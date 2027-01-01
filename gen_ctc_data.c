#define MA_NO_ENGINE
#define MINIAUDIO_IMPLEMENTATION
#include "dsp_internal.h"
#include "miniaudio.h"
#include "nn_morse.h"
#include <ctype.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *encode_symbol(char c);
int compare_doubles(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da > db) - (da < db);
}

#define SIM_STRIDE NN_CFG_SIM_STRIDE
#define NOISE_TBL_SIZE 16384
#define NOISE_TBL_MASK (NOISE_TBL_SIZE - 1)
#define MAX_REAL_SAMPLES (SAMPLE_RATE * 96)
#define CTC_MAX_FRAMES 256
#define CTC_MAX_LABEL 24
#define WATTERSON_DELAY_MAX 256
/* Live code merges tracks closer than 95 Hz and flags pairs under 200 Hz. */
#define QRM_TRACK_MIN_HZ 95.0
#define QRM_TRACK_MAX_HZ 200.0
static _Thread_local float g_raw_ctc_buf[1280][NN_CTC_FEAT_DIM];

static double g_gz_coeff[NUM_BINS], g_gz_cos[NUM_BINS], g_gz_sin[NUM_BINS];
static float *g_real_buf = NULL;
static size_t g_real_len = 0;

static char (*g_scp_calls)[16] = NULL;
static int g_scp_count = 0;

typedef struct {
  int32_t n_frames;
  int32_t label_len;
  int32_t is_qrm;
  int32_t is_hard;
  float snr_db;
  int32_t labels[CTC_MAX_LABEL];
  float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM];
} CtcRec;

static inline uint32_t rng_next(uint32_t *s) {
  uint32_t x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return (*s = x);
}

static void pick_random_soup(uint32_t *rng, char out[CTC_MAX_LABEL + 1]) {
  static const char KOCH[38] = {
      'K', 'M', 'R', 'S', 'U', 'A', 'P', 'T', 'L', 'O', 'W', 'I', 'N',
      'J', 'E', 'F', '0', 'Y', 'V', 'G', '5', 'Q', '9', 'Z', 'H', '3',
      '8', 'B', '?', '4', '2', '7', 'C', '1', 'D', '6', 'X', '/'};
  uint32_t lesson = 1u + (rng_next(rng) % 13u);
  uint32_t n_syms = lesson * 3u;
  if (n_syms > 38u)
    n_syms = 38u;
  uint32_t new_start = (n_syms > 3u) ? (n_syms - 3u) : 0u;
  int n_groups = ((rng_next(rng) % 3u) == 0u) ? 2 : 1;
  int pos = 0;
  for (int g = 0; g < n_groups && pos + 6 <= CTC_MAX_LABEL; g++) {
    if (g > 0 && pos < CTC_MAX_LABEL)
      out[pos++] = ' ';
    for (int i = 0; i < 6 && pos < CTC_MAX_LABEL; i++) {
      uint32_t idx = (new_start > 0u && (rng_next(rng) & 1u) == 0u)
                         ? (new_start + (rng_next(rng) % (n_syms - new_start)))
                         : (rng_next(rng) % n_syms);
      char ch = KOCH[idx];
      if ((ch == '/' || ch == '?') &&
          (pos == 0 || out[pos - 1] == ' ' || out[pos - 1] == '/' ||
           out[pos - 1] == '?'))
        ch = KOCH[rng_next(rng) % 12u];
      out[pos++] = ch;
    }
  }
  if (pos == 0)
    out[pos++] = 'K';
  out[pos] = '\0';
}

static inline double rand_u(uint32_t *s) {
  return (double)(rng_next(s) & 0xFFFFFFu) * (1.0 / 16777216.0);
}

static inline double rand_range(uint32_t *s, double lo, double hi) {
  return lo + rand_u(s) * (hi - lo);
}

static inline double rand_gauss(uint32_t *s) {
  return (rand_u(s) + rand_u(s) + rand_u(s) - 1.5) * 2.0;
}

static int char_to_id(char c) {
  if (c == ' ')
    return NN_CTC_SPACE_ID;
  c = (char)toupper((unsigned char)c);
  if (c >= 'A' && c <= 'Z')
    return c - 'A';
  if (c >= '0' && c <= '9')
    return 26 + (c - '0');
  if (c == '/')
    return 36;
  if (c == '?')
    return 37;
  return -1;
}

static void load_scp_vocab(const char *path) {
  FILE *fp = fopen(path, "r");
  if (!fp)
    return;
  int cap = 65536;
  g_scp_calls = malloc((size_t)cap * 16);
  if (!g_scp_calls) {
    fclose(fp);
    return;
  }
  char line[64];
  while (fgets(line, sizeof(line), fp)) {
    char *p = line;
    while (*p == ' ' || *p == '\t')
      p++;
    if (*p == '#' || *p == ';' || *p == '\r' || *p == '\n' || *p == '\0')
      continue;
    char norm[16] = {0};
    size_t j = 0;
    int too_long = 0;
    for (size_t i = 0; p[i]; i++) {
      unsigned char c = (unsigned char)p[i];
      if (isalnum(c) || c == '/') {
        if (j >= 8) {
          too_long = 1;
          break;
        }
        norm[j++] = (char)toupper(c);
      }
    }
    if (!too_long && j >= 3 && j <= 8) {
      if (g_scp_count >= cap) {
        cap *= 2;
        char (*tmp)[16] = realloc(g_scp_calls, (size_t)cap * 16);
        if (!tmp)
          break;
        g_scp_calls = tmp;
      }
      memcpy(g_scp_calls[g_scp_count++], norm, 16);
    }
  }
  fclose(fp);
  if (g_scp_count > 0)
    printf("[GEN-CTC] Loaded %d callsigns from %s\n", g_scp_count, path);
}
static void append_real_noise_wav(const char *path) {
  if (!path || !path[0] || g_real_len >= MAX_REAL_SAMPLES)
    return;
  ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 0, SAMPLE_RATE);
  ma_decoder dec;
  if (ma_decoder_init_file(path, &cfg, &dec) != MA_SUCCESS)
    return;
  int ch = (dec.outputChannels >= 2) ? 2 : 1;
  ma_decoder_uninit(&dec);
  cfg = ma_decoder_config_init(ma_format_f32, (ma_uint32)ch, SAMPLE_RATE);
  if (ma_decoder_init_file(path, &cfg, &dec) != MA_SUCCESS)
    return;
  if (!g_real_buf) {
    g_real_buf = malloc((size_t)MAX_REAL_SAMPLES * sizeof(float));
    if (!g_real_buf) {
      ma_decoder_uninit(&dec);
      return;
    }
  }
  size_t start = g_real_len, max_per_file = SAMPLE_RATE * 24;
  float raw[4096];
  double dphi = (2.0 * M_PI * 1500.0) / SAMPLE_RATE, sr = cos(dphi),
         si = sin(dphi), wr = 1.0, wi = 0.0, sum_sq = 0.0;

  while (g_real_len < MAX_REAL_SAMPLES && (g_real_len - start) < max_per_file) {
    ma_uint64 got = 0;
    if (ma_decoder_read_pcm_frames(&dec, raw, 2048, &got) != MA_SUCCESS ||
        got == 0)
      break;
    for (ma_uint64 i = 0; i < got && g_real_len < MAX_REAL_SAMPLES &&
                          (g_real_len - start) < max_per_file;
         i++) {
      double y = (ch == 2)
                     ? ((double)raw[2 * i] * wr - (double)raw[2 * i + 1] * wi)
                     : (double)raw[i];
      g_real_buf[g_real_len++] = (float)y;
      sum_sq += y * y;
      double nwr = wr * sr - wi * si;
      wi = wr * si + wi * sr;
      wr = nwr;
    }
  }
  ma_decoder_uninit(&dec);
  size_t added = g_real_len - start;
  if (added > SAMPLE_RATE) {
    float scale = (float)(0.04 / (sqrt(sum_sq / (double)added) + 1e-9));
    for (size_t i = start; i < g_real_len; i++)
      g_real_buf[i] *= scale;
    printf("[GEN-CTC] Added %.1fs off-air noise from %s (total %.1fs)\n",
           (double)added / SAMPLE_RATE, path, (double)g_real_len / SAMPLE_RATE);
  } else {
    g_real_len = start;
  }
}

typedef struct {
  char text[32];
  const char *pat;
  int pos, pat_idx, is_mark, rem_samp, ramp_samp, total_samp;
  double dot_s, dah_ratio, ratio, hz, phase, amp;
  double wr, wi, wsr, wsi;
  int active;
} CwInterferer;

typedef struct {
  double freq_hz, true_freq_hz, anchor_hz, drift_hz_s, sig_amp, qrm_ref_amp,
      phase, real_gain, elapsed_s, qrn_imp_amp, qsb_hz, qsb_depth,
      flutter_hz, flutter_d, key_click_amp;
  int ramp_ms_tenths;
  CwInterferer qrm1, qrm2;
  int use_watterson, delay_taps, d_head;
  double watt_alpha, watt_beta, path2_gain;
  double g1_i, g1_q, g2_i, g2_q;
  double dline_i[WATTERSON_DELAY_MAX], dline_q[WATTERSON_DELAY_MAX];
  int qrn_imp_rem, use_real, frame_stride, tick_counter;
  size_t real_pos;
} SimChan;

static void step_sim_frame(DecoderState *dec, StationTracker *st,
                           const SimChan *sc, double step_ms, CtcRec *rec,
                           int record, int frame_stride, int *tick_counter) {
  int ws = (dec->corr_head + PRETRIG_RING_SIZE - WIN_SIZE) % PRETRIG_RING_SIZE;
  if (ws + WIN_SIZE <= PRETRIG_RING_SIZE) {
    memcpy(dec->sample_ring, &dec->corr_ring[ws], sizeof(float) * WIN_SIZE);
  } else {
    int first = PRETRIG_RING_SIZE - ws;
    memcpy(dec->sample_ring, &dec->corr_ring[ws], sizeof(float) * (size_t)first);
    memcpy(dec->sample_ring + first, dec->corr_ring,
           sizeof(float) * (size_t)(WIN_SIZE - first));
  }

  double bins5[5] = {0};
  if (record) {
    int b0 = st->tracked_bin - 2;
    b0 = (b0 < 0) ? 0 : ((b0 > NUM_BINS - 5) ? NUM_BINS - 5 : b0);
    for (int k = 0; k < 5; k++) {
      int idx = b0 + k, pos = ws;
      double coeff = g_gz_coeff[idx], s1 = 0.0, s2 = 0.0;
      for (int n = 0; n < WIN_SIZE; n += SIM_STRIDE) {
        double s0 =
            (double)dec->corr_ring[pos] * dec->hann_window[n] + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
        pos += SIM_STRIDE;
        if (pos >= PRETRIG_RING_SIZE)
          pos -= PRETRIG_RING_SIZE;
      }
      bins5[k] = hypot(s1 - s2 * g_gz_cos[idx], s2 * g_gz_sin[idx]) * SIM_STRIDE;
    }
  }

  StationSnap snap[MAX_STATIONS] = {0};
  snap[0].freq_hz = st->kf_freq_hz;
  snap[0].iq_phase = st->iq_phase;
  snap[0].env_high = st->env_high;
  snap[0].env_low = st->env_low;
  snap[0].active = 1;
  snap[0].verified = 1;
  snap[0].confirmed_sig = 1;
  if (sc && sc->qrm1.active && fabs(sc->qrm1.hz - st->kf_freq_hz) >= QRM_TRACK_MIN_HZ) {
    snap[1].freq_hz = sc->qrm1.hz;
    snap[1].iq_phase = sc->qrm1.phase;
    snap[1].env_high = st->env_high * sc->qrm1.ratio;
    snap[1].env_low = st->env_low;
    snap[1].active = 1;
    snap[1].verified = 1;
    snap[1].confirmed_sig = 1;
  }
  if (sc && sc->qrm2.active && fabs(sc->qrm2.hz - st->kf_freq_hz) >= QRM_TRACK_MIN_HZ) {
    snap[2].freq_hz = sc->qrm2.hz;
    snap[2].iq_phase = sc->qrm2.phase;
    snap[2].env_high = st->env_high * sc->qrm2.ratio;
    snap[2].env_low = st->env_low;
    snap[2].active = 1;
    snap[2].verified = 1;
    snap[2].confirmed_sig = 1;
  }

  double dt_s = step_ms / 1000.0;
  double corr_snr = eval_station_correlator_snr(dec, snap, 0, st, dt_s);
  if (record)
    nn_morse_push_frame(&st->nn, st->last_corr_mag, st->env_low, st->env_high,
                        bins5, step_ms, st->est_dot_ms);
  int tone_det = bayesian_tone_detect(st, corr_snr, 3.8);
  if (tone_det) {
    if (!st->is_tone_active) {
      st->is_tone_active = 1;
      st->active_ms = step_ms;
      st->silence_ms = 0.0;
    } else {
      st->active_ms += step_ms;
    }
  } else {
    if (st->is_tone_active) {
      st->is_tone_active = 0;
      st->silence_ms = step_ms;
      st->active_ms = 0.0;
    } else {
      st->silence_ms += step_ms;
    }
  }

  (void)frame_stride;
  if (record && rec) {
    int idx = *tick_counter;
    (*tick_counter)++;
    if (idx < 1280) {
      int last = (st->nn.ring_head + NN_WIN_TICKS - 1) % NN_WIN_TICKS;
      float *rdst = g_raw_ctc_buf[idx];
      memcpy(rdst, st->nn.ring[last], sizeof(float) * NN_FEAT_DIM);
      rdst[26] = st->nn.cur_dphi;
      rdst[27] = st->nn.cur_par;
      memcpy(rdst + 28, st->nn.cur_sub_iq, sizeof(float) * 8);
      memcpy(rdst + 36, st->nn.cur_narrow5_iq, sizeof(float) * 10);
    }
    rec->n_frames = idx + 1;
  }
}

/* Noise floor of the real recording around one bin, measured like the live
 * estimator: 28th percentile of the neighbouring bins, averaged over the
 * stretch of audio this record will use. */
static double measure_real_floor(const DecoderState *dec, size_t start, int bin) {
  enum { HALF = 28, WINS = 12 };
  int lo = (bin > HALF) ? (bin - HALF) : 0;
  int hi = (bin + HALF < dec->active_bins) ? (bin + HALF) : (dec->active_bins - 1);
  double acc = 0.0;
  for (int w = 0; w < WINS; w++) {
    double mags[2 * HALF + 1];
    int cnt = 0;
    size_t base = (start + (size_t)w * (SAMPLE_RATE / 2)) % g_real_len;
    for (int b = lo; b <= hi; b++) {
      double s1 = 0.0, s2 = 0.0;
      size_t pos = base;
      for (int i = 0; i < WIN_SIZE; i += SIM_STRIDE) {
        double s0 = (double)g_real_buf[pos] * dec->hann_window[i] + g_gz_coeff[b] * s1 - s2;
        s2 = s1;
        s1 = s0;
        if ((pos += SIM_STRIDE) >= g_real_len)
          pos -= g_real_len;
      }
      mags[cnt++] = hypot(s1 - s2 * g_gz_cos[b], s2 * g_gz_sin[b]) * SIM_STRIDE;
    }
    qsort(mags, (size_t)cnt, sizeof(double), compare_doubles);
    acc += mags[(cnt * 28) / 100];
  }
  double nf = acc / WINS;
  return (nf > 1e-4) ? nf : 1e-4;
}

static void pick_qrm_burst(uint32_t *rng, char out[32]) {
  static const char *const QRM_KW[] = {"CQ",   "TEST", "5NN",  "TU",  "DE",
                                       "K",    "73",   "QRZ?", "AGN", "PSE",
                                       "DARC", "RSGB", "JARL", "14",  "28"};
  uint32_t r = rng_next(rng);
  if ((r % 3u) == 0u) {
    snprintf(out, 32, "%s", QRM_KW[(r >> 4) % 15u]);
  } else if (g_scp_count > 0) {
    snprintf(out, 32, "%s", g_scp_calls[(r >> 4) % (uint32_t)g_scp_count]);
  } else {
    snprintf(out, 32, "W%uAW", (unsigned)((r >> 4) % 10u));
  }
}

static void step_cw_interferer(uint32_t *rng, CwInterferer *q, double sig_amp) {
  if (!q->active)
    return;
  if (q->text[0] == '\0' || q->text[q->pos] == '\0') {
    pick_qrm_burst(rng, q->text);
    q->pos = 0;
    q->pat = NULL;
    q->pat_idx = 0;
    q->is_mark = 0;
    double pause_dots = rand_range(rng, 4.0, 14.0);
    q->rem_samp = (int)(pause_dots * q->dot_s * SAMPLE_RATE);
    q->total_samp = q->rem_samp;
    if (q->rem_samp < SIM_STRIDE * 2)
      q->rem_samp = SIM_STRIDE * 2;
    return;
  }
  if (q->is_mark) {
    q->is_mark = 0;
    q->pat_idx++;
    double gap_dots = (q->pat && q->pat[q->pat_idx] != '\0') ? 1.0 : 3.0;
    if (!q->pat || q->pat[q->pat_idx] == '\0') {
      q->pos++;
      q->pat = NULL;
      q->pat_idx = 0;
      if (q->text[q->pos] == ' ') {
        q->pos++;
        gap_dots = 7.0;
      }
    }
    q->rem_samp = (int)(gap_dots * q->dot_s * SAMPLE_RATE);
    q->total_samp = q->rem_samp;
    if (q->rem_samp < SIM_STRIDE * 2)
      q->rem_samp = SIM_STRIDE * 2;
    return;
  }
  while (q->text[q->pos] == ' ')
    q->pos++;
  if (q->text[q->pos] == '\0') {
    step_cw_interferer(rng, q, sig_amp);
    return;
  }
  if (!q->pat) {
    q->pat = encode_symbol(q->text[q->pos]);
    q->pat_idx = 0;
    if (!q->pat || q->pat[0] == '\0') {
      q->pos++;
      q->pat = NULL;
      q->rem_samp = SIM_STRIDE * 4;
      q->total_samp = q->rem_samp;
      return;
    }
  }
  q->is_mark = 1;
  double units = (q->pat[q->pat_idx] == '-') ? q->dah_ratio : 1.0;
  q->rem_samp = (int)(units * q->dot_s * SAMPLE_RATE);
  if (q->rem_samp < SIM_STRIDE * 2)
    q->rem_samp = SIM_STRIDE * 2;
  q->total_samp = q->rem_samp;
  q->ramp_samp = (int)(0.004 * SAMPLE_RATE);
  q->amp = sig_amp * q->ratio;
}

static inline double eval_cw_interferer(uint32_t *rng, CwInterferer *q,
                                        double sig_amp, double dt) {
  if (!q->active)
    return 0.0;
  if (q->rem_samp <= 0)
    step_cw_interferer(rng, q, sig_amp);
  double out = 0.0;
  if (q->is_mark) {
    int elapsed = q->total_samp - q->rem_samp;
    double env = 1.0;
    if (q->ramp_samp > 0) {
      if (elapsed < q->ramp_samp) {
        double u = (double)elapsed / (double)q->ramp_samp;
        env = u * u * (3.0 - 2.0 * u);
      } else if (q->rem_samp < q->ramp_samp) {
        double u = (double)q->rem_samp / (double)q->ramp_samp;
        env = u * u * (3.0 - 2.0 * u);
      }
    }
    if (q->wsr == 0.0 && q->wsi == 0.0) {
      double dp = 2.0 * M_PI * q->hz * dt;
      q->wsr = cos(dp);
      q->wsi = sin(dp);
      q->wr = cos(q->phase);
      q->wi = sin(q->phase);
    }
    double nwr = q->wr * q->wsr - q->wi * q->wsi;
    q->wi = q->wr * q->wsi + q->wi * q->wsr;
    q->wr = nwr;
    out = q->amp * env * q->wi;
  }
  q->rem_samp -= SIM_STRIDE;
  return out;
}

static void feed_seg(DecoderState *dec, StationTracker *st, uint32_t *rng,
                     const float *ntbl, SimChan *sc, int down, int nsamp,
                     CtcRec *rec, int record) {
  const double step_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE,
               dt = (double)SIM_STRIDE / SAMPLE_RATE;
  double ramp_s = (sc->ramp_ms_tenths > 0) ? (sc->ramp_ms_tenths * 0.0001) : 0.004;
  int ramp = (int)(ramp_s * SAMPLE_RATE);
  double inv_ramp = (ramp > 0) ? (1.0 / (double)ramp) : 0.0;
  uint32_t ni = rng_next(rng) & NOISE_TBL_MASK;
  double wr = cos(sc->phase), wi = sin(sc->phase);
  double base_dp =
      2.0 * M_PI * (sc->freq_hz + sc->drift_hz_s * sc->elapsed_s) * dt;
  double wsr = cos(base_dp), wsi = sin(base_dp);
  double qsb_dp = 2.0 * M_PI * sc->qsb_hz * dt;
  double qsb_wr = cos(2.0 * M_PI * sc->qsb_hz * sc->elapsed_s);
  double qsb_wi = sin(2.0 * M_PI * sc->qsb_hz * sc->elapsed_s);
  double qsb_sr = cos(qsb_dp), qsb_si = sin(qsb_dp);
  int step_cnt = 0;

  for (int i = 0; i < nsamp; i += SIM_STRIDE) {
    double sig = 0.0;
    sc->elapsed_s += dt;
    if (sc->drift_hz_s != 0.0) {
      double inst_f = sc->freq_hz + sc->drift_hz_s * sc->elapsed_s;
      sc->true_freq_hz = inst_f;
      double dp = 2.0 * M_PI * inst_f * dt;
      wsr = cos(dp);
      wsi = sin(dp);
    } else {
      sc->true_freq_hz = sc->freq_hz;
    }
    double nwr = wr * wsr - wi * wsi;
    wi = wr * wsi + wi * wsr;
    wr = nwr;
    double nqr = qsb_wr * qsb_sr - qsb_wi * qsb_si;
    qsb_wi = qsb_wr * qsb_si + qsb_wi * qsb_sr;
    qsb_wr = nqr;
    if ((++step_cnt & 63) == 0) {
      double inv_n = 1.5 - 0.5 * (wr * wr + wi * wi);
      wr *= inv_n;
      wi *= inv_n;
      double inv_q = 1.5 - 0.5 * (qsb_wr * qsb_wr + qsb_wi * qsb_wi);
      qsb_wr *= inv_q;
      qsb_wi *= inv_q;
    }
    double env = 0.0;
    if (down) {
      if (i < ramp) {
        double u = (double)i * inv_ramp;
        env = u * u * (3.0 - 2.0 * u);
      } else if (i >= nsamp - ramp) {
        double u = (double)(nsamp - 1 - i) * inv_ramp;
        env = u * u * (3.0 - 2.0 * u);
      } else {
        env = 1.0;
      }
    }
    double qsb = 1.0 - sc->qsb_depth * 0.5 * (1.0 - qsb_wr);
    double flt = 1.0, flt_c = 1.0, flt_s = 0.0;
    if (sc->flutter_d > 0.0) {
      double fph = 2.0 * M_PI * sc->flutter_hz * sc->elapsed_s;
      flt = 1.0 - sc->flutter_d * 0.5 * (1.0 - sin(fph));
      double pjit = 0.45 * sc->flutter_d * cos(fph);
      flt_c = cos(pjit);
      flt_s = sin(pjit);
    }
    double scale = sc->sig_amp * qsb * flt * env;
    double bb_i = scale * (wr * flt_c - wi * flt_s);
    double bb_q = scale * (wi * flt_c + wr * flt_s);
    if (sc->use_watterson) {
      sc->g1_i = sc->watt_alpha * sc->g1_i + sc->watt_beta * rand_gauss(rng);
      sc->g1_q = sc->watt_alpha * sc->g1_q + sc->watt_beta * rand_gauss(rng);
      sc->g2_i = sc->watt_alpha * sc->g2_i + sc->watt_beta * rand_gauss(rng);
      sc->g2_q = sc->watt_alpha * sc->g2_q + sc->watt_beta * rand_gauss(rng);
      sc->dline_i[sc->d_head] = bb_i;
      sc->dline_q[sc->d_head] = bb_q;
      int tap2 = (sc->d_head + WATTERSON_DELAY_MAX - sc->delay_taps) %
                 WATTERSON_DELAY_MAX;
      sc->d_head = (sc->d_head + 1) % WATTERSON_DELAY_MAX;
      double p1_q = sc->g1_i * bb_q + sc->g1_q * bb_i;
      double p2_q = sc->path2_gain * (sc->g2_i * sc->dline_q[tap2] +
                                      sc->g2_q * sc->dline_i[tap2]);
      sig = 0.75 * (p1_q + p2_q);
    } else {
      sig = bb_q;
    }
    double qrm_ref = (sc->qrm_ref_amp > 0.0) ? sc->qrm_ref_amp : sc->sig_amp;
    double qrm = eval_cw_interferer(rng, &sc->qrm1, qrm_ref, dt) +
                 eval_cw_interferer(rng, &sc->qrm2, qrm_ref, dt);
    double bg = (sc->use_real && g_real_buf)
                    ? (sc->real_gain * (double)g_real_buf[sc->real_pos])
                    : (0.04 * (double)ntbl[ni]);
    if (down && sc->key_click_amp > 0.0 && (i < ramp + 16 || i >= nsamp - ramp - 16)) {
      bg += sc->key_click_amp * (double)ntbl[(ni + 911u) & NOISE_TBL_MASK];
    }
    if (sc->qrn_imp_rem > 0) {
      bg += sc->qrn_imp_amp * (double)ntbl[(ni + 317u) & NOISE_TBL_MASK];
      sc->qrn_imp_rem -= SIM_STRIDE;
    } else if (record && (rng_next(rng) & 0x3FFFu) == 0u) {
      sc->qrn_imp_amp = rand_range(rng, 0.28, 0.72);
      sc->qrn_imp_rem = (int)(rand_range(rng, 0.0015, 0.0040) * SAMPLE_RATE);
    }
    if (sc->use_real && g_real_len > 0 &&
        (sc->real_pos += SIM_STRIDE) >= g_real_len)
      sc->real_pos -= g_real_len;
    dec->corr_ring[dec->corr_head] = (float)(sig + qrm + bg);
    ni = (ni + 1u) & NOISE_TBL_MASK;
    if ((dec->corr_head += SIM_STRIDE) >= PRETRIG_RING_SIZE)
      dec->corr_head -= PRETRIG_RING_SIZE;
    if ((dec->ring_fill += SIM_STRIDE) >= HOP_SIZE) {
      dec->ring_fill -= HOP_SIZE;
      step_sim_frame(dec, st, sc, step_ms, rec, record, sc->frame_stride,
                     &sc->tick_counter);
    }
  }
  sc->phase = atan2(wi, wr);
}

static void pick_call(uint32_t *rng, char out[16]) {
  uint32_t r = rng_next(rng);
  if (g_scp_count > 0 && (r % 10u) < 8u) {
    snprintf(out, 16, "%s", g_scp_calls[(r >> 4) % (uint32_t)g_scp_count]);
    size_t l = strlen(out);
    if (l <= 6 && (r % 11u) == 0 && strchr(out, '/') == NULL) {
      const char *sfx[] = {"/P", "/M", "/4", "/QRP"};
      strncat(out, sfx[(r >> 12) % 4u], 15 - l);
    }
    return;
  }
  int pfx_len = 1 + (int)((r >> 4) % 2u);
  int sfx_len = 2 + (int)((r >> 6) % 2u);
  int pos = 0;
  for (int i = 0; i < pfx_len; i++)
    out[pos++] = (char)('A' + (rng_next(rng) % 26u));
  out[pos++] = (char)('0' + (rng_next(rng) % 10u));
  for (int i = 0; i < sfx_len; i++)
    out[pos++] = (char)('A' + (rng_next(rng) % 26u));
  out[pos] = '\0';
}

static void pick_word(uint32_t *rng, char out[16]) {
  static const char *const KW[] = {
      "CQ",   "TEST", "5NN", "599", "579", "559",  "QRZ?", "QRL?", "POTA",
      "SOTA", "IOTA", "DE",  "TU",  "73",  "88",   "AGN",  "PSE",  "BK",
      "SK",   "AR",   "WW",  "WPX", "NY",  "IL",   "DX",   "SRAL", "PZK",
      "CRC",  "HQ",   "K",   "QTH", "QSL", "NAME", "RIG",  "ANT",  "PWR",
      "WX",   "RST",  "UR",  "FB",  "OM",  "YL",   "ES",   "TNX",  "FER"};
  static const char *const ZONES[] = {"04", "05", "14", "15", "16", "20",
                                      "25", "28", "29", "33", "NY", "IL",
                                      "CA", "TX", "ON", "DL", "JA", "EU"};
  uint32_t r = rng_next(rng);
  uint32_t bucket = r % 20u;
  if (bucket < 5u) {
    snprintf(out, 16, "%s", KW[(r >> 4) % (sizeof(KW) / sizeof(KW[0]))]);
    return;
  }
  if (bucket < 8u) {
    uint32_t v = r >> 5;
    if ((v % 3u) == 0u)
      snprintf(out, 16, "%03u", (unsigned)((v >> 2) % 999u) + 1u);
    else if ((v % 3u) == 1u)
      snprintf(out, 16, "5NN%s",
               ZONES[(v >> 2) % (sizeof(ZONES) / sizeof(ZONES[0]))]);
    else
      snprintf(out, 16, "5NN%03u", (unsigned)((v >> 2) % 250u) + 1u);
    return;
  }
  pick_call(rng, out);
}
static void pick_phrase(uint32_t *rng, char out[CTC_MAX_LABEL + 1]) {
  static const char *const NAMES[] = {"BOB",  "TOM",  "JIM",  "MIKE", "JOHN",
                                      "PAUL", "DAVE", "TIM",  "SAM",  "HANS",
                                      "MAX",  "ALEX", "MARK", "JAN",  "KEN"};
  static const char *const RIGS[] = {"IC7300", "FT991A", "KX3",   "K3",
                                     "TS590",  "FT891",  "IC705", "G90"};
  static const char *const WXS[] = {"SUN",  "CLDY", "RAIN", "WARM",
                                    "COOL", "COLD", "WIND", "FB"};
  static const char *const RAG_RSTS[] = {"579", "559", "589", "55N"};
  static const char *const HQ_CALLS[] = {
      "DA0HQ", "TM0HQ", "SN0HQ", "II1HQ", "EM5HQ", "B8HQ",  "R3HQ",
      "LZ0HQ", "YR0HQ", "OM0HQ", "OL4HQ", "S50HQ", "9A0HQ", "E7HQ"};
  static const char *const IARU_SOCS[] = {
      "DARC", "RSGB", "JARL",  "URE", "ARI",  "REF",  "PZK",
      "ARRL", "RAC",  "VERON", "UBA", "USKA", "NRRL", "SSA"};
  char c1[16], c2[16], base1[16], tmp[64];
  pick_call(rng, c1);
  pick_call(rng, c2);
  snprintf(base1, sizeof(base1), "%s", c1);
  char *slash = strchr(base1, '/');
  if (slash)
    *slash = '\0';

  uint32_t r = rng_next(rng);
  const char *c_rst = ((r >> 12) % 5u == 0u) ? "ENN" : "5NN";
  const char *r_rst = RAG_RSTS[(r >> 14) % 4u];
  switch (r % 16u) {
  case 0:
    snprintf(tmp, sizeof(tmp), "CQ TEST %s", c1);
    break;
  case 1:
    snprintf(tmp, sizeof(tmp), "TEST %s %s", c1, c1);
    break;
  case 2:
    snprintf(tmp, sizeof(tmp), "%s TEST", c1);
    break;
  case 3:
    snprintf(tmp, sizeof(tmp), "TU %s TEST", c1);
    break;
  case 4:
    snprintf(tmp, sizeof(tmp), "%s %s %02u", c1, c_rst,
             (unsigned)(((r >> 4) % 40u) + 1u));
    break;
  case 5:
    snprintf(tmp, sizeof(tmp), "%s %02u TU", c_rst,
             (unsigned)(((r >> 4) % 40u) + 1u));
    break;
  case 6:
    snprintf(tmp, sizeof(tmp), "DE %s %s", c1, c1);
    break;
  case 7:
    snprintf(tmp, sizeof(tmp), "%s %s K", c1, c2);
    break;
  case 8:
    snprintf(tmp, sizeof(tmp), "CQ POTA DE %s/P K", base1);
    break;
  case 9:
    snprintf(tmp, sizeof(tmp), "CQ SOTA DE %s/P K", base1);
    break;
  case 10:
    snprintf(tmp, sizeof(tmp), "UR RST %s %s QTH", r_rst, r_rst);
    break;
  case 11:
    snprintf(tmp, sizeof(tmp), "NAME IS %s RIG %s",
             NAMES[(r >> 6) % (sizeof(NAMES) / sizeof(NAMES[0]))],
             RIGS[(r >> 10) % (sizeof(RIGS) / sizeof(RIGS[0]))]);
    break;
  case 12:
    snprintf(tmp, sizeof(tmp), "WX %s PWR 100W",
             WXS[(r >> 6) % (sizeof(WXS) / sizeof(WXS[0]))]);
    break;
  case 13:
    snprintf(tmp, sizeof(tmp), "TEST %s %s",
             HQ_CALLS[(r >> 6) % (sizeof(HQ_CALLS) / sizeof(HQ_CALLS[0]))],
             HQ_CALLS[(r >> 6) % (sizeof(HQ_CALLS) / sizeof(HQ_CALLS[0]))]);
    break;
  case 14:
    snprintf(tmp, sizeof(tmp), "%s %s %s", c1, c_rst,
             IARU_SOCS[(r >> 6) % (sizeof(IARU_SOCS) / sizeof(IARU_SOCS[0]))]);
    break;
  default:
    snprintf(tmp, sizeof(tmp), "R TU 73 DE %s SK", c1);
    break;
  }
  size_t tlen = strlen(tmp);
  if (tlen <= CTC_MAX_LABEL) {
    memcpy(out, tmp, tlen + 1);
  } else {
    size_t n = strlen(c1);
    if (n > CTC_MAX_LABEL)
      n = CTC_MAX_LABEL;
    memcpy(out, c1, n);
    out[n] = '\0';
  }
}

static void pick_dx_phrase(uint32_t *rng, char out[CTC_MAX_LABEL + 1]) {
  char c1[16], c2[16], tmp[64];
  pick_call(rng, c1);
  pick_call(rng, c2);
  uint32_t r = rng_next(rng);
  unsigned up_khz = 1u + ((r >> 6) % 9u);
  switch (r % 10u) {
  case 0:
    snprintf(tmp, sizeof(tmp), "CQ DX DE %s %s K", c1, c1);
    break;
  case 1:
    snprintf(tmp, sizeof(tmp), "CQ DX %s %s", c1, c1);
    break;
  case 2:
    snprintf(tmp, sizeof(tmp), "DE %s %s K", c1, c1);
    break;
  case 3:
    snprintf(tmp, sizeof(tmp), "DE %s UP %u", c1, up_khz);
    break;
  case 4:
    snprintf(tmp, sizeof(tmp), "QSX UP %u DE %s", up_khz, c1);
    break;
  case 5:
    snprintf(tmp, sizeof(tmp), "%s 599 599 BK", c1);
    break;
  case 6:
    snprintf(tmp, sizeof(tmp), "%s TU 599 %s", c1, c2);
    break;
  case 7:
    snprintf(tmp, sizeof(tmp), "CQ IOTA DE %s K", c1);
    break;
  case 8:
    snprintf(tmp, sizeof(tmp), "AGN DE %s %s", c1, c1);
    break;
  default:
    snprintf(tmp, sizeof(tmp), "R TU 73 DE %s SK", c1);
    break;
  }
  size_t tlen = strlen(tmp);
  if (tlen <= CTC_MAX_LABEL) {
    memcpy(out, tmp, tlen + 1);
  } else {
    size_t n = strlen(c1);
    if (n > CTC_MAX_LABEL)
      n = CTC_MAX_LABEL;
    memcpy(out, c1, n);
    out[n] = '\0';
  }
}

static int is_rubber_stamp_word(const char *phrase, int start, int end) {
  int wlen = end - start;
  if (wlen == 2 && (memcmp(phrase + start, "TU", 2) == 0 ||
                    memcmp(phrase + start, "CQ", 2) == 0 ||
                    memcmp(phrase + start, "DE", 2) == 0 ||
                    memcmp(phrase + start, "73", 2) == 0))
    return 1;
  if (wlen == 3 && (memcmp(phrase + start, "5NN", 3) == 0 ||
                    memcmp(phrase + start, "ENN", 3) == 0 ||
                    memcmp(phrase + start, "599", 3) == 0 ||
                    memcmp(phrase + start, "589", 3) == 0 ||
                    memcmp(phrase + start, "579", 3) == 0 ||
                    memcmp(phrase + start, "559", 3) == 0 ||
                    memcmp(phrase + start, "55N", 3) == 0))
    return 1;
  if (wlen == 4 && memcmp(phrase + start, "TEST", 4) == 0)
    return 1;
  return 0;
}

int main(int argc, char **argv) {
  int dx_mode = 0, hard_mode = 0, pos = 0;
  uint32_t seed_base = 0xA5A51234u;
  int total = 180000;
  const char *out_path = "nn_ctc_data.bin";
  for (int a = 1; a < argc; a++) {
    if (strcmp(argv[a], "--dx") == 0) {
      dx_mode = 1;
    } else if (strcmp(argv[a], "--hard") == 0) {
      hard_mode = 1;
    } else if (strcmp(argv[a], "--seed") == 0 && a + 1 < argc) {
      seed_base = (uint32_t)strtoul(argv[++a], NULL, 0);
    } else if (pos == 0) {
      total = atoi(argv[a]);
      pos++;
    } else if (pos == 1) {
      out_path = argv[a];
      pos++;
    } else {
      append_real_noise_wav(argv[a]);
    }
  }
  if (total < 100)
    total = 100;
  load_scp_vocab("MASTER.SCP");
  char tmp_path[512];
  snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", out_path);
  CtcRec *recs = malloc((size_t)total * sizeof(CtcRec));
  FILE *fp = fopen(tmp_path, "wb");
  if (!recs || !fp) {
    if (fp)
      fclose(fp);
    free(recs);
    return 1;
  }
  double dummy[NUM_BINS];
  (void)dummy;
  for (int b = 0; b < NUM_BINS; b++) {
    dummy[b] = 0.26;
    double dphi = (2.0 * M_PI * (MIN_BIN + b) * SIM_STRIDE) / FFT_SIZE;
    g_gz_cos[b] = cos(dphi);
    g_gz_sin[b] = sin(dphi);
    g_gz_coeff[b] = 2.0 * g_gz_cos[b];
  }
  int hist_wpm[5] = {0};
  int hist_len[4] = {0};
  int valid_total = 0;
#pragma omp parallel
  {
    DecoderState *dec = calloc(1, sizeof(DecoderState));
    float *ntbl = malloc(NOISE_TBL_SIZE * sizeof(float));
    uint32_t ir = 0x517CC1B7u;
    for (int i = 0; i < NOISE_TBL_SIZE; i++)
      ntbl[i] = (float)(rand_u(&ir) + rand_u(&ir) + rand_u(&ir) - 1.5) * 2.0f;
    for (int i = 0; i < WIN_SIZE; i++)
      dec->hann_window[i] =
          0.5 * (1.0 - cos((2.0 * M_PI * i) / (WIN_SIZE - 1)));
    for (int i = 0; i < CORR_WIN_SIZE; i++)
      dec->corr_hann_window[i] =
          0.5 * (1.0 - cos((2.0 * M_PI * i) / (CORR_WIN_SIZE - 1)));
    for (int i = 0; i < DX_NARROW_WIN_SIZE; i++)
      dec->dx_narrow_hann_window[i] =
          0.5 * (1.0 - cos((2.0 * M_PI * i) / (DX_NARROW_WIN_SIZE - 1)));
    dec->active_bins = 413;
    dec->avg_noise_floor = 0.26;
    for (int b = 0; b < NUM_BINS; b++)
      dec->local_noise_floor[b] = 0.26;
#pragma omp for schedule(dynamic, 16) reduction(+ : hist_wpm, hist_len, valid_total)
    for (int n = 0; n < total; n++) {
      uint32_t rng = seed_base ^ (uint32_t)(n * 2654435761u);
      int final_lcnt = 0;
      double final_wpm = 0.0;
      for (int attempt = 0; attempt < 6; attempt++) {
        memset(&recs[n], 0, sizeof(CtcRec));
        char phrase[CTC_MAX_LABEL + 1];
        uint32_t mode_r = rng_next(&rng) % 20u;
        if (dx_mode) {
          if (attempt >= 3 || mode_r < 7u)
            pick_random_soup(&rng, phrase);
          else if (mode_r < 10u)
            pick_call(&rng, phrase);
          else
            pick_dx_phrase(&rng, phrase);
        } else if (attempt >= 3 || mode_r < 8u)
          pick_random_soup(&rng, phrase);
        else if (mode_r < 12u)
          pick_word(&rng, phrase);
        else
          pick_phrase(&rng, phrase);
        int plen = (int)strlen(phrase);
        int is_multi = (memchr(phrase, ' ', (size_t)plen) != NULL);
        int hard = hard_mode || (rand_u(&rng) < NN_CFG_HARD_BUG_PROB);
        double min_wpm =
            is_multi ? NN_CFG_CTC_PHRASE_MIN_WPM
                     : ((attempt >= 2) ? 18.0 : NN_CFG_CTC_MIN_WPM);
        double wpm = rand_range(&rng, min_wpm, NN_CFG_CTC_MAX_WPM);
        double dot = 1200.0 / wpm, est_dot = dot * rand_range(&rng, 0.88, 1.15);
        int fstride = (est_dot > 10.0)
                          ? (int)llround(est_dot / NN_CFG_CTC_STRIDE_DIVISOR)
                          : 2;
        fstride = (fstride < 1)
                      ? 1
                      : ((fstride > NN_CFG_CTC_MAX_STRIDE)
                             ? NN_CFG_CTC_MAX_STRIDE
                             : fstride);
        double farn_mult = (wpm <= 24.0 && rand_u(&rng) < NN_CFG_FARNSWORTH_PROB)
                               ? rand_range(&rng, NN_CFG_FARNSWORTH_GAP_MIN,
                                            NN_CFG_FARNSWORTH_GAP_MAX)
                               : 1.0;
        double dah_ratio = hard ? rand_range(&rng, 2.75, NN_CFG_DAH_RATIO_MAX)
                                : rand_range(&rng, 2.85, 3.20);
        double jit = rand_range(&rng, 0.0, hard ? 0.15 : 0.07);
        double qsk_frac =
            (hard && rand_u(&rng) < 0.45) ? rand_range(&rng, 0.15, 0.55) : 0.0;
        double front_att =
            (hard && rand_u(&rng) < 0.35) ? rand_range(&rng, 0.40, 0.78) : 1.0;
        int has_qsb = (rand_u(&rng) < (dx_mode ? 0.75 : 0.45));
        double fhz = rand_range(&rng, 240.0, 2600.0);
        double snr = dx_mode ? rand_range(&rng, -1.5, 16.0)
                             : rand_range(&rng, 6.0, 48.0);
        int use_real = (g_real_buf != NULL && g_real_len > 0 && rand_u(&rng) < 0.70);
        int use_watt = (rand_u(&rng) < (dx_mode ? 0.75 : 0.45)),
            close_pileup = (!dx_mode && rand_u(&rng) < NN_CFG_CLOSE_PILEUP_PROB);
        double qrm_off = close_pileup
                             ? rand_range(&rng, NN_CFG_CLOSE_PILEUP_OFF_MIN,
                                          NN_CFG_CLOSE_PILEUP_OFF_MAX)
                             : rand_range(&rng, 90.0, 240.0);
        double qrm_ratio = close_pileup
                               ? rand_range(&rng, NN_CFG_CLOSE_PILEUP_RATIO_MIN,
                                            NN_CFG_CLOSE_PILEUP_RATIO_MAX)
                               : (dx_mode ? rand_range(&rng, 0.15, 0.45)
                                          : rand_range(&rng, 0.35, hard ? 1.15 : 0.85));
        double qrm_wpm = rand_range(&rng, 16.0, 42.0);
        int has_qrm2 = (close_pileup && rand_u(&rng) < 0.25);
        double qrm2_off = rand_range(&rng, 22.0, 95.0);
        double qrm2_wpm = rand_range(&rng, 18.0, 40.0);
        double dt_step = (double)SIM_STRIDE / SAMPLE_RATE;
        double alpha = exp(
            -M_PI *
            (hard ? rand_range(&rng, 1.2, 3.5) : rand_range(&rng, 0.3, 1.4)) *
            dt_step);
        int dtaps = (int)llround(rand_range(&rng, 0.0005, 0.0030) / dt_step);
        dtaps = (dtaps < 1)
                    ? 1
                    : ((dtaps >= WATTERSON_DELAY_MAX) ? WATTERSON_DELAY_MAX - 1
                                                      : dtaps);
        int bin = (int)llround((fhz / BIN_HZ) - MIN_BIN);
        bin = (bin < 5) ? 5 : ((bin >= NUM_BINS - 5) ? NUM_BINS - 6 : bin);
        SimChan sc = {
            .freq_hz = fhz,
            .true_freq_hz = fhz,
            .anchor_hz = bin_to_hz(bin),
            .drift_hz_s = hard ? rand_range(&rng, -3.0, 3.0) : 0.0,
            .sig_amp = 0.04 * pow(10.0, snr / 20.0) * 0.25,
            .qrm_ref_amp = 0.04 * pow(10.0, snr / 20.0) * 0.25,
            .phase = rand_range(&rng, 0.0, 6.28),
            .real_gain = rand_range(&rng, 0.5, 1.2),
            .qsb_hz = has_qsb ? rand_range(&rng, 0.4, 3.8) : 0.2,
            .qsb_depth = has_qsb ? rand_range(&rng, dx_mode ? 0.30 : 0.25, 0.68) : 0.0,
            .flutter_hz = (dx_mode && rand_u(&rng) < 0.55) ? rand_range(&rng, 1.5, 7.5) : 0.0,
            .flutter_d = 0.0,
            .ramp_ms_tenths = (hard && rand_u(&rng) < 0.35) ? (int)rand_range(&rng, 4.0, 12.0) : 40,
            .key_click_amp = (hard && rand_u(&rng) < 0.35) ? rand_range(&rng, 0.12, 0.38) : 0.0,
            .qrm1 = {.active = close_pileup || (rand_u(&rng) < (dx_mode ? 0.08 : 0.30)),
                     .hz = fhz + ((rand_u(&rng) < 0.5) ? -1.0 : 1.0) * qrm_off,
                     .ratio = qrm_ratio,
                     .phase = rand_range(&rng, 0.0, 6.28),
                     .dot_s = 1.2 / qrm_wpm,
                     .dah_ratio = rand_range(&rng, 2.8, 3.6),
                     .rem_samp =
                         (int)(rand_range(&rng, 0.02, 0.25) * SAMPLE_RATE)},
            .qrm2 = {.active = has_qrm2,
                     .hz = fhz + ((rand_u(&rng) < 0.5) ? -1.0 : 1.0) * qrm2_off,
                     .ratio = rand_range(&rng, 0.45, 1.15),
                     .phase = rand_range(&rng, 0.0, 6.28),
                     .dot_s = 1.2 / qrm2_wpm,
                     .dah_ratio = rand_range(&rng, 2.8, 3.6),
                     .rem_samp =
                         (int)(rand_range(&rng, 0.03, 0.35) * SAMPLE_RATE)},
            .use_watterson = use_watt,
            .delay_taps = dtaps,
            .watt_alpha = alpha,
            .watt_beta = sqrt(1.0 - alpha * alpha) * 0.70710678,
            .path2_gain = rand_range(&rng, 0.35, 0.85),
            .g1_i = 0.7 + 0.3 * rand_gauss(&rng),
            .g1_q = 0.3 * rand_gauss(&rng),
            .g2_i = 0.5 * rand_gauss(&rng),
            .g2_q = 0.5 * rand_gauss(&rng),
            .use_real = use_real,
            .frame_stride = fstride,
            .real_pos =
                use_real
                    ? ((size_t)(rand_u(&rng) * (double)(g_real_len - 1)) & ~7u)
                    : 0};
        dec->ring_fill = dec->corr_head = 0;
        memset(dec->corr_ring, 0, sizeof(dec->corr_ring));
        StationTracker *stp = &dec->stations[0];
        memset(stp, 0, sizeof(*stp));
        if (sc.flutter_hz > 0.0)
          sc.flutter_d = rand_range(&rng, 0.20, 0.55);
        double nf_est = use_real ? (sc.real_gain * measure_real_floor(dec, sc.real_pos, bin)) : 1.74;
        double rec_nf[NUM_BINS];
        for (int b = 0; b < NUM_BINS; b++)
          rec_nf[b] = nf_est;
        dec->avg_noise_floor = nf_est;
        memcpy(dec->local_noise_floor, rec_nf, sizeof(rec_nf));
        init_tracker(stp, 1, bin, rec_nf);
        stp->verified = stp->early_redecoded = 1;
        stp->nn.enabled = 2;
        stp->kf_freq_hz = fhz + rand_range(&rng, -7.0, 7.0);
        stp->est_dot_ms = est_dot;
        double d1 = fabs(sc.qrm1.hz - fhz), d2 = fabs(sc.qrm2.hz - fhz);
        stp->qrm_collision = (sc.qrm1.active && d1 >= QRM_TRACK_MIN_HZ && d1 < QRM_TRACK_MAX_HZ) ||
                             (sc.qrm2.active && d2 >= QRM_TRACK_MIN_HZ && d2 < QRM_TRACK_MAX_HZ);
        nn_morse_set_qrm(&stp->nn, stp->qrm_collision);
        int cold_start = (rand_u(&rng) < NN_CFG_COLD_START_PROB);
        if (!cold_start) {
          feed_seg(dec, stp, &rng, ntbl, &sc, 0,
                   ((int)((dot * 4.0 / 1000.0) * SAMPLE_RATE)) & ~3, NULL, 0);
          for (int p = 0; p < 1; p++) {
            for (int e = 0; e < 3; e++) {
              feed_seg(dec, stp, &rng, ntbl, &sc, 1,
                       ((int)((dot / 1000.0) * SAMPLE_RATE)) & ~3, NULL, 0);
              feed_seg(dec, stp, &rng, ntbl, &sc, 0,
                       ((int)((dot / 1000.0) * SAMPLE_RATE)) & ~3, NULL, 0);
            }
            feed_seg(dec, stp, &rng, ntbl, &sc, 1,
                     ((int)((dot * 3.0 / 1000.0) * SAMPLE_RATE)) & ~3, NULL, 0);
            if (p < 2)
              feed_seg(dec, stp, &rng, ntbl, &sc, 0,
                       ((int)((dot * 3.0 / 1000.0) * SAMPLE_RATE)) & ~3, NULL,
                       0);
          }
        } else {
          stp->env_high = stp->env_low * rand_range(&rng, 1.4, 3.2);
        }
        double lead_sil = dot * rand_range(&rng, 1.5, 8.0);
        feed_seg(dec, stp, &rng, ntbl, &sc, 0,
                 ((int)((lead_sil / 1000.0) * SAMPLE_RATE)) & ~3, &recs[n], 1);
        double wpm_slope =
            (hard && rand_u(&rng) < 0.25) ? rand_range(&rng, -0.04, 0.04) : 0.0;
        double burst_scale = 1.0;
        double base_sig_amp = sc.sig_amp;
        int qsb_split_pos =
            (!is_multi && plen >= 4 && rand_u(&rng) < 0.18)
                ? (1 + (int)(rng_next(&rng) % (uint32_t)(plen - 2)))
                : -1;
        int lcnt = 0, truncated = 0;
        for (int c = 0; c < plen && lcnt < CTC_MAX_LABEL; c++) {
          if (c == 0 || phrase[c - 1] == ' ') {
            int we = c;
            while (we < plen && phrase[we] != ' ')
              we++;
            if (is_multi && is_rubber_stamp_word(phrase, c, we) &&
                rand_u(&rng) < 0.45)
              burst_scale = rand_range(&rng, 0.68, 0.85);
            else
              burst_scale = 1.0;
          }
          double cur_dot = dot * burst_scale * (1.0 + (wpm_slope / (double)(plen > 0 ? plen : 1)) * c);
          cur_dot =
              (cur_dot < 20.0) ? 20.0 : ((cur_dot > 165.0) ? 165.0 : cur_dot);
          if (phrase[c] == ' ') {
            double wg = ((rand_u(&rng) < 0.25)
                             ? (dot * rand_range(&rng, 4.50, 5.50))
                             : (dot * rand_range(&rng, 5.50, 8.50))) *
                        farn_mult;
            feed_seg(dec, stp, &rng, ntbl, &sc, 0,
                     ((int)((wg / 1000.0) * SAMPLE_RATE)) & ~3, &recs[n], 1);
            if (recs[n].n_frames >= 1280) {
              truncated = 1;
              break;
            }
            recs[n].labels[lcnt++] = NN_CTC_SPACE_ID;
            continue;
          }
          int cid = char_to_id(phrase[c]);
          const char *pat = encode_symbol(phrase[c]);
          if (cid < 0 || !pat)
            continue;
          int bug_clip = (hard && rand_u(&rng) < 0.45);
          double cur_eg =
              fmax(cur_dot * (bug_clip ? 0.52 : 0.65), cur_dot * (2.0 - (dah_ratio / 3.0)));
          for (int k = 0; pat[k]; k++) {
            double elem_scale = (pat[k] == '-')
                ? (dah_ratio * (bug_clip ? rand_range(&rng, 1.05, 1.25) : 1.0))
                : (bug_clip && k > 0 && pat[k + 1] ? rand_range(&rng, 0.58, 0.85) : 1.0);
            double d = cur_dot * elem_scale *
                       rand_range(&rng, 1.0 - jit, 1.0 + jit);
            sc.sig_amp = base_sig_amp;
            if (c == 0 && k == 0) {
              if (qsk_frac > 0.0)
                d *= (1.0 - qsk_frac);
              sc.sig_amp = base_sig_amp * front_att;
            }
            feed_seg(dec, stp, &rng, ntbl, &sc, 1,
                     ((int)((d / 1000.0) * SAMPLE_RATE)) & ~3, &recs[n], 1);
            sc.sig_amp = base_sig_amp;
            if (pat[k + 1])
              feed_seg(dec, stp, &rng, ntbl, &sc, 0,
                       ((int)((cur_eg * rand_range(&rng, 0.85, 1.20) / 1000.0) *
                              SAMPLE_RATE)) &
                           ~3,
                       &recs[n], 1);
          }
          if (recs[n].n_frames >= 1280) {
            truncated = 1;
            break;
          }
          recs[n].labels[lcnt++] = cid;
          if (c + 1 < plen && phrase[c + 1] != ' ') {
            double cgap = ((c == qsb_split_pos)
                               ? (cur_dot * rand_range(&rng, 3.55, 4.10))
                               : (cur_dot * rand_range(&rng, 2.50, 3.50))) *
                          farn_mult;
            feed_seg(dec, stp, &rng, ntbl, &sc, 0,
                     ((int)((cgap / 1000.0) * SAMPLE_RATE)) & ~3, &recs[n], 1);
          } else if (c + 1 == plen) {
            feed_seg(dec, stp, &rng, ntbl, &sc, 0,
                     ((int)((dot * rand_range(&rng, 3.5, 4.5) / 1000.0) *
                            SAMPLE_RATE)) &
                         ~3,
                     &recs[n], 1);
          }
        }
        /* Only trailing silence can run past the buffer here; drop the excess. */
        int raw_n = (recs[n].n_frames > 1280) ? 1280 : recs[n].n_frames;
        if (!truncated && lcnt > 0) {
          int dec = fstride;
          int min_dec = (raw_n + CTC_MAX_FRAMES - 1) / CTC_MAX_FRAMES;
          if (dec < min_dec) dec = min_dec;
          if (dec < 1) dec = 1;
          int out_f = 0;
          for (int i = 0; i < raw_n && out_f < CTC_MAX_FRAMES; i += dec) {
            int ej = (i + dec < raw_n) ? (i + dec) : raw_n;
            float inv_c = 1.0f / (float)(ej - i);
            float *dst = recs[n].frames[out_f++];
            memset(dst, 0, sizeof(float) * NN_CTC_FEAT_DIM);
            for (int j = i; j < ej; j++)
              for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
                dst[c] += g_raw_ctc_buf[j][c];
            for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
              dst[c] *= inv_c;
          }
          recs[n].n_frames = out_f;
        }
        if (!truncated && lcnt > 0 && recs[n].n_frames >= 4 * lcnt + 2) {
          final_lcnt = lcnt;
          final_wpm = wpm;
          recs[n].is_qrm = (sc.qrm1.active && d1 <= 220.0) ||
                           (sc.qrm2.active && d2 <= 220.0);
          recs[n].is_hard = hard;
          recs[n].snr_db = (float)snr;
          break;
        }
      }
      recs[n].label_len = final_lcnt;
      if (final_lcnt > 0) {
        valid_total++;
        int wb = (final_wpm < 14.0) ? 0 : (final_wpm < 20.0) ? 1 : (final_wpm < 28.0) ? 2 : (final_wpm < 36.0) ? 3 : 4;
        int lb = (final_lcnt <= 4) ? 0 : (final_lcnt <= 9) ? 1 : (final_lcnt <= 15) ? 2 : 3;
        hist_wpm[wb]++;
        hist_len[lb]++;
      }
    }
    free(ntbl);
    free(dec);
  }
  uint32_t hdr[3] = {(uint32_t)total, CTC_MAX_FRAMES, NN_CTC_FEAT_DIM};
  if (fwrite(hdr, sizeof(uint32_t), 3, fp) != 3 ||
      fwrite(recs, sizeof(CtcRec), (size_t)total, fp) != (size_t)total ||
      ferror(fp) != 0 || fclose(fp) != 0) {
    fprintf(stderr, "[GEN-CTC] Error writing %s\n", tmp_path);
    remove(tmp_path);
    free(recs);
    return 1;
  }
  if (rename(tmp_path, out_path) != 0) {
    perror("[GEN-CTC] rename failed");
    remove(tmp_path);
    free(recs);
    return 1;
  }
  free(recs);
  free(g_scp_calls);
  free(g_real_buf);
  printf("[GEN-CTC] Wrote %d sequences (%d valid) to %s | WPM[<14:%d 14-20:%d 20-28:%d 28-36:%d >=36:%d] | Len[1-4:%d 5-9:%d 10-15:%d 16-24:%d]\n",
         total, valid_total, out_path,
         hist_wpm[0], hist_wpm[1], hist_wpm[2], hist_wpm[3], hist_wpm[4],
         hist_len[0], hist_len[1], hist_len[2], hist_len[3]);
  return 0;
}
