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
#define WATTERSON_DELAY_MAX 64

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

static double probe_mag_at(const DecoderState *dec, int ws, double freq_hz,
                           double phase, double *oi, double *oq) {
  double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE, sp = dphi * SIM_STRIDE;
  double wsr = cos(sp), wsi = -sin(sp), wr = cos(phase), wi = sin(phase);
  double ci = 0.0, cq = 0.0;
  int pos = ws;
  for (int n = 0; n < WIN_SIZE; n += SIM_STRIDE) {
    double x = (double)dec->corr_ring[pos] * dec->hann_window[n];
    ci += x * wr;
    cq += x * wi;
    double nr = wr * wsr - wi * wsi;
    wi = wr * wsi + wi * wsr;
    wr = nr;
    pos += SIM_STRIDE;
    if (pos >= PRETRIG_RING_SIZE)
      pos -= PRETRIG_RING_SIZE;
  }
  if (oi)
    *oi = ci * SIM_STRIDE;
  if (oq)
    *oq = cq * SIM_STRIDE;
  return hypot(ci * SIM_STRIDE, cq * SIM_STRIDE);
}

static double compute_subhop_iq_feats(const DecoderState *dec, int ws,
                                      double freq_hz, double phase,
                                      double env_low, double env_high,
                                      float out_sub_iq[8]) {
  const int sub_len = WIN_SIZE / 4;
  double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE, sp = dphi * SIM_STRIDE;
  double wsr = cos(sp), wsi = -sin(sp);
  double max_m = 0.0, sum_m = 0.0, si_arr[4], sq_arr[4], tot_i = 0.0,
         tot_q = 0.0;
  for (int q = 0; q < 4; q++) {
    int pos = (ws + q * sub_len) % PRETRIG_RING_SIZE;
    double p0 = phase - dphi * (q * sub_len);
    double wr = cos(p0), wi = sin(p0), ci = 0.0, cq = 0.0;
    for (int n = 0; n < sub_len; n += SIM_STRIDE) {
      double x = (double)dec->corr_ring[pos];
      ci += x * wr;
      cq += x * wi;
      double nr = wr * wsr - wi * wsi;
      wi = wr * wsi + wi * wsr;
      wr = nr;
      pos += SIM_STRIDE;
      if (pos >= PRETRIG_RING_SIZE)
        pos -= PRETRIG_RING_SIZE;
    }
    ci *= SIM_STRIDE;
    cq *= SIM_STRIDE;
    si_arr[q] = ci;
    sq_arr[q] = cq;
    tot_i += ci;
    tot_q += cq;
    double m = hypot(ci, cq);
    if (m > max_m)
      max_m = m;
    sum_m += m;
  }
  if (out_sub_iq) {
    double tot_m = hypot(tot_i, tot_q);
    double ur = (tot_m > 1e-6) ? (tot_i / tot_m) : 1.0;
    double ui = (tot_m > 1e-6) ? (tot_q / tot_m) : 0.0;
    double nl = (env_low > 1e-6) ? env_low : 1e-4;
    double nh = (env_high > nl * 2.1) ? env_high : (nl * 2.1);
    double sub_span = (nh - nl) * 0.25;
    if (sub_span < 1e-4)
      sub_span = 1e-4;
    for (int q = 0; q < 4; q++) {
      double rot_i = si_arr[q] * ur + sq_arr[q] * ui;
      double rot_q = sq_arr[q] * ur - si_arr[q] * ui;
      out_sub_iq[2 * q] = (float)(rot_i / sub_span);
      out_sub_iq[2 * q + 1] = (float)(rot_q / sub_span);
    }
  }
  double mean_m = sum_m * 0.25;
  return (mean_m > 1e-6) ? ((max_m / mean_m) - 1.0) : 0.0;
}

static double probe_mag_long_at(const DecoderState *dec, double freq_hz,
                                double end_phase, double *oi, double *oq) {
  double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
  double start_phase = end_phase + dphi * (CORR_WIN_SIZE - WIN_SIZE);
  double sp = dphi * SIM_STRIDE;
  double wsr = cos(sp), wsi = -sin(sp);
  double wr = cos(start_phase), wi = sin(start_phase);
  double ci = 0.0, cq = 0.0;
  int pos =
      (dec->corr_head + PRETRIG_RING_SIZE - CORR_WIN_SIZE) % PRETRIG_RING_SIZE;
  for (int n = 0; n < CORR_WIN_SIZE; n += SIM_STRIDE) {
    double x = (double)dec->corr_ring[pos] * dec->corr_hann_window[n];
    ci += x * wr;
    cq += x * wi;
    double nr = wr * wsr - wi * wsi;
    wi = wr * wsi + wi * wsr;
    wr = nr;
    pos += SIM_STRIDE;
    if (pos >= PRETRIG_RING_SIZE)
      pos -= PRETRIG_RING_SIZE;
  }
  double scale =
      (double)SIM_STRIDE * ((double)WIN_SIZE / (double)CORR_WIN_SIZE);
  ci *= scale;
  cq *= scale;
  if (oi)
    *oi = ci;
  if (oq)
    *oq = cq;
  return hypot(ci, cq);
}

static void compute_probe5_all_sim(const DecoderState *dec, int ws,
                                   const StationTracker *st, int use_long_win,
                                   double *out_mag_l, double *out_mag_c,
                                   double *out_mag_r, double *out_ci,
                                   double *out_cq, float out_probe5_iq[10]) {
  static const double offsets[5] = {
      -2.0 * NN_CFG_PROBE_DF_HZ, -NN_CFG_PROBE_DF_HZ, 0.0, NN_CFG_PROBE_DF_HZ,
      2.0 * NN_CFG_PROBE_DF_HZ};
  double nl = (st->env_low > 1e-6) ? st->env_low : 1e-4;
  double nh = (st->env_high > nl * (double)NN_CFG_ENV_HIGH_MIN_RATIO)
                  ? st->env_high
                  : (nl * (double)NN_CFG_ENV_HIGH_MIN_RATIO);
  double span = (nh - nl > 1e-4) ? (nh - nl) : 1e-4;
  double inv_span = 1.0 / span;
  const double clamp = (double)NN_CFG_PROBE5_IQ_CLAMP;
  for (int k = 0; k < 5; k++) {
    double si = 0.0, sq = 0.0;
    double f = st->kf_freq_hz + offsets[k];
    double m = use_long_win ? probe_mag_long_at(dec, f, st->iq_phase, &si, &sq)
                            : probe_mag_at(dec, ws, f, st->iq_phase, &si, &sq);
    if (k == 1)
      *out_mag_l = m;
    else if (k == 2) {
      *out_mag_c = m;
      *out_ci = si;
      *out_cq = sq;
    } else if (k == 3)
      *out_mag_r = m;
    double norm_i = si * inv_span;
    double norm_q = sq * inv_span;
    out_probe5_iq[2 * k] =
        (float)((norm_i < -clamp) ? -clamp
                                  : ((norm_i > clamp) ? clamp : norm_i));
    out_probe5_iq[2 * k + 1] =
        (float)((norm_q < -clamp) ? -clamp
                                  : ((norm_q > clamp) ? clamp : norm_q));
  }
}

typedef struct {
  char text[32];
  const char *pat;
  int pos, pat_idx, is_mark, rem_samp, ramp_samp, total_samp;
  double dot_s, dah_ratio, ratio, hz, phase, amp;
  int active;
} CwInterferer;

typedef struct {
  double freq_hz, true_freq_hz, anchor_hz, drift_hz_s, sig_amp, phase,
      real_gain, elapsed_s, qrn_imp_amp, qsb_hz, qsb_depth;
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
  int ws = (dec->corr_head + PRETRIG_RING_SIZE - WIN_SIZE) % PRETRIG_RING_SIZE,
      b0 = st->tracked_bin - 2;
  b0 = (b0 < 0) ? 0 : ((b0 > NUM_BINS - 5) ? NUM_BINS - 5 : b0);
  double bins5[5], dphi = (2.0 * M_PI * st->kf_freq_hz) / SAMPLE_RATE;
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
  st->iq_phase = fmod(st->iq_phase - dphi * HOP_SIZE, 2.0 * M_PI);

  double contrast = (st->env_low > 1e-6 && st->env_high > 0.0)
                        ? (st->env_high / st->env_low)
                        : 10.0;
  int is_weak_sig = (contrast < 4.8 && st->est_dot_ms >= 42.0);
  int use_long_win = (st->est_dot_ms >= 80.0 || is_weak_sig ||
                      (st->qrm_collision && st->est_dot_ms >= 58.0));

  double mag_l = 0.0, mag_c = 0.0, mag_r = 0.0, ci = 0.0, cq = 0.0;
  float probe5_iq[10] = {0};
  compute_probe5_all_sim(dec, ws, st, use_long_win, &mag_l, &mag_c, &mag_r, &ci,
                         &cq, probe5_iq);

  double mag = mag_c, nf = 2.5;
  if (st->env_low <= 1e-6)
    st->env_low = nf;
  if (!st->is_tone_active && mag < nf * 1.6)
    st->env_low = 0.94 * st->env_low + 0.06 * mag;
  st->env_low = (st->env_low < nf * 0.92)
                    ? nf * 0.92
                    : ((st->env_low > nf * 2.35) ? nf * 2.35 : st->env_low);

  /* Match update_envelope_slicer hold timer + word-pause QSB step-down */
  int hold_target = (int)(st->est_dot_ms * 10.0 / step_ms);
  if (hold_target < 48)
    hold_target = 48;
  if (hold_target > 220)
    hold_target = 220;

  if (st->env_high <= 1e-6 || mag > st->env_high) {
    st->env_high =
        (st->env_high <= 1e-6) ? mag : (0.45 * st->env_high + 0.55 * mag);
    st->env_hold_frames = hold_target;
  } else if (st->is_tone_active && mag > st->env_low * 2.1) {
    double word_sil_gate = st->est_dot_ms * 5.2;
    if (word_sil_gate < 180.0)
      word_sil_gate = 180.0;
    if (st->silence_ms >= word_sil_gate && mag < st->env_high * 0.65)
      st->env_high = 0.40 * st->env_high + 0.60 * mag;
    else
      st->env_high = 0.90 * st->env_high + 0.10 * mag;
    st->env_hold_frames = hold_target;
  } else if (st->env_hold_frames > 0) {
    st->env_hold_frames--;
    st->env_high *= 0.9975;
  } else {
    st->env_high *= 0.990;
  }
  if (st->env_high < st->env_low * 2.45)
    st->env_high = st->env_low * 2.45;

  if (st->is_tone_active)
    st->silence_ms = 0.0;
  else
    st->silence_ms += step_ms;

  float sub_iq[8] = {0};
  double subhop_par = compute_subhop_iq_feats(
      dec, ws, st->kf_freq_hz, st->iq_phase, st->env_low, st->env_high, sub_iq);
  double coh = (st->has_prev_iq && mag > 1e-6)
                   ? ((ci * st->prev_iq_i + cq * st->prev_iq_q) /
                      (mag * hypot(st->prev_iq_i, st->prev_iq_q) + 1e-9))
                   : 0.0;
  double dphi_norm = 0.0;
  if (st->has_prev_iq && mag > 1e-6) {
    double cross = st->prev_iq_i * cq - st->prev_iq_q * ci;
    double dotp = st->prev_iq_i * ci + st->prev_iq_q * cq;
    dphi_norm = atan2(cross, dotp) / M_PI;
  }
  if ((mag / st->env_low) > 3.6) {
    if (!st->qrm_collision && (mag_l > 0.0 || mag_r > 0.0) && sc) {
      double peak_m = mag_c, offset_hz = 0.0;
      if (mag_l > peak_m) {
        peak_m = mag_l;
        offset_hz = -NN_CFG_PROBE_DF_HZ;
      }
      if (mag_r > peak_m) {
        peak_m = mag_r;
        offset_hz = NN_CFG_PROBE_DF_HZ;
      }
      if (offset_hz == 0.0) {
        double denom = mag_l - 2.0 * mag_c + mag_r;
        if (denom < -1e-6) {
          double delta = 0.5 * (mag_l - mag_r) / denom;
          if (delta < -0.5)
            delta = -0.5;
          if (delta > 0.5)
            delta = 0.5;
          offset_hz = delta * NN_CFG_PROBE_DF_HZ;
        }
      }
      double target_hz = st->kf_freq_hz + offset_hz * 0.35;
      if (fabs(target_hz - sc->anchor_hz) <= NN_CFG_SIM_AFC_MAX_PULL_HZ) {
        st->kf_freq_hz += NN_CFG_SIM_AFC_GAIN * (target_hz - st->kf_freq_hz);
        int nb = (int)llround((st->kf_freq_hz / BIN_HZ) - MIN_BIN);
        if (nb >= 5 && nb < NUM_BINS - 5)
          st->tracked_bin = nb;
      }
    }
    st->prev_iq_i = ci;
    st->prev_iq_q = cq;
    st->has_prev_iq = 1;
  } else {
    st->has_prev_iq = 0;
  }
  nn_morse_set_phase_coh(&st->nn, coh);
  nn_morse_set_probes(&st->nn, mag_l, mag_c, mag_r);
  nn_morse_set_beat_feats(&st->nn, dphi_norm, subhop_par, sub_iq);
  nn_morse_set_probe5_iq(&st->nn, probe5_iq);
  nn_morse_push_frame(&st->nn, mag, st->env_low, st->env_high, bins5, step_ms,
                      st->est_dot_ms);
  if (record && rec && rec->n_frames < CTC_MAX_FRAMES) {
    if (((*tick_counter)++ % frame_stride) == 0) {
      int last = (st->nn.ring_head + NN_WIN_TICKS - 1) % NN_WIN_TICKS;
      float *dst = rec->frames[rec->n_frames++];
      memcpy(dst, st->nn.ring[last], sizeof(float) * NN_FEAT_DIM);
      dst[26] = st->nn.cur_dphi;
      dst[27] = st->nn.cur_par;
      memcpy(dst + 28, st->nn.cur_sub_iq, sizeof(float) * 8);
    }
  }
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
    double dp = 2.0 * M_PI * q->hz * dt;
    q->phase += dp;
    if (q->phase > 6.283185307179586)
      q->phase -= 6.283185307179586;
    out = q->amp * env * sin(q->phase);
  }
  q->rem_samp -= SIM_STRIDE;
  return out;
}

static void feed_seg(DecoderState *dec, StationTracker *st, uint32_t *rng,
                     const float *ntbl, SimChan *sc, int down, int nsamp,
                     CtcRec *rec, int record) {
  const double step_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE,
               dt = (double)SIM_STRIDE / SAMPLE_RATE;
  int ramp = (int)(0.004 * SAMPLE_RATE);
  double inv_ramp = (ramp > 0) ? (1.0 / (double)ramp) : 0.0;
  uint32_t ni = rng_next(rng) & NOISE_TBL_MASK;
  st->is_tone_active = down;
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
    double bb_i = sc->sig_amp * qsb * env * wr;
    double bb_q = sc->sig_amp * qsb * env * wi;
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
    double qrm = eval_cw_interferer(rng, &sc->qrm1, sc->sig_amp, dt) +
                 eval_cw_interferer(rng, &sc->qrm2, sc->sig_amp, dt);
    double bg = (sc->use_real && g_real_buf)
                    ? (sc->real_gain * (double)g_real_buf[sc->real_pos])
                    : (0.04 * (double)ntbl[ni]);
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
  int total = (argc > 1) ? atoi(argv[1]) : 180000;
  if (total < 100)
    total = 100;
  const char *out_path = (argc > 2) ? argv[2] : "nn_ctc_data.bin";
  for (int a = 3; a < argc; a++)
    append_real_noise_wav(argv[a]);
  load_scp_vocab("MASTER.SCP");
  CtcRec *recs = malloc((size_t)total * sizeof(CtcRec));
  FILE *fp = fopen(out_path, "wb");
  if (!recs || !fp)
    return 1;
  double dummy[NUM_BINS];
  for (int b = 0; b < NUM_BINS; b++) {
    dummy[b] = 2.5;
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
#pragma omp for schedule(dynamic, 16) reduction(+ : hist_wpm, hist_len, valid_total)
    for (int n = 0; n < total; n++) {
      uint32_t rng = 0xA5A51234u ^ (uint32_t)(n * 2654435761u);
      int final_lcnt = 0;
      double final_wpm = 0.0;
      for (int attempt = 0; attempt < 6; attempt++) {
        memset(&recs[n], 0, sizeof(CtcRec));
        char phrase[CTC_MAX_LABEL + 1];
        uint32_t mode_r = rng_next(&rng) % 10u;
        if (attempt >= 3 || mode_r < 4u)
          pick_random_soup(&rng, phrase);
        else if (mode_r < 6u)
          pick_word(&rng, phrase);
        else
          pick_phrase(&rng, phrase);
        int plen = (int)strlen(phrase);
        int is_multi = (memchr(phrase, ' ', (size_t)plen) != NULL);
        int hard = (rand_u(&rng) < NN_CFG_HARD_BUG_PROB);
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
        int has_qsb = (rand_u(&rng) < 0.45);
        double fhz = rand_range(&rng, 240.0, 2600.0);
        double snr = rand_range(&rng, 6.0, 48.0);
        int use_real = (g_real_buf != NULL && g_real_len > 0 && rand_u(&rng) < 0.70);
        int use_watt = (rand_u(&rng) < 0.45),
            close_pileup = (rand_u(&rng) < NN_CFG_CLOSE_PILEUP_PROB);
        double qrm_off = close_pileup
                             ? rand_range(&rng, NN_CFG_CLOSE_PILEUP_OFF_MIN,
                                          NN_CFG_CLOSE_PILEUP_OFF_MAX)
                             : rand_range(&rng, 50.0, 210.0);
        double qrm_ratio = close_pileup
                               ? rand_range(&rng, NN_CFG_CLOSE_PILEUP_RATIO_MIN,
                                            NN_CFG_CLOSE_PILEUP_RATIO_MAX)
                               : rand_range(&rng, 0.35, hard ? 1.15 : 0.85);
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
            .phase = rand_range(&rng, 0.0, 6.28),
            .real_gain = rand_range(&rng, 0.5, 1.2),
            .qsb_hz = has_qsb ? rand_range(&rng, 0.4, 3.8) : 0.2,
            .qsb_depth = has_qsb ? rand_range(&rng, 0.25, 0.68) : 0.0,
            .qrm1 = {.active = close_pileup || (rand_u(&rng) < 0.30),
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
        StationTracker st = {0};
        init_tracker(&st, 1, bin, dummy);
        st.verified = st.early_redecoded = 1;
        st.nn.enabled = 2;
        st.kf_freq_hz = fhz + rand_range(&rng, -7.0, 7.0);
        st.est_dot_ms = est_dot;
        st.qrm_collision =
            ((sc.qrm1.active && fabs(sc.qrm1.hz - fhz) <= 220.0) ||
             (sc.qrm2.active && fabs(sc.qrm2.hz - fhz) <= 220.0));
        nn_morse_set_qrm(&st.nn, st.qrm_collision);
        int cold_start = (rand_u(&rng) < NN_CFG_COLD_START_PROB);
        if (!cold_start) {
          feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                   ((int)((dot * 4.0 / 1000.0) * SAMPLE_RATE)) & ~3, NULL, 0);
          for (int p = 0; p < 1; p++) {
            for (int e = 0; e < 3; e++) {
              feed_seg(dec, &st, &rng, ntbl, &sc, 1,
                       ((int)((dot / 1000.0) * SAMPLE_RATE)) & ~3, NULL, 0);
              feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                       ((int)((dot / 1000.0) * SAMPLE_RATE)) & ~3, NULL, 0);
            }
            feed_seg(dec, &st, &rng, ntbl, &sc, 1,
                     ((int)((dot * 3.0 / 1000.0) * SAMPLE_RATE)) & ~3, NULL, 0);
            if (p < 2)
              feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                       ((int)((dot * 3.0 / 1000.0) * SAMPLE_RATE)) & ~3, NULL,
                       0);
          }
        } else {
          st.env_high = st.env_low * rand_range(&rng, 1.4, 3.2);
        }
        double lead_sil = dot * rand_range(&rng, 1.5, 8.0);
        feed_seg(dec, &st, &rng, ntbl, &sc, 0,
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
          double cur_dot = dot * burst_scale * (1.0 + wpm_slope * (c % 10));
          cur_dot =
              (cur_dot < 20.0) ? 20.0 : ((cur_dot > 165.0) ? 165.0 : cur_dot);
          if (phrase[c] == ' ') {
            double wg = ((rand_u(&rng) < 0.25)
                             ? (dot * rand_range(&rng, 4.50, 5.50))
                             : (dot * rand_range(&rng, 5.50, 8.50))) *
                        farn_mult;
            feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                     ((int)((wg / 1000.0) * SAMPLE_RATE)) & ~3, &recs[n], 1);
            if (recs[n].n_frames >= CTC_MAX_FRAMES) {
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
            feed_seg(dec, &st, &rng, ntbl, &sc, 1,
                     ((int)((d / 1000.0) * SAMPLE_RATE)) & ~3, &recs[n], 1);
            sc.sig_amp = base_sig_amp;
            if (pat[k + 1])
              feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                       ((int)((cur_eg * rand_range(&rng, 0.85, 1.20) / 1000.0) *
                              SAMPLE_RATE)) &
                           ~3,
                       &recs[n], 1);
          }
          if (recs[n].n_frames >= CTC_MAX_FRAMES) {
            truncated = 1;
            break;
          }
          recs[n].labels[lcnt++] = cid;
          if (c + 1 < plen && phrase[c + 1] != ' ') {
            double cgap = ((c == qsb_split_pos)
                               ? (cur_dot * rand_range(&rng, 3.55, 4.10))
                               : (cur_dot * rand_range(&rng, 2.50, 3.50))) *
                          farn_mult;
            feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                     ((int)((cgap / 1000.0) * SAMPLE_RATE)) & ~3, &recs[n], 1);
          } else if (c + 1 == plen) {
            feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                     ((int)((dot * rand_range(&rng, 3.5, 4.5) / 1000.0) *
                            SAMPLE_RATE)) &
                         ~3,
                     &recs[n], 1);
          }
        }
        if (!truncated && lcnt > 0 && recs[n].n_frames >= 4 * lcnt + 2) {
          final_lcnt = lcnt;
          final_wpm = wpm;
          recs[n].is_qrm = st.qrm_collision;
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
      fwrite(recs, sizeof(CtcRec), (size_t)total, fp) != (size_t)total) {
    fprintf(stderr, "[GEN-CTC] Error writing %s\n", out_path);
    fclose(fp);
    free(recs);
    return 1;
  }
  fclose(fp);
  free(recs);
  free(g_scp_calls);
  free(g_real_buf);
  printf("[GEN-CTC] Wrote %d sequences (%d valid) to %s | WPM[<14:%d 14-20:%d 20-28:%d 28-36:%d >=36:%d] | Len[1-4:%d 5-9:%d 10-15:%d 16-24:%d]\n",
         total, valid_total, out_path,
         hist_wpm[0], hist_wpm[1], hist_wpm[2], hist_wpm[3], hist_wpm[4],
         hist_len[0], hist_len[1], hist_len[2], hist_len[3]);
  return 0;
}
