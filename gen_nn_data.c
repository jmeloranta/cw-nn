#define MA_NO_ENGINE
#define MINIAUDIO_IMPLEMENTATION
#include "dsp_internal.h"
#include "miniaudio.h"
#include "nn_morse.h"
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

#define SIM_STRIDE 4
#define NOISE_TBL_SIZE 16384
#define NOISE_TBL_MASK (NOISE_TBL_SIZE - 1)
#define MAX_REAL_SAMPLES (SAMPLE_RATE * 24)
#define WATTERSON_DELAY_MAX 64

static const char ALPHA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/?";
static double g_gz_coeff[NUM_BINS], g_gz_cos[NUM_BINS], g_gz_sin[NUM_BINS];
static float *g_real_buf = NULL;
static size_t g_real_len = 0;

static inline uint32_t rng_next(uint32_t *s) {
  uint32_t x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return (*s = x);
}
static inline double rand_u(uint32_t *s) {
  return (double)(rng_next(s) & 0xFFFFFFu) * (1.0 / 16777216.0);
}
static inline double rand_range(uint32_t *s, double lo, double hi) {
  return lo + rand_u(s) * (hi - lo);
}
static inline double rand_gauss(uint32_t *s) {
  double u1 = rand_u(s) + 1e-12, u2 = rand_u(s);
  return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void load_real_noise_wav(const char *path) {
  if (!path || !path[0])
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
  g_real_buf = malloc((size_t)MAX_REAL_SAMPLES * sizeof(float));
  if (!g_real_buf) {
    ma_decoder_uninit(&dec);
    return;
  }
  float raw[4096];
  double dphi = (2.0 * M_PI * 1500.0) / SAMPLE_RATE, sr = cos(dphi),
         si = sin(dphi), wr = 1.0, wi = 0.0, sum_sq = 0.0;
  while (g_real_len < MAX_REAL_SAMPLES) {
    ma_uint64 got = 0;
    if (ma_decoder_read_pcm_frames(&dec, raw, 2048, &got) != MA_SUCCESS ||
        got == 0)
      break;
    for (ma_uint64 i = 0; i < got && g_real_len < MAX_REAL_SAMPLES; i++) {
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
  if (g_real_len > SAMPLE_RATE) {
    float scale = (float)(0.04 / (sqrt(sum_sq / (double)g_real_len) + 1e-9));
    for (size_t i = 0; i < g_real_len; i++)
      g_real_buf[i] *= scale;
    printf("[GEN-NN] Loaded %.1fs off-air noise from %s\n",
           (double)g_real_len / SAMPLE_RATE, path);
  } else {
    free(g_real_buf);
    g_real_buf = NULL;
    g_real_len = 0;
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

static void compute_probe5_iq_sim(const DecoderState *dec, int ws,
                                  const StationTracker *st,
                                  float out_probe5_iq[10]) {
  static const double offsets[5] = {-18.0, -9.0, 0.0, 9.0, 18.0};
  double nl = (st->env_low > 1e-6) ? st->env_low : 1e-4;
  double nh = (st->env_high > nl * 2.1) ? st->env_high : (nl * 2.1);
  double span = (nh - nl > 1e-4) ? (nh - nl) : 1e-4;
  for (int k = 0; k < 5; k++) {
    double si = 0.0, sq = 0.0;
    probe_mag_at(dec, ws, st->kf_freq_hz + offsets[k], st->iq_phase, &si, &sq);
    double norm_i = si / span;
    double norm_q = sq / span;
    out_probe5_iq[2 * k] =
        (float)((norm_i < -1.5) ? -1.5 : ((norm_i > 1.5) ? 1.5 : norm_i));
    out_probe5_iq[2 * k + 1] =
        (float)((norm_q < -1.5) ? -1.5 : ((norm_q > 1.5) ? 1.5 : norm_q));
  }
}

static void step_sim_frame(DecoderState *dec, StationTracker *st,
                           double step_ms) {
  int ws = (dec->corr_head + PRETRIG_RING_SIZE - WIN_SIZE) % PRETRIG_RING_SIZE,
      b0 = st->tracked_bin - 2;
  b0 = (b0 < 0) ? 0 : ((b0 > NUM_BINS - 5) ? NUM_BINS - 5 : b0);
  double bins5[5], dphi = (2.0 * M_PI * st->kf_freq_hz) / SAMPLE_RATE, ci = 0.0,
                   cq = 0.0;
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
  if (st->iq_phase < 0.0)
    st->iq_phase += 2.0 * M_PI;
  double mag_c = probe_mag_at(dec, ws, st->kf_freq_hz, st->iq_phase, &ci, &cq);
  double mag_l = probe_mag_at(dec, ws, st->kf_freq_hz - 9.0, 0.0, NULL, NULL);
  double mag_r = probe_mag_at(dec, ws, st->kf_freq_hz + 9.0, 0.0, NULL, NULL);
  double mag = mag_c, nf = 2.5;
  if (st->env_low <= 1e-6)
    st->env_low = nf;
  if (!st->is_tone_active && mag < nf * 1.6)
    st->env_low = 0.94 * st->env_low + 0.06 * mag;
  st->env_low = (st->env_low < nf * 0.92)
                    ? nf * 0.92
                    : ((st->env_low > nf * 2.35) ? nf * 2.35 : st->env_low);
  if (st->env_high <= 1e-6 || mag > st->env_high)
    st->env_high =
        (st->env_high <= 1e-6) ? mag : (0.45 * st->env_high + 0.55 * mag);
  else if (st->is_tone_active && mag > st->env_low * 2.1)
    st->env_high = 0.90 * st->env_high + 0.10 * mag;
  else
    st->env_high *= 0.996;
  if (st->env_high < st->env_low * 2.45)
    st->env_high = st->env_low * 2.45;
  float probe5_iq[10] = {0};
  compute_probe5_iq_sim(dec, ws, st, probe5_iq);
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
  st->prev_iq_i = ci;
  st->prev_iq_q = cq;
  st->has_prev_iq = (mag / st->env_low > 2.4);
  nn_morse_set_phase_coh(&st->nn, coh);
  nn_morse_set_probes(&st->nn, mag_l, mag_c, mag_r);
  nn_morse_set_beat_feats(&st->nn, dphi_norm, 0.0, NULL);
  nn_morse_set_probe5_iq(&st->nn, probe5_iq);
  nn_morse_push_frame(&st->nn, mag, st->env_low, st->env_high, bins5, step_ms,
                      st->est_dot_ms);
}

typedef struct {
  double freq_hz, qrm_hz, qrm_ratio, sig_amp, qrm_amp, phase, qrm_phase, real_gain,
      fade_gain, qrn_imp_amp, qsb_hz, qsb_depth, qsb_t, qrm_dot_s;
  int use_watterson, delay_taps, d_head;
  double watt_alpha, watt_beta, path2_gain;
  double g1_i, g1_q, g2_i, g2_q;
  double dline_i[WATTERSON_DELAY_MAX], dline_q[WATTERSON_DELAY_MAX];
  int has_qrm, qrm_on, qrm_rem, use_real, qrn_imp_rem;
  uint32_t qrm_bits;
  size_t real_pos;
} SimChan;

static void advance_morse_qrm(uint32_t *rng, SimChan *sc) {
  sc->qrm_on = !sc->qrm_on;
  if (sc->qrm_on) {
    int is_dah = (sc->qrm_bits & 1u) != 0u;
    sc->qrm_bits = (sc->qrm_bits >> 1) | ((rng_next(rng) & 1u) << 31);
    double units = is_dah ? 3.0 : 1.0;
    sc->qrm_rem = (int)(units * sc->qrm_dot_s * SAMPLE_RATE);
  } else {
    uint32_t r = rng_next(rng) % 10u;
    double units = (r < 5u) ? 1.0 : ((r < 8u) ? 3.0 : 6.0);
    sc->qrm_rem = (int)(units * sc->qrm_dot_s * SAMPLE_RATE);
  }
  if (sc->qrm_rem < SIM_STRIDE * 2)
    sc->qrm_rem = SIM_STRIDE * 2;
}

static float (*g_tone_pool)[NN_TONE_WIN][NN_FEAT_DIM] = NULL;
static int32_t *g_tone_y_pool = NULL;
static int g_tone_pool_cap = 0;
static int g_tone_pool_len = 0;

static void feed_seg(DecoderState *dec, StationTracker *st, uint32_t *rng,
                     const float *ntbl, SimChan *sc, int down, int nsamp) {
  const double step_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE,
               dt = (double)SIM_STRIDE / SAMPLE_RATE;
  double sp_r = cos(sc->phase), sp_i = sin(sc->phase),
         sd = 2.0 * M_PI * sc->freq_hz * dt, ss_r = cos(sd), ss_i = sin(sd);
  double qp_r = cos(sc->qrm_phase), qp_i = sin(sc->qrm_phase),
         qd = 2.0 * M_PI * sc->qrm_hz * dt, qs_r = cos(qd), qs_i = sin(qd);
  int ramp = (int)(0.004 * SAMPLE_RATE);
  double qamp = sc->qrm_amp;
  uint32_t ni = rng_next(rng) & NOISE_TBL_MASK;
  st->is_tone_active = down;
  for (int i = 0; i < nsamp; i += SIM_STRIDE) {
    double sig = 0.0, qrm = 0.0;
    sc->qsb_t += dt;
    double e = 0.0;
    if (down) {
      e = (i < ramp)
              ? (0.5 * (1.0 - cos(M_PI * i / (double)ramp)))
              : ((i >= nsamp - ramp)
                     ? (0.5 *
                        (1.0 - cos(M_PI * (nsamp - 1 - i) / (double)ramp)))
                     : 1.0);
    }
    double qsb = 1.0 - sc->qsb_depth * 0.5 *
                           (1.0 - cos(2.0 * M_PI * sc->qsb_hz * sc->qsb_t));
    double amp_e = sc->sig_amp * sc->fade_gain * qsb * e;
    double bb_i = amp_e * sp_r;
    double bb_q = amp_e * sp_i;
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
    double nr = sp_r * ss_r - sp_i * ss_i;
    sp_i = sp_r * ss_i + sp_i * ss_r;
    sp_r = nr;
    if (sc->has_qrm) {
      if ((sc->qrm_rem -= SIM_STRIDE) <= 0)
        advance_morse_qrm(rng, sc);
      if (sc->qrm_on) {
        qrm = qamp * qp_i;
        double qnr = qp_r * qs_r - qp_i * qs_i;
        qp_i = qp_r * qs_i + qp_i * qs_r;
        qp_r = qnr;
      }
    }
    double bg = (sc->use_real && g_real_buf)
                    ? (sc->real_gain * (double)g_real_buf[sc->real_pos])
                    : (0.04 * (double)ntbl[ni]);
    if (sc->qrn_imp_rem > 0) {
      bg += sc->qrn_imp_amp * (double)ntbl[(ni + 317u) & NOISE_TBL_MASK];
      sc->qrn_imp_rem -= SIM_STRIDE;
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
      step_sim_frame(dec, st, step_ms);
      if (g_tone_pool && st->nn.has_key_prob &&
          (rng_next(rng) % 12u) == 0u) {
        int idx;
#pragma omp atomic capture
        idx = g_tone_pool_len++;
        if (idx < g_tone_pool_cap) {
          nn_morse_export_tone_win(&st->nn, g_tone_pool[idx]);
          g_tone_y_pool[idx] = (down && sc->sig_amp > 0.0) ? 1 : 0;
        }
      }
    }
  }
  sc->phase = atan2(sp_i, sp_r);
  sc->qrm_phase = atan2(qp_i, qp_r);
}

typedef struct {
  int32_t mark_y, gap_y, tone_y, char_y;
  float tf_mark[NN_TIMING_DIM], tf_gap[NN_TIMING_DIM];
  float x_mark[NN_WIN_TICKS][NN_FEAT_DIM], x_gap[NN_WIN_TICKS][NN_FEAT_DIM];
  float x_tone[NN_TONE_WIN][NN_FEAT_DIM];
} ElemRec;

int main(int argc, char **argv) {
  int total = (argc > 1) ? atoi(argv[1]) : 192000;
  if (total < 100)
    total = 100;
  const char *out_path = (argc > 2) ? argv[2] : "nn_train_data.bin";
  if (argc > 3)
    load_real_noise_wav(argv[3]);
  ElemRec *recs = calloc((size_t)total, sizeof(ElemRec));
  g_tone_pool_cap = total;
  g_tone_pool = malloc((size_t)g_tone_pool_cap * sizeof(*g_tone_pool));
  g_tone_y_pool = malloc((size_t)g_tone_pool_cap * sizeof(int32_t));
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
#pragma omp parallel
  {
    DecoderState *dec = calloc(1, sizeof(DecoderState));
    float *ntbl = malloc(NOISE_TBL_SIZE * sizeof(float));
    uint32_t ir = 0x517CC1B7u ^ ((uint32_t)(omp_get_thread_num() + 1) * 2654435761u);
    for (int i = 0; i < NOISE_TBL_SIZE; i++)
      ntbl[i] = (float)(rand_u(&ir) + rand_u(&ir) + rand_u(&ir) - 1.5) * 2.0f;
    for (int i = 0; i < WIN_SIZE; i++)
      dec->hann_window[i] =
          0.5 * (1.0 - cos((2.0 * M_PI * i) / (WIN_SIZE - 1)));
#pragma omp for schedule(static, 64)
    for (int n = 0; n < total; n++) {
      uint32_t rng = 0x9E3779B9u ^ (uint32_t)(n * 2654435761u);
      int tgt_c = (int)((uint32_t)n % (uint32_t)NN_CHAR_CLASSES);
      const char *cpat = encode_symbol(ALPHA[tgt_c]);
      int cplen = (int)strlen(cpat);
      int is_glitch = (n % 5 == 4);
      int tgt_m = is_glitch ? 2 : ((cpat[cplen - 1] == '-') ? 1 : 0);
      int tgt_g = n % NN_GAP_CLASSES;
      int hard_contest = (rand_u(&rng) < 0.35);
      double wpm = rand_range(&rng, 11.0, 48.0), dot = 1200.0 / wpm;
      double farn_mult =
          (n % 4 == 1 && wpm >= 16.0) ? rand_range(&rng, 1.18, 1.72) : 1.0;
      double space_dot = dot * farn_mult;
      double kwt = rand_range(&rng, 0.85, 1.25);
      double dah_ratio = hard_contest ? rand_range(&rng, 2.7, 4.3)
                                      : rand_range(&rng, 2.8, 3.3);
      double jit = rand_range(&rng, 0.0, hard_contest ? 0.16 : 0.10);
      double fhz = rand_range(&rng, 240.0, 4600.0),
             snr = rand_range(&rng, 2.0, 34.0);
      int use_real = (g_real_buf != NULL && g_real_len > 0 && rand_u(&rng) < 0.65);
      int use_watt = (rand_u(&rng) < 0.45);
      double qrm_off =
          (tgt_m == 2) ? ((rand_u(&rng) < 0.50) ? rand_range(&rng, 22.0, 68.0)
                                                : rand_range(&rng, 70.0, 220.0))
                       : rand_range(&rng, 22.0, 140.0);
      int has_flutter = (hard_contest && rand_u(&rng) < 0.45);
      double qrm_wpm = rand_range(&rng, 16.0, 42.0);
      double dt_step = (double)SIM_STRIDE / SAMPLE_RATE;
      double alpha = exp(-M_PI *
                         (hard_contest ? rand_range(&rng, 1.2, 3.5)
                                       : rand_range(&rng, 0.3, 1.4)) *
                         dt_step);
      int dtaps = (int)llround(rand_range(&rng, 0.0005, 0.0030) / dt_step);
      dtaps = (dtaps < 1)
                  ? 1
                  : ((dtaps >= WATTERSON_DELAY_MAX) ? WATTERSON_DELAY_MAX - 1
                                                    : dtaps);
      double base_sig_amp = 0.04 * pow(10.0, snr / 20.0) * 0.25;
      double base_qrm_ratio = rand_range(&rng, 0.5, hard_contest ? 2.6 : 1.8);
      SimChan sc = {
          .freq_hz = fhz,
          .qrm_hz = fhz + ((rand_u(&rng) < 0.5) ? -1.0 : 1.0) * qrm_off,
          .qrm_ratio = base_qrm_ratio,
          .sig_amp = base_sig_amp,
          .qrm_amp = base_sig_amp * base_qrm_ratio,
          .phase = rand_range(&rng, 0.0, 6.28),
          .qrm_phase = rand_range(&rng, 0.0, 6.28),
          .real_gain = rand_range(&rng, 0.6, 1.5),
          .fade_gain = 1.0,
          .qsb_hz = has_flutter ? rand_range(&rng, 2.5, 4.5) : 0.2,
          .qsb_depth = has_flutter ? rand_range(&rng, 0.35, 0.60) : 0.0,
          .qsb_t = rand_range(&rng, 0.0, 6.28),
          .qrm_dot_s = 1.2 / qrm_wpm,
          .use_watterson = use_watt,
          .delay_taps = dtaps,
          .watt_alpha = alpha,
          .watt_beta = sqrt(1.0 - alpha * alpha) * 0.70710678,
          .path2_gain = rand_range(&rng, 0.35, 0.85),
          .g1_i = 0.7 + 0.3 * rand_gauss(&rng),
          .g1_q = 0.3 * rand_gauss(&rng),
          .g2_i = 0.5 * rand_gauss(&rng),
          .g2_q = 0.5 * rand_gauss(&rng),
          .has_qrm = (tgt_m == 2 || rand_u(&rng) < 0.45),
          .qrm_on = (tgt_m == 2),
          .qrm_rem = (int)(0.04 * SAMPLE_RATE),
          .qrm_bits = rng_next(&rng),
          .use_real = use_real,
          .real_pos =
              use_real
                  ? ((size_t)(rand_u(&rng) * (double)(g_real_len - 1)) & ~3u)
                  : 0};
      int bin = (int)llround((fhz / BIN_HZ) - MIN_BIN);
      bin = (bin < 5) ? 5 : ((bin >= NUM_BINS - 5) ? NUM_BINS - 6 : bin);
      dec->ring_fill = dec->corr_head = 0;
      memset(dec->corr_ring, 0, sizeof(dec->corr_ring));
      StationTracker st = {0};
      init_tracker(&st, 1, bin, dummy);
      st.kf_freq_hz = fhz + rand_range(&rng, -11.0, 11.0);
      st.verified = st.early_redecoded = st.nn.enabled = 1;
      st.est_dot_ms = dot * (hard_contest ? rand_range(&rng, 0.74, 1.35)
                                          : rand_range(&rng, 0.90, 1.12));
      st.qrm_collision = (fabs(sc.qrm_hz - fhz) <= 220.0 && sc.has_qrm);
      nn_morse_set_qrm(&st.nn, st.qrm_collision);
      feed_seg(dec, &st, &rng, ntbl, &sc, 0,
               ((int)((space_dot * 5.0 / 1000.0) * SAMPLE_RATE)) & ~3);
      double durs[16], gaps[16], ng = space_dot * 3.0;
      double eg = dot * (2.0 - (dah_ratio / 3.0));
      if (eg < dot * 0.65)
        eg = dot * 0.65;
      int cnt = 0;
      static const char *const PRE_WORDS[] = {"CQ", "TEST", "DE",  "5NN", "TU",
                                              "73", "QRZ",  "AGN", "PSE"};
      char pre_seq[12] = {0};
      uint32_t pr = rng_next(&rng);
      if ((pr % 10u) < 4u) {
        snprintf(
            pre_seq, sizeof(pre_seq), "%s",
            PRE_WORDS[(pr >> 4) % (sizeof(PRE_WORDS) / sizeof(PRE_WORDS[0]))]);
      } else if ((pr % 10u) < 7u) {
        int pfx = 1 + (int)((pr >> 4) & 1u);
        int sfx = 1 + (int)((pr >> 5) % 3u);
        int pos = 0;
        for (int i = 0; i < pfx; i++)
          pre_seq[pos++] = (char)('A' + (rng_next(&rng) % 26u));
        pre_seq[pos++] = (char)('0' + (rng_next(&rng) % 10u));
        for (int i = 0; i < sfx; i++)
          pre_seq[pos++] = (char)('A' + (rng_next(&rng) % 26u));
        pre_seq[pos] = '\0';
      } else {
        pre_seq[0] = ALPHA[rng_next(&rng) % 38u];
        pre_seq[1] = '\0';
      }
      for (int pw = 0; pre_seq[pw] != '\0'; pw++) {
        const char *prev_pat = encode_symbol(pre_seq[pw]);
        if (!prev_pat)
          continue;
        for (int k = 0; prev_pat[k]; k++) {
          double d = (prev_pat[k] == '-' ? dot * dah_ratio : dot) * kwt *
                     rand_range(&rng, 1.0 - jit, 1.0 + jit);
          feed_seg(dec, &st, &rng, ntbl, &sc, 1,
                   ((int)((d / 1000.0) * SAMPLE_RATE)) & ~3);
          if (cnt < 6) {
            durs[cnt] = d;
            gaps[cnt++] = ng;
          } else {
            memmove(durs, durs + 1, 5 * sizeof(double));
            memmove(gaps, gaps + 1, 5 * sizeof(double));
            durs[5] = d;
            gaps[5] = ng;
          }
          int more_in_char = (prev_pat[k + 1] != '\0');
          int more_in_word = (pre_seq[pw + 1] != '\0');
          ng = more_in_char
                   ? eg
                   : (more_in_word ? (space_dot * rand_range(&rng, 2.6, 3.4))
                                   : ng);
          if (more_in_char || more_in_word) {
            feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                     ((int)((ng / 1000.0) * SAMPLE_RATE)) & ~3);
          }
        }
      }
      double wgap_lo = hard_contest ? 4.2 : 4.8;
      double fg =
          (tgt_g == 0)
              ? (eg * rand_range(&rng, 0.85, 1.25))
              : ((tgt_g == 1) ? (space_dot * rand_range(&rng, 2.75, 3.55))
                              : (space_dot * rand_range(&rng, wgap_lo, 8.5)));
      int fg_s = ((int)((fg / 1000.0) * SAMPLE_RATE)) & ~3;
      if ((n & 1) == 0 && fg_s > HOP_SIZE * 2 && rand_u(&rng) < 0.25) {
        int pre_s = fg_s - HOP_SIZE;
        feed_seg(dec, &st, &rng, ntbl, &sc, 0, pre_s);
        sc.qrn_imp_amp = rand_range(&rng, 0.35, 0.75);
        sc.qrn_imp_rem = (int)(rand_range(&rng, 0.001, 0.003) * SAMPLE_RATE);
        feed_seg(dec, &st, &rng, ntbl, &sc, 0, HOP_SIZE);
        sc.qrn_imp_rem = 0;
      } else {
        feed_seg(dec, &st, &rng, ntbl, &sc, 0, fg_s);
      }
      if ((n & 1) == 0) {
        nn_morse_export_tone_win(&st.nn, recs[n].x_tone);
        recs[n].tone_y = 0;
      }
      feed_seg(dec, &st, &rng, ntbl, &sc, 1, HOP_SIZE);
      float inv_d = 1.0f / (float)st.est_dot_ms;
      nn_morse_export_window(&st.nn, recs[n].x_gap);
      recs[n].tf_gap[0] = logf((float)st.est_dot_ms) - 3.9f;
      recs[n].tf_gap[1] = st.qrm_collision ? 1.0f : 0.0f;
      recs[n].tf_gap[3] = fminf(1.8f, (float)fg * inv_d * 0.20f);
      for (int k = 0; k < 5 && cnt - 1 - k >= 0; k++) {
        recs[n].tf_gap[2 + 2 * k] =
            fminf(1.8f, (float)durs[cnt - 1 - k] * inv_d * 0.33f);
        if (k > 0)
          recs[n].tf_gap[2 + 2 * k + 1] =
              fminf(1.8f, (float)gaps[cnt - 1 - k] * inv_d * 0.20f);
      }

      double cur_g = fg;
      for (int k = 0; k < cplen - 1 && cnt < 11; k++) {
        double d = (cpat[k] == '-' ? dot * dah_ratio : dot) * kwt *
                   rand_range(&rng, 1.0 - jit, 1.0 + jit);
        if (k == 0 && tgt_g == 2 && rand_u(&rng) < 0.55) {
          double clip = rand_range(&rng, 10.0, 28.0);
          if (d - clip >= 15.0)
            d -= clip;
        }
        int seg_s = ((int)((d / 1000.0) * SAMPLE_RATE)) & ~3;
        if (k == 0)
          seg_s -= HOP_SIZE;
        if (seg_s > 0) {
          if (cpat[k] == '-' && rand_u(&rng) < 0.25 && seg_s > HOP_SIZE * 4) {
            int h1 = seg_s / 3;
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, h1);
            sc.fade_gain = rand_range(&rng, 0.22, 0.52);
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, HOP_SIZE * 2);
            sc.fade_gain = 1.0;
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, seg_s - h1 - HOP_SIZE * 2);
          } else {
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, seg_s);
          }
        }
        durs[cnt] = d;
        gaps[cnt++] = cur_g;
        cur_g = eg * rand_range(&rng, 0.85, 1.25);
        feed_seg(dec, &st, &rng, ntbl, &sc, 0,
                 ((int)((cur_g / 1000.0) * SAMPLE_RATE)) & ~3);
      }

      double fd = (tgt_m == 2) ? rand_range(&rng, 14.0, 30.0)
                               : ((tgt_m == 1 ? dot * dah_ratio : dot) * kwt *
                                  rand_range(&rng, 1.0 - jit, 1.0 + jit));
      if (tgt_m != 2 && cplen == 1 && tgt_g == 2 && rand_u(&rng) < 0.50) {
        double clip = rand_range(&rng, 10.0, 28.0);
        if (fd - clip >= 15.0)
          fd -= clip;
      }
      int glitch_mode = (tgt_m == 2) ? (int)(rng_next(&rng) % 3u) : -1;
      if (glitch_mode == 0) {
        sc.sig_amp = 0.0;
        sc.qrm_on = 1;
        sc.qrm_rem = SAMPLE_RATE;
      } else if (glitch_mode == 1) {
        sc.sig_amp = 0.0;
        sc.qrn_imp_amp = rand_range(&rng, 0.45, 0.95);
        sc.qrn_imp_rem = SAMPLE_RATE;
      } else if (glitch_mode == 2) {
        sc.fade_gain = rand_range(&rng, 0.30, 0.55);
      }
      int fd_s = ((int)((fd / 1000.0) * SAMPLE_RATE)) & ~3;
      if (cplen > 1) {
        if (fd_s > 0) {
          if (tgt_m == 1 && rand_u(&rng) < 0.25 && fd_s > HOP_SIZE * 4) {
            int h1 = fd_s / 3;
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, h1);
            sc.fade_gain = rand_range(&rng, 0.22, 0.52);
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, HOP_SIZE * 2);
            sc.fade_gain = 1.0;
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, fd_s - h1 - HOP_SIZE * 2);
          } else {
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, fd_s);
          }
        }
      } else {
        int rem_s = fd_s - HOP_SIZE;
        if (rem_s > 0) {
          if (tgt_m == 1 && rand_u(&rng) < 0.35 && rem_s > HOP_SIZE * 4) {
            int h1 = rem_s / 3;
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, h1);
            sc.fade_gain = rand_range(&rng, 0.22, 0.52);
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, HOP_SIZE * 2);
            sc.fade_gain = 1.0;
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, rem_s - h1 - HOP_SIZE * 2);
          } else {
            feed_seg(dec, &st, &rng, ntbl, &sc, 1, rem_s);
          }
        }
      }
      sc.qrn_imp_rem = 0;
      sc.fade_gain = 1.0;
      if ((n & 1) == 1) {
        nn_morse_export_tone_win(&st.nn, recs[n].x_tone);
        recs[n].tone_y = (tgt_m == 2) ? 0 : 1;
      }
      feed_seg(dec, &st, &rng, ntbl, &sc, 0, HOP_SIZE);
      durs[cnt] = fd;
      gaps[cnt++] = cur_g;
      recs[n].mark_y = tgt_m;
      recs[n].gap_y = tgt_g;
      recs[n].char_y = (is_glitch || tgt_g == 0) ? -1 : tgt_c;
      nn_morse_export_window(&st.nn, recs[n].x_mark);
      recs[n].tf_mark[0] = logf((float)st.est_dot_ms) - 3.9f;
      recs[n].tf_mark[1] = st.qrm_collision ? 1.0f : 0.0f;
      for (int k = 0; k < 6 && cnt - 1 - k >= 0; k++) {
        recs[n].tf_mark[2 + 2 * k] =
            fminf(1.8f, (float)durs[cnt - 1 - k] * inv_d * 0.33f);
        recs[n].tf_mark[2 + 2 * k + 1] =
            fminf(1.8f, (float)gaps[cnt - 1 - k] * inv_d * 0.20f);
      }
    }
    free(ntbl);
    free(dec);
  }
  int n_pool = (g_tone_pool_len < g_tone_pool_cap) ? g_tone_pool_len : g_tone_pool_cap;
  if (g_tone_pool && n_pool > 1000) {
    for (int n = 0; n < total; n++) {
      int pi = n % n_pool;
      memcpy(recs[n].x_tone, g_tone_pool[pi], sizeof(recs[n].x_tone));
      recs[n].tone_y = g_tone_y_pool[pi];
    }
  }
  free(g_tone_pool);
  free(g_tone_y_pool);
  uint32_t hdr[3] = {(uint32_t)total, NN_WIN_TICKS, NN_FEAT_DIM};
  fwrite(hdr, sizeof(uint32_t), 3, fp);
  fwrite(recs, sizeof(ElemRec), (size_t)total, fp);
  fclose(fp);
  free(recs);
  free(g_real_buf);
  printf("[GEN-NN] Wrote %d 3-probe+tone+onset+char windows to %s\n", total,
         out_path);
  return 0;
}
