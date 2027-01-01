#define MA_NO_ENGINE
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
#include "dsp.h"
#include "nn_acq.h"
#include "skimmer.h"
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int compare_doubles(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da > db) - (da < db);
}

#define SIM_STRIDE 4
#define ROW_HOP (NN_ACQ_ROW_HOPS * HOP_SIZE)
#define MAX_REAL_SAMPLES (SAMPLE_RATE * 64)

typedef struct {
  float label;
  float patch[NN_ACQ_FRAMES][NN_ACQ_BINS];
} AcqRec;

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
  size_t start = g_real_len, max_per_file = SAMPLE_RATE * 16;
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
    printf("[GEN-ACQ] Added %.1fs off-air noise from %s\n",
           (double)added / SAMPLE_RATE, path);
  } else {
    g_real_len = start;
  }
}

static int render_cw_track(float *buf, int total_samples, double freq_hz,
                           double amp, double wpm, double qsb_depth,
                           double qsb_hz, double flutter_hz, double flutter_d,
                           uint32_t *rng, double *out_duty) {
  double dot_s = 1.2 / wpm;
  int ramp = (int)(0.004 * SAMPLE_RATE);
  double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
  double ph = rand_range(rng, 0.0, 2.0 * M_PI);
  int pos = 0, transitions = 0, down_samples = 0, first_seg = 1;
  int down = (rng_next(rng) & 1u) != 0;
  while (pos < total_samples) {
    double units = down ? ((rng_next(rng) & 1u) ? 3.0 : 1.0)
                        : ((rng_next(rng) % 3u == 0u) ? 3.0 : 1.0);
    double frac = first_seg ? rand_range(rng, 0.15, 1.0) : 1.0;
    first_seg = 0;
    int seg = (int)(units * frac * dot_s * rand_range(rng, 0.88, 1.15) * SAMPLE_RATE);
    if (seg < 64)
      seg = 64;
    seg &= ~(SIM_STRIDE - 1);
    if (pos + seg > total_samples)
      seg = total_samples - pos;
    for (int i = 0; i < seg; i += SIM_STRIDE) {
      int idx = pos + i;
      double env = 0.0;
      if (down) {
        env = (i < ramp)
                  ? (0.5 * (1.0 - cos(M_PI * i / (double)ramp)))
                  : ((i >= seg - ramp)
                         ? (0.5 *
                            (1.0 - cos(M_PI * (seg - 1 - i) / (double)ramp)))
                         : 1.0);
      }
      double t_s = (double)idx / SAMPLE_RATE;
      double qsb =
          1.0 - qsb_depth * 0.5 * (1.0 - cos(2.0 * M_PI * qsb_hz * t_s));
      double flt = (flutter_d > 0.0)
                       ? (1.0 - flutter_d * 0.5 * (1.0 - sin(2.0 * M_PI * flutter_hz * t_s)))
                       : 1.0;
      double ph_jit = (flutter_d > 0.0) ? (0.45 * flutter_d * cos(2.0 * M_PI * flutter_hz * t_s)) : 0.0;
      buf[idx] += (float)(amp * qsb * flt * env * sin(ph + ph_jit + dphi * idx));
    }
    if (down) down_samples += seg;
    pos += seg;
    if (pos < total_samples)
      transitions++;
    down = !down;
  }
  if (out_duty) *out_duty = (total_samples > 0) ? ((double)down_samples / total_samples) : 0.0;
  return transitions;
}
int main(int argc, char **argv) {
  int dx_mode = 0, argi = 1;
  if (argi < argc && strcmp(argv[argi], "--dx") == 0) {
    dx_mode = 1;
    argi++;
  }
  int total = (argi < argc) ? atoi(argv[argi++]) : 96000;
  if (total < 200)
    total = 200;
  const char *out_path = (argi < argc) ? argv[argi++] : "nn_acq_data.bin";
  for (int a = argi; a < argc; a++)
    append_real_noise_wav(argv[a]);

  AcqRec *recs = calloc((size_t)total, sizeof(AcqRec));
  FILE *fp = fopen(out_path, "wb");
  if (!recs || !fp)
    return 1;

  double hann[WIN_SIZE];
  for (int i = 0; i < WIN_SIZE; i++)
    hann[i] = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (WIN_SIZE - 1)));

  const int total_samples = WIN_SIZE + (NN_ACQ_FRAMES - 1) * ROW_HOP;
  const int half_b = NN_ACQ_BINS / 2;
  const double nf_dn = 1.0 - pow(0.85, NN_ACQ_ROW_HOPS);
  const double nf_up = 1.0 - pow(0.985, NN_ACQ_ROW_HOPS);

#ifdef _OPENMP
  omp_set_max_active_levels(1);
#endif
#pragma omp parallel
  {
    float *buf = malloc((size_t)total_samples * sizeof(float));
    double (*raw_band)[2 * 33 + 1] = malloc((size_t)NN_ACQ_FRAMES * sizeof(*raw_band));
#pragma omp for schedule(static, 64)
    for (int n = 0; n < total; n++) {
      uint32_t rng = 0x7A3195C3u ^ (uint32_t)(n * 2654435761u);
      memset(buf, 0, (size_t)total_samples * sizeof(float));

      int is_pos = (n % 2 == 0);
      recs[n].label = is_pos ? 1.0f : 0.0f;

      int center_bin = 120 + (int)(rng_next(&rng) % 240u);
      double center_hz = (MIN_BIN + center_bin) * BIN_HZ;
      int use_real =
          (g_real_buf != NULL && g_real_len > (size_t)total_samples &&
           rand_u(&rng) < 0.70);
      double real_gain = rand_range(&rng, 0.6, 1.35);
      size_t rpos =
          use_real
              ? ((size_t)(rand_u(&rng) * (double)(g_real_len - total_samples)) &
                 ~3u)
              : 0;

      for (int i = 0; i < total_samples; i += SIM_STRIDE) {
        double bg = use_real
                        ? (real_gain * (double)g_real_buf[rpos + (size_t)i])
                        : (0.04 * rand_gauss(&rng));
        buf[i] = (float)bg;
      }

      if (is_pos) {
        double snr_db = dx_mode ? rand_range(&rng, -2.0, 12.0) : rand_range(&rng, 3.2, 24.0);
        double amp = 0.04 * pow(10.0, snr_db / 20.0) * 0.30;
        double f_off = rand_range(&rng, -5.5, 5.5);
        double wpm = dx_mode ? rand_range(&rng, 9.0, 34.0) : rand_range(&rng, 14.0, 44.0);
        double qsb_d = dx_mode
            ? ((rand_u(&rng) < 0.80) ? rand_range(&rng, 0.30, 0.70) : 0.0)
            : ((rand_u(&rng) < 0.50) ? rand_range(&rng, 0.25, 0.70) : 0.0);
        double flt_hz = (dx_mode && rand_u(&rng) < 0.55) ? rand_range(&rng, 1.5, 7.5) : 0.0;
        double flt_d = (flt_hz > 0.0) ? rand_range(&rng, 0.20, 0.55) : 0.0;
        float *bg_save = malloc((size_t)total_samples * sizeof(float));
        if (bg_save)
          memcpy(bg_save, buf, (size_t)total_samples * sizeof(float));
        for (int tries = 0; tries < 10; tries++) {
          if (tries > 0 && bg_save)
            memcpy(buf, bg_save, (size_t)total_samples * sizeof(float));
          double duty = 0.0;
          int tr = render_cw_track(buf, total_samples, center_hz + f_off, amp,
                                   wpm, qsb_d, rand_range(&rng, 0.5, 3.8),
                                   flt_hz, flt_d, &rng, &duty);
          if ((tr >= 3 && duty >= 0.15 && duty <= 0.85) || !bg_save)
            break;
        }
        if (bg_save && rand_u(&rng) < 0.40) {
          int cut = ((int)(rand_range(&rng, 0.10, 0.60) * total_samples)) & ~(SIM_STRIDE - 1);
          if (rand_u(&rng) < 0.75)
            memcpy(buf, bg_save, (size_t)cut * sizeof(float));
          else
            memcpy(buf + total_samples - cut, bg_save + total_samples - cut,
                   (size_t)cut * sizeof(float));
        }
        free(bg_save);
        /* 55% of positives have 1..2 adjacent contest pileup signals */
        double qrm_p = dx_mode ? 0.22 : 0.55;
        int n_qrm = (rand_u(&rng) < qrm_p) ? ((rand_u(&rng) < 0.35) ? 2 : 1) : 0;
        for (int q = 0; q < n_qrm; q++) {
          int side = (rng_next(&rng) & 1u) ? 1 : -1;
          int q_bins = 4 + (int)(rng_next(&rng) % 12u);
          double q_snr = rand_range(&rng, 12.0, 36.0);
          double q_amp = 0.04 * pow(10.0, q_snr / 20.0) * 0.30;
          render_cw_track(buf, total_samples,
                          center_hz + side * q_bins * BIN_HZ, q_amp,
                          rand_range(&rng, 18.0, 42.0), 0.0, 1.0, 0.0, 0.0, &rng, NULL);
        }
      } else {
        uint32_t neg_mode = rng_next(&rng) % 20u;
        if (neg_mode < 9u) {
          /* Hann window sidelobe from strong station 3..16 bins away */
          int side = (rng_next(&rng) & 1u) ? 1 : -1;
          int q_bins = (rng_next(&rng) & 1u) ? (11 + (int)(rng_next(&rng) % 6u))
                                             : (3 + (int)(rng_next(&rng) % 8u));
          double q_snr = rand_range(&rng, 22.0, 48.0);
          double q_amp = 0.04 * pow(10.0, q_snr / 20.0) * 0.30;
          render_cw_track(buf, total_samples,
                          center_hz + side * q_bins * BIN_HZ, q_amp,
                          rand_range(&rng, 16.0, 42.0), 0.0, 1.0, 0.0, 0.0, &rng, NULL);
        } else if (neg_mode < 14u) {
          /* Broadband QRN / key-click impulse across 1..3 frames */
          int n_click = 1 + (int)(rng_next(&rng) % 12u);
          for (int cc = 0; cc < n_click; cc++) {
            int click_f = (int)(rng_next(&rng) % (uint32_t)(total_samples / HOP_SIZE - 3));
            int click_len = (1 + (int)(rng_next(&rng) % 2u)) * HOP_SIZE;
            int s0 = click_f * HOP_SIZE;
            double imp_amp = rand_range(&rng, 0.25, 0.90);
            for (int i = 0; i < click_len && s0 + i < total_samples;
                 i += SIM_STRIDE)
              buf[s0 + i] += (float)(imp_amp * rand_gauss(&rng));
          }
        } else if (neg_mode < 16u) {
          double n_amp = 0.04 * pow(10.0, rand_range(&rng, 1.5, 5.5) / 20.0) * 0.30;
          int b_len = (2 + (int)(rng_next(&rng) % 4u)) * HOP_SIZE;
          int s0 = (int)(rng_next(&rng) % (uint32_t)(total_samples - b_len));
          double dphi = (2.0 * M_PI * (center_hz + rand_range(&rng, -8.0, 8.0))) / SAMPLE_RATE;
          for (int i = 0; i < b_len; i += SIM_STRIDE) buf[s0 + i] += (float)(n_amp * sin(dphi * i));
        } else if (neg_mode < 18u) {
          /* Unkeyed continuous carrier / birdie */
          double c_snr = rand_range(&rng, 4.0, 24.0);
          double c_amp = 0.04 * pow(10.0, c_snr / 20.0) * 0.30;
          double dphi =
              (2.0 * M_PI * (center_hz + rand_range(&rng, -4.0, 4.0))) /
              SAMPLE_RATE;
          double ph = rand_range(&rng, 0.0, 6.28);
          for (int i = 0; i < total_samples; i += SIM_STRIDE)
            buf[i] += (float)(c_amp * sin(ph + dphi * i));
        }
      }

      /* Compute 16 x 67 band magnitudes (4 + 28 half_win) identically to dsp.c */
      const int band_half = 33;
      const int band_bins = 2 * band_half + 1;
      if (!buf || !raw_band) continue;
      for (int t = 0; t < NN_ACQ_FRAMES; t++) {
        int s0 = t * ROW_HOP;
        for (int db = -band_half; db <= band_half; db++) {
          int fft_k = MIN_BIN + center_bin + db;
          double dphi = (2.0 * M_PI * fft_k * SIM_STRIDE) / FFT_SIZE;
          double wsr = cos(dphi), wsi = -sin(dphi), wr = 1.0, wi = 0.0;
          double re = 0.0, im = 0.0;
          for (int i = 0; i < WIN_SIZE; i += SIM_STRIDE) {
            double x = (double)buf[s0 + i] * hann[i];
            re += x * wr;
            im += x * wi;
            double nwr = wr * wsr - wi * wsi;
            wi = wr * wsi + wi * wsr;
            wr = nwr;
          }
          raw_band[t][db + band_half] = hypot(re, im) * SIM_STRIDE;
        }
      }

      double avg_nf = 0.0;
      double local_nf[NUM_BINS] = {0};
      double inst_local[NUM_BINS] = {0};
      for (int t = 0; t < NN_ACQ_FRAMES; t++) {
        double inst_nf = estimate_band_noise(raw_band[t], band_bins, NULL);
        if ((t & 3) == 0)
          estimate_local_band_noise(raw_band[t], inst_local, band_bins, inst_nf);
        if (t == 0) {
          avg_nf = inst_nf;
          memcpy(local_nf, inst_local, sizeof(local_nf));
        } else {
          double g_alpha = (inst_nf < avg_nf) ? nf_dn : nf_up;
          avg_nf = (1.0 - g_alpha) * avg_nf + g_alpha * inst_nf;
          double max_local_nf = avg_nf * 2.2;
          for (int b = 0; b < band_bins; b++) {
            double alpha = (inst_local[b] < local_nf[b]) ? nf_dn : nf_up;
            local_nf[b] = (1.0 - alpha) * local_nf[b] + alpha * inst_local[b];
            if (local_nf[b] > max_local_nf)
              local_nf[b] = max_local_nf;
          }
        }
        for (int df = -half_b; df <= half_b; df++) {
          int b = band_half + df;
          double safe_nf = (local_nf[b] > 1e-6) ? local_nf[b] : 1e-6;
          double snr = raw_band[t][b] / safe_nf;
          if (snr > 25.0)
            snr = 25.0;
          recs[n].patch[t][df + half_b] = (float)log1p(snr);
        }
      }
      /* Simulate adjacent guard-band masking on outer columns in 35% of patches
       */
      if (rand_u(&rng) < 0.35) {
        int mask_cols = 1 + (int)(rng_next(&rng) % 3u);
        int left_side = (rng_next(&rng) & 1u) != 0;
        for (int t = 0; t < NN_ACQ_FRAMES; t++) {
          for (int c = 0; c < mask_cols; c++) {
            int col = left_side ? c : (NN_ACQ_BINS - 1 - c);
            recs[n].patch[t][col] = 0.0f;
          }
        }
      }
    }
    free(raw_band);
    free(buf);
  }

  uint32_t hdr[3] = {(uint32_t)total, NN_ACQ_FRAMES, NN_ACQ_BINS};
  fwrite(hdr, sizeof(uint32_t), 3, fp);
  fwrite(recs, sizeof(AcqRec), (size_t)total, fp);
  fclose(fp);
  free(recs);
  free(g_real_buf);
  printf("[GEN-ACQ] Wrote %d acquisition patches to %s\n", total, out_path);
  return 0;
}
