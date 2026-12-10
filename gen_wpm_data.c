#include "nn_wpm.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

const char *encode_symbol(char c);
int compare_doubles(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da > db) - (da < db);
}

static const char ALPHA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/?";
static const char *PROSIGNS[] = {"CQ", "TEST", "5NN", "599", "TU",  "DE",
                                 "73", "QRZ?", "AGN", "NR",  "RST", "QSL"};

typedef struct {
  float log_dot;
  float dah_ratio;
  float x[NN_WPM_WIN][NN_WPM_FEAT];
} WpmRec;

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

static void gen_text(uint32_t *rng, char *buf, int cap) {
  double r = rand_u(rng);
  if (r < 0.14) {
    const char *mon = (rand_u(rng) < 0.5) ? "EISH5" : "TMO0";
    int n = 3 + (int)(rand_u(rng) * 5.0);
    for (int i = 0; i < n && i + 1 < cap; i++)
      buf[i] = mon[rng_next(rng) % (mon[0] == 'E' ? 5u : 4u)];
    buf[n] = '\0';
    return;
  }
  int p = 0;
  while (p + 6 < cap) {
    if (p > 0)
      buf[p++] = ' ';
    if (rand_u(rng) < 0.5) {
      const char *w = PROSIGNS[rng_next(rng) % 12u];
      for (int i = 0; w[i] && p + 1 < cap; i++)
        buf[p++] = w[i];
    } else {
      int len = 3 + (int)(rand_u(rng) * 4.0);
      for (int i = 0; i < len && p + 1 < cap; i++)
        buf[p++] = ALPHA[rng_next(rng) % 38u];
    }
  }
  buf[p] = '\0';
}

int main(int argc, char **argv) {
  int total = (argc > 1) ? atoi(argv[1]) : 120000;
  const char *out_path = (argc > 2) ? argv[2] : "nn_wpm_data.bin";
  WpmRec *recs = calloc((size_t)total, sizeof(WpmRec));
  FILE *fp = fopen(out_path, "wb");
  if (!recs || !fp)
    return 1;

#pragma omp parallel for schedule(static, 256)
  for (int n = 0; n < total; n++) {
    uint32_t rng = 0x85EBCA6Bu ^ (uint32_t)(n * 2246822519u);
    double wpm = (rand_u(&rng) < 0.70) ? rand_range(&rng, 18.0, 48.0)
                                       : rand_range(&rng, 9.0, 56.0);
    double dot = 1200.0 / wpm;
    double key_wt = rand_range(&rng, 0.82, 1.32);
    double jitter = rand_range(&rng, 0.0, 0.14);
    double cgap_mult = (rand_u(&rng) < 0.25) ? rand_range(&rng, 3.0, 4.8)
                                             : rand_range(&rng, 2.6, 3.4);
    double wgap_mult = rand_range(&rng, 5.5, 8.5);
    double edge_bias = rand_range(&rng, -4.5, 1.5);
    double durs[64], gaps[64];
    int cnt = 0;
    char text[24];
    gen_text(&rng, text, sizeof(text));
    double next_gap = dot * rand_range(&rng, 3.0, 8.0);
    for (int i = 0; text[i] && cnt < 60; i++) {
      if (text[i] == ' ') {
        next_gap = dot * wgap_mult * rand_range(&rng, 0.88, 1.12);
        continue;
      }
      const char *pat = encode_symbol(text[i]);
      for (int k = 0; pat[k] && cnt < 60; k++) {
        double base = (pat[k] == '-') ? (dot * 3.0) : dot;
        double d =
            base * key_wt * rand_range(&rng, 1.0 - jitter, 1.0 + jitter) +
            edge_bias;
        d = fmax(15.0, round(d / 2.5) * 2.5);
        double g = fmax(15.0, round((next_gap - edge_bias) / 2.5) * 2.5);
        if (pat[k] == '-' && rand_u(&rng) < 0.025 && cnt + 1 < 60) {
          double f = rand_range(&rng, 0.35, 0.65);
          durs[cnt] = d * f;
          gaps[cnt++] = g;
          durs[cnt] = d * (1.0 - f);
          gaps[cnt++] = rand_range(&rng, 8.0, 18.0);
        } else {
          durs[cnt] = d;
          gaps[cnt++] = g;
        }
        next_gap = pat[k + 1]
                       ? (dot * (2.0 - key_wt) *
                          rand_range(&rng, 1.0 - jitter, 1.0 + jitter))
                       : (dot * cgap_mult * rand_range(&rng, 0.90, 1.12));
      }
    }
    int use_n = 4 + (int)(rand_u(&rng) * (double)(cnt - 3));
    if (use_n > NN_WPM_WIN)
      use_n = NN_WPM_WIN;
    int off =
        (cnt > use_n) ? (int)(rand_u(&rng) * (double)(cnt - use_n + 1)) : 0;
    recs[n].log_dot = (float)log(dot);
    double eff_ratio = (3.0 * key_wt < 2.25)
                           ? 2.25
                           : ((3.0 * key_wt > 3.85) ? 3.85 : (3.0 * key_wt));
    recs[n].dah_ratio = (float)eff_ratio;
    nn_wpm_build_input(durs + off, gaps + off, use_n, recs[n].x);
  }

  uint32_t hdr[3] = {(uint32_t)total, NN_WPM_WIN, NN_WPM_FEAT};
  fwrite(hdr, sizeof(uint32_t), 3, fp);
  fwrite(recs, sizeof(WpmRec), (size_t)total, fp);
  fclose(fp);
  free(recs);
  printf("[GEN-WPM] Wrote %d timing windows to %s\n", total, out_path);
  return 0;
}
