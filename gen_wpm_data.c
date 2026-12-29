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

typedef struct {
  float tgt_log_dot, tgt_dah_ratio;
  float x[NN_WPM_WIN][NN_WPM_FEAT];
} WpmRec;

int main(int argc, char **argv) {
  int total = (argc > 1) ? atoi(argv[1]) : 120000;
  if (total < 100)
    total = 100;
  const char *out_path = (argc > 2) ? argv[2] : "nn_wpm_data.bin";
  WpmRec *recs = calloc((size_t)total, sizeof(WpmRec));
  FILE *fp = fopen(out_path, "wb");
  if (!recs || !fp)
    return 1;

  for (int n = 0; n < total; n++) {
    uint32_t rng = 0xA5A51234u ^ (uint32_t)(n * 2654435761u);
    int hard = (n % 3 == 0);
    int mid_shift = (n % 5 == 0);
    double wpm = rand_range(&rng, 10.0, 50.0), dot = 1200.0 / wpm;
    double dah_r =
        hard ? rand_range(&rng, 2.55, 4.30) : rand_range(&rng, 2.75, 3.35);
    double kwt = rand_range(&rng, 0.85, 1.22),
           jit = rand_range(&rng, 0.01, hard ? 0.17 : 0.11);
    double farn = (rand_u(&rng) < 0.30) ? rand_range(&rng, 1.15, 1.85) : 1.0;
    double stretch = rand_range(&rng, -3.5, 4.5);
    double durs[NN_WPM_WIN], gaps[NN_WPM_WIN], obs_dot_at[NN_WPM_WIN],
        obs_dah_r_at[NN_WPM_WIN];
    int cnt = 0, word_start = 1, shifted = 0, burst_rem = 0;
    double burst_mult = 1.0;
    double cur_gap = dot * rand_range(&rng, 4.5, 9.0) * farn;
    while (cnt < NN_WPM_WIN) {
      if (cnt > 4 && rand_u(&rng) < 0.18) {
        cur_gap = dot * rand_range(&rng, 5.2, 10.0) * farn;
        word_start = 1;
        if (mid_shift && !shifted && cnt >= 6 && cnt <= 14) {
          double mult = (rand_u(&rng) < 0.5) ? rand_range(&rng, 1.30, 1.65)
                                             : rand_range(&rng, 0.60, 0.78);
          wpm *= mult;
          if (wpm < 10.0)
            wpm = 10.0;
          if (wpm > 50.0)
            wpm = 50.0;
          dot = 1200.0 / wpm;
          shifted = 1;
        } else if (hard && burst_rem == 0 && cnt >= 6 && rand_u(&rng) < 0.25) {
          /* Temporary 3-5 element rubber-stamp burst (e.g. 5NN / TU) */
          burst_rem = 3 + (int)(rng_next(&rng) % 3u);
          burst_mult = rand_range(&rng, 0.68, 0.85);
        }
      }
      const char *pat = encode_symbol(ALPHA[rng_next(&rng) % 38u]);
      for (int k = 0; pat[k] && cnt < NN_WPM_WIN; k++) {
        double eff_dot = (burst_rem > 0) ? (dot * burst_mult) : dot;
        if (burst_rem > 0)
          burst_rem--;
        double base = (pat[k] == '-') ? (eff_dot * dah_r) : eff_dot;
        double d =
            base * kwt * rand_range(&rng, 1.0 - jit, 1.0 + jit) + stretch;
        if (word_start && k == 0 && hard && rand_u(&rng) < 0.35)
          d -= rand_range(&rng, 6.0, 15.0);
        if (d < 15.0)
          d = 15.0;
        if (cnt > 0 && rand_u(&rng) < 0.04)
          d *= rand_range(&rng, 0.45, 0.70);
        double q_d = round(d / 5.0) * 5.0;
        if (q_d < 15.0)
          q_d = 15.0;
        double q_g = round(cur_gap / 5.0) * 5.0;
        if (q_g < 15.0)
          q_g = 15.0;
        double obs_dot = eff_dot * kwt + stretch;
        if (obs_dot < 15.0)
          obs_dot = 15.0;
        double obs_dah = eff_dot * dah_r * kwt + stretch;
        if (obs_dah < obs_dot * 1.8)
          obs_dah = obs_dot * 1.8;
        durs[cnt] = q_d;
        gaps[cnt] = q_g;
        obs_dot_at[cnt] = obs_dot;
        obs_dah_r_at[cnt] = obs_dah / obs_dot;
        cnt++;
        word_start = 0;
        double eg = eff_dot * (2.0 - (dah_r / 3.0));
        if (eg < eff_dot * 0.65)
          eg = eff_dot * 0.65;
        double next_gap = pat[k + 1]
                              ? (eg * rand_range(&rng, 0.85, 1.18))
                              : (dot * rand_range(&rng, 2.75, 3.65) * farn);
        next_gap -= (d - base);
        if (next_gap < 15.0)
          next_gap = 15.0;
        cur_gap = next_gap;
      }
    }
    int use_n = (int)rand_range(&rng, 4.0, (double)NN_WPM_WIN + 0.99);
    if (use_n > NN_WPM_WIN)
      use_n = NN_WPM_WIN;
    recs[n].tgt_log_dot = logf((float)obs_dot_at[use_n - 1]);
    recs[n].tgt_dah_ratio = (float)obs_dah_r_at[use_n - 1];
    nn_wpm_build_input(durs, gaps, use_n, recs[n].x);
  }
  uint32_t hdr[3] = {(uint32_t)total, NN_WPM_WIN, NN_WPM_FEAT};
  fwrite(hdr, sizeof(uint32_t), 3, fp);
  fwrite(recs, sizeof(WpmRec), (size_t)total, fp);
  fclose(fp);
  free(recs);
  printf("[GEN-WPM] Wrote %d WPM windows to %s\n", total, out_path);
  return 0;
}
