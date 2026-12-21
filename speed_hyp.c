#include "speed_lock_internal.h"
#include <stdio.h>
#include <stdlib.h>

double find_bimodal_timing(const double *durs, int count, double min_dot,
                           double max_dot, double fallback_dot,
                           double *out_dah) {
  double sorted[64];
  int n = 0;
  for (int i = 0; i < count && n < 64; i++) {
    if (durs[i] >= 20.0)
      sorted[n++] = durs[i];
  }
  if (n < 4) {
    if (out_dah)
      *out_dah = fallback_dot * 3.0;
    return fallback_dot;
  }
  qsort(sorted, n, sizeof(double), compare_doubles);

  double best_score = 1e18;
  double best_dot = fallback_dot;
  double best_dah = fallback_dot * 3.0;

  for (int split = 1; split <= n - 1; split++) {
    double sum_d = 0.0, sum_a = 0.0;
    for (int i = 0; i < split; i++)
      sum_d += sorted[i];
    for (int i = split; i < n; i++)
      sum_a += sorted[i];
    double mean_d = sum_d / split;
    double mean_a = sum_a / (n - split);

    if (mean_d < min_dot || mean_d > max_dot)
      continue;
    double ratio = mean_a / mean_d;
    if (ratio < 2.15 || ratio > 4.85)
      continue;

    double var = 0.0;
    for (int i = 0; i < split; i++) {
      double e = (sorted[i] - mean_d) / mean_d;
      var += e * e;
    }
    for (int i = split; i < n; i++) {
      double e = (sorted[i] - mean_a) / mean_a;
      var += e * e;
    }
    double singleton_pen = (split == 1 || split == n - 1) ? 0.12 : 0.0;
    double score =
        (var / n) + (ratio - 3.0) * (ratio - 3.0) * 0.22 + singleton_pen;
    if (score < best_score) {
      best_score = score;
      best_dot = mean_d;
      double clamped_ratio =
          (ratio < 2.40) ? 2.40 : ((ratio > 4.35) ? 4.35 : ratio);
      best_dah = mean_d * clamped_ratio;
    }
  }
  if (out_dah)
    *out_dah = best_dah;
  return best_dot;
}

void decode_with_speed_hypotheses(const double *durs, const double *gaps, int n,
                                  double base_dot, double base_dah,
                                  double base_cgap, double lead_gap,
                                  char *out_buf, size_t out_cap,
                                  double *out_best_dot, double *out_best_dah) {
  double best_cost = viterbi_segment_elements(
      durs, gaps, n, base_dot, base_dah, base_cgap, lead_gap, out_buf, out_cap);
  double win_dot = base_dot;
  double win_dah = base_dah;

  if (n < 3) {
    if (out_best_dot)
      *out_best_dot = win_dot;
    if (out_best_dah)
      *out_best_dah = win_dah;
    return;
  }

  double ratio = (base_dot > 1.0) ? (base_dah / base_dot) : 3.0;
  double cand_dots[7] = {base_dot * 0.84,
                         base_dot * 1.18,
                         (base_dot >= 44.0) ? (base_dot * 0.62) : 0.0,
                         base_dot * 1.70,
                         0.0,
                         0.0,
                         0.0};
  double cand_dahs[7] = {base_dah * 0.84,
                         base_dah * 1.18,
                         base_dah * 0.62,
                         base_dah * 1.70,
                         0.0,
                         0.0,
                         0.0};
  double cand_bias[7] = {0.35, 0.35, 0.48, 0.48, 0.38, 0.30, 0.18};
  int num_cands = 4;

  double min_d = 1e9, max_d = 0.0;
  for (int i = 0; i < n; i++) {
    if (durs[i] >= 22.0 && durs[i] < min_d)
      min_d = durs[i];
    if (durs[i] > max_d)
      max_d = durs[i];
  }
  if (min_d >= 24.0 && min_d < base_dot * 0.78) {
    cand_dots[num_cands] = min_d;
    cand_dahs[num_cands] = min_d * ratio;
    num_cands++;
  }
  if (min_d >= 24.0 && min_d <= 85.0 && max_d / min_d >= 3.35) {
    cand_dots[num_cands] = min_d;
    cand_dahs[num_cands] = (max_d < min_d * 4.25) ? max_d : (min_d * 4.00);
    num_cands++;
  }
  if (ratio > 3.25 || (min_d >= 24.0 && max_d / min_d >= 3.45)) {
    double bug_dot =
        (min_d >= 24.0 && min_d < base_dot * 1.05) ? min_d : base_dot;
    cand_dots[num_cands] = bug_dot;
    cand_dahs[num_cands] = bug_dot * 4.05;
    num_cands++;
  }

  char cand_buf[64];
  for (int h = 0; h < num_cands; h++) {
    double d = cand_dots[h], a = cand_dahs[h];
    if (d < 24.0 || d > 125.0)
      continue;
    if (a < d * 2.2)
      a = d * ratio;
    double cg = (base_dot > 1.0 && base_cgap > base_dot * 3.1)
                    ? (base_cgap * (d / base_dot))
                    : (d * 3.0);

    double c = viterbi_segment_elements(durs, gaps, n, d, a, cg, lead_gap,
                                        cand_buf, sizeof(cand_buf));
    if (c + cand_bias[h] < best_cost && cand_buf[0] != '\0') {
      best_cost = c + cand_bias[h];
      snprintf(out_buf, out_cap, "%s", cand_buf);
      win_dot = d;
      win_dah = a;
    }
  }

  if (out_best_dot)
    *out_best_dot = win_dot;
  if (out_best_dah)
    *out_best_dah = win_dah;
}
