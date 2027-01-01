#include "nn_morse.h"
#include "viterbi_grid.h"

static void try_blip_skip(ViterbiGrid *g, const double *durs,
                          const double *gaps, int n, int i, int s, int sp_mode,
                          int eff_cs, int eff_slash, int eff_plen, int eff_slen,
                          int eff_apunct, double dot_ms, double dah_ms,
                          double char_gap_ms, double gap_cost, int eff_rst) {
  for (int len = 1; len <= 6 && (i + len + 1) <= n; len++) {
    for (int skip = 0; skip < len; skip++) {
      double blip_u = durs[i + skip] / dot_ms;
      double g_bonus =
          (blip_u < 0.85) ? nn_morse_viterbi_glitch_cost(i + skip) : 0.0;
      double base_limit = (skip == 0) ? 0.58 : 0.78;
      double max_blip = (len == 6 && skip > 0) ? 1.60 : base_limit;
      if (g_bonus < -0.25 && max_blip < 0.85)
        max_blip = 0.85;
      if (blip_u >= max_blip)
        continue;

      double sub_durs[8], sub_gaps[8];
      int m = 0;
      for (int k = 0; k <= len; k++) {
        if (k == skip)
          continue;
        sub_durs[m] = durs[i + k];
        if (m == 0)
          sub_gaps[m] =
              (skip == 0) ? (gaps[i] + durs[i] + gaps[i + 1]) : gaps[i];
        else if (k == skip + 1) {
          double raw_comb =
              gaps[i + skip] + durs[i + skip] + gaps[i + skip + 1];
          sub_gaps[m] = (raw_comb <= dot_ms * 2.4 && raw_comb > dot_ms * 1.35)
                            ? (dot_ms * 1.35)
                            : raw_comb;
        } else
          sub_gaps[m] = gaps[i + k];
        m++;
      }

      char ch = '\0';
      int nn_off = (skip == 0) ? (i + 1) : i;
      double c_cost = score_viterbi_char_at(
          sub_durs, sub_gaps, 0, nn_off, len, dot_ms, dah_ms, char_gap_ms,
          eff_cs, eff_slash, eff_plen, eff_slen, eff_apunct, eff_rst, &ch);
      if (c_cost >= 1e8)
        continue;
      if (blip_u >= 0.78 && len == 6 && skip > 0 && ch != '?')
        continue;

      double skip_pen =
          (len == 6 && ch == '?')
              ? (0.40 + blip_u * 0.20)
              : ((eff_cs == 3 && eff_slen == 1) ? (1.10 + blip_u * 0.20)
                                                : (1.85 + blip_u * 0.35));
      skip_pen += g_bonus;
      if (skip_pen < 0.35)
        skip_pen = 0.35;
      int next_cs, next_slash, next_pre, next_suf, next_punct;
      advance_callsign_state(ch, eff_cs, eff_slash, eff_plen, eff_slen,
                             &next_cs, &next_slash, &next_pre, &next_suf,
                             &next_punct);

      double total = g->dp[i][s] + gap_cost + c_cost + skip_pen;
      viterbi_relax(g, i + len + 1, next_cs, i, s, ch, sp_mode, next_slash,
                    next_pre, next_suf, next_punct, eff_rst, total);
    }
  }
}

static void try_fade_merge(ViterbiGrid *g, const double *durs,
                           const double *gaps, int n, int i, int s, int sp_mode,
                           int eff_cs, int eff_slash, int eff_plen,
                           int eff_slen, int eff_apunct, double dot_ms,
                           double dah_ms, double char_gap_ms, double gap_cost,
                           int eff_rst) {
  for (int len = 1; len <= 5 && (i + len + 1) <= n; len++) {
    for (int m_pos = 0; m_pos < len; m_pos++) {
      double fade_gap = gaps[i + m_pos + 1];
      if (fade_gap > dot_ms * 0.72)
        continue;
      double merged_dur = durs[i + m_pos] + fade_gap + durs[i + m_pos + 1];
      int is_dah_merge =
          (merged_dur >= dah_ms * 0.72 && merged_dur <= dah_ms * 1.38);
      int is_dot_merge =
          (!is_dah_merge && fade_gap <= dot_ms * 0.45 &&
           durs[i + m_pos] < dot_ms * 0.75 &&
           durs[i + m_pos + 1] < dot_ms * 0.75 && merged_dur >= dot_ms * 0.65 &&
           merged_dur <= dot_ms * 1.35);
      if (!is_dah_merge && !is_dot_merge)
        continue;
      if (is_dah_merge) {
        double half_cap = (fade_gap < 8.0) ? (dah_ms * 0.85) : (dah_ms * 0.65);
        if (durs[i + m_pos] >= half_cap || durs[i + m_pos + 1] >= half_cap)
          continue;
      }

      double sub_durs[8], sub_gaps[8];
      int m = 0;
      for (int k = 0; k <= len; k++) {
        if (k == m_pos) {
          sub_durs[m] = merged_dur;
          sub_gaps[m] = gaps[i + k];
          m++;
          k++;
        } else {
          sub_durs[m] = durs[i + k];
          sub_gaps[m] = gaps[i + k];
          m++;
        }
      }
      char ch = '\0';
      double c_cost = score_viterbi_char_at(
          sub_durs, sub_gaps, 0, i, len, dot_ms, dah_ms, char_gap_ms, eff_cs,
          eff_slash, eff_plen, eff_slen, eff_apunct, eff_rst, &ch);
      if (c_cost >= 1e8)
        continue;

      double merge_pen =
          (fade_gap < 8.0) ? 0.65 : ((eff_cs >= 1) ? 1.15 : 1.45);
      int next_cs, next_slash, next_pre, next_suf, next_punct;
      advance_callsign_state(ch, eff_cs, eff_slash, eff_plen, eff_slen,
                             &next_cs, &next_slash, &next_pre, &next_suf,
                             &next_punct);

      double total = g->dp[i][s] + gap_cost + c_cost + merge_pen;
      viterbi_relax(g, i + len + 1, next_cs, i, s, ch, sp_mode, next_slash,
                    next_pre, next_suf, next_punct, eff_rst, total);
    }
  }
}

void viterbi_try_repairs(ViterbiGrid *g, const double *durs, const double *gaps,
                         int n, int i, int s, int sp_mode, int eff_cs,
                         int eff_slash, int eff_plen, int eff_slen,
                         int eff_apunct, double dot_ms, double dah_ms,
                         double char_gap_ms, double gap_cost, int eff_rst) {
  try_blip_skip(g, durs, gaps, n, i, s, sp_mode, eff_cs, eff_slash, eff_plen,
                eff_slen, eff_apunct, dot_ms, dah_ms, char_gap_ms, gap_cost,
                eff_rst);
  try_fade_merge(g, durs, gaps, n, i, s, sp_mode, eff_cs, eff_slash, eff_plen,
                 eff_slen, eff_apunct, dot_ms, dah_ms, char_gap_ms, gap_cost,
                 eff_rst);
}
