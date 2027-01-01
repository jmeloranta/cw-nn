#include "nn_morse.h"
#include "nn_rerank.h"
#include "viterbi_grid.h"
#include <stdio.h>
#include <string.h>

static int is_rst_token(const char *w) {
  return (strcmp(w, "5NN") == 0 || strcmp(w, "599") == 0 ||
          strcmp(w, "579") == 0 || strcmp(w, "559") == 0);
}

static int next_is_slash_elem(const double *durs, int start, int n,
                              double dot_ms, double dah_ms) {
  if (start < 0 || start + 5 > n)
    return 0;
  double thresh = (dot_ms + dah_ms) * 0.48;
  return (durs[start] >= thresh && durs[start + 1] < thresh &&
          durs[start + 2] < thresh && durs[start + 3] >= thresh &&
          durs[start + 4] < thresh);
}

static int slash_within_one_char(const double *durs, int pos, int n,
                                 double dot_ms, double dah_ms) {
  if (next_is_slash_elem(durs, pos, n, dot_ms, dah_ms))
    return 1;
  for (int skip = 1; skip <= 4 && (pos + skip + 5) <= n; skip++)
    if (next_is_slash_elem(durs, pos + skip, n, dot_ms, dah_ms))
      return 1;
  return 0;
}

static void init_grid(ViterbiGrid *g, int n) {
  memset(g, 0, sizeof(*g));
  for (int i = 0; i <= n; i++) {
    for (int s = 0; s < 4; s++) {
      g->dp[i][s] = 1e9;
      g->parent[i][s] = -1;
    }
  }
  g->dp[0][0] = 0.0;
}

static double compute_end_bonus(const ViterbiGrid *g, int i, int s, int sp_mode,
                                char ch, int next_cs) {
  char trail_word[68];
  if (sp_mode == 1) {
    trail_word[0] = ch;
    trail_word[1] = '\0';
  } else {
    char base_w[68];
    extract_active_word(g->parent, g->parent_cs, g->chosen_ch, g->insert_space,
                        i, s, base_w, sizeof(base_w));
    size_t bl = strlen(base_w);
    if (bl + 1 >= sizeof(trail_word))
      return 0.0;
    memcpy(trail_word, base_w, bl);
    trail_word[bl] = ch;
    trail_word[bl + 1] = '\0';
  }
  size_t tlen = strlen(trail_word);
  if (strchr(trail_word, '/') != NULL && tlen >= 5)
    return -3.25;
  if (is_known_token(trail_word) && (tlen >= 5 || next_cs == 0))
    return (tlen >= 5) ? -0.90 : -0.65;
  if (next_cs == 3 && tlen >= 4)
    return -0.35;
  return 0.0;
}

static void backtrack_state(const ViterbiGrid *g, int n, int end_s, char *out,
                            size_t cap) {
  char rev[136];
  int rlen = 0, cur = n, cur_s = end_s;
  while (cur > 0 && g->parent[cur][cur_s] >= 0 && rlen < 134) {
    rev[rlen++] = g->chosen_ch[cur][cur_s];
    if (g->insert_space[cur][cur_s])
      rev[rlen++] = ' ';
    int pi = g->parent[cur][cur_s];
    cur_s = g->parent_cs[cur][cur_s];
    cur = pi;
  }
  size_t pos = 0;
  for (int i = rlen - 1; i >= 0 && pos + 1 < cap; i--)
    out[pos++] = rev[i];
  out[pos] = '\0';
}

int viterbi_segment_nbest(const double *durs, const double *gaps, int n,
                          double dot_ms, double dah_ms, double char_gap_ms,
                          double lead_gap_ms, char out_cands[][64],
                          double *out_costs, int max_cands) {
  if (n <= 0 || max_cands <= 0)
    return 0;

  if (n > NN_MAX_SLOTS)
    n = NN_MAX_SLOTS;
  if (dot_ms < 1.0)
    dot_ms = 60.0;
  if (dah_ms < dot_ms * 2.2)
    dah_ms = dot_ms * 3.0;
  if (char_gap_ms < dot_ms * 2.8)
    char_gap_ms = dot_ms * 3.0;

  ViterbiGrid g;
  init_grid(&g, n);
  double word_ref_ms = (char_gap_ms * 1.25 > dot_ms * 4.05)
                           ? (char_gap_ms * 1.25)
                           : (dot_ms * 4.05);
  if (word_ref_ms < 165.0)
    word_ref_ms = 165.0;

  for (int i = 0; i < n; i++) {
    double boundary_gap_ms = (i == 0) ? lead_gap_ms : gaps[i];
    double nn_wgap_bonus = (i > 0) ? nn_morse_viterbi_word_bonus(i) : 0.0;
    for (int s = 0; s < 4; s++) {
      if (g.dp[i][s] >= 1e8)
        continue;

      int in_call_core = (s == 1 || s == 2);
      int full_call = (s == 3 && g.suffix_len[i][s] >= 2);
      char prev_word[68] = {0};
      int prev_known = 0, prev_is_rst = 0;
      if (i > 0 && boundary_gap_ms >= dot_ms * 2.65) {
        extract_active_word(g.parent, g.parent_cs, g.chosen_ch, g.insert_space,
                            i, s, prev_word, sizeof(prev_word));
        prev_known = is_known_token(prev_word);
        prev_is_rst = is_rst_token(prev_word);
      }
      double min_non_call_gap = (char_gap_ms * 1.22 > dot_ms * 3.85)
                                    ? (char_gap_ms * 1.22)
                                    : (dot_ms * 3.85);
      double req_gap_ms = (full_call && prev_known)
                              ? (dot_ms * 2.95)
                              : ((s == 3) ? (word_ref_ms * 0.86)
                                          : (in_call_core ? (word_ref_ms * 0.94)
                                                          : min_non_call_gap));
      double nn_floor_ms = (char_gap_ms * 1.18 > dot_ms * 3.25)
                               ? (char_gap_ms * 1.18)
                               : (dot_ms * 3.25);
      if (nn_wgap_bonus <= -0.20 && req_gap_ms > nn_floor_ms)
        req_gap_ms = nn_floor_ms;
      int max_mode = (i > 0 && boundary_gap_ms >= req_gap_ms) ? 1 : 0;
      double prev_word_bonus = 0.0;
      if (max_mode == 1) {
        if (prev_known && (s != 3 || g.suffix_len[i][s] >= 2)) {
          prev_word_bonus = (s == 3 && g.suffix_len[i][s] < 3) ? -1.05 : -2.15;
        } else if (full_call) {
          prev_word_bonus = -0.65;
        } else if (strlen(prev_word) == 1 && prev_word[0] != 'R' &&
                   prev_word[0] != 'K') {
          prev_word_bonus = 1.25;
        }
      }
      for (int sp_mode = 0; sp_mode <= max_mode; sp_mode++) {
        double gap_cost = 0.0;
        int eff_cs = sp_mode ? 0 : s;
        int eff_slash = sp_mode ? 0 : g.slash_state[i][s];
        int eff_plen = sp_mode ? 0 : g.prefix_len[i][s];
        int eff_slen = sp_mode ? 0 : g.suffix_len[i][s];
        int eff_apunct = sp_mode ? 0 : g.after_punct[i][s];
        int eff_rst = sp_mode ? prev_is_rst : g.post_rst[i][s];

        if (i > 0) {
          if (sp_mode == 0) {
            double c_ratio = boundary_gap_ms / char_gap_ms;
            if (c_ratio < 0.45)
              gap_cost += 3.1;
            else if (c_ratio < 0.72) {
              double d = (0.72 - c_ratio) / 0.22;
              gap_cost += 0.5 * d * d;
            }
            if (nn_wgap_bonus < -0.25 && boundary_gap_ms >= char_gap_ms * 1.15)
              gap_cost += -0.45 * nn_wgap_bonus;
          } else {
            double ref =
                (full_call && prev_known) ? (char_gap_ms * 1.05) : word_ref_ms;
            double sp_pen = (boundary_gap_ms < ref)
                                ? (((ref - boundary_gap_ms) / dot_ms) * 0.85)
                                : 0.10;
            gap_cost += sp_pen + prev_word_bonus + nn_wgap_bonus;
          }
        }

        for (int len = 1; len <= 6 && (i + len) <= n; len++) {
          char ch = '\0';
          double c_cost = score_viterbi_char(
              durs, gaps, i, len, dot_ms, dah_ms, char_gap_ms, eff_cs,
              eff_slash, eff_plen, eff_slen, eff_apunct, eff_rst, &ch);
          if (c_cost >= 1e8) {
            if (len <= 5) {
              ch = '?';
              c_cost = 7.5 + (len * 0.8);
            } else
              continue;
          }
          int trail_slash = (s >= 2 && slash_within_one_char(durs, i + len, n,
                                                             dot_ms, dah_ms));
          double slash_sp_pen =
              (sp_mode == 1 && (ch == '/' || trail_slash)) ? 5.0 : 0.0;
          int next_cs, next_slash, next_pre, next_suf, next_punct;
          advance_callsign_state(ch, eff_cs, eff_slash, eff_plen, eff_slen,
                                 &next_cs, &next_slash, &next_pre, &next_suf,
                                 &next_punct);
          double end_bonus =
              (i + len == n) ? compute_end_bonus(&g, i, s, sp_mode, ch, next_cs)
                             : 0.0;
          double total =
              g.dp[i][s] + gap_cost + slash_sp_pen + c_cost + end_bonus;
          viterbi_relax(&g, i + len, next_cs, i, s, ch, sp_mode, next_slash,
                        next_pre, next_suf, next_punct, eff_rst, total);
        }

        if (sp_mode == 0) {
          viterbi_try_repairs(&g, durs, gaps, n, i, s, sp_mode, eff_cs,
                              eff_slash, eff_plen, eff_slen, eff_apunct, dot_ms,
                              dah_ms, char_gap_ms, gap_cost, eff_rst);
        }
      }
    }
  }

  int order[4] = {0, 1, 2, 3};
  for (int a = 0; a < 3; a++) {
    for (int b = a + 1; b < 4; b++) {
      if (g.dp[n][order[b]] < g.dp[n][order[a]]) {
        int tmp = order[a];
        order[a] = order[b];
        order[b] = tmp;
      }
    }
  }
  int n_cands = 0;
  for (int i2 = 0; i2 < 4 && n_cands < max_cands; i2++) {
    int st_id = order[i2];
    if (g.dp[n][st_id] >= 1e8)
      continue;
    char cand[64];
    backtrack_state(&g, n, st_id, cand, sizeof(cand));
    if (cand[0] == '\0')
      continue;
    int dup = 0;
    for (int k = 0; k < n_cands; k++) {
      if (strcmp(out_cands[k], cand) == 0) {
        dup = 1;
        break;
      }
    }
    if (!dup) {
      snprintf(out_cands[n_cands], 64, "%s", cand);
      out_costs[n_cands] = g.dp[n][st_id];
      n_cands++;
    }
  }
  return n_cands;
}

double viterbi_segment_elements(const double *durs, const double *gaps, int n,
                                double dot_ms, double dah_ms,
                                double char_gap_ms, double lead_gap_ms,
                                char *out_buf, size_t out_cap) {
  if (n <= 0 || out_cap == 0) {
    if (out_cap > 0)
      out_buf[0] = '\0';
    return 1e9;
  }
  char cands[1][64];
  double costs[1];
  int nc = viterbi_segment_nbest(durs, gaps, n, dot_ms, dah_ms, char_gap_ms,
                                 lead_gap_ms, cands, costs, 1);
  if (nc <= 0) {
    out_buf[0] = '\0';
    return 1e9;
  }
  snprintf(out_buf, out_cap, "%s", cands[0]);
  return costs[0];
}
