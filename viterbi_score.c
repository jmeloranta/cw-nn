#include "nn_morse.h"
#include "viterbi_internal.h"
#include <ctype.h>

static double cw_char_prior_cost(char ch) {
  switch (ch) {
  case 'E':
  case 'T':
  case 'A':
  case 'N':
  case 'I':
  case 'S':
  case 'R':
  case 'D':
  case 'C':
  case 'K':
  case 'M':
  case 'O':
  case 'W':
  case 'U':
  case 'L':
  case 'P':
  case 'G':
  case 'B':
  case 'Y':
    return 0.18;
  case 'H':
  case 'V':
  case 'F':
  case 'J':
  case 'X':
  case 'Z':
  case 'Q':
    return 0.34;
  default:
    if (isdigit((unsigned char)ch))
      return 0.22;
    return 0.32;
  }
}

double score_viterbi_char_at(const double *durs, const double *gaps, int start,
                             int nn_start, int len, double dot_ms,
                             double dah_ms, double char_gap_ms,
                             int callsign_state, int has_slash, int prefix_len,
                             int suffix_len, int after_punct, int post_rst,
                             char *out_ch) {
  if (len < 1 || len > 6)
    return 1e9;
  if (dot_ms < 1.0)
    dot_ms = 60.0;
  if (dah_ms < dot_ms * 2.2)
    dah_ms = dot_ms * 3.0;

  double dah_u = dah_ms / dot_ms;
  double base_thresh_u = (1.0 + dah_u) * 0.48;
  double sigma_dah_u = dah_u * 0.24;
  double char_gap_u =
      (char_gap_ms > dot_ms * 2.5) ? (char_gap_ms / dot_ms) : 3.0;
  double free_gap_u =
      1.65 + ((char_gap_u > 3.0) ? ((char_gap_u - 3.0) * 0.35) : 0.0);

  char pat[8];
  double elem_cost = 0.0;
  double max_intra_gap = (char_gap_ms * 0.85 > dot_ms * 2.55)
                             ? (char_gap_ms * 0.85)
                             : (dot_ms * 2.55);

  for (int k = 0; k < len; k++) {
    double u = durs[start + k] / dot_ms;
    double thresh_u =
        (len == 6 && k == 5 && callsign_state == 1 && prefix_len >= 3)
            ? (base_thresh_u + 0.48)
            : base_thresh_u;

    if (u < thresh_u) {
      pat[k] = '.';
      double diff = (u - 1.0) / 0.38;
      elem_cost += 0.5 * diff * diff + nn_morse_viterbi_mark_cost(nn_start + k, 0);
    } else {
      pat[k] = '-';
      double sig_u =
          (u > dah_u && u <= dah_u * 1.75)
              ? ((nn_start == 0 && k == 0) ? (dah_u * 0.45) : (dah_u * 0.38))
              : sigma_dah_u;
      double diff = (u - dah_u) / sig_u;
      elem_cost += 0.5 * diff * diff + nn_morse_viterbi_mark_cost(nn_start + k, 1);
    }

    if (k > 0) {
      double g = gaps[start + k];
      if (g > max_intra_gap)
        return 1e9;
      double g_u = g / dot_ms;
      if (g_u > free_gap_u) {
        double g_pen = (g_u - (free_gap_u - 0.30)) / 0.55;
        elem_cost += 0.5 * g_pen * g_pen;
      }
    }
  }
  pat[len] = '\0';
  char ch = decode_symbol(pat);
  if (ch == '\0')
    return 1e9;

  double cost = elem_cost + cw_char_prior_cost(ch) +
                nn_morse_viterbi_char_cost(nn_start + len - 1, ch);
  if (ch == '+' || ch == '@')
    cost += (ch == '+' && nn_start == 0) ? 6.85 : 3.65;
  else if (ch == '=' || ch == ',')
    cost += 2.35;
  if (after_punct && isalnum((unsigned char)ch))
    cost += 1.85;

  if (len == 6 && ch == '?') {
    cost -= (callsign_state == 1 && prefix_len >= 3) ? 1.35 : 0.65;
  }
  if (len == 5 && ch == '/') {
    if (!has_slash &&
        ((callsign_state == 3 && suffix_len >= 2) ||
         (callsign_state == 1 && prefix_len >= 2 && prefix_len <= 3))) {
      cost += 0.85;
    } else {
      cost += 2.60;
    }
  }

  if (nn_start == 0 && len == 3 && ch == 'K') {
    cost -= 0.35;
  }

  if (post_rst) {
    if (callsign_state == 1 && isdigit((unsigned char)ch)) {
      cost += 1.65;
    } else if (callsign_state == 1 && isalpha((unsigned char)ch) &&
               prefix_len >= 3) {
      cost += 1.35;
    } else if (callsign_state == 0 && isalpha((unsigned char)ch)) {
      cost -= 0.25;
    }
    *out_ch = ch;
    return cost;
  }

  if (callsign_state == 0) {
    if (len == 5 &&
        (ch == '9' || ch == '8' || ch == '7' || ch == '5' || ch == '0'))
      cost -= 0.65;
    if (start == 0 && (ch == 'C' || ch == 'K' || ch == 'W' || ch == 'N' ||
                       ch == 'A' || ch == 'D' || ch == 'G')) {
      cost -= 0.35;
    }
  } else if (callsign_state == 1) {
    if (len == 1 && ch == 'E' && prefix_len >= 3)
      cost += 0.55;
    if (isdigit((unsigned char)ch)) {
      if (prefix_len >= 1 && prefix_len <= 2)
        cost -= 0.45;
      else if (prefix_len >= 3)
        cost += 0.90;
    }
  } else if (callsign_state == 2) {
    if (isdigit((unsigned char)ch))
      cost += 1.15;
    else if (isalpha((unsigned char)ch))
      cost -= 0.30;
  } else if (callsign_state == 3 && !has_slash) {
    if (isdigit((unsigned char)ch))
      cost += 1.85;
    else if (isalpha((unsigned char)ch) && suffix_len >= 3)
      cost += 0.95;
    else if (suffix_len >= 2 && len == 1 && (ch == 'E' || ch == 'T'))
      cost += 1.25;
    else if (ch == 'X' || ch == 'Y' || ch == 'Z' || ch == 'Q')
      cost -= 0.22;
  }

  *out_ch = ch;
  return cost;
}

double score_viterbi_char(const double *durs, const double *gaps, int start,
                          int len, double dot_ms, double dah_ms,
                          double char_gap_ms, int callsign_state, int has_slash,
                          int prefix_len, int suffix_len, int after_punct,
                          int post_rst, char *out_ch) {
  return score_viterbi_char_at(durs, gaps, start, start, len, dot_ms, dah_ms,
                               char_gap_ms, callsign_state, has_slash,
                               prefix_len, suffix_len, after_punct, post_rst,
                               out_ch);
}

void advance_callsign_state(char ch, int cur_cs, int cur_slash, int cur_pre,
                            int cur_suf, int *next_cs, int *next_slash,
                            int *next_pre, int *next_suf, int *next_punct) {
  *next_cs = cur_cs;
  *next_slash = cur_slash;
  *next_pre = cur_pre;
  *next_suf = cur_suf;
  *next_punct = (ch == '?' || ch == '.' || ch == ',');

  if (ch == '/') {
    *next_slash = 1;
    *next_cs = 0;
    *next_pre = 0;
    *next_suf = 0;
  } else {
    if (cur_cs == 0 && isalpha((unsigned char)ch)) {
      *next_cs = 1;
      *next_pre = 1;
    } else if (cur_cs == 1 && isalpha((unsigned char)ch)) {
      *next_pre = cur_pre + 1;
    } else if (cur_cs == 1 && isdigit((unsigned char)ch)) {
      *next_cs = 2;
    } else if (cur_cs == 2 && isalpha((unsigned char)ch)) {
      *next_cs = 3;
      *next_suf = 1;
    } else if (cur_cs == 3 && isalpha((unsigned char)ch)) {
      *next_suf = cur_suf + 1;
    }
  }
}
