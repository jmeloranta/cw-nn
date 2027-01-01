#include <pthread.h>
#include "calldb.h"
#include "mon_out.h"
#include "morse_emit_internal.h"
#include "nn_rerank.h"
#include "nn_wpm.h"
#include "speed_lock_internal.h"
#include "viterbi_grid.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int is_sidelobe_dit_chatter(const char *w);
static int calldb_match_or_base(const char *call);

static int has_bad_qmark(const char *w) {
  return strchr(w, '?') && strcmp(w, "QRZ?") != 0;
}

static int has_qrm_chatter(const double *durs, int count) {
  int tiny = 0;
  for (int i = 0; i < count; i++)
    if (durs[i] < 24.0)
      tiny++;
  return (tiny * 4 > count);
}

static int estimate_bimodal_dot_speed(const DecoderState *state,
                                      StationTracker *st, const double *durs,
                                      const double *gaps, int count) {
  if (count >= 6) {
    durs++;
    gaps++;
    count--;
  }
  if (count < 4)
    return 0;
  double dah_est = 0.0;
  double best = find_bimodal_timing(durs, count, 24.0, 165.0, -1.0, &dah_est);
  if (best > 0.0) {
    st->est_dot_ms = best;
    st->est_dah_ms = dah_est;
    st->est_char_gap_ms = best * 3.0;
    return 1;
  }
  double nn_dot = 0.0, nn_dah = 0.0;
  if (st->verified && state->use_nn_wpm && count >= 5 && !st->qrm_collision &&
      st->est_dot_ms < 68.0 && !has_qrm_chatter(durs, count) &&
      nn_wpm_estimate(durs, gaps, count, &nn_dot, &nn_dah)) {
    st->est_dot_ms = nn_dot;
    st->est_dah_ms = nn_dah;
    st->est_char_gap_ms = nn_dot * 3.0;
    return 0;
  }
  double sorted[32];
  int n = 0;
  for (int i = 0; i < count && n < 32; i++)
    if (durs[i] >= 20.0)
      sorted[n++] = durs[i];
  if (n >= 4) {
    qsort(sorted, n, sizeof(double), compare_doubles);
    double q25 = sorted[n / 4];
    if (q25 >= 24.0 && q25 <= 165.0) {
      st->est_dot_ms = q25;
      st->est_dah_ms = q25 * 3.0;
      st->est_char_gap_ms = q25 * 3.0;
    }
  }
  return 0;
}

static void estimate_early_char_gap(StationTracker *st) {
  double cgaps[32];
  int ccount = 0;
  double min_cg = st->est_dot_ms * 2.2;
  double max_cg = st->est_dot_ms * ((st->est_dot_ms >= 42.0) ? 6.2 : 5.4);
  for (int i = 1; i < st->early_buf_len; i++) {
    double g = st->early_elem_gaps[i];
    if (g >= min_cg && g <= max_cg) {
      cgaps[ccount++] = g;
      if (st->gap_hist_count < ELEM_HIST_LEN) {
        st->gap_hist[st->gap_hist_idx] = g;
        st->gap_hist_idx = (st->gap_hist_idx + 1) % ELEM_HIST_LEN;
        st->gap_hist_count++;
      }
    }
  }
  if (ccount >= 1) {
    qsort(cgaps, ccount, sizeof(double), compare_doubles);
    double med = cgaps[ccount / 2];
    double cap = st->est_dot_ms * ((st->est_dot_ms >= 42.0) ? 6.40 : 3.5);
    if (med > cap)
      med = cap;
    if (med > st->est_char_gap_ms)
      st->est_char_gap_ms = med;
  }
}

static double score_early_dot_hypothesis(const StationTracker *st,
                                         double cand_dot, int *out_known_hits) {
  *out_known_hits = 0;
  if (cand_dot < 24.0 || cand_dot > 165.0)
    return 1e9;
  double cand_dah = cand_dot * 3.0;
  double cand_cgap = (st->est_char_gap_ms > cand_dot * 3.4)
                         ? st->est_char_gap_ms
                         : (cand_dot * 3.0);
  double mult = (cand_cgap > cand_dot * 3.4) ? 1.34 : 1.22;
  double wgap = (cand_cgap * mult > cand_dot * 3.25) ? (cand_cgap * mult)
                                                     : (cand_dot * 3.25);

  double wd[32], wg[32];
  int wl = 0;
  double lead = st->early_elem_gaps[0];
  double total_cost = 0.0;
  int words = 0;

  for (int i = 0; i <= st->early_buf_len; i++) {
    int flush = (i == st->early_buf_len) ||
                (i > 0 && st->early_elem_gaps[i] >= wgap && wl > 0);
    if (flush && wl > 0) {
      char w[64];
      double c = viterbi_segment_elements(wd, wg, wl, cand_dot, cand_dah,
                                          cand_cgap, lead, w, sizeof(w));
      total_cost += c;
      words++;
      if (w[0] != '\0' && !has_bad_qmark(w) &&
          (is_valid_cw_abbrev(w) ||
           (has_callsign_shape(w) && calldb_exists(w)))) {
        (*out_known_hits)++;
      }
      wl = 0;
      if (i < st->early_buf_len)
        lead = st->early_elem_gaps[i];
    }
    if (i < st->early_buf_len && wl < 32) {
      wd[wl] = st->early_elem_durs[i];
      wg[wl] = st->early_elem_gaps[i];
      wl++;
    }
  }
  return (words > 0) ? (total_cost / (double)words) : 1e9;
}

static void pool_insert_cand(char cands[][64], double *costs, double *dots,
                             double *dahs, int *count, int max_cands,
                             const char *str, double cost, double dot,
                             double dah) {
  if (!str || str[0] == '\0' || max_cands <= 0)
    return;
  for (int i = 0; i < *count; i++) {
    if (strcmp(cands[i], str) == 0) {
      if (cost < costs[i]) {
        costs[i] = cost;
        if (dots) dots[i] = dot;
        if (dahs) dahs[i] = dah;
      }
      return;
    }
  }
  if (*count < max_cands) {
    snprintf(cands[*count], 64, "%s", str);
    costs[*count] = cost;
    if (dots) dots[*count] = dot;
    if (dahs) dahs[*count] = dah;
    (*count)++;
  } else {
    int worst = 0;
    for (int i = 1; i < *count; i++)
      if (costs[i] > costs[worst]) worst = i;
    if (cost < costs[worst]) {
      snprintf(cands[worst], 64, "%s", str);
      costs[worst] = cost;
      if (dots) dots[worst] = dot;
      if (dahs) dahs[worst] = dah;
    }
  }
}

int decode_nbest_with_speed_hypotheses(const double *durs, const double *gaps,
                                       int n, double base_dot, double base_dah,
                                       double base_cgap, double lead_gap,
                                       char out_cands[][64], double *out_costs,
                                       double *out_dots, double *out_dahs,
                                       int max_cands) {
  int count = 0;
  char raw_cands[4][64];
  double raw_costs[4];
  int nc = viterbi_segment_nbest(durs, gaps, n, base_dot, base_dah, base_cgap,
                                 lead_gap, raw_cands, raw_costs, 4);
  for (int k = 0; k < nc; k++)
    pool_insert_cand(out_cands, out_costs, out_dots, out_dahs, &count,
                     max_cands, raw_cands[k], raw_costs[k], base_dot, base_dah);
  if (n >= 3) {
    double ratio = (base_dot > 1.0) ? (base_dah / base_dot) : 3.0;
    double cand_dots[7] = {base_dot * 0.84, base_dot * 1.18,
                           (base_dot >= 44.0) ? (base_dot * 0.62) : 0.0,
                           base_dot * 1.70, 0.0, 0.0, 0.0};
    double cand_dahs[7] = {base_dah * 0.84, base_dah * 1.18, base_dah * 0.62,
                           base_dah * 1.70, 0.0, 0.0, 0.0};
    double cand_bias[7] = {0.35, 0.35, 0.48, 0.48, 0.38, 0.30, 0.18};
    int num_cands = 4;
    double min_d = 1e9, max_d = 0.0;
    for (int i = 0; i < n; i++) {
      if (durs[i] >= 22.0 && durs[i] < min_d) min_d = durs[i];
      if (durs[i] > max_d) max_d = durs[i];
    }
    if (min_d >= 24.0 && min_d < base_dot * 0.78) {
      cand_dots[num_cands] = min_d;
      cand_dahs[num_cands++] = min_d * ratio;
    }
    if (min_d >= 24.0 && min_d <= 85.0 && max_d / min_d >= 3.35) {
      cand_dots[num_cands] = min_d;
      cand_dahs[num_cands++] = (max_d < min_d * 4.25) ? max_d : (min_d * 4.00);
    }
    if (ratio > 3.25 || (min_d >= 24.0 && max_d / min_d >= 3.45)) {
      double bug_dot = (min_d >= 24.0 && min_d < base_dot * 1.05) ? min_d : base_dot;
      cand_dots[num_cands] = bug_dot;
      cand_dahs[num_cands++] = bug_dot * 4.05;
    }
    for (int h = 0; h < num_cands; h++) {
      double d = cand_dots[h], a = cand_dahs[h];
      if (d < 24.0 || d > 125.0) continue;
      if (a < d * 2.2) a = d * ratio;
      double cg = (base_dot > 1.0 && base_cgap > base_dot * 3.1)
                      ? (base_cgap * (d / base_dot)) : (d * 3.0);
      int nh = viterbi_segment_nbest(durs, gaps, n, d, a, cg, lead_gap,
                                     raw_cands, raw_costs, 3);
      for (int k = 0; k < nh; k++)
        pool_insert_cand(out_cands, out_costs, out_dots, out_dahs, &count,
                         max_cands, raw_cands[k], raw_costs[k] + cand_bias[h], d, a);
    }
  }
  for (int i = 0; i + 1 < count; i++) {
    for (int j = i + 1; j < count; j++) {
      if (out_costs[j] < out_costs[i]) {
        char tc[64];
        snprintf(tc, sizeof(tc), "%s", out_cands[i]);
        snprintf(out_cands[i], 64, "%s", out_cands[j]);
        snprintf(out_cands[j], 64, "%s", tc);
        double tv = out_costs[i]; out_costs[i] = out_costs[j]; out_costs[j] = tv;
        if (out_dots) { tv = out_dots[i]; out_dots[i] = out_dots[j]; out_dots[j] = tv; }
        if (out_dahs) { tv = out_dahs[i]; out_dahs[i] = out_dahs[j]; out_dahs[j] = tv; }
      }
    }
  }
  return count;
}

void redecode_early_characters(DecoderState *state, StationTracker *st) {
  if (!st || st->early_redecoded || st->early_buf_len < 6)
    return;
  int firm = estimate_bimodal_dot_speed(state, st, st->early_elem_durs,
                                        st->early_elem_gaps, st->early_buf_len);
  estimate_early_char_gap(st);
  if (!firm) {
    double base_dot = st->est_dot_ms;
    double cands[3] = {base_dot, base_dot * 0.72, base_dot * 1.38};
    int best_hits = -1;
    double best_cost = 1e9;
    double best_dot = base_dot;
    for (int k = 0; k < 3; k++) {
      int hits = 0;
      double cost = score_early_dot_hypothesis(st, cands[k], &hits);
      if (hits > best_hits ||
          (hits == best_hits && hits > 0 && cost + 0.15 < best_cost)) {
        best_hits = hits;
        best_cost = cost;
        best_dot = cands[k];
      }
    }
    if (best_hits > 0 && fabs(best_dot - base_dot) > 1.0) {
      st->est_dot_ms = best_dot;
      st->est_dah_ms = best_dot * 3.0;
      st->est_char_gap_ms = best_dot * 3.0;
      firm = 1;
    }
  }
  st->locked_dot_ms =
      (firm || !state->use_nn_wpm || !st->verified) ? st->est_dot_ms : 0.0;
  if (!st->verified) {
    st->text_len = 0;
    st->rolling_text[0] = '\0';
    st->log_idx = 0;
    st->log_buf[0] = '\0';
    st->valid_elements = 0;
  }
  double word_durs[32], word_gaps[32];
  int wlen = 0, wstart = 0;
  double lead_gap = st->early_elem_gaps[0];
  double mult = (st->est_char_gap_ms > st->est_dot_ms * 3.4) ? 1.34 : 1.22;
  double word_gap_thresh = (st->est_char_gap_ms * mult > st->est_dot_ms * 3.25)
                               ? (st->est_char_gap_ms * mult)
                               : (st->est_dot_ms * 3.25);
  int heavy_bug_early =
      (st->est_dot_ms > 1.0 && st->est_dah_ms > st->est_dot_ms * 3.55);
  int use_nn =
      (state->use_nn_decoder && nn_morse_weights_loaded() && !heavy_bug_early);
  nn_morse_bind_viterbi(use_nn ? &st->nn : NULL);
  for (int i = 0; i < st->early_buf_len; i++) {
    if (i > 0 && st->early_elem_gaps[i] >= word_gap_thresh && wlen > 0) {
      char decoded_word[64];
      double local_dah = st->est_dah_ms, local_dot = st->est_dot_ms;
      if (wlen >= 6)
        local_dot = find_bimodal_timing(
            word_durs + 1, wlen - 1, st->est_dot_ms * 0.72,
            st->est_dot_ms * 1.32, st->est_dot_ms, &local_dah);
      double local_cgap = (st->est_char_gap_ms > local_dot * 3.4)
                              ? st->est_char_gap_ms
                              : (local_dot * 3.0);
      double win_dot = local_dot, win_dah = local_dah;
      decode_with_speed_hypotheses(
          word_durs, word_gaps, wlen, local_dot, local_dah, local_cgap,
          lead_gap, decoded_word, sizeof(decoded_word), &win_dot, &win_dah);
      if (wlen >= 4) {
        st->est_dot_ms = 0.72 * st->est_dot_ms + 0.28 * win_dot;
        st->est_dah_ms = 0.72 * st->est_dah_ms + 0.28 * win_dah;
      }
      if (wlen >= 2 && !has_bad_qmark(decoded_word))
        emit_word_and_space(state, st, decoded_word, 1);
      wlen = 0;
      wstart = i;
      lead_gap = st->early_elem_gaps[i];
      nn_morse_bind_viterbi(NULL);
    }
    if (wlen < 32) {
      word_durs[wlen] = st->early_elem_durs[i];
      word_gaps[wlen] = st->early_elem_gaps[i];
      wlen++;
    }
  }
  nn_morse_bind_viterbi(NULL);
  int early_ctc_verified = 0;
  if (state->use_nn_decoder && nn_morse_ctc_weights_loaded() &&
      st->nn.ctc_len >= 24) {
    char early_ctc[64] = {0}, fast_ctc[64] = {0};
    float early_conf = 0.0f, fast_conf = 0.0f;
    double fast_dot = (st->est_dot_ms >= 35.0) ? (st->est_dot_ms * 0.72) : 0.0;
    int clen = nn_morse_ctc_decode_dual(
        &st->nn, st->est_dot_ms, fast_dot, early_ctc, sizeof(early_ctc),
        &early_conf, fast_ctc, sizeof(fast_ctc), &fast_conf);
    int flen = (int)strlen(fast_ctc);
    if (flen >= 4 && fast_conf > early_conf + 0.04f) {
      snprintf(early_ctc, sizeof(early_ctc), "%s", fast_ctc);
      early_conf = fast_conf;
      clen = flen;
    }
    if (clen >= 4 && early_conf >= 0.70f && !has_bad_qmark(early_ctc) &&
        !is_sidelobe_dit_chatter(early_ctc)) {
      int has_scp_call = 0;
      char scan[64];
      snprintf(scan, sizeof(scan), "%s", early_ctc);
      char *sp = NULL, *tk = strtok_r(scan, " ", &sp);
      while (tk) {
        if (calldb_match_or_base(tk)) {
          has_scp_call = 1;
          break;
        }
        tk = strtok_r(NULL, " ", &sp);
      }
      if (has_scp_call) {
        st->text_len = 0;
        st->rolling_text[0] = '\0';
        st->log_idx = 0;
        st->log_buf[0] = '\0';
        st->last_callsign[0] = '\0';
        st->verified = 1;
        early_ctc_verified = 1;
        wlen = 0;
        wstart = st->early_buf_len;
        emit_word_and_space(state, st, early_ctc, 1);
      }
    }
  }
  if (heavy_bug_early && !st->verified && !early_ctc_verified) {
    st->text_len = 0;
    st->rolling_text[0] = '\0';
    st->log_idx = 0;
    st->log_buf[0] = '\0';
  }
  if (wlen == 0 && !heavy_bug_early) {
    nn_morse_ctc_reset(&st->nn);
  } else if (wstart > 0) {
    double hop_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE;
    int est_hops =
        (int)llround((double)wlen * (st->est_dot_ms / hop_ms) * 3.0) + 20;
    if (est_hops < 32)
      est_hops = 32;
    if (st->nn.ctc_len > est_hops) {
      memmove(st->nn.ctc_frames[0],
              st->nn.ctc_frames[st->nn.ctc_len - est_hops],
              (size_t)est_hops * sizeof(float) * NN_CTC_FEAT_DIM);
      st->nn.ctc_len = est_hops;
    }
  }
  st->viterbi_len = 0;
  for (int i = 0; i < wlen && i < 32; i++) {
    st->viterbi_durs[i] = word_durs[i];
    st->viterbi_gaps[i] = word_gaps[i];
    st->viterbi_len++;
    if (wstart > 0 && (wstart + i) < 32) {
      memcpy(st->nn.elem_mark_logp[i], st->nn.elem_mark_logp[wstart + i],
             sizeof(st->nn.elem_mark_logp[0]));
      memcpy(st->nn.elem_gap_logp[i], st->nn.elem_gap_logp[wstart + i],
             sizeof(st->nn.elem_gap_logp[0]));
      memcpy(st->nn.elem_logp[i], st->nn.elem_logp[wstart + i],
             sizeof(st->nn.elem_logp[0]));
      st->nn.elem_wgap_prob[i] = st->nn.elem_wgap_prob[wstart + i];
      st->nn.elem_valid[i] = st->nn.elem_valid[wstart + i];
      st->nn.gap_valid[i] = st->nn.gap_valid[wstart + i];
      st->nn.char_valid[i] = st->nn.char_valid[wstart + i];
    } else if (wstart > 0) {
      st->nn.elem_valid[i] = 0;
      st->nn.gap_valid[i] = 0;
      st->nn.char_valid[i] = 0;
    }
  }
  for (int i = wlen; i < 32; i++) {
    st->nn.elem_valid[i] = 0;
    st->nn.gap_valid[i] = 0;
    st->nn.char_valid[i] = 0;
  }
  st->viterbi_lead_gap_ms = lead_gap;
  st->early_redecoded = 1;
}

static int is_sidelobe_dit_chatter(const char *w) {
  size_t len = strlen(w), dits = 0;
  if (len < 7 || strchr(w, ' ') != NULL)
    return 0;
  for (size_t i = 0; i < len; i++)
    if (w[i] == 'E' || w[i] == 'I' || w[i] == 'S' || w[i] == 'H')
      dits++;
  return (dits * 10 >= len * 9);
}

static int try_split_two_word_viterbi(const StationTracker *st, double win_dot,
                                      double win_dah, double word_cgap,
                                      char *out_pair, size_t out_cap) {
  if (!st->verified || st->viterbi_len < 10 || st->viterbi_len > 56)
    return 0;

  int best_k = -1;
  double best_gap = win_dot * 3.35;
  for (int k = 4; k <= st->viterbi_len - 4; k++) {
    if (st->viterbi_gaps[k] > best_gap) {
      best_gap = st->viterbi_gaps[k];
      best_k = k;
    }
  }
  if (best_k < 4)
    return 0;
  char w1[64] = {0}, w2[64] = {0};
  double d1 = win_dot, dah1 = win_dah;
  if (best_k >= 6) {
    double c_dah = win_dah;
    double c_dot = find_bimodal_timing(st->viterbi_durs, best_k, 24.0, 165.0,
                                       -1.0, &c_dah);
    if (c_dot > 0.0) {
      d1 = c_dot;
      dah1 = c_dah;
    }
  }
  double cg1 = (word_cgap > d1 * 3.4) ? word_cgap : (d1 * 3.0);
  viterbi_segment_elements(st->viterbi_durs, st->viterbi_gaps, best_k, d1, dah1,
                           cg1, st->viterbi_lead_gap_ms, w1, sizeof(w1));
  int rem = st->viterbi_len - best_k;
  double d2 = d1, dah2 = dah1;
  if (rem >= 5) {
    double c_dah = dah1;
    double c_dot = find_bimodal_timing(st->viterbi_durs + best_k, rem, 24.0,
                                       165.0, -1.0, &c_dah);
    if (c_dot > 0.0) {
      d2 = c_dot;
      dah2 = c_dah;
    }
  }
  double cg2 = (word_cgap > d2 * 3.4) ? word_cgap : (d2 * 3.0);
  viterbi_segment_elements(st->viterbi_durs + best_k, st->viterbi_gaps + best_k,
                           rem, d2, dah2, cg2, st->viterbi_gaps[best_k], w2,
                           sizeof(w2));

  if (w1[0] == '\0' || w2[0] == '\0' || has_bad_qmark(w1) ||
      has_bad_qmark(w2) || is_sidelobe_dit_chatter(w1) ||
      is_sidelobe_dit_chatter(w2))
    return 0;

  int k1 = is_known_token(w1);
  int k2 = is_known_token(w2);
  if (!k2 && rem >= 10) {
    int sub_k = -1;
    double sub_gap = d2 * 3.35;
    for (int k = 4; k <= rem - 4; k++) {
      if (st->viterbi_gaps[best_k + k] > sub_gap) {
        sub_gap = st->viterbi_gaps[best_k + k];
        sub_k = k;
      }
    }
    if (sub_k >= 4) {
      char w2a[24] = {0}, w2b[24] = {0};
      viterbi_segment_elements(st->viterbi_durs + best_k,
                               st->viterbi_gaps + best_k, sub_k, d2, dah2, cg2,
                               st->viterbi_gaps[best_k], w2a, sizeof(w2a));
      viterbi_segment_elements(st->viterbi_durs + best_k + sub_k,
                               st->viterbi_gaps + best_k + sub_k, rem - sub_k,
                               d2, dah2, cg2, st->viterbi_gaps[best_k + sub_k],
                               w2b, sizeof(w2b));
      if (w2a[0] != '\0' && w2b[0] != '\0' && !has_bad_qmark(w2a) &&
          !has_bad_qmark(w2b) && (is_known_token(w2a) || is_known_token(w2b))) {
        snprintf(out_pair, out_cap, "%.20s %.20s %.20s", w1, w2a, w2b);
        return 1;
      }
    }
  }
  if (!k1 && !k2)
    return 0;

  snprintf(out_pair, out_cap, "%.30s %.30s", w1, w2);
  return 1;
}

static void extract_last_log_token(const StationTracker *st, char *out,
                                   size_t cap) {
  out[0] = '\0';
  if (!st || cap < 2 || st->log_idx < 3 || st->log_buf[st->log_idx - 1] != ' ')
    return;
  int end = st->log_idx - 1;
  int start = end;
  while (start > 0 && st->log_buf[start - 1] != ' ')
    start--;
  int len = end - start;
  if (len >= 2 && len < 16 && (size_t)len < cap) {
    memcpy(out, st->log_buf + start, (size_t)len);
    out[len] = '\0';
  }
}

static int calldb_match_or_base(const char *call) {
  if (calldb_count() <= 0 || !has_callsign_shape(call))
    return 0;
  if (calldb_exists(call))
    return 1;
  const char *slash = strchr(call, '/');
  if (!slash)
    return 0;
  int blen = (int)(slash - call);
  if (blen < 3 || blen >= 16)
    return 0;
  char base[16];
  memcpy(base, call, (size_t)blen);
  base[blen] = '\0';
  return calldb_exists(base);
}

static int ctc_dump_char_id(char c) {
  if (c == ' ')
    return NN_CTC_SPACE_ID;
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
static void dump_verified_ctc_record(DecoderState *state,
                                     const StationTracker *st,
                                     const char *final_word,
                                     const char *vit_word, const char *ctc_word,
                                     float ctc_conf, double dot_ms) {
  if (!state || !state->ctc_dump_file || !st || !st->verified ||
      st->nn.ctc_len < 28 || !final_word || final_word[0] == '\0')
    return;
  int wlen = (int)strlen(final_word);
  if (wlen < 3 || wlen > 24 || has_bad_qmark(final_word) ||
      is_sidelobe_dit_chatter(final_word))
    return;

  int vit_agrees = (vit_word && strcmp(final_word, vit_word) == 0);
  int ctc_agrees = (ctc_word && strcmp(final_word, ctc_word) == 0);
  int trusted =
      (vit_agrees && ctc_agrees && ctc_conf >= 0.84f) ||
      (ctc_agrees && ctc_conf >= 0.90f &&
       (is_known_token(final_word) || is_valid_cw_abbrev(final_word)));
  if (!trusted)
    return;

  int cap_stride = (st->nn.ctc_stride > 0) ? st->nn.ctc_stride : 1;
  int desired_stride = (dot_ms > 10.0)
                           ? (int)llround(dot_ms / NN_CFG_CTC_STRIDE_DIVISOR)
                           : cap_stride;
  if (desired_stride < 1)
    desired_stride = 1;
  if (desired_stride > NN_CFG_CTC_MAX_STRIDE)
    desired_stride = NN_CFG_CTC_MAX_STRIDE;
  int decimate = (desired_stride + cap_stride / 2) / cap_stride;
  if (decimate < 1)
    decimate = 1;

  struct {
    int32_t n_frames;
    int32_t label_len;
    int32_t is_qrm;
    int32_t is_hard;
    float snr_db;
    int32_t labels[24];
    float frames[256][NN_CTC_FEAT_DIM];
  } rec;
  memset(&rec, 0, sizeof(rec));
  rec.is_qrm = st->qrm_collision ? 1 : 0;
  rec.is_hard =
      ((st->est_dot_ms > 1.0 && st->est_dah_ms > st->est_dot_ms * 3.45) ||
       st->est_dot_ms >= 85.0)
          ? 1
          : 0;
  double contrast =
      (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
  rec.snr_db = (float)(20.0 * log10((contrast > 1.0) ? contrast : 1.0));

  for (int i = 0; i < wlen && rec.label_len < 24; i++) {
    int id = ctc_dump_char_id(final_word[i]);
    if (id < 0)
      return;
    rec.labels[rec.label_len++] = id;
  }

  int max_raw = 256 * decimate;
  int start_i = (st->nn.ctc_len > max_raw) ? (st->nn.ctc_len - max_raw) : 0;
  for (int i = start_i; i < st->nn.ctc_len && rec.n_frames < 256;
       i += decimate) {
    int end_j = (i + decimate < st->nn.ctc_len) ? (i + decimate) : st->nn.ctc_len;
    float inv_cnt = 1.0f / (float)(end_j - i);
    float *dst = rec.frames[rec.n_frames++];
    memset(dst, 0, sizeof(float) * NN_CTC_FEAT_DIM);
    for (int j = i; j < end_j; j++)
      for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
        dst[c] += st->nn.ctc_frames[j][c];
    for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
      dst[c] *= inv_cnt;
  }
  if (rec.n_frames > 0 && dot_ms > 10.0) {
    double hop_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE;
    float tpd = (float)(dot_ms / hop_ms);
    float f11 = (logf(tpd) - 2.1f) * 0.8f;
    if (f11 < -1.2f)
      f11 = -1.2f;
    if (f11 > 1.5f)
      f11 = 1.5f;
    for (int t = 0; t < rec.n_frames; t++)
      rec.frames[t][11] = f11;
  }
  if (rec.label_len <= 0 || rec.n_frames < 4 * rec.label_len + 2)
    return;

  ma_mutex_lock(&state->ctc_dump_mutex);
  if (fwrite(&rec, sizeof(rec), 1, state->ctc_dump_file) == 1)
    state->ctc_dump_count++;
  ma_mutex_unlock(&state->ctc_dump_mutex);
}
static void append_shadow_viterbi_word(DecoderState *state, StationTracker *st,
                                       const char *vit_word, int add_space) {
  if (!state || !state->hybrid_spots || !st || !vit_word ||
      vit_word[0] == '\0' || has_bad_qmark(vit_word) ||
      is_sidelobe_dit_chatter(vit_word))
    return;
  char corrected[64];
  correct_callsign_with_db(st, vit_word, corrected, sizeof(corrected));
  size_t add_len = strlen(corrected) + (add_space ? 1 : 0);
  if (add_len == 0 || add_len >= TEXT_VIEW_LEN)
    return;
  if (st->vit_log_len + (int)add_len > TEXT_VIEW_LEN) {
    int drop = (st->vit_log_len + (int)add_len) - TEXT_VIEW_LEN;
    if (drop >= st->vit_log_len) {
      st->vit_log_len = 0;
    } else {
      memmove(st->vit_log_buf, st->vit_log_buf + drop,
              (size_t)(st->vit_log_len - drop));
      st->vit_log_len -= drop;
    }
  }
  size_t clen = strlen(corrected);
  memcpy(st->vit_log_buf + st->vit_log_len, corrected, clen);
  st->vit_log_len += (int)clen;
  if (add_space && st->vit_log_len < TEXT_VIEW_LEN)
    st->vit_log_buf[st->vit_log_len++] = ' ';
  st->vit_log_buf[st->vit_log_len] = '\0';
  spotter_process_shadow_viterbi(state, st);
}

typedef struct {
  int track_id;
  int count;
  char words[6][32];
  float confs[6];
} CtcRepeatHist;

static CtcRepeatHist g_ctc_rep_hist[64];
static pthread_mutex_t g_ctc_rep_lock = PTHREAD_MUTEX_INITIALIZER;

static CtcRepeatHist *get_ctc_rep_hist(int track_id) {
  int empty = -1, oldest = 0;
  for (int i = 0; i < 64; i++) {
    if (g_ctc_rep_hist[i].track_id == track_id)
      return &g_ctc_rep_hist[i];
    if (g_ctc_rep_hist[i].track_id == 0 && empty < 0)
      empty = i;
    if (g_ctc_rep_hist[i].track_id < g_ctc_rep_hist[oldest].track_id)
      oldest = i;
  }
  int slot = (empty >= 0) ? empty : oldest;
  memset(&g_ctc_rep_hist[slot], 0, sizeof(g_ctc_rep_hist[slot]));
  g_ctc_rep_hist[slot].track_id = track_id;
  return &g_ctc_rep_hist[slot];
}

static int ctc_hamming_dist(const char *a, const char *b) {
  size_t la = strlen(a), lb = strlen(b);
  if (la != lb)
    return 99;
  int d = 0;
  for (size_t i = 0; i < la; i++)
    if (a[i] != b[i])
      d++;
  return d;
}

static void apply_ctc_repeat_consensus(int track_id, char *word, size_t cap,
                                       float *conf) {
  if (!word || word[0] == '\0' || !conf || *conf < 0.52f)
    return;
  char scan[64];
  snprintf(scan, sizeof(scan), "%s", word);
  char out[64] = {0};
  int changed = 0, first = 1;
  pthread_mutex_lock(&g_ctc_rep_lock);
  CtcRepeatHist *h = get_ctc_rep_hist(track_id);

  char *sp = NULL, *tk = strtok_r(scan, " ", &sp);
  while (tk) {
    char chosen[32];
    snprintf(chosen, sizeof(chosen), "%s", tk);
    size_t tlen = strlen(tk);
    if (tlen >= 4 && tlen < 20 && has_callsign_shape(tk) &&
        !is_valid_cw_abbrev(tk)) {
      int exact_hits = 0;
      float best_exact_conf = *conf;
      char best_cand[32] = {0};
      float best_cand_score = 0.0f;

      for (int i = 0; i < h->count; i++) {
        const char *prev = h->words[i];
        float pconf = h->confs[i];
        if (strcmp(prev, tk) == 0) {
          exact_hits++;
          if (pconf > best_exact_conf)
            best_exact_conf = pconf;
          continue;
        }
        size_t plen = strlen(prev);
        int dist = ctc_hamming_dist(prev, tk);
        int is_sub = (plen == tlen + 1 &&
                      (strncmp(prev, tk, tlen) == 0 ||
                       strcmp(prev + 1, tk) == 0));
        if (dist == 1 || is_sub) {
          int prev_in_db = calldb_match_or_base(prev);
          int cur_in_db = calldb_match_or_base(tk);
          int prev_reps = 0;
          for (int j = 0; j < h->count; j++)
            if (strcmp(h->words[j], prev) == 0)
              prev_reps++;
          if ((prev_in_db && !cur_in_db) || prev_reps >= 2 ||
              (pconf > *conf + 0.12f && !cur_in_db)) {
            float sc = pconf + (prev_in_db ? 0.35f : 0.0f) +
                       0.20f * (float)prev_reps;
            if (sc > best_cand_score) {
              best_cand_score = sc;
              snprintf(best_cand, sizeof(best_cand), "%s", prev);
            }
          }
        }
      }

      if (best_cand[0] != '\0' && *conf < 0.86f) {
        snprintf(chosen, sizeof(chosen), "%s", best_cand);
        if (*conf < 0.85f)
          *conf = 0.85f;
        changed = 1;
      } else if (exact_hits >= 1) {
        float boosted = best_exact_conf + 0.12f * (float)exact_hits;
        if (boosted > 0.94f)
          boosted = 0.94f;
        if (boosted > *conf) {
          *conf = boosted;
          changed = 1;
        }
      }

      if (h->count < 6) {
        snprintf(h->words[h->count], sizeof(h->words[0]), "%s", chosen);
        h->confs[h->count] = *conf;
        h->count++;
      } else {
        memmove(h->words[0], h->words[1], 5 * sizeof(h->words[0]));
        memmove(h->confs, h->confs + 1, 5 * sizeof(float));
        snprintf(h->words[5], sizeof(h->words[0]), "%s", chosen);
        h->confs[5] = *conf;
      }
    }
    size_t cur_len = strlen(out);
    snprintf(out + cur_len, sizeof(out) - cur_len, "%s%s", first ? "" : " ",
             chosen);
    first = 0;
    tk = strtok_r(NULL, " ", &sp);
  }
  pthread_mutex_unlock(&g_ctc_rep_lock);
  if (changed && out[0] != '\0')
    snprintf(word, cap, "%s", out);
}

void flush_viterbi_window(DecoderState *state, StationTracker *st,
                          int add_word_space) {
  if (st->viterbi_len <= 0) {
    nn_morse_ctc_reset(&st->nn);
    if (add_word_space && st->verified) {
      append_char_display(st, ' ');
      append_char_log(st, ' ');
    }
    return;
  }
  if (st->viterbi_len >= 8) {
    int bad_gaps = 0;
    for (int k = 1; k < st->viterbi_len; k++)
      if (st->viterbi_gaps[k] < st->est_dot_ms * 0.45)
        bad_gaps++;
    if (bad_gaps * 2 > (st->viterbi_len - 1)) {
      st->viterbi_len = 0;
      nn_morse_ctc_reset(&st->nn);
      return;
    }
  }
  int is_turnover = (st->verified && !st->qrm_collision &&
                     st->viterbi_lead_gap_ms >= 350.0 && st->viterbi_len >= 4);
  int is_word_burst =
      (st->verified && !st->qrm_collision && st->est_dot_ms >= 44.0 &&
       st->viterbi_lead_gap_ms >= st->est_dot_ms * 4.5 && st->viterbi_len >= 4);
  int soft_lock =
      (state->use_nn_wpm && st->locked_dot_ms <= 1.0 && st->est_dot_ms < 68.0);
  double word_dot = st->est_dot_ms, word_cgap = st->est_char_gap_ms;
  double word_dah = (st->est_dah_ms > st->est_dot_ms * 2.0)
                        ? st->est_dah_ms
                        : (st->est_dot_ms * 3.0);
  if (st->viterbi_len >= 6 || is_turnover || is_word_burst) {
    double cand_dah = word_dah;
    double min_d = (is_turnover || soft_lock)
                       ? 24.0
                       : (is_word_burst ? fmax(24.0, st->est_dot_ms * 0.50)
                                        : (st->est_dot_ms * 0.80));
    double max_d = (is_turnover || soft_lock)
                       ? 165.0
                       : (is_word_burst ? fmin(165.0, st->est_dot_ms * 1.80)
                                        : (st->est_dot_ms * 1.18));
    const double *fit_durs =
        (st->viterbi_len >= 6) ? (st->viterbi_durs + 1) : st->viterbi_durs;
    int fit_len =
        (st->viterbi_len >= 6) ? (st->viterbi_len - 1) : st->viterbi_len;
    double cand = find_bimodal_timing(fit_durs, fit_len, min_d, max_d,
                                      st->est_dot_ms, &cand_dah);
    if (cand != st->est_dot_ms) {
      word_dot = cand;
      word_dah = cand_dah;
      word_cgap = (st->est_char_gap_ms > cand * 3.4) ? st->est_char_gap_ms
                                                     : (cand * 3.0);
    }
  }
  char decoded_word[64];
  double win_dot = word_dot, win_dah = word_dah;
  double win_vit_cost = 0.0;
  char win_ctc_word[64] = {0};
  float win_ctc_conf = 0.0f;
  int win_ctc_ok = 0, ctc_was_stripped = 0;
  int heavy_bug_w =
      (st->est_dot_ms > 1.0 && st->est_dah_ms > st->est_dot_ms * 3.55);
  int speed_shifted = (fabs(word_dot - st->est_dot_ms) > st->est_dot_ms * 0.12);
  int use_nn =
      (st->verified && state->use_nn_decoder && nn_morse_weights_loaded() &&
       st->early_redecoded && !speed_shifted && !heavy_bug_w);
  nn_morse_bind_viterbi(use_nn ? &st->nn : NULL);
  char nbest_cands[NNR_MAX_NBEST][64];
  double nbest_costs[NNR_MAX_NBEST];
  double nbest_dots[NNR_MAX_NBEST];
  double nbest_dahs[NNR_MAX_NBEST];
  int n_nbest = decode_nbest_with_speed_hypotheses(
      st->viterbi_durs, st->viterbi_gaps, st->viterbi_len, word_dot, word_dah,
      word_cgap, st->viterbi_lead_gap_ms, nbest_cands, nbest_costs, nbest_dots,
      nbest_dahs, 8);
  if (n_nbest > 0) {
    snprintf(decoded_word, sizeof(decoded_word), "%s", nbest_cands[0]);
    win_dot = nbest_dots[0];
    win_dah = nbest_dahs[0];
  } else {
    decoded_word[0] = '\0';
  }
  if (state->use_nn_wpm && !heavy_bug_w && st->viterbi_len >= 4 &&
      !st->qrm_collision && st->est_dot_ms < 68.0 &&
      !has_qrm_chatter(st->viterbi_durs, st->viterbi_len)) {
    double nn_dot = 0.0, nn_dah = 0.0;
    double lo_lim = (is_turnover || soft_lock)
                        ? 24.0
                        : (is_word_burst ? fmax(24.0, st->est_dot_ms * 0.50)
                                         : (st->est_dot_ms * 0.78));
    double hi_lim = (is_turnover || soft_lock)
                        ? 165.0
                        : (is_word_burst ? fmin(165.0, st->est_dot_ms * 1.55)
                                         : (st->est_dot_ms * 1.25));
    if (nn_wpm_estimate(st->viterbi_durs, st->viterbi_gaps, st->viterbi_len,
                        &nn_dot, &nn_dah) &&
        nn_dot >= lo_lim && nn_dot <= hi_lim &&
        fabs(nn_dot - win_dot) > win_dot * 0.06) {
      char base_word[64], nn_word[64];
      double nn_cg = (st->est_char_gap_ms > nn_dot * 3.4) ? st->est_char_gap_ms
                                                          : (nn_dot * 3.0);
      double base_c = viterbi_segment_elements(
          st->viterbi_durs, st->viterbi_gaps, st->viterbi_len, win_dot, win_dah,
          word_cgap, st->viterbi_lead_gap_ms, base_word, sizeof(base_word));
      double nn_c = viterbi_segment_elements(
          st->viterbi_durs, st->viterbi_gaps, st->viterbi_len, nn_dot, nn_dah,
          nn_cg, st->viterbi_lead_gap_ms, nn_word, sizeof(nn_word));
      int base_known = is_known_token(base_word);
      int nn_known = is_known_token(nn_word);
      if (nn_c + 0.15 < base_c && nn_word[0] != '\0' &&
          (!base_known || nn_known)) {
        snprintf(decoded_word, sizeof(decoded_word), "%s", nn_word);
        win_dot = nn_dot;
        win_dah = nn_dah;
        word_cgap = nn_cg;
      }
    }
  }
  nn_morse_bind_viterbi(NULL);
  if (use_nn && !is_valid_cw_abbrev(decoded_word) &&
      !calldb_match_or_base(decoded_word)) {
    char pure_word[64];
    double pure_dot = word_dot, pure_dah = word_dah;
    decode_with_speed_hypotheses(st->viterbi_durs, st->viterbi_gaps,
                                 st->viterbi_len, word_dot, word_dah, word_cgap,
                                 st->viterbi_lead_gap_ms, pure_word,
                                 sizeof(pure_word), &pure_dot, &pure_dah);
    if (pure_word[0] != '\0' && !has_bad_qmark(pure_word) &&
        !is_sidelobe_dit_chatter(pure_word) &&
        calldb_match_or_base(pure_word)) {
      snprintf(decoded_word, sizeof(decoded_word), "%s", pure_word);
      win_dot = pure_dot;
      win_dah = pure_dah;
    }
  }
  int used_caller_hyp = 0;
  if (st->verified && st->viterbi_len >= 5 && !is_known_token(decoded_word)) {
    double alt_dah = 0.0;
    double alt_dot = find_bimodal_timing(st->viterbi_durs, st->viterbi_len,
                                         24.0, 165.0, -1.0, &alt_dah);
    if (alt_dot > 0.0 && fabs(alt_dot - win_dot) > win_dot * 0.14) {
      char alt_word[64];
      viterbi_segment_elements(
          st->viterbi_durs, st->viterbi_gaps, st->viterbi_len, alt_dot, alt_dah,
          alt_dot * 3.0, st->viterbi_lead_gap_ms, alt_word, sizeof(alt_word));
      if (alt_word[0] != '\0' && !has_bad_qmark(alt_word) &&
          !is_sidelobe_dit_chatter(alt_word) && is_known_token(alt_word)) {
        snprintf(decoded_word, sizeof(decoded_word), "%s", alt_word);
        win_dot = alt_dot;
        win_dah = alt_dah;
        used_caller_hyp = 1;
      }
    }
  }
  if (!used_caller_hyp && !is_known_token(decoded_word)) {
    char split_pair[64];
    if (try_split_two_word_viterbi(st, win_dot, win_dah, word_cgap, split_pair,
                                   sizeof(split_pair))) {
      snprintf(decoded_word, sizeof(decoded_word), "%s", split_pair);
      used_caller_hyp = 1;
    }
  }
  int mon_low = (state->monitor_audio && !state->quiet_mode &&
                 state->frame_count > 60 && mon_out_buffered() < 9600);
  if (mon_low && state->use_nn_decoder && nn_morse_ctc_weights_loaded())
    atomic_store_explicit(&state->nn_throttle_hold, 75, memory_order_relaxed);
  if (state->use_nn_decoder && nn_morse_ctc_weights_loaded() && !mon_low &&
      (st->verified || heavy_bug_w) && st->viterbi_len >= 1) {
    int has_sp = (strchr(decoded_word, ' ') != NULL);
    int vit_is_short_abbrev = !has_sp && is_valid_cw_abbrev(decoded_word) &&
                              strlen(decoded_word) >= 2 &&
                              strlen(decoded_word) <= 3 &&
                              strpbrk(decoded_word, "0123456789") == NULL;
    if (!vit_is_short_abbrev) {
      double alt_dot_cand =
          (fabs(win_dot - st->est_dot_ms) > st->est_dot_ms * 0.16)
              ? st->est_dot_ms
              : ((win_dot < 36.0) ? (win_dot * 1.35) : (win_dot * 0.72));
      char ctc_alt[64] = {0};
      float alt_conf = 0.0f;
      int clen = nn_morse_ctc_decode_dual(
          &st->nn, win_dot, alt_dot_cand, win_ctc_word, sizeof(win_ctc_word),
          &win_ctc_conf, ctc_alt, sizeof(ctc_alt), &alt_conf);
      int alen = (int)strlen(ctc_alt);
      if (alt_dot_cand > 20.0 && alen >= 2) {
        int cur_known =
            (clen >= 2) &&
            (is_valid_cw_abbrev(win_ctc_word) ||
             (has_callsign_shape(win_ctc_word) && calldb_exists(win_ctc_word)));
        int alt_known = is_valid_cw_abbrev(ctc_alt) ||
                        (has_callsign_shape(ctc_alt) && calldb_exists(ctc_alt));
        if ((alt_known && !cur_known) ||
            (alt_known == cur_known && alt_conf > win_ctc_conf + 0.05f)) {
          snprintf(win_ctc_word, sizeof(win_ctc_word), "%s", ctc_alt);
          win_ctc_conf = alt_conf;
          clen = alen;
        }
      }
      for (int strip_pass = 0; strip_pass < 2 && clen >= 4; strip_pass++) {
        char prev_tok[16];
        extract_last_log_token(st, prev_tok, sizeof(prev_tok));
        size_t plen = strlen(prev_tok);
        if (plen >= 2 && strncmp(win_ctc_word, prev_tok, plen) == 0 &&
            win_ctc_word[plen] == ' ' && win_ctc_word[plen + 1] != '\0') {
          memmove(win_ctc_word, win_ctc_word + plen + 1,
                  strlen(win_ctc_word + plen + 1) + 1);
          clen = (int)strlen(win_ctc_word);
          ctc_was_stripped = 1;
        } else {
          break;
        }
      }
      win_ctc_ok = (clen >= 2 && !has_bad_qmark(win_ctc_word) &&
                    !is_sidelobe_dit_chatter(win_ctc_word));
      if (win_ctc_ok)
        apply_ctc_repeat_consensus(st->track_id, win_ctc_word,
                                   sizeof(win_ctc_word), &win_ctc_conf);
      char vit_tmp[64];
      win_vit_cost = viterbi_segment_elements(
          st->viterbi_durs, st->viterbi_gaps, st->viterbi_len, win_dot, win_dah,
          word_cgap, st->viterbi_lead_gap_ms, vit_tmp, sizeof(vit_tmp));
    }
  }
  double dot_ms =
      (st->locked_dot_ms > 0.0) ? st->locked_dot_ms : st->est_dot_ms;
  float wpm = (dot_ms > 0.0) ? (float)(1200.0 / dot_ms) : 0.0f;
  float env_snr =
      (st->env_low > 1e-6) ? (float)(st->env_high / st->env_low) : 0.0f;
  char orig_vit_word[64];
  snprintf(orig_vit_word, sizeof(orig_vit_word), "%s", decoded_word);
  char lua_word[64] = {0};
  if (state->debug_elements)
    fprintf(stderr,
            "[DBG-CTC TRK %02d @ %.1f Hz] vit='%s' (cost=%.2f) ctc='%s' "
            "(conf=%.2f, ok=%d, len=%d)\n",
            st->track_id, st->kf_freq_hz, decoded_word, win_vit_cost,
            win_ctc_word, win_ctc_conf, win_ctc_ok, st->nn.ctc_len);
  if (cw_lua_pick_token(&st->lua_vm, st, decoded_word, (float)win_vit_cost,
                        win_ctc_ok ? win_ctc_word : NULL,
                        win_ctc_ok ? win_ctc_conf : 0.0f, st->kf_freq_hz, wpm,
                        env_snr, lua_word, sizeof(lua_word))) {
    if (lua_word[0] == '\0') {
      nn_morse_ctc_reset(&st->nn);
      st->viterbi_len = 0;
      return;
    }
    snprintf(decoded_word, sizeof(decoded_word), "%s", lua_word);
  }
  if (n_nbest > 0 && st->verified && st->viterbi_len >= 3) {
    char pool_cands[NNR_MAX_NBEST][64];
    double pool_costs[NNR_MAX_NBEST];
    double pool_dots[NNR_MAX_NBEST];
    double pool_dahs[NNR_MAX_NBEST];
    int n_pool = 0;
    for (int i = 0; i < n_nbest && n_pool < NNR_MAX_NBEST; i++) {
      snprintf(pool_cands[n_pool], 64, "%.63s", nbest_cands[i]);
      pool_costs[n_pool] = nbest_costs[i];
      pool_dots[n_pool] = nbest_dots[i];
      pool_dahs[n_pool] = nbest_dahs[i];
      n_pool++;
    }
    const char *extra[2] = {decoded_word, win_ctc_ok ? win_ctc_word : NULL};
    for (int e = 0; e < 2; e++) {
      if (!extra[e] || extra[e][0] == '\0' || n_pool >= NNR_MAX_NBEST)
        continue;
      int found = 0;
      for (int i = 0; i < n_pool; i++)
        if (strcmp(pool_cands[i], extra[e]) == 0) found = 1;
      if (!found) {
        snprintf(pool_cands[n_pool], 64, "%s", extra[e]);
        pool_costs[n_pool] = (n_nbest > 0) ? (nbest_costs[0] + 0.65) : 5.0;
        pool_dots[n_pool] = win_dot;
        pool_dahs[n_pool] = win_dah;
        n_pool++;
      }
    }
    if (n_pool > 1) {
      int pick = nn_rerank_final_pick(
          pool_cands, pool_costs, n_pool, orig_vit_word, decoded_word,
          win_ctc_ok ? win_ctc_word : NULL, win_ctc_conf, win_ctc_ok,
          st->viterbi_len, st->runner_callsign, st->last_callsign,
          st->log_buf, env_snr, wpm);
      if (pick >= 0 && pick < n_pool &&
          strcmp(pool_cands[pick], decoded_word) != 0) {
        snprintf(decoded_word, sizeof(decoded_word), "%s", pool_cands[pick]);
        win_dot = pool_dots[pick];
        win_dah = pool_dahs[pick];
      }
    }
  }
  int keep_ctc_sliding =
      (!add_word_space || (!st->verified && heavy_bug_w) ||
       (strlen(decoded_word) <= 4 && !is_known_token(decoded_word) &&
        !is_valid_cw_abbrev(decoded_word)));
  if (!keep_ctc_sliding) {
    if (!ctc_was_stripped)
      dump_verified_ctc_record(state, st, decoded_word, orig_vit_word,
                               win_ctc_ok ? win_ctc_word : NULL, win_ctc_conf,
                               win_dot);
    nn_morse_ctc_reset(&st->nn);
  }
  if (state->use_nn_decoder && !is_valid_cw_abbrev(decoded_word) &&
      !calldb_match_or_base(decoded_word) && st->viterbi_len >= 4) {
    char pure_word[64];
    double pure_dot = st->est_dot_ms;
    double pure_dah = (st->est_dah_ms > st->est_dot_ms * 2.0)
                          ? st->est_dah_ms
                          : (st->est_dot_ms * 3.0);
    double pure_cg = (st->est_char_gap_ms > pure_dot * 3.4)
                         ? st->est_char_gap_ms
                         : (pure_dot * 3.0);
    nn_morse_bind_viterbi(NULL);
    decode_with_speed_hypotheses(st->viterbi_durs, st->viterbi_gaps,
                                 st->viterbi_len, pure_dot, pure_dah, pure_cg,
                                 st->viterbi_lead_gap_ms, pure_word,
                                 sizeof(pure_word), &pure_dot, &pure_dah);
    if (pure_word[0] != '\0' && !has_bad_qmark(pure_word) &&
        !is_sidelobe_dit_chatter(pure_word) &&
        calldb_match_or_base(pure_word)) {
      snprintf(decoded_word, sizeof(decoded_word), "%s", pure_word);
      win_dot = pure_dot;
      win_dah = pure_dah;
    }
  }
  if (!st->verified && st->est_dot_ms < 36.0 && st->viterbi_len >= 3) {
    double alt_dah = 0.0;
    double alt_dot = find_bimodal_timing(st->viterbi_durs, st->viterbi_len,
                                         42.0, 165.0, -1.0, &alt_dah);
    if (alt_dot > st->est_dot_ms * 1.65) {
      st->est_dot_ms = alt_dot;
      st->est_dah_ms = alt_dah;
      st->locked_dot_ms = 0.0;
      st->est_char_gap_ms = alt_dot * 3.0;
    }
  }
  if (!used_caller_hyp && st->viterbi_len >= 4) {
    double ref_dot =
        (st->locked_dot_ms > 1.0) ? st->locked_dot_ms : st->est_dot_ms;
    double lo_g = st->qrm_collision ? 0.85 : 0.80,
           hi_g = st->qrm_collision ? 1.14 : 1.20;
    int transient_macro_jump =
        (!is_turnover || st->viterbi_len < 6) &&
        (fabs(win_dot - ref_dot) > ref_dot * 0.22) &&
        (st->viterbi_len <= 8 || is_valid_cw_abbrev(decoded_word));
    if (transient_macro_jump) {
      st->est_dot_ms = 0.94 * st->est_dot_ms + 0.06 * win_dot;
      st->est_dah_ms = 0.94 * st->est_dah_ms + 0.06 * win_dah;
    } else if ((is_turnover || soft_lock) && win_dot >= 24.0 &&
               win_dot <= 165.0) {
      st->est_dot_ms = 0.45 * st->est_dot_ms + 0.55 * win_dot;
      st->est_dah_ms = 0.45 * st->est_dah_ms + 0.55 * win_dah;
      st->locked_dot_ms = st->est_dot_ms;
      if (st->est_char_gap_ms <= st->est_dot_ms * 3.55) st->est_char_gap_ms = st->est_dot_ms * 3.0;
    } else if (win_dot >= ref_dot * lo_g && win_dot <= ref_dot * hi_g) {
      st->est_dot_ms = 0.78 * st->est_dot_ms + 0.22 * win_dot;
      st->est_dah_ms = 0.78 * st->est_dah_ms + 0.22 * win_dah;
    }
  }
  if ((st->viterbi_len == 1 &&
       (decoded_word[0] == 'E' || decoded_word[0] == '?' ||
        (!st->verified && decoded_word[0] == 'T'))) ||
      has_bad_qmark(decoded_word) || is_sidelobe_dit_chatter(decoded_word)) {
    st->viterbi_len = 0;
    nn_morse_ctc_reset(&st->nn);
    return;
  }
  emit_word_and_space(state, st, decoded_word, add_word_space);
  if (state->hybrid_spots && st->viterbi_len >= 2) {
    char shadow_word[64];
    double s_dot = st->est_dot_ms;
    double s_dah = (st->est_dah_ms > st->est_dot_ms * 2.0)
                       ? st->est_dah_ms
                       : (st->est_dot_ms * 3.0);
    double s_cg = (st->est_char_gap_ms > s_dot * 3.4)
                      ? st->est_char_gap_ms
                      : (s_dot * 3.0);
    nn_morse_bind_viterbi(NULL);
    decode_with_speed_hypotheses(st->viterbi_durs, st->viterbi_gaps,
                                 st->viterbi_len, s_dot, s_dah, s_cg,
                                 st->viterbi_lead_gap_ms, shadow_word,
                                 sizeof(shadow_word), &s_dot, &s_dah);
    append_shadow_viterbi_word(state, st, shadow_word, add_word_space);
  }
  st->viterbi_len = 0;
}
