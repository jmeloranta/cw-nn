#define _POSIX_C_SOURCE 200809L
#include "nn_rerank.h"
#include "calldb.h"
#include "morse_emit_internal.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int nn_rerank_weights_loaded(void) { return 1; }
double nn_rerank_score_seq(const char *seq) { (void)seq; return 0.0; }

static int calldb_tok_match(const char *tok) {
  if (!tok || tok[0] == '\0') return 0;
  if (calldb_exists(tok)) return 1;
  const char *slash = strchr(tok, '/');
  if (!slash) return 0;
  int blen = (int)(slash - tok);
  if (blen < 3 || blen >= 16) return 0;
  char base[16];
  memcpy(base, tok, (size_t)blen);
  base[blen] = '\0';
  return calldb_exists(base);
}

static int hamming_dist_same_len(const char *a, const char *b) {
  size_t la = strlen(a), lb = strlen(b);
  if (la != lb) return 99;
  int d = 0;
  for (size_t i = 0; i < la; i++) if (a[i] != b[i]) d++;
  return d;
}

static int is_exchange_tok(const char *tok) {
  size_t len = strlen(tok);
  if (len == 3 && (strcmp(tok, "5NN") == 0 || strcmp(tok, "599") == 0 ||
                   strcmp(tok, "579") == 0 || strcmp(tok, "ENN") == 0))
    return 1;
  if (len >= 2 && len <= 4) {
    int digits = 0;
    for (size_t i = 0; i < len; i++) if (isdigit((unsigned char)tok[i])) digits++;
    if (digits == (int)len) return 1;
  }
  return 0;
}

static int has_bad_qmark_local(const char *w) {
  return (strchr(w, '?') != NULL && strcmp(w, "QRZ?") != 0);
}

static int is_dit_chatter_local(const char *w) {
  size_t len = strlen(w), dits = 0;
  if (len < 7 || strchr(w, ' ') != NULL) return 0;
  for (size_t i = 0; i < len; i++)
    if (w[i] == 'E' || w[i] == 'I' || w[i] == 'S' || w[i] == 'H') dits++;
  return (dits * 10 >= len * 9);
}

static int seq_contains_token(const char *haystack, const char *needle) {
  if (!haystack || !haystack[0] || !needle || !needle[0]) return 0;
  char buf[256];
  snprintf(buf, sizeof(buf), "%s", haystack);
  char *sp = NULL, *tk = strtok_r(buf, " ", &sp);
  while (tk) {
    if (strcmp(tk, needle) == 0) return 1;
    tk = strtok_r(NULL, " ", &sp);
  }
  return 0;
}

static double score_candidate_13f(
    const char *cand, double vit_cost, int is_vit_top1, int is_lua_pick,
    const char *ctc_word, float ctc_conf, int ctc_ok, int n_elems,
    const char *runner_call, const char *last_call, const char *recent_log,
    float env_snr, float wpm) {
  if (!cand || cand[0] == '\0') return -1e9;
  (void)wpm;

  double norm_vit = (vit_cost < 1e7) ? (vit_cost / (double)(n_elems > 0 ? n_elems : 1)) : 1.35;
  double f1_vit_cost = -1.10 * norm_vit;
  double f2_vit_top1 = is_vit_top1 ? 0.22 : 0.0;
  double f3_lua_pick = is_lua_pick ? 0.35 : 0.0;

  double f4_ctc = 0.0;
  if (ctc_ok && ctc_word && ctc_word[0] != '\0' && ctc_conf >= 0.48f) {
    if (strcmp(cand, ctc_word) == 0) f4_ctc = 1.35 * (double)ctc_conf;
    else if (hamming_dist_same_len(cand, ctc_word) == 1) f4_ctc = 0.45 * (double)ctc_conf;
    else if (seq_contains_token(ctc_word, cand) || seq_contains_token(cand, ctc_word))
      f4_ctc = 0.35 * (double)ctc_conf;
  }

  char buf[72];
  snprintf(buf, sizeof(buf), "%s", cand);
  int has_db = (calldb_count() > 0);
  int scp_calls = 0, call_shapes = 0, known_abbrevs = 0;
  int runner_hits = 0, last_hits = 0, log_hits = 0, bad_frags = 0;

  char *sp = NULL, *tk = strtok_r(buf, " ", &sp);
  while (tk) {
    size_t tl = strlen(tk);
    int is_call = has_callsign_shape(tk);
    int is_abbr = is_valid_cw_abbrev(tk) || is_exchange_tok(tk);
    if (is_call) {
      call_shapes++;
      if (has_db && tl >= 4 && calldb_tok_match(tk)) scp_calls++;
      if (runner_call && runner_call[0] != '\0' && strcmp(tk, runner_call) == 0) runner_hits++;
      if (last_call && last_call[0] != '\0' && strcmp(tk, last_call) == 0) last_hits++;
      if (recent_log && recent_log[0] != '\0' && seq_contains_token(recent_log, tk)) log_hits++;
    } else if (is_abbr) {
      known_abbrevs++;
    } else if (tl == 1 && tk[0] != 'K' && tk[0] != 'R') {
      bad_frags++;
    }
    tk = strtok_r(NULL, " ", &sp);
  }

  double f5_scp = 0.95 * (double)scp_calls;
  double f6_runner = 0.90 * (double)runner_hits;
  double f7_last = 0.65 * (double)last_hits;
  double f8_log = 0.45 * (double)log_hits;
  double f9_abbrev = 0.45 * (double)known_abbrevs;
  double f10_callshape = 0.25 * (double)(call_shapes - scp_calls);
  double f11_frag_pen = -0.65 * (double)bad_frags;
  double f12_noise_pen = (has_bad_qmark_local(cand) ? -1.80 : 0.0) +
                         (is_dit_chatter_local(cand) ? -2.20 : 0.0);
  double low_snr_boost = (env_snr > 0.5f && env_snr < 5.0f && (scp_calls > 0 || f4_ctc > 0.5))
                             ? 0.25 : 0.0;

  return f1_vit_cost + f2_vit_top1 + f3_lua_pick + f4_ctc + f5_scp +
         f6_runner + f7_last + f8_log + f9_abbrev + f10_callshape +
         f11_frag_pen + f12_noise_pen + low_snr_boost;
}

int nn_rerank_pick_best(const char cands[4][72], const double *costs, int n_cands) {
  if (n_cands <= 1) return 0;
  char c64[4][64];
  for (int i = 0; i < n_cands && i < 4; i++) snprintf(c64[i], 64, "%s", cands[i]);
  return nn_rerank_final_pick(c64, costs, n_cands, c64[0], c64[0], NULL, 0.0f,
                              0, 6, NULL, NULL, NULL, 6.0f, 25.0f);
}

int nn_rerank_final_pick(const char cands[][64], const double *vit_costs,
                         int n_cands, const char *vit_top1,
                         const char *lua_pick, const char *ctc_word,
                         float ctc_conf, int ctc_ok, int n_elems,
                         const char *runner_call, const char *last_call,
                         const char *recent_log, float env_snr, float wpm) {
  if (n_cands <= 1) return 0;
  int base_idx = 0;
  for (int i = 0; i < n_cands; i++) {
    if (lua_pick && lua_pick[0] != '\0' && strcmp(cands[i], lua_pick) == 0) {
      base_idx = i;
      break;
    }
  }
  double scores[NNR_MAX_NBEST];
  int best = base_idx;
  for (int i = 0; i < n_cands && i < NNR_MAX_NBEST; i++) {
    int is_v1 = (vit_top1 && strcmp(cands[i], vit_top1) == 0);
    int is_lp = (lua_pick && strcmp(cands[i], lua_pick) == 0);
    scores[i] = score_candidate_13f(cands[i], vit_costs[i], is_v1, is_lp,
                                    ctc_word, ctc_conf, ctc_ok, n_elems,
                                    runner_call, last_call, recent_log,
                                    env_snr, wpm);
    if (scores[i] > scores[best]) best = i;
  }

  if (best != base_idx && has_callsign_shape(cands[best]) &&
      calldb_tok_match(cands[best])) {
    double margin = scores[best] - scores[base_idx];
    int ctc_corrob = (ctc_ok && ctc_word && ctc_conf >= 0.55f &&
                      (strcmp(cands[best], ctc_word) == 0 ||
                       hamming_dist_same_len(cands[best], ctc_word) == 1));
    int hist_corrob = ((runner_call && strcmp(cands[best], runner_call) == 0) ||
                       (last_call && strcmp(cands[best], last_call) == 0) ||
                       seq_contains_token(recent_log, cands[best]));
    if (!ctc_corrob && !hist_corrob && (margin < 0.45 || strlen(cands[best]) < 5))
      best = base_idx;
  }
  return best;
}
