#define _POSIX_C_SOURCE 200809L
#include "calldb.h"
#include "morse_emit_internal.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

const char *encode_symbol(char c);

static int morse_char_dist(char a, char b) {
  if (a == b)
    return 0;
  const char *ma = encode_symbol(a), *mb = encode_symbol(b);
  if (!ma || !mb)
    return 99;
  int la = (int)strlen(ma), lb = (int)strlen(mb);
  int diff = (la > lb) ? (la - lb) : (lb - la), m = (la < lb) ? la : lb;
  for (int i = 0; i < m; i++)
    if (ma[i] != mb[i])
      diff++;
  return diff;
}

static int is_call_candidate_loose(const char *w) {
  int len = (int)strlen(w);
  if (len < 4 || len > 9 || is_valid_cw_abbrev(w))
    return 0;
  int letters = 0, digits = 0;
  for (int i = 0; i < len; i++) {
    unsigned char c = (unsigned char)w[i];
    if (isalpha(c))
      letters++;
    else if (isdigit(c))
      digits++;
    else if (c != '/')
      return 0;
  }
  return (letters >= 2 && digits >= 1 && digits <= 2 &&
          isalnum((unsigned char)w[0]) && isalnum((unsigned char)w[len - 1]));
}

static int has_valid_itu_prefix(const char *w) {
  if (!w || calldb_count() <= 0 || strlen(w) < 4)
    return 0;
  if (isalpha((unsigned char)w[0]) && isalpha((unsigned char)w[1]) &&
      isdigit((unsigned char)w[2]) && isdigit((unsigned char)w[3]))
    return 0;
  char pfx[4] = {0};
  int p = 0;
  for (int i = 0; w[i] && p < 3; i++) {
    if (w[i] == '/')
      break;
    pfx[p++] = w[i];
    if (isdigit((unsigned char)w[i]))
      break;
  }
  if (p >= 2 && calldb_has_prefix(pfx))
    return 1;
  if (p == 3 && isalpha((unsigned char)pfx[0]) &&
      isalpha((unsigned char)pfx[1]) && isdigit((unsigned char)pfx[2])) {
    char pfx2[3] = {pfx[0], pfx[1], '\0'};
    return calldb_has_prefix(pfx2);
  }
  return 0;
}

static int try_morse_2char_db_rescue(const char *w, char *out, size_t cap) {
  static const char alpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  size_t len = strlen(w);
  if (len < 4 || len > 7)
    return 0;
  char cand[16], best[16] = {0};
  int best_dist = 4, hits = 0;
  snprintf(cand, sizeof(cand), "%s", w);

  for (size_t i = 0; i < len; i++) {
    char orig_i = cand[i];
    for (size_t a = 0; alpha[a]; a++) {
      if (alpha[a] == orig_i)
        continue;
      int d1 = morse_char_dist(orig_i, alpha[a]);
      if (d1 > 2)
        continue;
      cand[i] = alpha[a];
      if (has_callsign_shape(cand) && calldb_exists(cand)) {
        if (d1 < best_dist) {
          best_dist = d1;
          snprintf(best, sizeof(best), "%s", cand);
          hits = 1;
        } else if (d1 == best_dist && strcmp(best, cand) != 0)
          hits++;
      }
      for (size_t j = i + 1; j < len; j++) {
        char orig_j = cand[j];
        for (size_t b = 0; alpha[b]; b++) {
          if (alpha[b] == orig_j)
            continue;
          int d2 = d1 + morse_char_dist(orig_j, alpha[b]);
          if (d2 > 3)
            continue;
          cand[j] = alpha[b];
          if (has_callsign_shape(cand) && calldb_exists(cand)) {
            if (d2 < best_dist) {
              best_dist = d2;
              snprintf(best, sizeof(best), "%s", cand);
              hits = 1;
            } else if (d2 == best_dist && strcmp(best, cand) != 0)
              hits++;
          }
        }
        cand[j] = orig_j;
      }
    }
    cand[i] = orig_i;
  }
  if (hits == 1 && best[0] != '\0') {
    snprintf(out, cap, "%s", best);
    return 1;
  }
  return 0;
}

static int try_itu_prefix_rescue(const char *w, char *out, size_t cap) {
  if (!w || calldb_count() <= 0 || strlen(w) < 4 ||
      !isalpha((unsigned char)w[0]) || !isalpha((unsigned char)w[1]) ||
      !isdigit((unsigned char)w[2]))
    return 0;
  char pfx[4] = {w[0], w[1], w[2], '\0'};
  if (calldb_has_prefix(pfx))
    return 0;
  char cand[16], best[16] = {0};
  snprintf(cand, sizeof(cand), "%s", w);
  int hits = 0, best_dist = 3;
  for (int pos = 0; pos < 2; pos++) {
    char orig = cand[pos];
    for (char c = 'A'; c <= 'Z'; c++) {
      if (c == orig)
        continue;
      int d = morse_char_dist(orig, c);
      if (d > best_dist)
        continue;
      cand[pos] = c;
      char tpfx[4] = {cand[0], cand[1], cand[2], '\0'};
      if (calldb_has_prefix(tpfx) && has_callsign_shape(cand)) {
        if (d < best_dist) {
          best_dist = d;
          snprintf(best, sizeof(best), "%s", cand);
          hits = 1;
        } else if (d == best_dist) {
          hits++;
        }
      }
    }
    cand[pos] = orig;
  }
  if (hits == 1) {
    snprintf(out, cap, "%s", best);
    return 1;
  }
  return 0;
}

static int morse_elem_count(const char *w) {
  int total = 0;
  for (size_t i = 0; w[i] != '\0'; i++) {
    const char *m = encode_symbol(w[i]);
    if (!m)
      return 0;
    total += (int)strlen(m);
  }
  return total;
}

int flat_morse_dist(const char *a, const char *b) {
  char ma[64], mb[64];
  int la = 0, lb = 0;
  for (size_t i = 0; a[i] != '\0'; i++) {
    const char *s = encode_symbol(a[i]);
    if (!s)
      return 99;
    int sl = (int)strlen(s);
    if (la + sl >= (int)sizeof(ma))
      return 99;
    memcpy(ma + la, s, (size_t)sl);
    la += sl;
  }
  for (size_t i = 0; b[i] != '\0'; i++) {
    const char *s = encode_symbol(b[i]);
    if (!s)
      return 99;
    int sl = (int)strlen(s);
    if (lb + sl >= (int)sizeof(mb))
      return 99;
    memcpy(mb + lb, s, (size_t)sl);
    lb += sl;
  }
  int dp[65];
  for (int j = 0; j <= lb; j++)
    dp[j] = j;
  for (int i = 1; i <= la; i++) {
    int prev = dp[0];
    dp[0] = i;
    for (int j = 1; j <= lb; j++) {
      int tmp = dp[j];
      int cost = (ma[i - 1] == mb[j - 1]) ? 0 : 1;
      int v = prev + cost;
      if (dp[j] + 1 < v)
        v = dp[j] + 1;
      if (dp[j - 1] + 1 < v)
        v = dp[j - 1] + 1;
      dp[j] = v;
      prev = tmp;
    }
  }
  return dp[lb];
}

static int ends_with_tu_token(const StationTracker *st) {
  if (!st)
    return 0;
  if (st->log_idx >= 3 && strncmp(st->log_buf + st->log_idx - 3, "TU ", 3) == 0)
    return 1;
  if (st->text_len >= 3 &&
      strncmp(st->rolling_text + st->text_len - 3, "TU ", 3) == 0)
    return 1;
  if (st->log_idx >= 5 && strstr(st->log_buf, " TU ") != NULL)
    return 1;
  return 0;
}

static int resolve_repeat_callsign(const StationTracker *st, const char *w,
                                   int after_tu, char *out, size_t cap) {
  if (!st)
    return 0;
  int w_elems = morse_elem_count(w), w_in_db = calldb_exists(w);
  if ((!w_in_db || after_tu) && st->runner_callsign[0] != '\0' &&
      strcmp(st->runner_callsign, w) != 0) {
    int r_in_db = calldb_exists(st->runner_callsign);
    int r_ldiff = (int)strlen(st->runner_callsign) - (int)strlen(w);
    if (r_ldiff < 0)
      r_ldiff = -r_ldiff;
    int max_r_dist = after_tu ? 6 : ((r_in_db && !w_in_db) ? 3 : 1);
    if (r_ldiff <= ((r_in_db && !w_in_db) ? 1 : 0) &&
        !(w_in_db && st->qrm_collision &&
          flat_morse_dist(st->runner_callsign, w) >= 2) &&
        flat_morse_dist(st->runner_callsign, w) <= max_r_dist) {
      snprintf(out, cap, "%s", st->runner_callsign);
      return 1;
    }
  }
  if (st->text_len >= 4 || st->log_idx >= 4) {
    char buf[sizeof(st->log_buf)];
    if (st->log_idx >= 4) {
      memcpy(buf, st->log_buf, (size_t)st->log_idx);
      buf[st->log_idx] = '\0';
    } else {
      memcpy(buf, st->rolling_text, (size_t)st->text_len);
      buf[st->text_len] = '\0';
    }

    char *saveptr = NULL, *tok = strtok_r(buf, " ", &saveptr);
    while (tok) {
      if (w_in_db && strcmp(tok, w) != 0 &&
          (!after_tu || st->qrm_collision || flat_morse_dist(tok, w) >= 2)) {
        tok = strtok_r(NULL, " ", &saveptr);
        continue;
      }
      int tok_in_db = calldb_exists(tok);
      int len_diff = (int)strlen(tok) - (int)strlen(w);
      if (len_diff < 0)
        len_diff = -len_diff;
      int max_len_diff = (tok_in_db && !w_in_db) ? 1 : 0;
      int max_f = after_tu ? 6 : ((tok_in_db && !w_in_db) ? 3 : 2);
      if (strcmp(tok, w) != 0 && has_callsign_shape(tok) &&
          len_diff <= max_len_diff &&
          (tok_in_db || morse_elem_count(tok) >= w_elems) &&
          flat_morse_dist(tok, w) <= max_f) {
        snprintf(out, cap, "%s", tok);
        return 1;
      }
      tok = strtok_r(NULL, " ", &saveptr);
    }
  }
  if (!w_in_db && st->last_callsign[0] != '\0' &&
      strcmp(st->last_callsign, w) != 0 &&
      strlen(st->last_callsign) == strlen(w) &&
      (calldb_exists(st->last_callsign) ||
       morse_elem_count(st->last_callsign) >= w_elems) &&
      flat_morse_dist(st->last_callsign, w) <= 1) {
    snprintf(out, cap, "%s", st->last_callsign);
    return 1;
  }
  return 0;
}

static void retro_replace_tail(StationTracker *st, int span_len,
                               const char *good) {
  int glen = (int)strlen(good);
  if (st->log_idx >= span_len + 1 && st->log_buf[st->log_idx - 1] == ' ') {
    int base = st->log_idx - 1 - span_len;
    if (base + glen + 1 < (int)sizeof(st->log_buf)) {
      memcpy(st->log_buf + base, good, (size_t)glen);
      st->log_buf[base + glen] = ' ';
      st->log_buf[base + glen + 1] = '\0';
      st->log_idx = base + glen + 1;
    }
  }
  if (st->text_len >= span_len + 1 &&
      st->rolling_text[st->text_len - 1] == ' ') {
    int base = st->text_len - 1 - span_len;
    int overflow = (base + glen + 1) - TEXT_VIEW_LEN;
    if (overflow > 0 && overflow <= base) {
      memmove(st->rolling_text, st->rolling_text + overflow,
              (size_t)(base - overflow));
      base -= overflow;
    }
    if (base >= 0 && base + glen + 1 <= TEXT_VIEW_LEN) {
      memcpy(st->rolling_text + base, good, (size_t)glen);
      st->rolling_text[base + glen] = ' ';
      st->rolling_text[base + glen + 1] = '\0';
      st->text_len = base + glen + 1;
    }
  }
}

static void retro_fix_prev_callsign(StationTracker *st, const char *good) {
  if (!st || !good || st->log_idx < 4 || st->log_buf[st->log_idx - 1] != ' ')
    return;
  int good_in_db = (calldb_count() > 0 && calldb_exists(good));
  int e1 = st->log_idx - 1, s1 = e1;
  while (s1 > 0 && st->log_buf[s1 - 1] != ' ')
    s1--;
  int l1 = e1 - s1;
  if (l1 >= 3 && l1 < 15) {
    char t1[16];
    memcpy(t1, st->log_buf + s1, (size_t)l1);
    t1[l1] = '\0';
    if (strcmp(t1, good) != 0 && !is_valid_cw_abbrev(t1) &&
        !has_valid_itu_prefix(t1) &&
        (!calldb_exists(t1) ||
         (!good_in_db && flat_morse_dist(t1, good) <= 2)) &&
        (good_in_db || !has_callsign_shape(t1) ||
         morse_elem_count(good) > morse_elem_count(t1) ||
         flat_morse_dist(t1, good) <= 2) &&
        flat_morse_dist(t1, good) <= 2) {
      retro_replace_tail(st, l1, good);
      return;
    }
  }
  if (s1 >= 3 && st->log_buf[s1 - 1] == ' ') {
    int e2 = s1 - 1, s2 = e2;
    while (s2 > 0 && st->log_buf[s2 - 1] != ' ')
      s2--;
    int l2 = e2 - s2;
    if (l1 >= 1 && l2 >= 1 && l1 + l2 == (int)strlen(good) && l1 + l2 < 15) {
      char comb[16], t1[16], t2[16];
      memcpy(t2, st->log_buf + s2, (size_t)l2);
      t2[l2] = '\0';
      memcpy(t1, st->log_buf + s1, (size_t)l1);
      t1[l1] = '\0';
      if (!is_valid_cw_abbrev(t2) && !is_valid_cw_abbrev(t1)) {
        memcpy(comb, t2, (size_t)l2);
        memcpy(comb + l2, t1, (size_t)l1);
        comb[l1 + l2] = '\0';
        if (strcmp(comb, good) != 0 && flat_morse_dist(comb, good) <= 3)
          retro_replace_tail(st, e1 - s2, good);
      }
    }
  }
}
static int rolling_ends_with_call_context(const StationTracker *st) {
  if (!st || st->text_len < 2)
    return 0;
  int end = st->text_len;
  while (end > 0 && st->rolling_text[end - 1] == ' ')
    end--;
  int start = end;
  while (start > 0 && st->rolling_text[start - 1] != ' ')
    start--;
  int len = end - start;
  if (len < 2 || len >= 16)
    return 0;
  char prev[16];
  memcpy(prev, st->rolling_text + start, (size_t)len);
  prev[len] = '\0';
  return (strcmp(prev, "CQ") == 0 || strcmp(prev, "DE") == 0 ||
          strcmp(prev, "TU") == 0 || strcmp(prev, "TEST") == 0 ||
          strcmp(prev, "QRZ?") == 0 || has_callsign_shape(prev));
}
static void retro_rescue_clipped_call(StationTracker *st) {
  if (!st || calldb_count() <= 0 || st->log_idx < 4 ||
      st->log_buf[st->log_idx - 1] != ' ')
    return;
  int end = st->log_idx - 1, start = end;
  while (start > 0 && st->log_buf[start - 1] != ' ')
    start--;
  int len = end - start;
  if (len < 3 || len > 4)
    return;
  char prev[16], best[16];
  memcpy(prev, st->log_buf + start, (size_t)len);
  prev[len] = '\0';
  if (is_valid_cw_abbrev(prev) || calldb_exists(prev))
    return;
  if (calldb_suggest_1char(prev, best, sizeof(best)) ||
      calldb_suggest_morse(prev, best, sizeof(best))) {
    retro_replace_tail(st, len, best);
    return;
  }
  if (len == 3 && prev[0] == 'O' && isalpha((unsigned char)prev[1]) &&
      isalpha((unsigned char)prev[2])) {
    char cand[16];
    snprintf(cand, sizeof(cand), "W1%.7s", prev + 1);
    if (calldb_exists(cand)) {
      retro_replace_tail(st, len, cand);
      return;
    }
  }
  if (len == 3) {
    static const char pfx[] = {'W', 'K', 'N', 'A', 'V', 'G', 'D'};
    char unique_hit[16] = {0};
    int hits = 0;
    for (size_t i = 0; i < sizeof(pfx); i++) {
      char ext[16];
      snprintf(ext, sizeof(ext), "%c%.7s", pfx[i], prev);
      if (has_callsign_shape(ext) && calldb_exists(ext)) {
        snprintf(unique_hit, sizeof(unique_hit), "%s", ext);
        hits++;
      } else if (calldb_suggest_1char(ext, best, sizeof(best)) &&
                 best[0] == pfx[i] && has_callsign_shape(best)) {
        snprintf(unique_hit, sizeof(unique_hit), "%s", best);
        hits++;
      }
    }
    if (hits == 1) {
      retro_replace_tail(st, len, unique_hit);
      return;
    }
  }
}
static int is_rst_report(const char *w) {
  return (strcmp(w, "5NN") == 0 || strcmp(w, "599") == 0 ||
          strcmp(w, "579") == 0 || strcmp(w, "559") == 0);
}

void update_last_callsign(StationTracker *st, const char *w) {
  if (!st || !w || !has_callsign_shape(w))
    return;
  int w_in_db = (calldb_count() > 0 && calldb_exists(w));
  if (w_in_db || strlen(w) >= 5)
    retro_fix_prev_callsign(st, w);
  if (st->runner_callsign[0] == '\0') {
    if (calldb_count() <= 0 || w_in_db || has_valid_itu_prefix(w))
      snprintf(st->runner_callsign, sizeof(st->runner_callsign), "%s", w);
  } else if (strcmp(st->runner_callsign, w) != 0 && w_in_db &&
             !ends_with_tu_token(st)) {
    int r_ldiff = (int)strlen(st->runner_callsign) - (int)strlen(w);
    if (r_ldiff < 0)
      r_ldiff = -r_ldiff;
    if (r_ldiff <= 1 && flat_morse_dist(st->runner_callsign, w) <= 3) {
      snprintf(st->runner_callsign, sizeof(st->runner_callsign), "%s", w);
    }
  }
  if (calldb_count() > 0 && !w_in_db && !has_valid_itu_prefix(w) &&
      st->last_callsign[0] != '\0' && calldb_exists(st->last_callsign))
    return;
  snprintf(st->last_callsign, sizeof(st->last_callsign), "%s", w);
}

static int token_in_log_buf(const StationTracker *st, const char *tok) {
  if (!st || !tok || tok[0] == '\0' || st->log_idx <= 0)
    return 0;
  size_t tlen = strlen(tok);
  const char *p = st->log_buf;
  while ((p = strstr(p, tok)) != NULL) {
    int left_ok = (p == st->log_buf || p[-1] == ' ');
    int right_ok = (p[tlen] == '\0' || p[tlen] == ' ');
    if (left_ok && right_ok)
      return 1;
    p += tlen;
  }
  return 0;
}

static void split_call_portable(const char *tok, char *base, size_t base_cap,
                                char *suf, size_t suf_cap) {
  const char *sl = strchr(tok, '/');
  if (!sl) {
    snprintf(base, base_cap, "%s", tok);
    suf[0] = '\0';
    return;
  }
  size_t blen = (size_t)(sl - tok);
  if (blen >= base_cap)
    blen = base_cap - 1;
  memcpy(base, tok, blen);
  base[blen] = '\0';
  snprintf(suf, suf_cap, "%s", sl);
}

typedef struct {
  char tok[16];
  float vit_cost;
  float ctc_prob;
  int fdist;
  int in_scp;
  int is_runner;
  int in_log;
} ArbCand;

static float arb_score(const ArbCand *c, float ref_vit_cost) {
  float s = 0.0f;
  if (isfinite(c->vit_cost) && isfinite(ref_vit_cost)) {
    float dv = c->vit_cost - ref_vit_cost;
    s -= 1.25f * (dv > 0.0f ? dv : 0.0f);
  } else {
    s -= 1.85f;
  }
  float p = c->ctc_prob;
  if (p < 1e-4f)
    p = 1e-4f;
  else if (p > 1.0f)
    p = 1.0f;
  s += 0.90f * logf(p);

  if (c->fdist == 1)
    s -= 0.70f;
  else if (c->fdist == 2)
    s -= 1.15f;
  else if (c->fdist >= 3)
    s -= 2.20f * (float)c->fdist;

  if (c->in_scp)
    s += 2.35f;
  if (c->is_runner)
    s += 1.40f;
  else if (c->in_log)
    s += 1.10f;
  return s;
}

static int is_dit_noise_tok(const char *w) {
  int len = (int)strlen(w), bad = 0;
  if (len <= 0 || strcmp(w, "TEST") == 0)
    return 0;
  for (int i = 0; i < len; i++) {
    char c = w[i];
    if (c == 'E' || c == 'I' || c == 'S' || c == 'H' || c == '5' || c == 'T' ||
        c == '?')
      bad++;
  }
  return (bad * 100 >= len * 65);
}

int arb_pick_token(const StationTracker *st, const char *vit_tok,
                   float vit_cost, const char *ctc_tok, float ctc_conf,
                   char *out, size_t out_cap) {
  if (!vit_tok || vit_tok[0] == '\0' || !out || out_cap < 2)
    return 0;
  char v_base[16], v_suf[16];
  split_call_portable(vit_tok, v_base, sizeof(v_base), v_suf, sizeof(v_suf));

  int has_db = (calldb_count() > 0);
  int v_valid_call = has_callsign_shape(v_base);
  ArbCand cands[3];
  int n = 0;

  cands[n].vit_cost = vit_cost;
  cands[n].ctc_prob =
      (ctc_tok && strcmp(v_base, ctc_tok) == 0) ? ctc_conf : 0.25f;
  cands[n].fdist = 0;
  cands[n].in_scp = (has_db && calldb_exists(v_base));
  cands[n].is_runner = (st && st->runner_callsign[0] != '\0' &&
                        strcmp(v_base, st->runner_callsign) == 0);
  cands[n].in_log = token_in_log_buf(st, v_base);
  snprintf(cands[n].tok, sizeof(cands[n].tok), "%s", v_base);
  n++;

  if (ctc_tok && ctc_tok[0] != '\0' && !is_dit_noise_tok(ctc_tok)) {
    char c_base[16], c_suf[16];
    split_call_portable(ctc_tok, c_base, sizeof(c_base), c_suf, sizeof(c_suf));
    int c_in_scp = (has_db && calldb_exists(c_base));
    int fd = flat_morse_dist(v_base, c_base);
    int c_allowed =
        ((c_in_scp && ctc_conf >= 0.55f) ||
         (is_valid_cw_abbrev(c_base) && !v_valid_call && ctc_conf >= 0.65f) ||
         (has_callsign_shape(c_base) && ctc_conf >= 0.72f)) &&
        (!v_valid_call || fd <= 2 || ctc_conf >= 0.85f);
    if (c_allowed && strcmp(c_base, v_base) != 0) {
      cands[n].vit_cost = INFINITY;
      cands[n].ctc_prob = ctc_conf;
      cands[n].fdist = fd;
      cands[n].in_scp = c_in_scp;
      cands[n].is_runner = (st && st->runner_callsign[0] != '\0' &&
                            strcmp(c_base, st->runner_callsign) == 0);
      cands[n].in_log = token_in_log_buf(st, c_base);
      snprintf(cands[n].tok, sizeof(cands[n].tok), "%s", c_base);
      n++;
    }
  }

  int weak_or_qrm = (!st || st->qrm_collision ||
                     (st->env_low > 1e-6 && st->env_high < st->env_low * 4.5));
  if (has_db && !cands[0].in_scp && is_call_candidate_loose(v_base)) {
    char nbr[16] = {0};
    if (calldb_suggest_1char(v_base, nbr, sizeof(nbr)) ||
        calldb_suggest_morse(v_base, nbr, sizeof(nbr))) {
      int fd = flat_morse_dist(v_base, nbr);
      int ctc_agrees =
          (ctc_tok && strcmp(nbr, ctc_tok) == 0 && ctc_conf >= 0.40f);
      int allow_nbr =
          ctc_agrees ||
          ((weak_or_qrm || !v_valid_call || vit_cost > 1.25f) && fd <= 2);
      if (fd >= 1 && allow_nbr && has_callsign_shape(nbr) &&
          !is_dit_noise_tok(nbr) && strcmp(nbr, v_base) != 0 &&
          (n < 2 || strcmp(nbr, cands[1].tok) != 0)) {
        cands[n].vit_cost = vit_cost + 0.35f;
        cands[n].ctc_prob = ctc_agrees ? ctc_conf : 0.25f;
        cands[n].fdist = fd;
        cands[n].in_scp = 1;
        cands[n].is_runner = (st && st->runner_callsign[0] != '\0' &&
                              strcmp(nbr, st->runner_callsign) == 0);
        cands[n].in_log = token_in_log_buf(st, nbr);
        snprintf(cands[n].tok, sizeof(cands[n].tok), "%s", nbr);
        n++;
      }
    }
  }

  int best = 0;
  float best_s = arb_score(&cands[0], vit_cost);
  for (int i = 1; i < n; i++) {
    float s = arb_score(&cands[i], vit_cost);
    if (s > best_s) {
      best_s = s;
      best = i;
    }
  }

  snprintf(out, out_cap, "%s%s", cands[best].tok, v_suf);
  return best != 0;
}

void correct_callsign_with_db(StationTracker *st, const char *in_word,
                              char *out_word, size_t out_cap) {
  split_glued_contest_tokens(st, in_word, out_word, out_cap);
  if (strchr(out_word, ' ') != NULL)
    return;
  char cand[16], consensus[16];
  snprintf(cand, sizeof(cand), "%s", out_word);
  double snr_ratio =
      (st && st->env_low > 1e-6) ? (st->env_high / st->env_low) : 0.0;
  int strong_clean = (st && !st->qrm_collision && snr_ratio >= 6.0);
  int weak_or_qrm = (!st || st->qrm_collision || snr_ratio < 4.5);
  int after_tu = ends_with_tu_token(st);
  if (after_tu && calldb_count() > 0 &&
      resolve_repeat_callsign(st, cand, 1, consensus, sizeof(consensus))) {
    snprintf(out_word, out_cap, "%s", consensus);
    update_last_callsign(st, out_word);
    return;
  }
  if (snap_contest_keyword(st, out_word, out_cap)) {
    if (is_rst_report(out_word))
      retro_rescue_clipped_call(st);
    return;
  }
  if (strcmp(out_word, "DE") == 0 || is_rst_report(out_word)) {
    retro_rescue_clipped_call(st);
    return;
  }
  snprintf(cand, sizeof(cand), "%s", out_word);
  if (is_valid_cw_abbrev(cand) || calldb_count() <= 0)
    return;
  if (!is_call_candidate_loose(cand))
    return;
  int valid_shape = has_callsign_shape(cand);
  if (valid_shape && calldb_exists(cand)) {
    if (resolve_repeat_callsign(st, cand, after_tu, consensus,
                                sizeof(consensus))) {
      snprintf(out_word, out_cap, "%s", consensus);
    }
    update_last_callsign(st, out_word);
    return;
  }
  if (resolve_repeat_callsign(st, cand, after_tu, consensus,
                              sizeof(consensus))) {
    snprintf(out_word, out_cap, "%s", consensus);
    update_last_callsign(st, out_word);
    return;
  }
  char best[16];
  if (try_itu_prefix_rescue(cand, best, sizeof(best))) {
    snprintf(out_word, out_cap, "%s", best);
    update_last_callsign(st, out_word);
    return;
  }
  int in_ctx = rolling_ends_with_call_context(st);
  if ((weak_or_qrm || !valid_shape || in_ctx) &&
      calldb_suggest_1char(cand, best, sizeof(best)) &&
      has_callsign_shape(best) &&
      (in_ctx || weak_or_qrm ||
       (st && st->last_callsign[0] != '\0' &&
        strcmp(st->last_callsign, cand) == 0))) {
    snprintf(out_word, out_cap, "%s", best);
    update_last_callsign(st, out_word);
    return;
  }
  if (valid_shape && strong_clean) {
    update_last_callsign(st, cand);
    return;
  }
  if (valid_shape && !weak_or_qrm) {
    update_last_callsign(st, cand);
    return;
  }
  if (in_ctx && (weak_or_qrm || !valid_shape) &&
      (calldb_suggest_morse(cand, best, sizeof(best)) ||
       (st && st->qrm_collision &&
        try_morse_2char_db_rescue(cand, best, sizeof(best))))) {
    snprintf(out_word, out_cap, "%s", best);
    update_last_callsign(st, out_word);
  } else if (valid_shape) {
    update_last_callsign(st, cand);
  }
}
