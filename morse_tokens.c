#include "calldb.h"
#include "morse_emit_internal.h"
#include "nn_morse.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>

const char *encode_symbol(char c);

int has_callsign_shape(const char *w) {
  int len = (int)strlen(w);
  if (len < 4 || len > 10)
    return 0;
  if (strcmp(w, "TEST") == 0 || strcmp(w, "POTA") == 0 ||
      strcmp(w, "SOTA") == 0 || strcmp(w, "IOTA") == 0 ||
      strcmp(w, "QRZ?") == 0 || strcmp(w, "5NN") == 0 ||
      strcmp(w, "599") == 0 || strcmp(w, "579") == 0 || strcmp(w, "559") == 0)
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
  if (isdigit((unsigned char)w[0]) && isdigit((unsigned char)w[1]))
    return 0;
  return (letters >= 2 && digits >= 1 && isalnum((unsigned char)w[0]) &&
          isalnum((unsigned char)w[len - 1]));
}

int is_valid_cw_abbrev(const char *w) {
  static const char *abbrevs[] = {
      "CQ",   "DE",   "TU",   "73",   "88",   "5NN",  "599",  "579", "559",
      "TEST", "RST",  "QRZ",  "QRZ?", "QTH",  "QSL",  "QRM",  "QRN", "QSB",
      "QRP",  "QRS",  "QRQ",  "AGN",  "NR",   "BK",   "KN",   "SK",  "AR",
      "AS",   "CL",   "VA",   "PSE",  "GA",   "GE",   "GM",   "GN",  "GL",
      "GD",   "HI",   "HW",   "NO",   "OK",   "RR",   "R",    "K",   "UP",
      "OP",   "NAME", "WX",   "RIG",  "ANT",  "PWR",  "FER",  "FB",  "OM",
      "YL",   "ES",   "UR",   "TNX",  "TKS",  "CPY",  "SRI",  "HR",  "BTU",
      "TX",   "QSO",  "HERE", "DX",   "POTA", "SOTA", "IOTA", "WW",  "WPX",
      "FD",   "NA",   "EU",   "SA",   "OC",   "AF",   "JA"};
  for (size_t i = 0; i < sizeof(abbrevs) / sizeof(abbrevs[0]); i++) {
    if (strcmp(w, abbrevs[i]) == 0)
      return 1;
  }
  return 0;
}

static int is_hamming_one(const char *a, const char *b) {
  size_t la = strlen(a), lb = strlen(b);
  if (la != lb || la < 3)
    return 0;
  int diffs = 0;
  for (size_t i = 0; i < la; i++)
    if (a[i] != b[i])
      diffs++;
  return (la == 3) ? (diffs == 0) : (diffs <= 1);
}

static int recover_clipped_initial_call(const char *w, char *out, size_t cap) {
  if (nn_morse_get_beam_mode() == NN_BEAM_MODE_GENERAL)
    return 0;
  size_t len = strlen(w);
  if (calldb_count() <= 0 || len < 3 || len > 6 || calldb_exists(w) ||
      is_valid_cw_abbrev(w))
    return 0;
  if (len == 3 && (w[0] == 'O' || w[0] == 'T' || w[0] == 'M') &&
      isalpha((unsigned char)w[1]) && isalpha((unsigned char)w[2])) {
    static const char *const pfx1[] = {"W1", "K1", "N1"};
    char best3[16] = {0};
    int hits3 = 0;
    for (size_t i = 0; i < 3; i++) {
      char cand[16];
      snprintf(cand, sizeof(cand), "%s%s", pfx1[i], w + 1);
      if (has_callsign_shape(cand) && calldb_exists(cand)) {
        snprintf(best3, sizeof(best3), "%s", cand);
        if (++hits3 > 1)
          return 0;
      }
    }
    if (hits3 == 1) {
      snprintf(out, cap, "%s", best3);
      return 1;
    }
    return 0;
  }
  if (len < 4 || !isalpha((unsigned char)w[0]) || !isdigit((unsigned char)w[1]))
    return 0;
  static const char dah_starts[] = {'O', 'T', 'M', 'N', 'K', 'D', 'G'};
  char best[16] = {0};
  int hits = 0;
  for (size_t i = 0; i < sizeof(dah_starts); i++) {
    char cand[16];
    snprintf(cand, sizeof(cand), "%c%s", dah_starts[i], w);
    if (has_callsign_shape(cand) && calldb_exists(cand)) {
      snprintf(best, sizeof(best), "%s", cand);
      if (++hits > 1)
        return 0;
    }
  }
  if (hits == 1) {
    snprintf(out, cap, "%s", best);
    return 1;
  }
  return 0;
}

void split_glued_contest_tokens(const StationTracker *st, const char *in_word,
                                char *out_word, size_t out_cap) {
  int use_scp = (nn_morse_get_beam_mode() != NN_BEAM_MODE_GENERAL) &&
                (calldb_count() > 0);
  if ((in_word[0] == 'E' || in_word[0] == 'T') &&
      (strncmp(in_word + 1, "TEST", 4) == 0 ||
       strncmp(in_word + 1, "CQ", 2) == 0 ||
       strncmp(in_word + 1, "TU", 2) == 0))
    in_word++;
  size_t len = strlen(in_word);
  if (st && st->last_callsign[0] != '\0' &&
      (strcmp(in_word, "NST") == 0 || strcmp(in_word, "TST") == 0)) {
    snprintf(out_word, out_cap, "TEST");
    return;
  }
  if ((in_word[0] == 'E' || in_word[0] == 'T') && len >= 9 && (len % 2) == 1 &&
      (!use_scp || !calldb_exists(in_word))) {
    size_t half = (len - 1) / 2;
    if (half >= 4 && half <= 7 &&
        strncmp(in_word + 1, in_word + 1 + half, half) == 0) {
      in_word++;
      len--;
    }
  }

  if (strcmp(in_word, "CQTEST") == 0) {
    snprintf(out_word, out_cap, "CQ TEST");
    return;
  }
  if (len >= 5 && len <= 6 && isdigit((unsigned char)in_word[0]) &&
      isdigit((unsigned char)in_word[1]) &&
      (strcmp(in_word + len - 3, "5NN") == 0 ||
       strcmp(in_word + len - 3, "ENN") == 0)) {
    snprintf(out_word, out_cap, "%.*s 5NN", (int)(len - 3), in_word);
    return;
  }
  if (len >= 6 && (len % 2) == 0 && (!use_scp || !calldb_exists(in_word))) {
    size_t half = len / 2;
    char left[16] = {0}, right[16] = {0};
    if (half < sizeof(left)) {
      memcpy(left, in_word, half);
      memcpy(right, in_word + half, half);
      int half_scp = (use_scp && half >= 4 &&
                      ((has_callsign_shape(left) && calldb_exists(left)) ||
                       (has_callsign_shape(right) && calldb_exists(right))));
      if (half_scp || is_hamming_one(left, right) ||
          (st && st->last_callsign[0] != '\0' &&
           strlen(st->last_callsign) == half &&
           (is_hamming_one(left, st->last_callsign) ||
            is_hamming_one(right, st->last_callsign)))) {
        snprintf(out_word, out_cap, "%s %s", left, right);
        return;
      }
    }
  }
  const char *prefixes[] = {"CQTEST", "TEST", "5NN", "599", "SNN", "ENN",
                            "TU",     "73",   "88",  "DE",  "CQ",  "ES"};
  int whole_in_db = (use_scp && has_callsign_shape(in_word) && calldb_exists(in_word));
  for (size_t i = 0; !whole_in_db && i < sizeof(prefixes) / sizeof(prefixes[0]); i++) {
    size_t plen = strlen(prefixes[i]);
    if (strncmp(in_word, prefixes[i], plen) == 0 && len >= plen + 1) {
      const char *rest = in_word + plen;
      if (i == 0)
        snprintf(out_word, out_cap, "CQ TEST %s", rest);
      else
        snprintf(out_word, out_cap, "%s %s",
                 (i == 4 || i == 5) ? "5NN" : prefixes[i], rest);
      return;
    }
  }
  if (!whole_in_db && in_word[0] == 'B' && len >= 5 &&
      has_callsign_shape(in_word + 1) &&
      (calldb_count() <= 0 || calldb_exists(in_word + 1) ||
       !has_callsign_shape(in_word))) {
    snprintf(out_word, out_cap, "DE %s", in_word + 1);
    return;
  }
  if (len >= 4 && len <= 5 && isdigit((unsigned char)in_word[0]) &&
      isdigit((unsigned char)in_word[1]) &&
      strcmp(in_word + len - 2, "TU") == 0) {
    snprintf(out_word, out_cap, "%.*s TU", (int)(len - 2), in_word);
    return;
  }
  if (len >= 7 && isdigit((unsigned char)in_word[0]) &&
      isdigit((unsigned char)in_word[1]) &&
      strncmp(in_word + 2, "TU", 2) == 0) {
    snprintf(out_word, out_cap, "%.2s TU %s", in_word, in_word + 4);
    return;
  }
  const char *mid_tu = (len >= 8) ? strstr(in_word + 2, "TU") : NULL;
  if (mid_tu && (!use_scp || !calldb_exists(in_word)) &&
      strlen(mid_tu + 2) >= 4 && has_callsign_shape(mid_tu + 2)) {
    snprintf(out_word, out_cap, "%.*s TU %s", (int)(mid_tu - in_word), in_word,
             mid_tu + 2);
    return;
  }
  if (strncmp(in_word, "NN", 2) == 0 && len >= 4 && len <= 5 &&
      isdigit((unsigned char)in_word[2])) {
    snprintf(out_word, out_cap, "5NN %s", in_word + 2);
    return;
  }
  const char *mid_rst[] = {"5NN", "599", "VNN", "HNN", "ENN", "SNN"};
  for (size_t i = 0; i < 6; i++) {
    const char *hit = strstr(in_word + 1, mid_rst[i]);
    if (hit && len >= 6 && (size_t)(hit - in_word) >= 3) {
      char left_call[16];
      snprintf(left_call, sizeof(left_call), "%.*s", (int)(hit - in_word),
               in_word);
      if (has_callsign_shape(left_call) ||
          (strlen(left_call) >= 4 && isalpha((unsigned char)left_call[0]))) {
        const char *norm_rst = (i >= 2) ? "5NN" : mid_rst[i];
        if (hit[3] != '\0')
          snprintf(out_word, out_cap, "%s %s %s", left_call, norm_rst, hit + 3);
        else
          snprintf(out_word, out_cap, "%s %s", left_call, norm_rst);
        return;
      }
    }
  }
  const char *short_rst[] = {"FN", "SN", "HN", "NN"};
  for (size_t i = 0; len >= 8 && i < 4; i++) {
    const char *hit = strstr(in_word + 3, short_rst[i]);
    if (hit && (size_t)(hit - in_word) >= 4 && (size_t)(hit - in_word) <= 6 &&
        isdigit((unsigned char)hit[2]) && isdigit((unsigned char)hit[3]) &&
        hit[4] == '\0') {
      char left_call[16];
      snprintf(left_call, sizeof(left_call), "%.*s", (int)(hit - in_word),
               in_word);
      if (has_callsign_shape(left_call)) {
        snprintf(out_word, out_cap, "%s 5NN %s", left_call, hit + 2);
        return;
      }
    }
  }
  if (len >= 6 && len <= 9 && strchr(in_word, '/') == NULL &&
      (calldb_count() <= 0 || !calldb_exists(in_word))) {
    static const char *call_tails[] = {"KN", "GN", "GE", "GM", "GA", "GL",
                                       "TU", "73", "SK", "AR", "DE", "BK"};
    for (size_t i = 0; i < sizeof(call_tails) / sizeof(call_tails[0]); i++) {
      if (strcmp(in_word + len - 2, call_tails[i]) == 0) {
        char base_call[16];
        snprintf(base_call, sizeof(base_call), "%.*s", (int)(len - 2), in_word);
        if (has_callsign_shape(base_call) &&
            (!use_scp || calldb_exists(base_call))) {
          snprintf(out_word, out_cap, "%s %s", base_call, call_tails[i]);
          return;
        }
      }
    }
  }
  if (use_scp && len >= 5 && len <= 9 && !calldb_exists(in_word)) {
    if (in_word[len - 1] == 'K') {
      char base_call[16];
      snprintf(base_call, sizeof(base_call), "%.*s", (int)(len - 1), in_word);
      if (has_callsign_shape(base_call) && calldb_exists(base_call)) {
        snprintf(out_word, out_cap, "%s K", base_call);
        return;
      }
    }
    if (len >= 6 && (strcmp(in_word + len - 2, "5N") == 0 ||
                     strcmp(in_word + len - 2, "59") == 0)) {
      char base_call[16];
      snprintf(base_call, sizeof(base_call), "%.*s", (int)(len - 2), in_word);
      if (has_callsign_shape(base_call) && calldb_exists(base_call)) {
        snprintf(out_word, out_cap, "%s %s", base_call,
                 (in_word[len - 1] == 'N') ? "5NN" : "599");
        return;
      }
    }
    static const char *garbled_test[] = {"NST", "EST", "TST"};
    for (size_t i = 0; i < 3; i++) {
      if (len >= 7 && strcmp(in_word + len - 3, garbled_test[i]) == 0) {
        char base_call[16];
        snprintf(base_call, sizeof(base_call), "%.*s", (int)(len - 3), in_word);
        if (has_callsign_shape(base_call) && calldb_exists(base_call)) {
          snprintf(out_word, out_cap, "%s TEST", base_call);
          return;
        }
      }
    }
  }
  if ((strncmp(in_word, "5NN", 3) == 0 || strncmp(in_word, "5NT", 3) == 0 ||
       strncmp(in_word, "599", 3) == 0) &&
      len >= 5 && len <= 6 && isdigit((unsigned char)in_word[3]) &&
      isdigit((unsigned char)in_word[4]) && in_word[5] == '\0') {
    snprintf(out_word, out_cap, "%s %.2s", (in_word[1] == '9') ? "599" : "5NN",
             in_word + 3);
    return;
  }
  if (use_scp && len >= 9 && !calldb_exists(in_word)) {
    static const char *seps[] = {"TEST", "TU", "CQ", "DE"};
    for (size_t si = 0; si < 4; si++) {
      size_t slen = strlen(seps[si]);
      const char *hit = strstr(in_word + 4, seps[si]);
      if (hit && (size_t)(hit - in_word) <= 7 && strlen(hit + slen) >= 4 &&
          strlen(hit + slen) <= 7) {
        char lcall[16], rcall[16];
        snprintf(lcall, sizeof(lcall), "%.*s", (int)(hit - in_word), in_word);
        snprintf(rcall, sizeof(rcall), "%s", hit + slen);
        if (has_callsign_shape(lcall) && calldb_exists(lcall) &&
            has_callsign_shape(rcall) && calldb_exists(rcall)) {
          snprintf(out_word, out_cap, "%s %s %s", lcall, seps[si], rcall);
          return;
        }
      }
    }
    if (len >= 12 && strcmp(in_word + len - 4, "TEST") == 0 &&
        ((len - 4) % 2) == 0) {
      size_t half = (len - 4) / 2;
      if (half >= 4 && half <= 7 &&
          strncmp(in_word, in_word + half, half) == 0) {
        char call[16];
        snprintf(call, sizeof(call), "%.*s", (int)half, in_word);
        if (has_callsign_shape(call) && calldb_exists(call)) {
          snprintf(out_word, out_cap, "%s %s TEST", call, call);
          return;
        }
      }
    }
  }
  if (strcmp(in_word, "CONTEST") != 0 && !(use_scp && calldb_exists(in_word))) {
    const char *suffixes[] = {"TEST", "5NN", "599", "VNN", "HNN", "ENN", "SNN"};
    for (size_t i = 0; i < 7; i++) {
      size_t slen = strlen(suffixes[i]);
      if (len >= slen + 3 && strcmp(in_word + len - slen, suffixes[i]) == 0) {
        snprintf(out_word, out_cap, "%.*s %s", (int)(len - slen), in_word,
                 (i >= 3) ? "5NN" : suffixes[i]);
        return;
      }
    }
  }
  if (use_scp && len >= 6 && len <= 12 && !calldb_exists(in_word) &&
      (len >= 8 || isdigit((unsigned char)in_word[0]) || !has_callsign_shape(in_word))) {
    for (size_t clen = 6; clen >= 4; clen--) {
      if (len < clen + 2)
        continue;
      const char *tail = in_word + (len - clen);
      if (has_callsign_shape(tail) && calldb_exists(tail)) {
        snprintf(out_word, out_cap, "%.*s %s", (int)(len - clen), in_word,
                 tail);
        return;
      }
    }
  }
  if (recover_clipped_initial_call(in_word, out_word, out_cap))
    return;
  snprintf(out_word, out_cap, "%s", in_word);
}

static int encode_word_elems(const char *w, char *out, size_t cap) {
  size_t p = 0;
  for (size_t i = 0; w[i] != '\0'; i++) {
    const char *sym = encode_symbol(w[i]);
    if (!sym)
      return 0;
    size_t sl = strlen(sym);
    if (p + sl >= cap)
      return 0;
    memcpy(out + p, sym, sl);
    p += sl;
  }
  out[p] = '\0';
  return (int)p;
}
static int elem_dist_le1(const char *a, int l1, const char *b, int l2) {
  if (l1 == l2) {
    int d = 0;
    for (int i = 0; i < l1; i++)
      if (a[i] != b[i])
        d++;
    return d <= 1;
  }
  if (l1 - l2 != 1 && l2 - l1 != 1)
    return 0;
  const char *s = (l1 < l2) ? a : b, *l = (l1 < l2) ? b : a;
  int ls = (l1 < l2) ? l1 : l2, ll = (l1 < l2) ? l2 : l1, i = 0, j = 0, ed = 0;
  while (i < ls && j < ll) {
    if (s[i] != l[j]) {
      if (++ed > 1)
        return 0;
      j++;
    } else {
      i++;
      j++;
    }
  }
  return 1;
}
int snap_contest_keyword(const StationTracker *st, char *word, size_t cap) {
  if (nn_morse_get_beam_mode() == NN_BEAM_MODE_GENERAL)
    return 0;
  if (!st || !st->verified || is_valid_cw_abbrev(word) ||
      has_callsign_shape(word))
    return 0;
  if (calldb_count() > 0 && calldb_exists(word))
    return 0;
  if ((strcmp(word, "IK") == 0 || strcmp(word, "UK") == 0) &&
      (strstr(st->log_buf, "73 ") != NULL ||
       strstr(st->log_buf, "TU ") != NULL)) {
    snprintf(word, cap, "SK");
    return 1;
  }
  size_t wlen = strlen(word);
  if (wlen < 3 || wlen > 8)
    return 0;
  char m_in[64];
  int l1 = encode_word_elems(word, m_in, sizeof(m_in));
  if (l1 < 5)
    return 0;
  static const char *targets[] = {"TEST", "POTA", "SOTA", "CONTEST",
                                  "PSE",  "599",  "579",  "5NN"};
  for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); i++) {
    size_t tlen = strlen(targets[i]);
    if (wlen + 1 < tlen || tlen + 1 < wlen)
      continue;
    char m_tgt[64];
    int l2 = encode_word_elems(targets[i], m_tgt, sizeof(m_tgt));
    if (l2 >= 5 && elem_dist_le1(m_in, l1, m_tgt, l2)) {
      snprintf(word, cap, "%s", targets[i]);
      return 1;
    }
  }
  return 0;
}
