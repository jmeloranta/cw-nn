#include "morse_emit_internal.h"
#include "calldb.h"
#include <stdio.h>
#include <string.h>
#include <ctype.h>

const char *encode_symbol(char c);

static int is_hamming_one_call(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la != lb || la < 4) return 0;
    int diffs = 0;
    for (size_t i = 0; i < la; i++) if (a[i] != b[i]) diffs++;
    return diffs <= 1;
}

static int word_to_morse(const char *w, char *out_morse, size_t cap) {
    size_t pos = 0;
    for (size_t i = 0; w[i] != '\0'; i++) {
        const char *p = encode_symbol(w[i]);
        if (!p) return 0;
        size_t plen = strlen(p);
        if (pos + plen >= cap) return 0;
        memcpy(out_morse + pos, p, plen);
        pos += plen;
    }
    out_morse[pos] = '\0';
    return (int)pos;
}

static int morse_edit_dist_le(const char *a, int l1, const char *b, int l2, int max_ed) {
    if (l1 <= 0 || l2 <= 0) return 0;
    int diff_len = l1 - l2;
    if (diff_len < 0) diff_len = -diff_len;
    if (diff_len > max_ed) return 0;
    int dp[65];
    if (l2 > 64) l2 = 64;
    for (int j = 0; j <= l2; j++) dp[j] = j;
    for (int i = 1; i <= l1 && i <= 64; i++) {
        int prev = dp[0];
        dp[0] = i;
        for (int j = 1; j <= l2; j++) {
            int tmp = dp[j];
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            int del = dp[j] + 1, ins = dp[j - 1] + 1, sub = prev + cost;
            int best = (del < ins) ? del : ins;
            dp[j] = (sub < best) ? sub : best;
            prev = tmp;
        }
    }
    return dp[l2] <= max_ed;
}

static int shares_call_anchor(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la < 4 || lb < 4) return 0;
    char da = '\0', db = '\0';
    for (size_t i = 0; i < la; i++) if (isdigit((unsigned char)a[i])) { da = a[i]; break; }
    for (size_t i = 0; i < lb; i++) if (isdigit((unsigned char)b[i])) { db = b[i]; break; }
    if (!da || da != db) return 0;
    return (a[0] == b[0] || a[la - 1] == b[lb - 1]);
}

static int has_running_prefix_in_context(const StationTracker *st) {
    if (!st || st->text_len < 2) return 0;
    const char *tail = (st->text_len > 24) ? (st->rolling_text + st->text_len - 24) : st->rolling_text;
    return (strstr(tail, "CQ") != NULL || strstr(tail, "TEST") != NULL ||
            strstr(tail, "DE") != NULL || strstr(tail, "TU") != NULL);
}

static void upgrade_prior_call_in_buffer(char *buf, int *len, int cap, const char *old_c, const char *new_c) {
    char *hit = strstr(buf, old_c);
    if (!hit) return;
    size_t old_l = strlen(old_c), new_l = strlen(new_c);
    int delta = (int)new_l - (int)old_l;
    if (*len + delta >= cap) return;
    memmove(hit + new_l, hit + old_l, strlen(hit + old_l) + 1);
    memcpy(hit, new_c, new_l);
    *len += delta;
}

static void update_last_callsign(StationTracker *st, const char *call) {
    if (st && (st->last_callsign[0] == '\0' ||
               has_running_prefix_in_context(st) ||
               strstr(st->rolling_text, call) != NULL)) {
        snprintf(st->last_callsign, sizeof(st->last_callsign), "%s", call);
    }
}

void correct_callsign_with_db(StationTracker *st, const char *in_word, char *out_word, size_t out_cap) {
    split_glued_contest_tokens(st, in_word, out_word, out_cap);
    if (strchr(out_word, ' ') != NULL || snap_contest_keyword(st, out_word, out_cap)) return;

    if (has_callsign_shape(out_word) && calldb_count() > 0 && !calldb_exists(out_word)) {
        char db_hit[16];
        if (calldb_suggest_1char(out_word, db_hit, sizeof(db_hit))) {
            char m1[64], m2[64];
            int l1 = word_to_morse(out_word, m1, sizeof(m1));
            int l2 = word_to_morse(db_hit, m2, sizeof(m2));
            if (morse_edit_dist_le(m1, l1, m2, l2, 1)) snprintf(out_word, out_cap, "%s", db_hit);
        }
    }

    if (st && st->last_callsign[0] != '\0' && strcmp(out_word, st->last_callsign) != 0 && strlen(out_word) >= 4) {
        char m_in[64], m_last[64];
        int l1 = word_to_morse(out_word, m_in, sizeof(m_in));
        int l2 = word_to_morse(st->last_callsign, m_last, sizeof(m_last));
        if (morse_edit_dist_le(m_in, l1, m_last, l2, 1)) {
            if (l1 > l2 && has_callsign_shape(out_word)) {
                upgrade_prior_call_in_buffer(st->log_buf, &st->log_idx, (int)sizeof(st->log_buf), st->last_callsign, out_word);
                upgrade_prior_call_in_buffer(st->rolling_text, &st->text_len, TEXT_VIEW_LEN, st->last_callsign, out_word);
                snprintf(st->last_callsign, sizeof(st->last_callsign), "%s", out_word);
                return;
            }
            snprintf(out_word, out_cap, "%s", st->last_callsign);
            return;
        }
        int not_in_db = (calldb_count() <= 0 || !calldb_exists(out_word));
        if (not_in_db && shares_call_anchor(out_word, st->last_callsign) &&
            morse_edit_dist_le(m_in, l1, m_last, l2, 2)) {
            snprintf(out_word, out_cap, "%s", st->last_callsign);
            return;
        }
        if (l1 <= l2 && is_hamming_one_call(out_word, st->last_callsign)) {
            snprintf(out_word, out_cap, "%s", st->last_callsign);
            return;
        }
    }
    if (has_callsign_shape(out_word)) update_last_callsign(st, out_word);
}
