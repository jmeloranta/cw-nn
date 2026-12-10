#define _POSIX_C_SOURCE 200809L
#include "calldb.h"
#include "morse_emit_internal.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>

const char *encode_symbol(char c);

static int morse_char_dist(char a, char b) {
    if (a == b) return 0;
    const char *ma = encode_symbol(a), *mb = encode_symbol(b);
    if (!ma || !mb) return 99;
    int la = (int)strlen(ma), lb = (int)strlen(mb);
    int diff = (la > lb) ? (la - lb) : (lb - la);
    int m = (la < lb) ? la : lb;
    for (int i = 0; i < m; i++)
        if (ma[i] != mb[i]) diff++;
    return diff;
}

static int word_morse_dist(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la != lb || la < 4) return 99;
    int d = 0;
    for (size_t i = 0; i < la; i++) {
        d += morse_char_dist(a[i], b[i]);
        if (d > 3) return d;
    }
    return d;
}

static int is_call_candidate_loose(const char *w) {
    int len = (int)strlen(w);
    if (len < 4 || len > 9 || is_valid_cw_abbrev(w)) return 0;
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
    return (letters >= 2 && digits >= 1 && digits <= 2 && isalnum((unsigned char)w[0]) &&
            isalnum((unsigned char)w[len - 1]));
}

static int try_morse_2char_db_rescue(const char *w, char *out, size_t cap) {
    static const char alpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    size_t len = strlen(w);
    if (len < 4 || len > 7) return 0;
    char cand[16], best[16] = {0};
    int best_dist = 4, hits = 0;
    snprintf(cand, sizeof(cand), "%s", w);

    for (size_t i = 0; i < len; i++) {
        char orig_i = cand[i];
        for (size_t a = 0; alpha[a]; a++) {
            if (alpha[a] == orig_i) continue;
            int d1 = morse_char_dist(orig_i, alpha[a]);
            if (d1 > 2) continue;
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
                    if (alpha[b] == orig_j) continue;
                    int d2 = d1 + morse_char_dist(orig_j, alpha[b]);
                    if (d2 > 3) continue;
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

static int resolve_repeat_callsign(const StationTracker *st, const char *w, char *out, size_t cap) {
    if (!st || st->text_len < 4 || calldb_count() <= 0) return 0;
    char buf[TEXT_VIEW_LEN + 1];
    memcpy(buf, st->rolling_text, (size_t)st->text_len);
    buf[st->text_len] = '\0';

    char *saveptr = NULL;
    char *tok = strtok_r(buf, " ", &saveptr);
    while (tok) {
        if (strcmp(tok, w) != 0 && has_callsign_shape(tok) && calldb_exists(tok)) {
            if (word_morse_dist(tok, w) <= 3) {
                snprintf(out, cap, "%s", tok);
                return 1;
            }
        }
        tok = strtok_r(NULL, " ", &saveptr);
    }
    if (st->last_callsign[0] != '\0' && strcmp(st->last_callsign, w) != 0 && calldb_exists(st->last_callsign) &&
        word_morse_dist(st->last_callsign, w) <= 3) {
        snprintf(out, cap, "%s", st->last_callsign);
        return 1;
    }
    return 0;
}

static int rolling_ends_with_call_context(const StationTracker *st) {
    if (!st || st->text_len < 2) return 0;
    int end = st->text_len;
    while (end > 0 && st->rolling_text[end - 1] == ' ')
        end--;
    int start = end;
    while (start > 0 && st->rolling_text[start - 1] != ' ')
        start--;
    int len = end - start;
    if (len < 2 || len >= 16) return 0;
    char prev[16];
    memcpy(prev, st->rolling_text + start, (size_t)len);
    prev[len] = '\0';
    return (strcmp(prev, "CQ") == 0 || strcmp(prev, "DE") == 0 || strcmp(prev, "TU") == 0 ||
            strcmp(prev, "TEST") == 0 || strcmp(prev, "QRZ?") == 0 || has_callsign_shape(prev));
}

void update_last_callsign(StationTracker *st, const char *w) {
    if (!st || !w || !has_callsign_shape(w)) return;
    if (calldb_count() > 0 && !calldb_exists(w) && st->last_callsign[0] != '\0' && calldb_exists(st->last_callsign))
        return;
    snprintf(st->last_callsign, sizeof(st->last_callsign), "%s", w);
}

void correct_callsign_with_db(StationTracker *st, const char *in_word, char *out_word, size_t out_cap) {
    split_glued_contest_tokens(st, in_word, out_word, out_cap);
    if (strchr(out_word, ' ') != NULL || snap_contest_keyword(st, out_word, out_cap)) return;

    char cand[16];
    snprintf(cand, sizeof(cand), "%s", out_word);
    if (is_valid_cw_abbrev(cand) || calldb_count() <= 0 || !is_call_candidate_loose(cand)) return;

    if (has_callsign_shape(cand) && calldb_exists(cand)) {
        update_last_callsign(st, cand);
        return;
    }

    char consensus[16];
    if (resolve_repeat_callsign(st, cand, consensus, sizeof(consensus))) {
        snprintf(out_word, out_cap, "%s", consensus);
        update_last_callsign(st, out_word);
        return;
    }

    char best[16];
    int in_ctx = rolling_ends_with_call_context(st);
    if (calldb_suggest_1char(cand, best, sizeof(best)) ||
        (in_ctx &&
         (calldb_suggest_morse(cand, best, sizeof(best)) || try_morse_2char_db_rescue(cand, best, sizeof(best))))) {
        snprintf(out_word, out_cap, "%s", best);
        update_last_callsign(st, out_word);
    }
}
