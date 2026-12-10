#define _POSIX_C_SOURCE 200809L
#include "calldb.h"
#include "spotter_internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static int is_near_duplicate_call(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la < 4 || lb < 4) return 0;
    if (strcmp(a + la - 3, b + lb - 3) == 0) return 1;
    if (la == lb) {
        int diffs = 0;
        for (size_t i = 0; i < la; i++)
            if (a[i] != b[i]) diffs++;
        return diffs == 1;
    }
    if (la == lb + 1) return (strcmp(a + 1, b) == 0 || strncmp(a, b, lb) == 0);
    if (lb == la + 1) return (strcmp(b + 1, a) == 0 || strncmp(b, a, la) == 0);
    return 0;
}

static int call_in_db_or_base(const char *call) {
    if (calldb_exists(call)) return 1;
    const char *slash = strchr(call, '/');
    if (slash && (slash - call) >= 3) {
        char base[16];
        size_t len = (size_t)(slash - call);
        if (len >= sizeof(base)) len = sizeof(base) - 1;
        memcpy(base, call, len);
        base[len] = '\0';
        if (calldb_exists(base)) return 1;
    }
    return 0;
}

static void record_spot(DecoderState *state, const StationTracker *st, const char *call, const char *mode_tag,
                        int strong_ctx) {
    int in_db = call_in_db_or_base(call);
    if (state->strict_db && calldb_count() > 0 && !in_db) return;
    if (!in_db && calldb_count() > 0 && !strong_ctx) {
        if (strlen(call) < 4) return;
        int seen = 0;
        const char *p = st->rolling_text;
        size_t clen = strlen(call);
        while ((p = strstr(p, call)) != NULL) {
            seen++;
            p += clen;
        }
        if (seen < 2) return;
    }

    double freq_hz = st->kf_freq_hz;
    int wpm = (int)(1200.0 / st->est_dot_ms + 0.5);
    int b_idx = (st->tracked_bin >= 0 && st->tracked_bin < NUM_BINS) ? st->tracked_bin : 0;
    double nf = (state->local_noise_floor[b_idx] > 1e-6) ? state->local_noise_floor[b_idx] : st->env_low;
    double snr_ratio = (nf > 1e-6) ? (st->env_high / nf) : 1.0;
    int snr_db = (snr_ratio > 1.0) ? (int)(20.0 * log10(snr_ratio) - 12.0 + 0.5) : 1;
    if (snr_db < 1) snr_db = 1;
    if (snr_db > 60) snr_db = 60;

    int limit = (state->spot_count < MAX_SPOTS) ? state->spot_count : MAX_SPOTS;
    int upgrade_slot = -1;
    for (int i = 0; i < limit; i++) {
        double df = fabs(state->spots[i].freq_hz - freq_hz);
        if (strcmp(state->spots[i].callsign, call) == 0 && df < 150.0) {
            state->spots[i].snr_db = snr_db;
            state->spots[i].wpm = wpm;
            return;
        }
        size_t old_l = strlen(state->spots[i].callsign), new_l = strlen(call);
        int same_pfx = (df < 25.0 && old_l >= 4 && new_l >= 4 && strncmp(state->spots[i].callsign, call, 3) == 0);
        if ((df < 45.0 && is_near_duplicate_call(state->spots[i].callsign, call)) || same_pfx) {
            if (in_db && new_l > old_l &&
                (strncmp(call, state->spots[i].callsign, old_l) == 0 ||
                 strcmp(call + 1, state->spots[i].callsign) == 0)) {
                upgrade_slot = i;
                break;
            }
            return;
        }
        if (df < 45.0 && !in_db && state->spots[i].in_db) return;
    }

    time_t now = time(NULL);
    struct tm tm_buf;
    char ts[16];
    strftime(ts, sizeof(ts), "%H:%M:%S", localtime_r(&now, &tm_buf));

    int slot = (upgrade_slot >= 0) ? upgrade_slot : (state->spot_count++ % MAX_SPOTS);
    DxSpot *sp = &state->spots[slot];
    snprintf(sp->callsign, sizeof(sp->callsign), "%s", call);
    snprintf(sp->mode_tag, sizeof(sp->mode_tag), "%s", mode_tag);
    snprintf(sp->time_str, sizeof(sp->time_str), "%s", ts);
    sp->freq_hz = freq_hz;
    sp->wpm = wpm;
    sp->snr_db = snr_db;
    sp->in_db = in_db;

    const char *label = in_db ? "SPOT*" : "SPOT";
    if (state->dial_khz > 0.0) {
        snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
                 "[%s] [%-5s] %-10s @ %8.2f kHz | %2d WPM | %2d dB SNR | %s", ts, label, call,
                 state->dial_khz + (freq_hz / 1000.0), wpm, snr_db, mode_tag);
    } else {
        snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
                 "[%s] [%-5s] %-10s @ %6.1f Hz | %2d WPM | %2d dB SNR | %s", ts, label, call, freq_hz, wpm, snr_db,
                 mode_tag);
    }

    if (state->quiet_mode) {
        printf("%s\n", state->last_spot_banner);
        fflush(stdout);
    }
    if (state->log_file) {
        fprintf(state->log_file, "%s\n", state->last_spot_banner);
        fflush(state->log_file);
    }
    if (state->spot_file) {
        fprintf(state->spot_file, "%s\n", state->last_spot_banner);
        fflush(state->spot_file);
    }
}

void spotter_process_station_text(DecoderState *state, StationTracker *st) {
    if (!state || !st || !st->verified || st->text_len < 6) return;

    char buf[TEXT_VIEW_LEN + 1];
    memcpy(buf, st->rolling_text, (size_t)st->text_len);
    buf[st->text_len] = '\0';

    char *tokens[64];
    int n_tok = 0;
    char *saveptr = NULL;
    char *p = strtok_r(buf, " ", &saveptr);
    while (p && n_tok < 64) {
        tokens[n_tok++] = p;
        p = strtok_r(NULL, " ", &saveptr);
    }

    for (int i = 0; i < n_tok - 1; i++) {
        if (spot_is_valid_callsign(tokens[i]) && call_in_db_or_base(tokens[i]) &&
            (strcmp(tokens[i + 1], "TEST") == 0 || strcmp(tokens[i + 1], "QRZ?") == 0)) {
            int hits = 0;
            for (int k = 0; k < n_tok; k++)
                if (strcmp(tokens[k], tokens[i]) == 0) hits++;
            if (strlen(tokens[i]) >= 5 || hits >= 2) {
                record_spot(state, st, tokens[i], "TEST", 1);
                continue;
            }
        }
        if (i > 0 && strcmp(tokens[i], "DE") == 0 && spot_is_valid_callsign(tokens[i - 1]) &&
            spot_is_valid_callsign(tokens[i + 1]) && call_in_db_or_base(tokens[i + 1])) {
            record_spot(state, st, tokens[i + 1], "QSO", 1);
            continue;
        }
        int is_cq = (strcmp(tokens[i], "CQ") == 0 || strcmp(tokens[i], "TEST") == 0 || strcmp(tokens[i], "QRZ?") == 0);
        if (!is_cq) continue;

        int cand_idx = i + 1, skipped = 0, has_de = 0;
        const char *tag = (strcmp(tokens[i], "TEST") == 0) ? "TEST" : "CQ";
        while (cand_idx < n_tok && skipped < 4) {
            size_t tlen = strlen(tokens[cand_idx]);
            if (strcmp(tokens[cand_idx], "DE") == 0 || (!spot_is_valid_callsign(tokens[cand_idx]) && tlen >= 3 &&
                                                        strcmp(tokens[cand_idx] + tlen - 2, "DE") == 0)) {
                has_de = 1;
                cand_idx++;
                break;
            }
            if (strcmp(tokens[cand_idx], "CQ") == 0 || strcmp(tokens[cand_idx], "TEST") == 0 ||
                (!spot_is_valid_callsign(tokens[cand_idx]) && strncmp(tokens[cand_idx], "CQ", 2) == 0) ||
                spot_is_cq_modifier(tokens[cand_idx])) {
                if (strcmp(tokens[cand_idx], "SOTA") == 0 || strcmp(tokens[cand_idx], "POTA") == 0 ||
                    strcmp(tokens[cand_idx], "WWFF") == 0 || strcmp(tokens[cand_idx], "IOTA") == 0 ||
                    strcmp(tokens[cand_idx], "BOTA") == 0)
                    tag = tokens[cand_idx];
                cand_idx++;
                skipped++;
            } else
                break;
        }
        if (cand_idx >= n_tok) continue;

        const char *cand = tokens[cand_idx];
        if (!spot_is_valid_callsign(cand)) continue;
        if (cand_idx + 1 < n_tok &&
            (strcmp(tokens[cand_idx + 1], "5NN") == 0 || strcmp(tokens[cand_idx + 1], "599") == 0))
            continue;

        int confirmed = 0, has_end = 0;
        if (cand_idx + 1 < n_tok && strcmp(tokens[cand_idx + 1], cand) == 0) confirmed = 1;
        if (cand_idx + 1 < n_tok &&
            (strcmp(tokens[cand_idx + 1], "TEST") == 0 || strcmp(tokens[cand_idx + 1], "CQ") == 0 ||
             strcmp(tokens[cand_idx + 1], "K") == 0 || strcmp(tokens[cand_idx + 1], "Z") == 0 ||
             strcmp(tokens[cand_idx + 1], "PSE") == 0 || strcmp(tokens[cand_idx + 1], "AR") == 0)) {
            confirmed = 1;
            has_end = 1;
        }
        if (cand_idx > 0 && strcmp(tokens[cand_idx - 1], cand) == 0) confirmed = 1;
        if (cand_idx + 2 < n_tok && strcmp(tokens[cand_idx + 1], "CQ") == 0 &&
            strcmp(tokens[cand_idx + 2], "TEST") == 0)
            confirmed = 1;

        if (!confirmed && call_in_db_or_base(cand)) {
            int hits = 0;
            for (int k = 0; k < n_tok; k++)
                if (strcmp(tokens[k], cand) == 0) hits++;
            if (hits >= 2 || cand_idx == n_tok - 1 ||
                (i > 0 && (strcmp(tokens[i - 1], "TU") == 0 || strcmp(tokens[i - 1], "R") == 0))) {
                confirmed = 1;
            }
        }
        if (confirmed) record_spot(state, st, cand, tag, has_de && has_end);
    }
}
