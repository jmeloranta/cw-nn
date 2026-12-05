#include "spotter_internal.h"
#include "calldb.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>

static int is_near_duplicate_call(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    if (la != lb || la < 4) return 0;
    int diffs = 0;
    for (size_t i = 0; i < la; i++) if (a[i] != b[i]) diffs++;
    return diffs == 1;
}

static void record_spot(DecoderState *state, const StationTracker *st, const char *call, const char *mode_tag) {
    int in_db = calldb_exists(call);
    if (state->strict_db && calldb_count() > 0 && !in_db) return;
    if (!in_db && calldb_count() > 0) {
        if (strlen(call) < 4) return;
        int seen = 0;
        const char *p = st->rolling_text;
        size_t clen = strlen(call);
        while ((p = strstr(p, call)) != NULL) { seen++; p += clen; }
        if (seen < 2) return;
    }

    double freq_hz = st->kf_freq_hz;
    int wpm = (int)(1200.0 / st->est_dot_ms + 0.5);
    double snr_ratio = (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
    int snr_db = (snr_ratio > 1.0) ? (int)(20.0 * log10(snr_ratio) + 0.5) : 0;
    if (snr_db < 1) snr_db = 1;
    if (snr_db > 60) snr_db = 60;

    int limit = (state->spot_count < MAX_SPOTS) ? state->spot_count : MAX_SPOTS;
    for (int i = 0; i < limit; i++) {
        double df = fabs(state->spots[i].freq_hz - freq_hz);
        if (strcmp(state->spots[i].callsign, call) == 0 && df < 150.0) {
            state->spots[i].snr_db = snr_db;
            state->spots[i].wpm = wpm;
            return;
        }
        if (df < 45.0 && (is_near_duplicate_call(state->spots[i].callsign, call) || (!in_db && state->spots[i].in_db))) {
            return;
        }
    }

    time_t now = time(NULL);
    char ts[16];
    strftime(ts, sizeof(ts), "%H:%M:%S", localtime(&now));

    int slot = state->spot_count % MAX_SPOTS;
    state->spot_count++;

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
                 "[%s] [%-5s] %-10s @ %8.2f kHz | %2d WPM | %2d dB SNR | %s",
                 ts, label, call, state->dial_khz + (freq_hz / 1000.0), wpm, snr_db, mode_tag);
    } else {
        snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
                 "[%s] [%-5s] %-10s @ %6.1f Hz | %2d WPM | %2d dB SNR | %s",
                 ts, label, call, freq_hz, wpm, snr_db, mode_tag);
    }

    if (state->quiet_mode) { printf("%s\n", state->last_spot_banner); fflush(stdout); }
    if (state->log_file) { fprintf(state->log_file, "%s\n", state->last_spot_banner); fflush(state->log_file); }
    if (state->spot_file) { fprintf(state->spot_file, "%s\n", state->last_spot_banner); fflush(state->spot_file); }
}

void spotter_process_station_text(DecoderState *state, StationTracker *st) {
    if (!state || !st || !st->verified || st->text_len < 6) return;

    char buf[TEXT_VIEW_LEN + 1];
    memcpy(buf, st->rolling_text, st->text_len);
    buf[st->text_len] = '\0';

    char *tokens[64];
    int n_tok = 0;
    char *p = strtok(buf, " ");
    while (p && n_tok < 64) { tokens[n_tok++] = p; p = strtok(NULL, " "); }

    for (int i = 0; i < n_tok - 1; i++) {
        int is_cq = (strcmp(tokens[i], "CQ") == 0 || strcmp(tokens[i], "TEST") == 0 || strcmp(tokens[i], "QRZ?") == 0);
        if (!is_cq) continue;

        int cand_idx = i + 1, skipped = 0;
        while (cand_idx < n_tok && skipped < 4) {
            if (strcmp(tokens[cand_idx], "DE") == 0) { cand_idx++; break; }
            if (strcmp(tokens[cand_idx], "CQ") == 0 || strcmp(tokens[cand_idx], "TEST") == 0 ||
                spot_is_cq_modifier(tokens[cand_idx])) {
                cand_idx++; skipped++;
            } else break;
        }
        if (cand_idx >= n_tok) continue;

        const char *cand = tokens[cand_idx];
        if (!spot_is_valid_callsign(cand)) continue;
        if (cand_idx + 1 < n_tok && (strcmp(tokens[cand_idx + 1], "5NN") == 0 || strcmp(tokens[cand_idx + 1], "599") == 0)) continue;

        int confirmed = 0;
        if (cand_idx + 1 < n_tok && strcmp(tokens[cand_idx + 1], cand) == 0) confirmed = 1;
        if (cand_idx + 1 < n_tok && (strcmp(tokens[cand_idx + 1], "TEST") == 0 || strcmp(tokens[cand_idx + 1], "CQ") == 0 ||
            strcmp(tokens[cand_idx + 1], "K") == 0 || strcmp(tokens[cand_idx + 1], "Z") == 0 ||
            strcmp(tokens[cand_idx + 1], "PSE") == 0 || strcmp(tokens[cand_idx + 1], "AR") == 0)) confirmed = 1;
        if (cand_idx > 0 && strcmp(tokens[cand_idx - 1], cand) == 0) confirmed = 1;
        if (cand_idx + 2 < n_tok && strcmp(tokens[cand_idx + 1], "CQ") == 0 && strcmp(tokens[cand_idx + 2], "TEST") == 0) confirmed = 1;

        if (!confirmed && calldb_exists(cand)) {
            int hits = 0;
            for (int k = 0; k < n_tok; k++) if (strcmp(tokens[k], cand) == 0) hits++;
            if (hits >= 2 || cand_idx == n_tok - 1 || (i > 0 && (strcmp(tokens[i - 1], "TU") == 0 || strcmp(tokens[i - 1], "R") == 0))) {
                confirmed = 1;
            }
        }
        if (confirmed) record_spot(state, st, cand, (strcmp(tokens[i], "TEST") == 0) ? "TEST" : "CQ");
    }
}
