#include "speed_lock_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static void estimate_bimodal_dot_speed(StationTracker *st, const double *durs, int count) {
    if (count >= 6) {
        durs++;
        count--;
    }
    if (count < 4) return;

    double dah_est = 0.0;
    double best = find_bimodal_timing(durs, count, 24.0, 130.0, -1.0, &dah_est);
    if (best > 0.0) {
        st->est_dot_ms = best;
        st->est_dah_ms = dah_est;
        st->est_char_gap_ms = best * 3.0;
    } else {
        double sorted[32];
        int n = 0;
        for (int i = 0; i < count && n < 32; i++) if (durs[i] >= 20.0) sorted[n++] = durs[i];
        if (n >= 4) {
            qsort(sorted, n, sizeof(double), compare_doubles);
            double q25 = sorted[n / 4];
            if (q25 >= 24.0 && q25 <= 125.0) {
                st->est_dot_ms = q25;
                st->est_dah_ms = q25 * 3.0;
                st->est_char_gap_ms = q25 * 3.0;
            }
        }
    }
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
        double cap = st->est_dot_ms * ((st->est_dot_ms >= 42.0) ? 5.4 : 4.8);
        if (med > cap) med = cap;
        if (med > st->est_char_gap_ms) st->est_char_gap_ms = med;
    }
}

void redecode_early_characters(DecoderState *state, StationTracker *st) {
    if (!st || st->early_redecoded || st->early_buf_len < 6) return;

    estimate_bimodal_dot_speed(st, st->early_elem_durs, st->early_buf_len);
    estimate_early_char_gap(st);
    st->locked_dot_ms = st->est_dot_ms;

    if (!st->verified) {
        st->text_len = 0;
        st->rolling_text[0] = '\0';
        st->log_idx = 0;
        st->log_buf[0] = '\0';
        st->valid_elements = 0;
    }

    double word_durs[32], word_gaps[32];
    int wlen = 0;
    double lead_gap = st->early_elem_gaps[0];
    double mult = (st->est_char_gap_ms > st->est_dot_ms * 3.4) ? 1.34 : 1.22;
    double word_gap_thresh = (st->est_char_gap_ms * mult > st->est_dot_ms * 3.25)
                             ? (st->est_char_gap_ms * mult) : (st->est_dot_ms * 3.25);

    int use_nn = (state->use_nn_decoder && nn_morse_weights_loaded());
    nn_morse_bind_viterbi(use_nn ? &st->nn : NULL);
    for (int i = 0; i < st->early_buf_len; i++) {
        if (i > 0 && st->early_elem_gaps[i] >= word_gap_thresh && wlen > 0) {
            char decoded_word[64];
            double local_dah = st->est_dah_ms;
            double local_dot = (wlen >= 7)
                ? find_bimodal_timing(word_durs, wlen, st->est_dot_ms * 0.72, st->est_dot_ms * 1.32, st->est_dot_ms, &local_dah)
                : st->est_dot_ms;
            double local_cgap = (st->est_char_gap_ms > local_dot * 3.4) ? st->est_char_gap_ms : (local_dot * 3.0);
            if (local_dot == st->est_dot_ms) local_dah = st->est_dah_ms;

            double win_dot = local_dot, win_dah = local_dah;
            decode_with_speed_hypotheses(word_durs, word_gaps, wlen, local_dot, local_dah,
                                         local_cgap, lead_gap, decoded_word, sizeof(decoded_word),
                                         &win_dot, &win_dah);
            if (wlen >= 4) {
                st->est_dot_ms = 0.70 * st->est_dot_ms + 0.30 * win_dot;
                st->est_dah_ms = 0.70 * st->est_dah_ms + 0.30 * win_dah;
            }
            int all_dits = (wlen <= 3);
            for (int k = 0; k < wlen && all_dits; k++) {
                if (word_durs[k] >= st->est_dot_ms * 1.45) all_dits = 0;
            }
            if (!all_dits && decoded_word[0] != '?') {
                emit_word_and_space(state, st, decoded_word, 1);
            }
            wlen = 0;
            lead_gap = st->early_elem_gaps[i];
        }
        if (wlen < 32) {
            word_durs[wlen] = st->early_elem_durs[i];
            word_gaps[wlen] = st->early_elem_gaps[i];
            wlen++;
        }
    }
    nn_morse_bind_viterbi(NULL);

    st->viterbi_len = 0;
    for (int i = 0; i < wlen && i < 32; i++) {
        st->viterbi_durs[i] = word_durs[i];
        st->viterbi_gaps[i] = word_gaps[i];
        st->viterbi_len++;
    }
    st->viterbi_lead_gap_ms = lead_gap;
    st->early_redecoded = 1;
}

static void log_viterbi_debug(const DecoderState *state, const StationTracker *st,
                              double win_dot, double win_dah, double word_cgap) {
    if (!state->debug_elements || !st->verified) return;
    fprintf(stderr, "[DBG TRK %02d dot=%.1f dah=%.1f cgap=%.1f lead=%.1f n=%d]: ",
            st->track_id, win_dot, win_dah, word_cgap, st->viterbi_lead_gap_ms, st->viterbi_len);
    for (int k = 0; k < st->viterbi_len; k++) fprintf(stderr, "%.0f(g%.0f) ", st->viterbi_durs[k], st->viterbi_gaps[k]);
    fprintf(stderr, "\n");
    if (state->log_file) {
        fprintf(state->log_file, "[DBG TRK %02d dot=%.1f dah=%.1f cgap=%.1f lead=%.1f n=%d]: ",
                st->track_id, win_dot, win_dah, word_cgap, st->viterbi_lead_gap_ms, st->viterbi_len);
        for (int k = 0; k < st->viterbi_len; k++) fprintf(state->log_file, "%.0f(g%.0f) ", st->viterbi_durs[k], st->viterbi_gaps[k]);
        fprintf(state->log_file, "\n");
        fflush(state->log_file);
    }
}

void flush_viterbi_window(DecoderState *state, StationTracker *st, int add_word_space) {
    if (st->viterbi_len <= 0) {
        if (add_word_space && st->verified) { append_char_display(st, ' '); append_char_log(st, ' '); }
        return;
    }
    if (st->verified && add_word_space && st->viterbi_len <= 3) {
        int all_dits = 1;
        for (int k = 0; k < st->viterbi_len; k++) {
            if (st->viterbi_durs[k] >= st->est_dot_ms * 1.45) { all_dits = 0; break; }
        }
        if (all_dits) { st->viterbi_len = 0; return; }
    }

    double word_dot = st->est_dot_ms;
    double word_dah = (st->est_dah_ms > st->est_dot_ms * 2.0) ? st->est_dah_ms : (st->est_dot_ms * 3.0);
    double word_cgap = st->est_char_gap_ms;
    if (st->viterbi_len >= 7) {
        double cand_dah = word_dah;
        double cand = find_bimodal_timing(st->viterbi_durs, st->viterbi_len,
                                          st->est_dot_ms * 0.75, st->est_dot_ms * 1.30, st->est_dot_ms, &cand_dah);
        if (cand != st->est_dot_ms) {
            word_dot = cand;
            word_dah = cand_dah;
            word_cgap = (st->est_char_gap_ms > cand * 3.4) ? st->est_char_gap_ms : (cand * 3.0);
        }
    }

    int use_nn = (state->use_nn_decoder && nn_morse_weights_loaded() && st->early_redecoded);
    nn_morse_bind_viterbi(use_nn ? &st->nn : NULL);

    char decoded_word[64];
    double win_dot = word_dot, win_dah = word_dah;
    decode_with_speed_hypotheses(st->viterbi_durs, st->viterbi_gaps, st->viterbi_len,
                                 word_dot, word_dah, word_cgap, st->viterbi_lead_gap_ms,
                                 decoded_word, sizeof(decoded_word), &win_dot, &win_dah);
    nn_morse_bind_viterbi(NULL);

    if (st->viterbi_len >= 5) {
        double alpha = (st->viterbi_len >= 6 && fabs(win_dot - st->est_dot_ms) > st->est_dot_ms * 0.18) ? 0.50 : 0.20;
        st->est_dot_ms = (1.0 - alpha) * st->est_dot_ms + alpha * win_dot;
        st->est_dah_ms = (1.0 - alpha) * st->est_dah_ms + alpha * win_dah;
    }
    log_viterbi_debug(state, st, win_dot, win_dah, word_cgap);
    if (st->viterbi_len == 1 && (decoded_word[0] == 'E' || decoded_word[0] == 'T' || decoded_word[0] == '?')) {
        st->viterbi_len = 0;
        return;
    }
    emit_word_and_space(state, st, decoded_word, add_word_space);
    st->viterbi_len = 0;
}
