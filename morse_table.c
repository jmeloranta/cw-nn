#include "morse_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    const char *pattern;
    char character;
} MorseMap;

static const MorseMap MORSE_TABLE[] = {
    {".-", 'A'},    {"-...", 'B'},  {"-.-.", 'C'},  {"-..", 'D'},
    {".", 'E'},     {"..-.", 'F'},  {"--.", 'G'},   {"....", 'H'},
    {"..", 'I'},    {".---", 'J'},  {"-.-", 'K'},   {".-..", 'L'},
    {"--", 'M'},    {"-.", 'N'},    {"---", 'O'},   {".--.", 'P'},
    {"--.-", 'Q'},  {".-.", 'R'},   {"...", 'S'},   {"-", 'T'},
    {"..-", 'U'},   {"...-", 'V'},  {".--", 'W'},   {"-..-", 'X'},
    {"-.--", 'Y'},  {"--..", 'Z'},
    {"-----", '0'}, {".----", '1'}, {"..---", '2'}, {"...--", '3'},
    {"....-", '4'}, {".....", '5'}, {"-....", '6'}, {"--...", '7'},
    {"---..", '8'}, {"----.", '9'},
    {".-.-.-", '.'}, {"--..--", ','}, {"..--..", '?'}, {"-..-.", '/'},
    {"-...-", '='},  {".-.-.", '+'},  {"-...-", '@'}
};

#define MORSE_TABLE_SIZE (sizeof(MORSE_TABLE) / sizeof(MORSE_TABLE[0]))

char decode_symbol(const char *pattern) {
    if (!pattern || pattern[0] == '\0') return '\0';
    for (size_t i = 0; i < MORSE_TABLE_SIZE; i++) {
        if (strcmp(MORSE_TABLE[i].pattern, pattern) == 0) {
            return MORSE_TABLE[i].character;
        }
    }
    return '\0';
}

const char *encode_symbol(char c) {
    for (size_t i = 0; i < MORSE_TABLE_SIZE; i++) {
        if (MORSE_TABLE[i].character == c) {
            return MORSE_TABLE[i].pattern;
        }
    }
    return NULL;
}

char bayesian_classify_element(StationTracker *st, double dur_ms) {
    double dot = st->est_dot_ms;
    double dah = (st->est_dah_ms > dot * 2.0) ? st->est_dah_ms : (dot * 3.0);
    double sigma_dot = dot * 0.35;
    double sigma_dah = dah * 0.24;

    double z_dot = (dur_ms - dot) / sigma_dot;
    double z_dah = (dur_ms - dah) / sigma_dah;

    double p_dot = (0.55 / sigma_dot) * exp(-0.5 * z_dot * z_dot);
    double p_dah = (0.45 / sigma_dah) * exp(-0.5 * z_dah * z_dah);

    return (p_dah > p_dot) ? '-' : '.';
}

void update_median_speed(StationTracker *st, double dot_sample_ms) {
    if (!st || dot_sample_ms < 20.0 || dot_sample_ms > 150.0) return;

    if (st->locked_dot_ms > 1.0) {
        double min_allowed = st->locked_dot_ms * 0.76;
        double max_allowed = st->locked_dot_ms * 1.26;
        if (dot_sample_ms < min_allowed || dot_sample_ms > max_allowed) {
            return;
        }
    }

    double prev_dot = st->est_dot_ms;
    double weight_ratio = (prev_dot > 1.0 && st->est_dah_ms > prev_dot * 2.0)
                          ? (st->est_dah_ms / prev_dot) : 3.0;

    st->dot_hist[st->dot_hist_idx] = dot_sample_ms;
    st->dot_hist_idx = (st->dot_hist_idx + 1) % ELEM_HIST_LEN;
    if (st->dot_hist_count < ELEM_HIST_LEN) st->dot_hist_count++;

    double sorted[ELEM_HIST_LEN];
    for (int i = 0; i < st->dot_hist_count; i++) sorted[i] = st->dot_hist[i];
    qsort(sorted, st->dot_hist_count, sizeof(double), compare_doubles);

    double med = sorted[st->dot_hist_count / 2];
    st->est_dot_ms = 0.82 * st->est_dot_ms + 0.18 * med;
    st->est_dah_ms = st->est_dot_ms * weight_ratio;
    if (st->est_char_gap_ms < st->est_dot_ms * 3.0) {
        st->est_char_gap_ms = st->est_dot_ms * 3.0;
    }
}
