#ifndef MORSE_INTERNAL_H
#define MORSE_INTERNAL_H

#include "morse.h"

void append_char_display(StationTracker *st, char c);
void append_char_log(StationTracker *st, char c);
void emit_word_and_space(DecoderState *state, StationTracker *st,
                         const char *raw_word, int add_space);
void flush_viterbi_window(DecoderState *state, StationTracker *st,
                          int add_word_space);
void redecode_early_characters(DecoderState *state, StationTracker *st);
double viterbi_segment_elements(const double *durs, const double *gaps, int n,
                                double dot_ms, double dah_ms,
                                double char_gap_ms, double lead_gap_ms,
                                char *out_buf, size_t out_cap);

#endif // MORSE_INTERNAL_H
