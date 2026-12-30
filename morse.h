#ifndef MORSE_H
#define MORSE_H

#include "skimmer.h"

char decode_symbol(const char *code);
char decode_symbol_fuzzy_split(const StationTracker *st, char *out_second_char);
void redecode_early_characters(DecoderState *state, StationTracker *st);

void flush_station_log(DecoderState *state, StationTracker *st);
void append_decoded_char(DecoderState *state, StationTracker *st, char c);

void update_median_speed(StationTracker *st, double implied_dot);
char bayesian_classify_element(StationTracker *st, double duration_ms);
void process_station_morse(DecoderState *state, StationTracker *st,
                           int tone_detected, double step_ms);

/* Caller must hold state->state_mutex. */
void drain_and_flush_stations(DecoderState *state);

#endif // MORSE_H
