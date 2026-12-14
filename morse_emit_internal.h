#ifndef MORSE_EMIT_INTERNAL_H
#define MORSE_EMIT_INTERNAL_H

#include "morse_internal.h"
#include <stddef.h>

int has_callsign_shape(const char *w);
int is_valid_cw_abbrev(const char *w);
void split_glued_contest_tokens(const StationTracker *st, const char *in_word,
                                char *out_word, size_t out_cap);
int snap_contest_keyword(const StationTracker *st, char *word, size_t cap);
void correct_callsign_with_db(StationTracker *st, const char *in_word,
                              char *out_word, size_t out_cap);
int arb_pick_token(const StationTracker *st, const char *vit_tok,
                   float vit_cost, const char *ctc_tok, float ctc_conf,
                   char *out, size_t out_cap);

#endif
