#ifndef UI_MARKUP_H
#define UI_MARKUP_H

#include <stddef.h>
#include "skimmer.h"

int get_sorted_verified_stations(const DecoderState *state, int *sorted_idx);
void format_highlighted_markup(const char *text, char *out, size_t out_size);

#endif // UI_MARKUP_H
