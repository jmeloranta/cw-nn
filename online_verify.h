#ifndef ONLINE_VERIFY_H
#define ONLINE_VERIFY_H

#include "skimmer.h"

void online_verify_init(void);
void online_verify_enqueue(DecoderState *state, const DxSpot *sp,
                           int decode_hits);
void online_verify_shutdown(void);
void online_verify_set_enabled(int enabled);
int online_verify_is_enabled(void);
void online_verify_get_stats(int *out_total, int *out_valid, int *out_invalid);
void online_verify_clear_cache(void);

#endif // ONLINE_VERIFY_H
