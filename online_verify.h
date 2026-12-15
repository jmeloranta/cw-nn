#ifndef ONLINE_VERIFY_H
#define ONLINE_VERIFY_H

#include "skimmer.h"

void online_verify_init(void);
void online_verify_enqueue(DecoderState *state, const DxSpot *sp,
                           int decode_hits);
void online_verify_shutdown(void);

#endif // ONLINE_VERIFY_H
