#ifndef MON_OUT_H
#define MON_OUT_H

#include "skimmer.h"

void mon_out_start(DecoderState *state);
void mon_out_stop(void);
void mon_out_push(const DecoderState *state, const float *samples,
                  ma_uint32 frame_count);
unsigned int mon_out_buffered(void);
int mon_out_is_open(void);

#endif // MON_OUT_H
