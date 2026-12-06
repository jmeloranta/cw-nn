#ifndef RTLSDR_IN_H
#define RTLSDR_IN_H

#include <stdint.h>
#include <signal.h>
#include "skimmer.h"

typedef struct RtlSdrSession RtlSdrSession;

int rtlsdr_in_get_rate_count(void);
const char *rtlsdr_in_get_rate_label(int rate_index, int *is_default);
uint32_t rtlsdr_in_get_rate_hz(int rate_index);

RtlSdrSession *rtlsdr_in_start(DecoderState *state, int rate_index);
void rtlsdr_in_stop(RtlSdrSession *rtl);

int run_rtlsdr_quiet(DecoderState *state, volatile sig_atomic_t *keep_running);

#endif // RTLSDR_IN_H
