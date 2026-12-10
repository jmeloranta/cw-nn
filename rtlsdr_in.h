#ifndef RTLSDR_IN_H
#define RTLSDR_IN_H

#include "skimmer.h"
#include <signal.h>
#include <stddef.h>
#include <stdint.h>

typedef struct RtlSdrSession RtlSdrSession;

int rtlsdr_in_get_rate_count(void);
const char *rtlsdr_in_get_rate_label(int rate_index, int *is_default);
uint32_t rtlsdr_in_get_rate_hz(int rate_index);

RtlSdrSession *rtlsdr_in_start(DecoderState *state, int rate_index);
void rtlsdr_in_stop(RtlSdrSession *rtl);
void rtlsdr_in_set_freq_khz(RtlSdrSession *rtl, double user_khz);
int rtlsdr_in_get_gain_count(RtlSdrSession *rtl);
const char *rtlsdr_in_get_gain_label(RtlSdrSession *rtl, int index, char *buf,
                                     size_t sz, int *is_selected);
void rtlsdr_in_set_gain_index(RtlSdrSession *rtl, int index);

int run_rtlsdr_quiet(DecoderState *state, volatile sig_atomic_t *keep_running);

#endif // RTLSDR_IN_H
