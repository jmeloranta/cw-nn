#ifndef RTLTCP_IN_H
#define RTLTCP_IN_H

#include "skimmer.h"
#include <signal.h>
#include <stddef.h>
#include <stdint.h>

typedef struct RtlTcpSession RtlTcpSession;

RtlTcpSession *rtltcp_in_start(DecoderState *state, int rate_index);
void rtltcp_in_stop(RtlTcpSession *tcp);
void rtltcp_in_set_freq_khz(RtlTcpSession *tcp, double user_khz);
int rtltcp_in_get_gain_count(RtlTcpSession *tcp);
const char *rtltcp_in_get_gain_label(RtlTcpSession *tcp, int index, char *buf,
                                     size_t sz, int *is_selected);
void rtltcp_in_set_gain_index(RtlTcpSession *tcp, int index);
int run_rtltcp_quiet(DecoderState *state, volatile sig_atomic_t *keep_running);

#endif // RTLTCP_IN_H
