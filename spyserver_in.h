#ifndef SPYSERVER_IN_H
#define SPYSERVER_IN_H

#include "morse.h"
#include <signal.h>
#include <stddef.h>

typedef struct SpyServerSession SpyServerSession;

SpyServerSession *spyserver_in_start(DecoderState *state);
void spyserver_in_stop(SpyServerSession *spy);
void spyserver_in_set_freq_khz(SpyServerSession *spy, double user_khz);
int spyserver_in_get_gain_count(SpyServerSession *spy);
const char *spyserver_in_get_gain_label(SpyServerSession *spy, int index,
                                        char *buf, size_t sz, int *is_selected);
void spyserver_in_set_gain_index(SpyServerSession *spy, int index);
int run_spyserver_quiet(DecoderState *state,
                        volatile sig_atomic_t *keep_running);

#endif
