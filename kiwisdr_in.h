#ifndef KIWISDR_IN_H
#define KIWISDR_IN_H

#include "skimmer.h"
#include <signal.h>
#include <stddef.h>
#include <stdint.h>

typedef struct KiwiSdrSession KiwiSdrSession;

KiwiSdrSession *kiwisdr_in_start(DecoderState *state);
void kiwisdr_in_stop(KiwiSdrSession *kiwi);
void kiwisdr_in_set_freq_khz(KiwiSdrSession *kiwi, double user_khz);
int kiwisdr_in_get_gain_count(KiwiSdrSession *kiwi);
const char *kiwisdr_in_get_gain_label(KiwiSdrSession *kiwi, int index,
                                      char *buf, size_t sz, int *is_selected);
void kiwisdr_in_set_gain_index(KiwiSdrSession *kiwi, int index);
int run_kiwisdr_quiet(DecoderState *state, volatile sig_atomic_t *keep_running);

#endif // KIWISDR_IN_H
