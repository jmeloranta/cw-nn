#ifndef DSP_INTERNAL_H
#define DSP_INTERNAL_H

#include "dsp.h"

void acquire_new_stations(DecoderState *state, double *residual_mags,
                          int *bin_cooldown, double band_max_mag,
                          double effective_sql, double step_ms);

#endif
