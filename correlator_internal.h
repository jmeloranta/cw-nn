#ifndef CORRELATOR_INTERNAL_H
#define CORRELATOR_INTERNAL_H

#include "dsp.h"

double correlator_eval_3probe(const DecoderState *state,
                              const StationSnap *snap, int st_idx,
                              StationTracker *st, int use_long_win,
                              int close_qrm, double *out_i, double *out_q,
                              double *out_mag_l, double *out_mag_c,
                              double *out_mag_r, double *out_subhop_par,
                              float out_sub_iq[8]);
void correlator_eval_5probe_iq(const DecoderState *state,
                               const StationSnap *snap,
                               const StationTracker *st, int use_long_win,
                               float out_probe5_iq[10]);
void correlator_pull_afc(StationTracker *st, int close_qrm, double mag_l,
                         double mag_c, double mag_r, double sum_i, double sum_q,
                         double dt_s);

#endif
