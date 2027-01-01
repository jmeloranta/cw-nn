#ifndef SPEED_LOCK_INTERNAL_H
#define SPEED_LOCK_INTERNAL_H

#include "morse_internal.h"
#include <stddef.h>

double find_bimodal_timing(const double *durs, int count, double min_dot,
                           double max_dot, double fallback_dot,
                           double *out_dah);
int decode_nbest_with_speed_hypotheses(const double *durs, const double *gaps,
                                       int n, double base_dot, double base_dah,
                                       double base_cgap, double lead_gap,
                                       char out_cands[][64], double *out_costs,
                                       double *out_dots, double *out_dahs,
                                       int max_cands);
void decode_with_speed_hypotheses(const double *durs, const double *gaps, int n,
                                  double base_dot, double base_dah,
                                  double base_cgap, double lead_gap,
                                  char *out_buf, size_t out_cap,
                                  double *out_best_dot, double *out_best_dah);

#endif
