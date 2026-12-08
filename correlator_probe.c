#include "correlator_internal.h"
#include <math.h>

#define PROBE_DF_HZ 9.0

static void correlate_samples(const float *buf, const double *win, int len, int start_idx, int ring_cap,
                              double start_phase, double dphi, double *out_i, double *out_q) {
    const int stride = 4;
    double step_phi = dphi * stride;
    double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
    double w_r = cos(start_phase), w_i = -sin(start_phase);
    double sum_i = 0.0, sum_q = 0.0;

    int idx = start_idx, step_cnt = 0;
    for (int n = 0; n < len; n += stride) {
        double x = (double)buf[idx] * win[n];
        sum_i += x * w_r;
        sum_q += x * w_i;

        double next_w_r = w_r * w_step_r - w_i * w_step_i;
        w_i = w_r * w_step_i + w_i * w_step_r;
        w_r = next_w_r;

        if ((++step_cnt & 63) == 0) {
            double inv_norm = 1.5 - 0.5 * (w_r * w_r + w_i * w_i);
            w_r *= inv_norm;
            w_i *= inv_norm;
        }
        idx += stride;
        if (idx >= ring_cap) idx -= ring_cap;
    }
    *out_i = sum_i * stride;
    *out_q = sum_q * stride;
}

static double eval_probe_mag(const DecoderState *state, int use_long_win, double freq_hz, double iq_phase,
                             double *out_i, double *out_q) {
    double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
    double sum_i = 0.0, sum_q = 0.0;

    if (use_long_win) {
        double start_phase = iq_phase - dphi * (CORR_WIN_SIZE - WIN_SIZE);
        int start_idx = (state->corr_head + PRETRIG_RING_SIZE - CORR_WIN_SIZE) % PRETRIG_RING_SIZE;
        correlate_samples(state->corr_ring, state->corr_hann_window, CORR_WIN_SIZE,
                          start_idx, PRETRIG_RING_SIZE, start_phase, dphi, &sum_i, &sum_q);
        double scale = (double)WIN_SIZE / (double)CORR_WIN_SIZE;
        sum_i *= scale;
        sum_q *= scale;
    } else {
        correlate_samples(state->sample_ring, state->hann_window, WIN_SIZE,
                          0, WIN_SIZE, iq_phase, dphi, &sum_i, &sum_q);
    }
    if (out_i) *out_i = sum_i;
    if (out_q) *out_q = sum_q;
    return sqrt(sum_i * sum_i + sum_q * sum_q);
}

double correlator_eval_3probe(const DecoderState *state, const StationTracker *st,
                              int use_long_win, int close_qrm, double *out_i,
                              double *out_q, double *out_mag_l, double *out_mag_c,
                              double *out_mag_r) {
    (void)close_qrm;
    double mag_c = eval_probe_mag(state, use_long_win, st->kf_freq_hz, st->iq_phase, out_i, out_q);
    double mag = mag_c, mag_l = 0.0, mag_r = 0.0;

    if (st->verified) {
        mag_l = eval_probe_mag(state, use_long_win, st->kf_freq_hz - PROBE_DF_HZ, st->iq_phase, NULL, NULL);
        mag_r = eval_probe_mag(state, use_long_win, st->kf_freq_hz + PROBE_DF_HZ, st->iq_phase, NULL, NULL);

        if (mag_c > mag_l && mag_c > mag_r) {
            double denom = mag_l - 2.0 * mag_c + mag_r;
            if (denom < -1e-6) {
                double delta = 0.5 * (mag_l - mag_r) / denom;
                if (delta < -0.5) delta = -0.5;
                if (delta > 0.5) delta = 0.5;
                mag = mag_c - 0.25 * (mag_l - mag_r) * delta;
            }
        } else {
            if (mag_l > mag) mag = mag_l;
            if (mag_r > mag) mag = mag_r;
        }
    }
    *out_mag_l = mag_l;
    *out_mag_c = mag_c;
    *out_mag_r = mag_r;
    return mag;
}

void correlator_pull_afc(StationTracker *st, int close_qrm, double mag_l,
                         double mag_c, double mag_r, double sum_i, double sum_q,
                         double dt_s) {
    (void)close_qrm; (void)sum_i; (void)sum_q;
    if (mag_l > 0.0 || mag_r > 0.0) {
        double peak_m = mag_c, offset_hz = 0.0;
        if (mag_l > peak_m) { peak_m = mag_l; offset_hz = -PROBE_DF_HZ; }
        if (mag_r > peak_m) { peak_m = mag_r; offset_hz = PROBE_DF_HZ; }
        if (offset_hz == 0.0) {
            double denom = mag_l - 2.0 * mag_c + mag_r;
            if (denom < -1e-6) {
                double delta = 0.5 * (mag_l - mag_r) / denom;
                if (delta < -0.5) delta = -0.5;
                if (delta > 0.5) delta = 0.5;
                offset_hz = delta * PROBE_DF_HZ;
            }
        }
        double target_hz = st->kf_freq_hz + offset_hz * 0.35;
        if (fabs(target_hz - bin_to_hz(st->anchor_bin)) <= 18.0) kalman_update_freq(st, target_hz, dt_s);
    }
}
