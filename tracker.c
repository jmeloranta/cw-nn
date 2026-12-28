#include "dsp.h"
#include "nn_morse.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void init_tracker(StationTracker *st, int track_id, int bin_idx,
                  const double *mags) {
  lua_State *prev_vm = st->lua_vm;
  memset(st, 0, sizeof(StationTracker));
  st->lua_vm = prev_vm;
  st->active = 1;
  st->verified = 0;
  st->valid_elements = 0;
  st->track_id = track_id;
  st->tracked_bin = bin_idx;
  st->anchor_bin = bin_idx;

  int safe_bin =
      (bin_idx < 1) ? 1 : ((bin_idx >= NUM_BINS - 1) ? NUM_BINS - 2 : bin_idx);
  double init_hz = interpolate_subbin_hz(mags, safe_bin);
  st->kf_freq_hz = init_hz;
  st->kf_drift_hz_s = 0.0;
  st->kf_p00 = 25.0;
  st->kf_p01 = 0.0;
  st->kf_p10 = 0.0;
  st->kf_p11 = 4.0;

  st->iq_phase = 0.0;
  st->has_prev_iq = 0;
  st->prev_long_win = 0;
  st->env_high = 0.0;
  st->env_low = 0.0;
  st->env_hold_frames = 25;
  st->last_frame_snr = 0.0;
  st->qrm_collision = 0;

  st->p_tone = 0.5;
  st->is_tone_active = 1;
  for (int h = 0; h < 5; h++) {
    st->tone_hist[h] = 1;
  }

  st->est_dot_ms = 60.0;
  st->est_dah_ms = 180.0;
  st->locked_dot_ms = 0.0;
  st->est_char_gap_ms = 180.0;
  st->active_ms = 0.0;
  st->silence_ms = 0.0;
  st->pending_gap_ms = 240.0;
  st->time_since_last_tone = 0.0;
}

void kalman_update_freq(StationTracker *st, double z_hz, double dt_s) {
  if (dt_s <= 0.0)
    return;
  double f_pred = st->kf_freq_hz + st->kf_drift_hz_s * dt_s;
  double d_pred = st->kf_drift_hz_s;

  double y = z_hz - f_pred;
  if (st->verified && st->kf_p00 < 2.5 && fabs(y) > 14.0)
    return;

  const double q_freq = 0.6;
  const double q_drift = 0.12;

  double p00 = st->kf_p00 + dt_s * (st->kf_p10 + st->kf_p01) +
               dt_s * dt_s * st->kf_p11 + q_freq * dt_s;
  double p01 = st->kf_p01 + dt_s * st->kf_p11;
  double p10 = st->kf_p10 + dt_s * st->kf_p11;
  double p11 = st->kf_p11 + q_drift * dt_s;

  const double r_meas = st->verified ? 5.5 : 3.5;
  double s = p00 + r_meas;

  double k0 = p00 / s;
  double k1 = p10 / s;

  st->kf_freq_hz = f_pred + k0 * y;
  st->kf_drift_hz_s = d_pred + k1 * y;

  if (st->kf_drift_hz_s > 2.5)
    st->kf_drift_hz_s = 2.5;
  if (st->kf_drift_hz_s < -2.5)
    st->kf_drift_hz_s = -2.5;

  st->kf_p00 = (1.0 - k0) * p00;
  st->kf_p01 = (1.0 - k0) * p01;
  st->kf_p10 = st->kf_p01;
  st->kf_p11 = p11 - k1 * p01;
}

void update_station_frequency(StationTracker *st, const double *mags,
                              const double *local_nf, double dt_s,
                              double *out_snr) {
  int pred_bin = (int)round(st->kf_freq_hz / BIN_HZ) - MIN_BIN;
  if (pred_bin < 0)
    pred_bin = 0;
  if (pred_bin >= NUM_BINS)
    pred_bin = NUM_BINS - 1;

  int best_bin = pred_bin;
  double best_mag = mags[pred_bin];
  int search_radius = st->verified ? 1 : 2;
  double hop_bias = st->verified ? 1.18 : 1.0;
  for (int d = -search_radius; d <= search_radius; d++) {
    int b = pred_bin + d;
    if (d != 0 && b >= 0 && b < NUM_BINS && mags[b] > best_mag * hop_bias) {
      best_mag = mags[b];
      best_bin = b;
    }
  }

  int run_locked = (st->verified && st->last_callsign[0] != '\0');
  int max_bin_shift = run_locked ? 1 : (st->verified ? 2 : 4);
  int bin_diff = best_bin - st->anchor_bin;
  if (bin_diff > max_bin_shift)
    best_bin = st->anchor_bin + max_bin_shift;
  if (bin_diff < -max_bin_shift)
    best_bin = st->anchor_bin - max_bin_shift;
  if (best_bin < 0)
    best_bin = 0;
  if (best_bin >= NUM_BINS)
    best_bin = NUM_BINS - 1;

  double nf =
      (local_nf && local_nf[best_bin] > 1e-4) ? local_nf[best_bin] : 1e-4;
  double snr = best_mag / nf;
  *out_snr = snr;
  st->qrm_collision = 0;

  double max_hz_leash = run_locked ? 11.5 : (st->verified ? 18.0 : 35.0);
  if ((st->is_tone_active || st->p_tone > 0.65) && snr > 3.6 &&
      best_mag > MIN_ABS_MAG * 0.14) {
    int interp_bin =
        (best_bin < 1) ? 1
                       : ((best_bin >= NUM_BINS - 1) ? NUM_BINS - 2 : best_bin);
    double z_hz = interpolate_subbin_hz(mags, interp_bin);
    double anchor_hz = bin_to_hz(st->anchor_bin);
    if (fabs(z_hz - anchor_hz) <= max_hz_leash) {
      kalman_update_freq(st, z_hz, dt_s);
      if (!st->verified) {
        if (abs(best_bin - st->anchor_bin) >= 2 &&
            fabs(st->kf_freq_hz - anchor_hz) > 24.0) {
          st->early_redecoded = 0;
          st->early_buf_len = 0;
          st->viterbi_len = 0;
          st->est_dot_ms = 60.0;
          st->est_dah_ms = 180.0;
          st->locked_dot_ms = 0.0;
          st->est_char_gap_ms = 180.0;
          st->valid_elements = 0;
          nn_morse_ctc_reset(&st->nn);
        }
        st->anchor_bin = best_bin;
      } else {
        double creep = run_locked ? 0.0015 : 0.008;
        double new_anchor_hz =
            (1.0 - creep) * anchor_hz + creep * st->kf_freq_hz;
        int new_anchor_bin = (int)round(new_anchor_hz / BIN_HZ) - MIN_BIN;
        if (new_anchor_bin >= 0 && new_anchor_bin < NUM_BINS) {
          st->anchor_bin = new_anchor_bin;
        }
      }
    }
  } else {
    st->kf_freq_hz += st->kf_drift_hz_s * dt_s;
    st->kf_drift_hz_s *= 0.95;
  }

  int updated_bin = (int)round(st->kf_freq_hz / BIN_HZ) - MIN_BIN;
  if (updated_bin < 0)
    updated_bin = 0;
  if (updated_bin >= NUM_BINS)
    updated_bin = NUM_BINS - 1;
  st->tracked_bin = updated_bin;
}
