#include "dsp_internal.h"
#include "morse.h"
#include "nn_morse.h"
#include <math.h>
#include <stdio.h>

static inline int wrap_ring_idx(int idx, int cap) {
  int r = idx % cap;
  return (r < 0) ? (r + cap) : r;
}

static double eval_ring_hop_iq(const DecoderState *state, int start_idx,
                               double dphi, double phase, double *out_i,
                               double *out_q) {
  const int stride = 4;
  double step_phi = dphi * stride;
  double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
  double w_r = cos(phase), w_i = sin(phase);
  double sum_i = 0.0, sum_q = 0.0;
  int idx = wrap_ring_idx(start_idx, PRETRIG_RING_SIZE);
  for (int n = 0; n < WIN_SIZE; n += stride) {
    double x = (double)state->corr_ring[idx] * state->hann_window[n];
    sum_i += x * w_r;
    sum_q += x * w_i;
    double next_w_r = w_r * w_step_r - w_i * w_step_i;
    w_i = w_r * w_step_i + w_i * w_step_r;
    w_r = next_w_r;
    idx += stride;
    if (idx >= PRETRIG_RING_SIZE)
      idx -= PRETRIG_RING_SIZE;
  }
  sum_i *= stride;
  sum_q *= stride;
  if (out_i)
    *out_i = sum_i;
  if (out_q)
    *out_q = sum_q;
  return hypot(sum_i, sum_q);
}

static void replay_pretrigger_history(DecoderState *state, StationTracker *st,
                                      double peak_mag, double step_ms,
                                      double effective_sql) {
  const int max_rewind = 420;
  double best_f = st->kf_freq_hz, best_m = 0.0;
  for (int df = -8; df <= 8; df += 2) {
    double f = st->kf_freq_hz + (double)df;
    double dp = (2.0 * M_PI * f) / SAMPLE_RATE, m_sum = 0.0;
    for (int h = 0; h < 3; h++) {
      int idx = wrap_ring_idx(state->corr_head - WIN_SIZE - h * HOP_SIZE,
                              PRETRIG_RING_SIZE);
      m_sum += eval_ring_hop_iq(state, idx, dp, 0.0, NULL, NULL);
    }
    if (m_sum > best_m) {
      best_m = m_sum;
      best_f = f;
    }
  }
  st->kf_freq_hz = best_f;
  int refined_bin = (int)round(best_f / BIN_HZ) - MIN_BIN;
  if (refined_bin < 0)
    refined_bin = 0;
  if (refined_bin >= NUM_BINS)
    refined_bin = NUM_BINS - 1;
  st->tracked_bin = refined_bin;

  for (int j = 0; j < MAX_STATIONS; j++) {
    const StationTracker *other = &state->stations[j];
    if (other == st || !other->active || !other->verified)
      continue;
    double adf = fabs(other->kf_freq_hz - st->kf_freq_hz);
    if (adf >= 10.0 && adf <= 220.0) {
      st->qrm_collision = 1;
      break;
    }
  }

  double dphi = (2.0 * M_PI * st->kf_freq_hz) / SAMPLE_RATE;
  double dphi_l = (2.0 * M_PI * (st->kf_freq_hz - 9.0)) / SAMPLE_RATE;
  double dphi_r = (2.0 * M_PI * (st->kf_freq_hz + 9.0)) / SAMPLE_RATE;
  double band_noise_floor = state->local_noise_floor[st->tracked_bin];
  if (band_noise_floor < 1e-4)
    band_noise_floor = state->avg_noise_floor;
  if (band_noise_floor < 1e-4)
    band_noise_floor = 1e-4;

  st->env_low = band_noise_floor;
  st->env_high = (peak_mag > band_noise_floor * 3.0) ? (peak_mag * 0.85) : 0.0;
  st->env_hold_frames = (st->env_high > 0.0) ? 60 : 0;
  st->is_tone_active = 0;
  st->p_tone = 0.05;
  st->prev_p_tone = 0.05;
  for (int h = 0; h < 5; h++)
    st->tone_hist[h] = 0;

  int nn_active = (state->use_nn_decoder && (nn_morse_weights_loaded() ||
                                             nn_morse_ctc_weights_loaded()));
  if (nn_active && !st->nn.enabled)
    nn_morse_init(&st->nn);

  int oldest_start = wrap_ring_idx(
      state->corr_head - WIN_SIZE - (max_rewind * HOP_SIZE), PRETRIG_RING_SIZE);
  double mags[421], ci_arr[421], cq_arr[421];
  for (int r = 0; r <= max_rewind; r++) {
    int s_idx = wrap_ring_idx(oldest_start + r * HOP_SIZE, PRETRIG_RING_SIZE);
    mags[r] = eval_ring_hop_iq(state, s_idx, dphi, dphi * (r * HOP_SIZE),
                               &ci_arr[r], &cq_arr[r]);
  }

  double onset_thresh = band_noise_floor * (effective_sql * 0.90);
  int first_hot = max_rewind;
  for (int r = max_rewind - 3; r >= 0; r--) {
    if (mags[r + 3] > onset_thresh && mags[r + 2] > onset_thresh &&
        mags[r + 1] > onset_thresh && mags[r] > onset_thresh)
      first_hot = r;
  }

  int start_r = (first_hot >= 2) ? (first_hot - 2) : 0;
  if (start_r == 0 && mags[0] > onset_thresh) {
    st->p_tone = 0.85;
    st->prev_p_tone = 0.85;
  }

  double bins5[5] = {band_noise_floor, band_noise_floor, band_noise_floor,
                     band_noise_floor, band_noise_floor};
  int b0 = st->tracked_bin - 2;
  if (b0 < 0)
    b0 = 0;
  if (b0 > NUM_BINS - 5)
    b0 = NUM_BINS - 5;

  int is_live_sdr = (state->rtlsdr_mode || state->rtltcp_mode ||
                     state->kiwisdr_mode || state->spyserver_mode);
  uint32_t save_id = st->track_id;
  int save_bin = st->tracked_bin;
  double save_freq = st->kf_freq_hz;
  double seed_mags[NUM_BINS] = {0};
  if (save_bin >= 0 && save_bin < NUM_BINS)
    seed_mags[save_bin] = peak_mag;

  for (int r = start_r; r < max_rewind; r++) {
    double mag = mags[r];
    if (mag > st->env_high) {
      st->env_high = mag;
      st->env_hold_frames = 60;
    }
    if (nn_active && st->nn.enabled) {
      int s_idx = wrap_ring_idx(oldest_start + r * HOP_SIZE, PRETRIG_RING_SIZE);
      double mag_l = eval_ring_hop_iq(state, s_idx, dphi_l, 0.0, NULL, NULL);
      double mag_r = eval_ring_hop_iq(state, s_idx, dphi_r, 0.0, NULL, NULL);
      double coh = 0.0, dphi_norm = 0.0;
      if (st->has_prev_iq && mag > 1e-6) {
        double prev_mag = hypot(st->prev_iq_i, st->prev_iq_q);
        if (prev_mag > 1e-6) {
          double dotp = st->prev_iq_i * ci_arr[r] + st->prev_iq_q * cq_arr[r];
          double cross = st->prev_iq_i * cq_arr[r] - st->prev_iq_q * ci_arr[r];
          coh = dotp / (mag * prev_mag);
          dphi_norm = atan2(cross, dotp) / M_PI;
        }
      }
      bins5[1] = mag_l;
      bins5[2] = mag;
      bins5[3] = mag_r;
      nn_morse_set_phase_coh(&st->nn, coh);
      nn_morse_set_qrm(&st->nn, st->qrm_collision);
      nn_morse_set_probes(&st->nn, mag_l, mag, mag_r);
      nn_morse_set_beat_feats(&st->nn, dphi_norm, 0.0);
      nn_morse_push_frame(&st->nn, mag, st->env_low, st->env_high, bins5,
                          step_ms, st->est_dot_ms);
      if ((mag / st->env_low) > 2.4) {
        st->prev_iq_i = ci_arr[r];
        st->prev_iq_q = cq_arr[r];
        st->has_prev_iq = 1;
      } else {
        st->has_prev_iq = 0;
      }
    }
    double snr = mag / st->env_low;
    if (st->env_high / st->env_low > 5.0 && mag > band_noise_floor * 0.35) {
      double slicer = 0.36 * st->env_high + 0.64 * st->env_low;
      snr = (mag / slicer) * 3.8;
    }
    int tone_detected = bayesian_tone_detect(st, snr, effective_sql);
    double dt =
        (r == start_r) ? (step_ms + (WIN_SIZE * 500.0) / SAMPLE_RATE) : step_ms;
    process_station_morse(state, st, tone_detected, dt);
    if (!st->active) {
      if (is_live_sdr && r < max_rewind - 10) {
        init_tracker(st, save_id, save_bin, seed_mags);
        st->kf_freq_hz = save_freq;
        st->env_low = band_noise_floor;
        st->env_high =
            (peak_mag > band_noise_floor * 3.0) ? (peak_mag * 0.85) : 0.0;
        st->env_hold_frames = (st->env_high > 0.0) ? 60 : 0;
        if (nn_active)
          nn_morse_init(&st->nn);
      } else {
        break;
      }
    }
  }
  st->iq_phase = fmod(dphi * ((max_rewind - 1) * HOP_SIZE), 2.0 * M_PI);
  if (st->iq_phase < 0.0)
    st->iq_phase += 2.0 * M_PI;
}

static int find_best_peak_bin(const DecoderState *state,
                              const double *residual_mags,
                              const int *bin_cooldown, int nbins,
                              double rel_floor, double sql_scale,
                              double *out_score) {
  int peak_bin = -1;
  double best_score = 0.0;
  int is_live_sdr = (state->rtlsdr_mode || state->rtltcp_mode ||
                     state->kiwisdr_mode || state->spyserver_mode);
  double far_r1 = is_live_sdr ? 9.5 : 14.0;
  double far_r2 = is_live_sdr ? 8.0 : 11.0;

  for (int b = 5; b < nbins - 5; b++) {
    if (bin_cooldown[b] > 0)
      continue;
    double raw_snr = residual_mags[b] / state->local_noise_floor[b];
    double inst_snr = raw_snr;
    if (is_live_sdr) {
      /* 3-bin Hann main-lobe matched filter: preserves coherent CW tones
       * (~0.72 side bins) while attenuating single-bin impulse glitches. */
      double lobe_mag = (0.50 * residual_mags[b - 1] + residual_mags[b] +
                         0.50 * residual_mags[b + 1]) /
                        1.72;
      inst_snr = lobe_mag / state->local_noise_floor[b];
    }

    int strong_onset = (inst_snr >= (5.10 * sql_scale) &&
                        state->acq_accum[b] >= (3.80 * sql_scale));
    int weak_sustained = (inst_snr >= (4.50 * sql_scale) &&
                          state->acq_accum[b] >= (4.20 * sql_scale));
    int deep_dx = (inst_snr >= (3.85 * sql_scale) &&
                   state->acq_accum[b] >= (5.60 * sql_scale));
    if (!strong_onset && !weak_sustained && !deep_dx)
      continue;

    int is_peak = 1;
    for (int d = -3; d <= 3; d++)
      if (d != 0 && residual_mags[b] < residual_mags[b + d]) {
        is_peak = 0;
        break;
      }
    if (!is_peak)
      continue;

    int far_ok = 1;
    if (b >= 12 && residual_mags[b] < residual_mags[b - 12] * far_r1)
      far_ok = 0;
    if (b + 12 < nbins && residual_mags[b] < residual_mags[b + 12] * far_r1)
      far_ok = 0;
    if (b >= 14 && residual_mags[b] < residual_mags[b - 14] * far_r2)
      far_ok = 0;
    if (b + 14 < nbins && residual_mags[b] < residual_mags[b + 14] * far_r2)
      far_ok = 0;
    if (far_ok && residual_mags[b] > rel_floor && inst_snr > best_score &&
        residual_mags[b] > residual_mags[b - 5] * 1.25 &&
        residual_mags[b] > residual_mags[b + 5] * 1.25) {
      best_score = inst_snr;
      peak_bin = b;
    }
  }
  *out_score = best_score;
  return peak_bin;
}

static int alloc_station_slot(DecoderState *state, int *bin_cooldown,
                              double cand_hz, double best_score, int force) {
  for (int j = 0; j < MAX_STATIONS; j++) {
    if (!state->stations[j].active)
      continue;
    double min_sep =
        force ? 85.0 : (state->stations[j].verified ? 155.0 : 130.0);
    if (fabs(cand_hz - state->stations[j].kf_freq_hz) < min_sep) {
      if (force || (!state->stations[j].verified &&
                    state->stations[j].early_buf_len == 0 &&
                    !state->stations[j].is_tone_active &&
                    best_score > state->stations[j].last_frame_snr * 1.5)) {
        for (int d = -3; d <= 3; d++) {
          int cb = state->stations[j].anchor_bin + d;
          if (cb >= 0 && cb < NUM_BINS && bin_cooldown[cb] < 250)
            bin_cooldown[cb] = 250;
        }
        state->stations[j].active = 0;
      } else
        return -1;
    }
  }
  for (int s = 0; s < MAX_STATIONS; s++)
    if (!state->stations[s].active)
      return s;
  int slot = -1;
  double worst_snr = force ? 1e9 : (best_score * 0.85);
  for (int s = 0; s < MAX_STATIONS; s++) {
    if (!state->stations[s].verified && !state->stations[s].is_tone_active &&
        state->stations[s].last_frame_snr < worst_snr) {
      worst_snr = state->stations[s].last_frame_snr;
      slot = s;
    }
  }
  return slot;
}
void dsp_lock_station_hz(DecoderState *state, double freq_hz) {
  if (!state)
    return;
  int def_bins = (NUM_BINS < 413) ? NUM_BINS : 413;
  int nbins = (state->active_bins >= 160 && state->active_bins <= NUM_BINS)
                  ? state->active_bins
                  : def_bins;
  int base_bin = (int)llround((freq_hz / BIN_HZ) - MIN_BIN);
  if (base_bin < 5)
    base_bin = 5;
  if (base_bin >= nbins - 5)
    base_bin = nbins - 6;
  int best_bin = base_bin;
  for (int d = -2; d <= 2; d++) {
    if (base_bin + d >= 5 && base_bin + d < nbins - 5 &&
        state->display_spectrum[base_bin + d] >
            state->display_spectrum[best_bin])
      best_bin = base_bin + d;
  }
  for (int d = -4; d <= 4; d++)
    if (best_bin + d >= 0 && best_bin + d < NUM_BINS)
      state->bin_cooldown[best_bin + d] = 0;
  int slot = alloc_station_slot(state, state->bin_cooldown, bin_to_hz(best_bin),
                                10.0, 1);
  if (slot < 0)
    return;
  StationTracker *st = &state->stations[slot];
  init_tracker(st, state->next_track_id++, best_bin, state->display_spectrum);
  if (state->use_nn_decoder &&
      (nn_morse_weights_loaded() || nn_morse_ctc_weights_loaded()))
    nn_morse_init(&st->nn);
  replay_pretrigger_history(state, st, state->display_spectrum[best_bin],
                            (HOP_SIZE * 1000.0) / SAMPLE_RATE,
                            state->squelch_snr);
  st->active = 1;
  st->verified = 1;
}
void acquire_new_stations(DecoderState *state, double *residual_mags,
                          int *bin_cooldown, double band_max_mag,
                          double effective_sql, double step_ms) {
  int def_bins = (NUM_BINS < 413) ? NUM_BINS : 413;
  int nbins = (state->active_bins >= 160 && state->active_bins <= NUM_BINS)
                  ? state->active_bins
                  : def_bins;
  double res_max = 0.0;
  for (int b = 5; b < nbins - 5; b++)
    if (residual_mags[b] > res_max)
      res_max = residual_mags[b];
  double rel_floor = res_max * 0.012;
  if (rel_floor < band_max_mag * 0.0018)
    rel_floor = band_max_mag * 0.0018;
  double sql_scale = effective_sql / 3.8;
  int is_live_sdr = (state->rtlsdr_mode || state->rtltcp_mode ||
                     state->kiwisdr_mode || state->spyserver_mode);
  double min_mag = is_live_sdr ? 0.008 : (MIN_ABS_MAG * 0.20);
  int fail_cd = is_live_sdr ? 160 : 350;
  for (int attempt = 0; attempt < MAX_STATIONS; attempt++) {
    double best_score = 0.0;
    int peak_bin = find_best_peak_bin(state, residual_mags, bin_cooldown, nbins,
                                      rel_floor, sql_scale, &best_score);
    if (peak_bin < 0 || residual_mags[peak_bin] <= min_mag)
      break;
    int slot = alloc_station_slot(state, bin_cooldown, bin_to_hz(peak_bin),
                                  best_score, 0);
    if (slot >= 0) {
      StationTracker *st = &state->stations[slot];
      double peak_mag = residual_mags[peak_bin];
      init_tracker(st, state->next_track_id++, peak_bin, residual_mags);
      st->last_frame_snr = best_score;
      replay_pretrigger_history(state, st, peak_mag, step_ms, effective_sql);
      if (!st->active) {
        for (int d = -3; d <= 3; d++) {
          int cb = peak_bin + d;
          if (cb >= 0 && cb < NUM_BINS && bin_cooldown[cb] < fail_cd)
            bin_cooldown[cb] = fail_cd;
        }
      }
    }
    mask_guard_band(residual_mags, peak_bin);
  }
}
