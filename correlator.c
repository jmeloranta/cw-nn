#include "correlator_internal.h"
#include <math.h>

static void update_envelope_slicer(StationTracker *st, double mag,
                                   double band_noise_floor, double dt_s) {
  if (st->env_low <= 1e-6)
    st->env_low = band_noise_floor;
  if (!st->is_tone_active) {
    if (mag < band_noise_floor * 1.6) {
      st->env_low = 0.94 * st->env_low + 0.06 * mag;
    } else if (st->silence_ms >= st->est_dot_ms * 2.5 &&
               mag < band_noise_floor * 2.4) {
      st->env_low = 0.88 * st->env_low + 0.12 * mag;
    }
  }
  if (st->env_low < band_noise_floor * 0.92)
    st->env_low = band_noise_floor * 0.92;
  if (st->env_low > band_noise_floor * 2.35)
    st->env_low = band_noise_floor * 2.35;

  int hold_target = (int)(st->est_dot_ms * 10.0 / (dt_s * 1000.0));
  if (hold_target < 48)
    hold_target = 48;

  double eff_mag = mag;
  if (st->env_high > st->env_low * 5.0) {
    double max_click_mult = (!st->is_tone_active || st->active_ms < 15.0) ? 1.15 : 1.25;
    if (eff_mag > st->env_high * max_click_mult)
      eff_mag = st->env_high * max_click_mult;
    if (st->verified && st->peak_mag > st->env_low * 4.0 &&
        eff_mag > st->peak_mag * 1.18)
      eff_mag = st->peak_mag * 1.18;
  }

  double word_sil_gate = (st->est_char_gap_ms * 1.25 > st->est_dot_ms * 4.5)
                             ? (st->est_char_gap_ms * 1.25)
                             : (st->est_dot_ms * 4.5);
  if (!st->is_tone_active && st->verified && st->silence_ms >= word_sil_gate &&
      eff_mag > st->env_low * 2.55 && eff_mag < st->env_high * 0.65) {
    st->env_high = 0.40 * st->env_high + 0.60 * eff_mag;
    st->env_hold_frames = hold_target;
  } else if (st->env_high <= 1e-6) {
    st->env_high = eff_mag;
    st->env_hold_frames = hold_target;
  } else if (eff_mag > st->env_high) {
    st->env_high = 0.45 * st->env_high + 0.55 * eff_mag;
    st->env_hold_frames = hold_target;
  } else if (st->is_tone_active && eff_mag > st->env_low * 2.1) {
    st->env_high = 0.90 * st->env_high + 0.10 * eff_mag;
    st->env_hold_frames = hold_target;
  } else if (st->env_hold_frames > 0) {
    st->env_hold_frames--;
    st->env_high *= 0.9975;
  } else {
    st->env_high *= 0.990;
  }
  if (st->env_high < st->env_low * 2.45)
    st->env_high = st->env_low * 2.45;
}

double eval_station_correlator_snr(const DecoderState *state,
                                   const StationSnap *snap, int st_idx,
                                   StationTracker *st, double dt_s) {
  double dphi = (2.0 * M_PI * st->kf_freq_hz) / SAMPLE_RATE;
  st->iq_phase = fmod(st->iq_phase - dphi * HOP_SIZE, 2.0 * M_PI);
  if (st->iq_phase < 0.0)
    st->iq_phase += 2.0 * M_PI;

  int b_idx =
      (st->tracked_bin < 0)
          ? 0
          : ((st->tracked_bin >= NUM_BINS) ? NUM_BINS - 1 : st->tracked_bin);
  double band_noise_floor = state->local_noise_floor[b_idx];
  if (band_noise_floor < 1e-4)
    band_noise_floor = state->avg_noise_floor;
  if (band_noise_floor < 1e-6)
    band_noise_floor = 1e-6;

  int close_qrm = st->qrm_collision;
  st->qrm_collision = 0;
  if (!close_qrm && st->verified && st->early_redecoded) {
    int max_d = (int)(220.0 / BIN_HZ) + 1;
    int hot_nb = 0;
    for (int d = -max_d; d <= max_d; d++) {
      int nb = b_idx + d;
      if ((d < -4 || d > 4) && nb >= 0 && nb < NUM_BINS &&
          state->display_spectrum[nb] > band_noise_floor * 4.5 &&
          state->display_spectrum[nb] > st->env_high * 0.50) {
        hot_nb++;
      }
    }
    if (hot_nb >= 1 && hot_nb <= 8)
      close_qrm = 1;
  }
  if (close_qrm)
    st->qrm_collision = 1;

  double est_contrast =
      (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
  int is_weak_sig = (est_contrast < 6.5 && st->est_dot_ms >= 40.0);
  double long_thresh = st->prev_long_win ? 70.0 : 80.0;
  int use_dx_narrow = (st->verified && st->early_redecoded && !close_qrm &&
                       st->est_dot_ms >= 62.0 && est_contrast < 5.8);
  int use_long_win = use_dx_narrow
                         ? 2
                         : ((st->verified && st->early_redecoded &&
                             (st->est_dot_ms >= long_thresh || is_weak_sig ||
                              (close_qrm && st->est_dot_ms >= 58.0)))
                                ? 1
                                : 0);
  if (use_long_win != st->prev_long_win) {
    st->has_prev_iq = 0;
    st->prev_long_win = use_long_win;
  }
  double sum_i = 0.0, sum_q = 0.0, mag_l = 0.0, mag_c = 0.0, mag_r = 0.0;
  double subhop_par = 0.0;
  float sub_iq[8] = {0};
  double mag = correlator_eval_3probe(state, snap, st_idx, st, use_long_win,
                                      close_qrm, &sum_i, &sum_q, &mag_l, &mag_c,
                                      &mag_r, &subhop_par, sub_iq);
  st->last_corr_mag = mag;
  st->last_neighbor_mag = (mag_l > mag_r) ? mag_l : mag_r;

  update_envelope_slicer(st, mag, band_noise_floor, dt_s);
  if (st->is_tone_active && st->active_ms >= 20.0) {
    double max_plateau = st->env_high * 1.45;
    double clamped_mag = (mag < max_plateau) ? mag : max_plateau;
    if (clamped_mag > st->peak_mag)
      st->peak_mag = clamped_mag;
  } else {
    st->peak_mag *= 0.9995;
  }

  double det_mag = mag, coh = 0.0, dphi_norm = 0.0;
  if (st->has_prev_iq && mag_c > 1e-6) {
    double prev_mag = hypot(st->prev_iq_i, st->prev_iq_q);
    if (prev_mag > 1e-6) {
      double dotp = st->prev_iq_i * sum_i + st->prev_iq_q * sum_q;
      double cross = st->prev_iq_i * sum_q - st->prev_iq_q * sum_i;
      coh = dotp / (mag_c * prev_mag);
      dphi_norm = atan2(cross, dotp) / M_PI;
      if (st->is_tone_active && st->verified)
        det_mag *= (0.85 + 0.15 * coh);
    }
  }
  st->last_coh = coh;
  nn_morse_set_phase_coh(&st->nn, coh);
  nn_morse_set_qrm(&st->nn, st->qrm_collision);
  nn_morse_set_probes(&st->nn, mag_l, mag_c, mag_r);
  nn_morse_set_beat_feats(&st->nn, dphi_norm, subhop_par, sub_iq);
  int nn_throt = atomic_load_explicit(&state->nn_throttle_hold, memory_order_relaxed) > 0;
  if (st->nn.enabled && !nn_throt) {
    float probe5_iq[10] = {0};
    float narrow5_iq[10] = {0};
    correlator_eval_5probe_iq(state, snap, st, use_long_win, probe5_iq);
    nn_morse_set_probe5_iq(&st->nn, probe5_iq);
    correlator_eval_5probe_iq(state, snap, st, 2, narrow5_iq);
    nn_morse_set_narrow5_iq(&st->nn, narrow5_iq);
  }

  double min_mag_gate = band_noise_floor * 0.35;
  double local_snr = (det_mag > min_mag_gate) ? (det_mag / st->env_low) : 0.0;

  if ((st->verified || st->early_buf_len >= 4) && (mag / st->env_low) > 2.4) {
    if ((mag / st->env_low) > 3.6) {
      double prev_kf = st->kf_freq_hz;
      double side_max = (mag_l > mag_r) ? mag_l : mag_r;
      if (!st->verified) {
        correlator_pull_afc(st, close_qrm, mag_l, mag_c, mag_r, sum_i, sum_q,
                            dt_s);
      } else if (!close_qrm && side_max <= mag_c * 0.72) {
        correlator_pull_afc(st, 0, mag_l, mag_c, mag_r, sum_i, sum_q, dt_s);
        double step = st->kf_freq_hz - prev_kf;
        if (step > 0.12)
          st->kf_freq_hz = prev_kf + 0.12;
        else if (step < -0.12)
          st->kf_freq_hz = prev_kf - 0.12;
      }
    }
    st->prev_iq_i = sum_i;
    st->prev_iq_q = sum_q;
    st->has_prev_iq = 1;
  } else {
    st->has_prev_iq = 0;
  }

  double contrast = st->env_high / st->env_low;
  if (contrast > 4.6 && det_mag > min_mag_gate) {
    double alpha_hi = 0.34 + ((contrast - 4.6) / 16.0) * 0.035;
    if (alpha_hi > 0.375)
      alpha_hi = 0.375;
    double slicer = alpha_hi * st->env_high + (1.0 - alpha_hi) * st->env_low;
    double sliced_snr = (det_mag / slicer) * 3.8;
    double blend = (contrast >= 5.2) ? 1.0 : ((contrast - 4.6) / 0.6);
    return (1.0 - blend) * local_snr + blend * sliced_snr;
  }
  return local_snr;
}

int bayesian_tone_detect(StationTracker *st, double snr, double squelch_snr) {
  st->prev_p_tone = st->p_tone;
  int nn_active =
      (st->verified && st->early_redecoded && st->valid_elements >= 24 &&
       st->nn.enabled && st->nn.has_key_prob);
  double contrast = (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
  double raw_snr =
      (st->env_low > 1e-6) ? (st->last_corr_mag / st->env_low) : 0.0;
  int coherent_trough =
      (st->verified && st->early_redecoded && !st->qrm_collision &&
       contrast >= 2.8 && raw_snr >= 2.15 && st->last_coh >= 0.72);

  if (!st->is_tone_active && !coherent_trough && snr < squelch_snr * 0.35 &&
      st->p_tone < 0.01 && (!nn_active || st->nn.p_key_down < 0.50)) {
    st->p_tone *= 0.25;
    for (int h = 0; h < 4; h++)
      st->tone_hist[h] = st->tone_hist[h + 1];
    st->tone_hist[4] = 0;
    return (st->tone_hist[2] + st->tone_hist[3] + st->tone_hist[4]) >= 2;
  }

  double eff_squelch =
      st->qrm_collision
          ? (squelch_snr * 1.08)
          : ((contrast < 4.8) ? (squelch_snr * 0.74) : squelch_snr);
  if (!st->qrm_collision && st->verified && st->early_redecoded &&
      st->est_dot_ms >= 68.0) {
    eff_squelch *= 0.88;
  }
  if (coherent_trough) {
    eff_squelch *= 0.84;
  }

  double prior_on = (st->p_tone * 0.72) + ((1.0 - st->p_tone) * 0.28);
  if (nn_active) {
    int heavy_bug =
        (st->est_dot_ms > 1.0 && st->est_dah_ms > st->est_dot_ms * 3.55);
    double base_nn_w = (contrast > 14.0) ? 0.55 : ((contrast > 10.0) ? 0.75 : 0.95);
    double nn_w = heavy_bug ? 0.0 : (st->qrm_collision ? 0.75 : base_nn_w);
    if (nn_w > 0.0)
      prior_on = ((1.0 - nn_w) * prior_on) + (nn_w * (double)st->nn.p_key_down);
  }
  double thresh = st->is_tone_active ? (eff_squelch * 0.80) : eff_squelch;

  double likelihood_on = 1.0 / (1.0 + exp(-(snr - thresh) * 2.2));
  double likelihood_off = 1.0 / (1.0 + exp((snr - (thresh - 0.35)) * 2.2));

  double num = likelihood_on * prior_on;
  st->p_tone = num / (num + (likelihood_off * (1.0 - prior_on)));

  int raw_decision =
      st->is_tone_active ? (st->p_tone > 0.40) : (st->p_tone > 0.56);
  for (int h = 0; h < 4; h++)
    st->tone_hist[h] = st->tone_hist[h + 1];
  st->tone_hist[4] = raw_decision;
  return (st->tone_hist[2] + st->tone_hist[3] + st->tone_hist[4]) >= 2;
}
