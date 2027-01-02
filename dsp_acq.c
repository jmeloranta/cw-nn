#include "calldb.h"
#include "dsp_internal.h"
#include "morse.h"
#include "morse_emit_internal.h"
#include "nn_morse.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int wrap_ring_idx(int idx, int cap) {
  int r = idx % cap;
  return (r < 0) ? (r + cap) : r;
}

static double eval_ring_hop_iq(const DecoderState *state, int start_idx,
                               double dphi, double phase, double *out_i,
                               double *out_q) {
  const int stride = (state && state->active_bins > 413) ? 1 : 4;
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

static double eval_ring_subhop_iq(const DecoderState *state, int start_idx,
                                  double dphi, double phase, double env_low,
                                  double env_high, float out_sub_iq[8]) {
  const int stride = (state && state->active_bins > 413) ? 1 : 4;
  const int sub_blocks = 4;
  const int sub_len = WIN_SIZE / sub_blocks;
  double step_phi = dphi * stride;
  double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
  double max_m = 0.0, sum_m = 0.0, si_arr[4], sq_arr[4], tot_i = 0.0,
         tot_q = 0.0;

  for (int b = 0; b < sub_blocks; b++) {
    int off = b * sub_len;
    int idx = wrap_ring_idx(start_idx + off, PRETRIG_RING_SIZE);
    double p0 = phase - dphi * off;
    double w_r = cos(p0), w_i = sin(p0);
    double si = 0.0, sq = 0.0;
    for (int n = 0; n < sub_len; n += stride) {
      double x = (double)state->corr_ring[idx];
      si += x * w_r;
      sq += x * w_i;
      double next_w_r = w_r * w_step_r - w_i * w_step_i;
      w_i = w_r * w_step_i + w_i * w_step_r;
      w_r = next_w_r;
      idx += stride;
      if (idx >= PRETRIG_RING_SIZE)
        idx -= PRETRIG_RING_SIZE;
    }
    si *= stride;
    sq *= stride;
    si_arr[b] = si;
    sq_arr[b] = sq;
    tot_i += si;
    tot_q += sq;
    double m = hypot(si, sq);
    if (m > max_m)
      max_m = m;
    sum_m += m;
  }

  if (out_sub_iq) {
    double tot_m = hypot(tot_i, tot_q);
    double ur = (tot_m > 1e-6) ? (tot_i / tot_m) : 1.0;
    double ui = (tot_m > 1e-6) ? (tot_q / tot_m) : 0.0;
    double nl = (env_low > 1e-6) ? env_low : 1e-4;
    double nh = (env_high > nl * 2.1) ? env_high : (nl * 2.1);
    double sub_span = (nh - nl) * 0.25;
    if (sub_span < 1e-4)
      sub_span = 1e-4;
    for (int b = 0; b < sub_blocks; b++) {
      double rot_i = si_arr[b] * ur + sq_arr[b] * ui;
      double rot_q = sq_arr[b] * ur - si_arr[b] * ui;
      out_sub_iq[2 * b] = (float)(rot_i / sub_span);
      out_sub_iq[2 * b + 1] = (float)(rot_q / sub_span);
    }
  }
  double mean_m = sum_m * (1.0 / (double)sub_blocks);
  return (mean_m > 1e-6) ? ((max_m / mean_m) - 1.0) : 0.0;
}

static double eval_ring_subhop_on_frac(const DecoderState *state, int start_idx,
                                       double dphi, double phase,
                                       int was_active) {
  const int slices = 8;
  const int slen = HOP_SIZE / slices;
  const int c0 = (WIN_SIZE / 2) - (HOP_SIZE / 2);
  double e_sum = 0.0, mom_sum = 0.0;

  for (int s = 0; s < slices; s++) {
    int off = c0 + s * slen;
    int idx = wrap_ring_idx(start_idx + off, PRETRIG_RING_SIZE);
    const int stride = (state && state->active_bins > 413) ? 1 : 4;
    double p0 = phase - dphi * off;
    double step_phi = dphi * stride;
    double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
    double w_r = cos(p0), w_i = sin(p0);
    double si = 0.0, sq = 0.0;
    for (int n = 0; n < slen; n += stride) {
      double x = (double)state->corr_ring[idx];
      si += x * w_r;
      sq += x * w_i;
      double next_w_r = w_r * w_step_r - w_i * w_step_i;
      w_i = w_r * w_step_i + w_i * w_step_r;
      w_r = next_w_r;
      idx += stride;
      if (idx >= PRETRIG_RING_SIZE)
        idx -= PRETRIG_RING_SIZE;
    }
    double e = (si * si + sq * sq) * (double)(stride * stride);
    e_sum += e;
    mom_sum += (double)s * e;
  }
  if (e_sum < 1e-10)
    return 0.5;
  double norm_c = (mom_sum / e_sum) / (double)(slices - 1);
  double frac = was_active ? (2.0 * (1.0 - norm_c)) : (2.0 * norm_c);
  return (frac < 0.08) ? 0.08 : ((frac > 0.92) ? 0.92 : frac);
}

static void eval_ring_5probe_iq(const DecoderState *state, int start_idx,
                                const StationTracker *st, double hop_phase,
                                float out_probe5_iq[10]) {
  static const double offsets[5] = {-2.0 * NN_CFG_PROBE_DF_HZ,
                                    -NN_CFG_PROBE_DF_HZ, 0.0,
                                    NN_CFG_PROBE_DF_HZ,
                                    2.0 * NN_CFG_PROBE_DF_HZ};
  double nl = (st->env_low > 1e-6) ? st->env_low : 1e-4;
  double nh = (st->env_high > nl * (double)NN_CFG_ENV_HIGH_MIN_RATIO)
                  ? st->env_high
                  : (nl * (double)NN_CFG_ENV_HIGH_MIN_RATIO);
  double span = nh - nl;
  if (span < 1e-4)
    span = 1e-4;

  const double clamp = (double)NN_CFG_PROBE5_IQ_CLAMP;
  for (int k = 0; k < 5; k++) {
    double dp = (2.0 * M_PI * (st->kf_freq_hz + offsets[k])) / SAMPLE_RATE;
    double si = 0.0, sq = 0.0;
    eval_ring_hop_iq(state, start_idx, dp, hop_phase, &si, &sq);
    double norm_i = si / span;
    double norm_q = sq / span;
    if (norm_i < -clamp)
      norm_i = -clamp;
    else if (norm_i > clamp)
      norm_i = clamp;
    if (norm_q < -clamp)
      norm_q = -clamp;
    else if (norm_q > clamp)
      norm_q = clamp;
    out_probe5_iq[2 * k] = (float)norm_i;
    out_probe5_iq[2 * k + 1] = (float)norm_q;
  }
}

static void eval_ring_narrow5_iq(const DecoderState *state, int start_idx,
                                 const StationTracker *st, double hop_phase,
                                 float out_narrow5_iq[10]) {
  if (state->dx_narrow_hann_window[DX_NARROW_WIN_SIZE / 2] <= 0.0) {
    memset(out_narrow5_iq, 0, sizeof(float) * 10);
    return;
  }
  static const double offsets[5] = {-2.0 * NN_CFG_PROBE_DF_HZ,
                                    -NN_CFG_PROBE_DF_HZ, 0.0,
                                    NN_CFG_PROBE_DF_HZ,
                                    2.0 * NN_CFG_PROBE_DF_HZ};
  double nl = (st->env_low > 1e-6) ? st->env_low : 1e-4;
  double nh = (st->env_high > nl * (double)NN_CFG_ENV_HIGH_MIN_RATIO)
                  ? st->env_high
                  : (nl * (double)NN_CFG_ENV_HIGH_MIN_RATIO);
  double span = nh - nl;
  if (span < 1e-4)
    span = 1e-4;

  const int stride = (state && state->active_bins > 413) ? 1 : 4;
  const int wlen = DX_NARROW_WIN_SIZE;
  const double win_scale = (double)WIN_SIZE / (double)wlen;
  const double clamp = (double)NN_CFG_PROBE5_IQ_CLAMP;
  int narrow_start = wrap_ring_idx(start_idx + WIN_SIZE - wlen, PRETRIG_RING_SIZE);

  for (int k = 0; k < 5; k++) {
    double dp = (2.0 * M_PI * (st->kf_freq_hz + offsets[k])) / SAMPLE_RATE;
    double p0 = hop_phase + dp * (wlen - WIN_SIZE);
    double step_phi = dp * stride;
    double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
    double w_r = cos(p0), w_i = sin(p0);
    double si = 0.0, sq = 0.0;
    int idx = narrow_start;
    for (int n = 0; n < wlen; n += stride) {
      double x = (double)state->corr_ring[idx] * state->dx_narrow_hann_window[n];
      si += x * w_r;
      sq += x * w_i;
      double next_w_r = w_r * w_step_r - w_i * w_step_i;
      w_i = w_r * w_step_i + w_i * w_step_r;
      w_r = next_w_r;
      idx += stride;
      if (idx >= PRETRIG_RING_SIZE)
        idx -= PRETRIG_RING_SIZE;
    }
    si *= (double)stride * win_scale;
    sq *= (double)stride * win_scale;
    double norm_i = si / span;
    double norm_q = sq / span;
    if (norm_i < -clamp) norm_i = -clamp;
    else if (norm_i > clamp) norm_i = clamp;
    if (norm_q < -clamp) norm_q = -clamp;
    else if (norm_q > clamp) norm_q = clamp;
    out_narrow5_iq[2 * k] = (float)norm_i;
    out_narrow5_iq[2 * k + 1] = (float)norm_q;
  }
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
  double dphi_l =
      (2.0 * M_PI * (st->kf_freq_hz - NN_CFG_PROBE_DF_HZ)) / SAMPLE_RATE;
  double dphi_r =
      (2.0 * M_PI * (st->kf_freq_hz + NN_CFG_PROBE_DF_HZ)) / SAMPLE_RATE;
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
    mags[r] = eval_ring_hop_iq(state, s_idx, dphi, -dphi * (r * HOP_SIZE),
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

  int b0 = st->tracked_bin - 2;
  if (b0 < 0)
    b0 = 0;
  if (b0 > NUM_BINS - 5)
    b0 = NUM_BINS - 5;
  double bin_dphi[5];
  for (int k = 0; k < 5; k++)
    bin_dphi[k] = (2.0 * M_PI * bin_to_hz(b0 + k)) / SAMPLE_RATE;
  double bins5[5] = {band_noise_floor, band_noise_floor, band_noise_floor,
                     band_noise_floor, band_noise_floor};

  for (int r = start_r; r <= max_rewind; r++) {
    double mag = mags[r];
    if (mag > st->env_high) {
      st->env_high = mag;
      st->env_hold_frames = 60;
    }
    int s_idx = wrap_ring_idx(oldest_start + r * HOP_SIZE, PRETRIG_RING_SIZE);
    double hop_phase = -dphi * (r * HOP_SIZE);
    st->sub_edge_frac =
        (st->env_low > 1e-6 && (st->env_high / st->env_low) > 6.5)
            ? eval_ring_subhop_on_frac(state, s_idx, dphi, hop_phase,
                                       st->is_tone_active)
            : 0.5;
    if (nn_active && st->nn.enabled) {
      double mag_l = eval_ring_hop_iq(state, s_idx, dphi_l, 0.0, NULL, NULL);
      double mag_r = eval_ring_hop_iq(state, s_idx, dphi_r, 0.0, NULL, NULL);
      float sub_iq[8] = {0};
      double subhop_par = eval_ring_subhop_iq(
          state, s_idx, dphi, hop_phase, st->env_low, st->env_high, sub_iq);
      float probe5_iq[10] = {0};
      eval_ring_5probe_iq(state, s_idx, st, hop_phase, probe5_iq);
      float narrow5_iq[10] = {0};
      eval_ring_narrow5_iq(state, s_idx, st, hop_phase, narrow5_iq);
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
      for (int k = 0; k < 5; k++)
        bins5[k] = eval_ring_hop_iq(state, s_idx, bin_dphi[k], 0.0, NULL, NULL);
      nn_morse_set_phase_coh(&st->nn, coh);
      nn_morse_set_qrm(&st->nn, st->qrm_collision);
      nn_morse_set_probes(&st->nn, mag_l, mag, mag_r);
      nn_morse_set_beat_feats(&st->nn, dphi_norm, subhop_par, sub_iq);
      nn_morse_set_probe5_iq(&st->nn, probe5_iq);
      nn_morse_set_narrow5_iq(&st->nn, narrow5_iq);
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
    if (!st->active)
      break;
  }

  /* Direct NN Acquisition Decode: when the pre-trigger spectrogram patch
   * already contains a high-confidence SCP callsign paired with a contest/CQ
   * anchor (or repeated callsign), verify and emit it immediately without
   * blocking subsequent WPM/bug-weight speed lock. */
  if (st->active && !st->verified && state->use_nn_decoder &&
      nn_morse_ctc_weights_loaded() && st->nn.ctc_len >= 64) {
    char acq_ctc[64] = {0};
    float acq_conf = 0.0f;
    int clen = nn_morse_ctc_decode_scaled(&st->nn, st->est_dot_ms, acq_ctc,
                                          sizeof(acq_ctc), &acq_conf);
    if (st->est_dot_ms >= 35.0) {
      char fast_ctc[64] = {0};
      float fast_conf = 0.0f;
      int flen =
          nn_morse_ctc_decode_scaled(&st->nn, st->est_dot_ms * 0.72, fast_ctc,
                                     sizeof(fast_ctc), &fast_conf);
      if (flen >= 4 && fast_conf > acq_conf + 0.04f) {
        snprintf(acq_ctc, sizeof(acq_ctc), "%s", fast_ctc);
        acq_conf = fast_conf;
        clen = flen;
      }
    }
    if (clen >= 6 && acq_conf >= 0.85f && strchr(acq_ctc, '?') == NULL &&
        strchr(acq_ctc, ' ') != NULL) {
      int has_scp = 0, has_anchor = 0;
      char first_call[16] = {0};
      char scan[64];
      snprintf(scan, sizeof(scan), "%s", acq_ctc);
      char *sp = NULL, *tk = strtok_r(scan, " ", &sp);
      while (tk) {
        if (strcmp(tk, "CQ") == 0 || strcmp(tk, "TEST") == 0 ||
            strcmp(tk, "DE") == 0 || strcmp(tk, "QRZ") == 0 ||
            strcmp(tk, "5NN") == 0) {
          has_anchor = 1;
        } else if (calldb_count() > 0 && has_callsign_shape(tk) &&
                   calldb_exists(tk)) {
          if (first_call[0] != '\0' && strcmp(first_call, tk) == 0)
            has_anchor = 1;
          if (first_call[0] == '\0')
            snprintf(first_call, sizeof(first_call), "%s", tk);
          has_scp = 1;
        }
        tk = strtok_r(NULL, " ", &sp);
      }
      if (has_scp && has_anchor) {
        st->text_len = 0;
        st->rolling_text[0] = '\0';
        st->log_idx = 0;
        st->log_buf[0] = '\0';
        st->verified = 1;
        emit_word_and_space(state, st, acq_ctc, 1);
        nn_morse_ctc_reset(&st->nn);
      }
    }
  }

  st->iq_phase = fmod(-dphi * (max_rewind * HOP_SIZE), 2.0 * M_PI);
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
  const double far_r1 = 14.0;
  const double far_r2 = 11.0;
  const double side5_r = 1.25;
  const double sens = 0.98;
  int is_dx_mode = (strstr(state->lua_path, "dx.lua") != NULL);
  int use_nn_acq = (state->use_nn_decoder && nn_acq_weights_loaded() &&
                    state->frame_count >= NN_ACQ_FRAMES);
  int edge_bins =
      ((double)nbins * BIN_HZ <= 7000.0) ? (int)llround(125.0 / BIN_HZ) : 5;
  if (edge_bins < 5)
    edge_bins = 5;
  int b_end = nbins - edge_bins;

  for (int b = 5; b < b_end; b++) {
    if (bin_cooldown[b] > 0)
      continue;
    double inst_snr = residual_mags[b] / state->local_noise_floor[b];

    int strong_onset = (inst_snr >= (5.10 * sens * sql_scale) &&
                        state->acq_accum[b] >= (3.10 * sens * sql_scale));
    int weak_sustained = (inst_snr >= (4.50 * sens * sql_scale) &&
                          state->acq_accum[b] >= (4.20 * sens * sql_scale));
    double dx_snr_m = is_dx_mode ? 3.10 : 3.85;
    double dx_acc_m = is_dx_mode ? 4.40 : 5.60;
    double nn_acc_m = is_dx_mode ? 3.80 : 4.80;
    int deep_dx = (inst_snr >= (dx_snr_m * sens * sql_scale) &&
                   state->acq_accum[b] >= (dx_acc_m * sens * sql_scale));
    int nn_dx = (use_nn_acq && inst_snr >= (dx_snr_m * sens * sql_scale) &&
                 state->acq_accum[b] >= (nn_acc_m * sens * sql_scale));
    if (!strong_onset && !weak_sustained && !deep_dx && !nn_dx)
      continue;

    int is_peak = 1;
    for (int d = -3; d <= 3; d++)
      if (d != 0 && residual_mags[b] < residual_mags[b + d]) {
        is_peak = 0;
        break;
      }
    if (!is_peak)
      continue;

    int heur_ok = (strong_onset || weak_sustained || deep_dx);
    int far_ok = 1;
    if (heur_ok) {
      if (b >= 12 && residual_mags[b] < residual_mags[b - 12] * far_r1)
        far_ok = 0;
      if (b + 12 < nbins && residual_mags[b] < residual_mags[b + 12] * far_r1)
        far_ok = 0;
      if (b >= 14 && residual_mags[b] < residual_mags[b - 14] * far_r2)
        far_ok = 0;
      if (b + 14 < nbins && residual_mags[b] < residual_mags[b + 14] * far_r2)
        far_ok = 0;
    } else {
      for (int d = 12; d <= 14; d++) {
        if ((b >= d && residual_mags[b - d] > residual_mags[b] * 2.5) ||
            (b + d < nbins && residual_mags[b + d] > residual_mags[b] * 2.5)) {
          far_ok = 0;
          break;
        }
      }
    }
    int split_center = (residual_mags[b - 1] >= residual_mags[b] * 0.72 ||
                        residual_mags[b + 1] >= residual_mags[b] * 0.72);
    double s5 = heur_ok ? (split_center ? 1.12 : side5_r) : 1.38;
    if (!far_ok || residual_mags[b] <= rel_floor ||
        residual_mags[b] <= residual_mags[b - 5] * s5 ||
        residual_mags[b] <= residual_mags[b + 5] * s5)
      continue;

    /* Suppress Hann spectral-skirt / keying-splatter ghosts within +-3.5 kHz
     * of a dominant carrier or unacquired strong peak */
    int skirt_ghost = 0;
    double cand_hz = bin_to_hz(b);
    for (int j = 0; j < MAX_STATIONS; j++) {
      if (!state->stations[j].active)
        continue;
      double df_st = fabs(state->stations[j].kf_freq_hz - cand_hz);
      if (df_st <= 260.0 &&
          state->stations[j].env_high > residual_mags[b] * 1.45) {
        skirt_ghost = 1;
        break;
      }
      if (state->stations[j].verified && df_st <= 3500.0 &&
          state->stations[j].env_high > residual_mags[b] * 8.0) {
        skirt_ghost = 1;
        break;
      }
    }
    int k0 = (b > 60) ? (b - 60) : 0;
    int k1 = (b + 60 < nbins) ? (b + 60) : (nbins - 1);
    for (int k = k0; k <= k1; k++) {
      int dk = abs(k - b);
      if (dk >= 4) {
        double mult = (dk <= 16) ? 1.75 : ((dk <= 24) ? 6.0 : 14.0);
        if (residual_mags[k] > residual_mags[b] * mult ||
            state->display_spectrum[k] > residual_mags[b] * mult) {
          skirt_ghost = 1;
          break;
        }
      }
    }
    if (skirt_ghost)
      continue;

    int obvious_strong = (heur_ok && inst_snr >= 16.0 &&
                          state->acq_accum[b] >= 9.0);
    if (use_nn_acq && !obvious_strong) {
      float patch[NN_ACQ_FRAMES][NN_ACQ_BINS];
      int half_f = NN_ACQ_BINS / 2;
      for (int t = 0; t < NN_ACQ_FRAMES; t++) {
        int row = (state->acq_tf_head + t) % NN_ACQ_FRAMES;
        for (int df = -half_f; df <= half_f; df++) {
          int bi = b + df;
          patch[t][df + half_f] =
              (bi >= 0 && bi < nbins) ? state->acq_tf_ring[row][bi] : 0.0f;
        }
      }
      float acq_min_p = heur_ok ? NN_ACQ_MIN_P_RULES : (is_dx_mode ? NN_ACQ_MIN_P_NN_DX : NN_ACQ_MIN_P_NN);
      if (nn_acq_eval_patch(patch) < acq_min_p)
        continue;
    }

    if (inst_snr > best_score) {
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
        force ? 40.0 : (state->stations[j].verified ? 95.0 : 85.0);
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
        flush_station_log(state, &state->stations[j]);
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
  if (rel_floor < state->avg_noise_floor * 3.5)
    rel_floor = state->avg_noise_floor * 3.5;
  double sql_scale = effective_sql / 3.8;
  const double min_mag = 0.008;
  const int fail_cd = 350;

  int unverified_active = 0;
  for (int j = 0; j < MAX_STATIONS; j++)
    if (state->stations[j].active && !state->stations[j].verified)
      unverified_active++;
  if (unverified_active >= 6)
    return;

  for (int attempt = 0; attempt < MAX_STATIONS && unverified_active < 6; attempt++) {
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
      if (st->active && !st->verified)
        unverified_active++;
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
