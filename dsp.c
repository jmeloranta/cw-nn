#include "mon_out.h"
#include "cochannel_shadow.h"
#include "dsp_internal.h"
#include "morse.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  double snap_mags[NUM_BINS];
  double real[FFT_SIZE];
  double imag[FFT_SIZE];
  double disp_mags[NUM_BINS];
  double mags[NUM_BINS];
  double residual_mags[NUM_BINS];
  double sub_res[NUM_BINS];
  double prefix[NUM_BINS + 1];
} DspScratch;

static DspScratch *get_dsp_scratch(void) {
  static _Thread_local DspScratch *tls_scratch = NULL;
  if (!tls_scratch)
    tls_scratch = calloc(1, sizeof(DspScratch));
  return tls_scratch;
}

void mask_guard_band(double *mags, int center_bin) {
  for (int g = -GUARD_BINS; g <= GUARD_BINS; g++) {
    int idx = center_bin + g;
    if (idx >= 0 && idx < NUM_BINS)
      mags[idx] = 0.0;
  }
}

static int detect_adjacent_station_qrm(const StationSnap *snap, int idx) {
  double my_freq = snap[idx].freq_hz;
  for (int j = 0; j < MAX_STATIONS; j++) {
    if (j != idx && snap[j].active && snap[j].verified &&
        fabs(snap[j].freq_hz - my_freq) < 200.0)
      return 1;
  }
  return 0;
}

static void cooldown_pruned_track(DecoderState *state, StationTracker *st,
                                  int *bin_cooldown) {
  for (int d = -4; d <= 4; d++) {
    int cb = st->anchor_bin + d;
    if (cb >= 0 && cb < NUM_BINS) {
      if (bin_cooldown[cb] < 600)
        bin_cooldown[cb] = 600;
      state->acq_accum[cb] = 0.0;
    }
  }
  st->active = 0;
}

static void prune_duplicate_stations(DecoderState *state, int *bin_cooldown) {
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (!state->stations[i].active)
      continue;
    for (int j = i + 1; j < MAX_STATIONS; j++) {
      if (!state->stations[j].active)
        continue;
      double f_i = state->stations[i].kf_freq_hz;
      double f_j = state->stations[j].kf_freq_hz;
      if (fabs(f_i - f_j) < 95.0) {
        if (state->stations[i].verified && !state->stations[j].verified)
          cooldown_pruned_track(state, &state->stations[j], bin_cooldown);
        else if (!state->stations[i].verified && state->stations[j].verified)
          cooldown_pruned_track(state, &state->stations[i], bin_cooldown);
        else if (state->stations[i].track_id < state->stations[j].track_id) {
          flush_station_log(state, &state->stations[j]);
          cooldown_pruned_track(state, &state->stations[j], bin_cooldown);
        } else {
          flush_station_log(state, &state->stations[i]);
          cooldown_pruned_track(state, &state->stations[i], bin_cooldown);
        }
        if (!state->stations[i].active)
          break;
        continue;
      }
      if (!state->iq_mode) {
        int i_lo = (f_i < f_j);
        StationTracker *fund = i_lo ? &state->stations[i] : &state->stations[j];
        StationTracker *harm = i_lo ? &state->stations[j] : &state->stations[i];
        double flo = i_lo ? f_i : f_j;
        double fhi = i_lo ? f_j : f_i;
        if (fund->verified && flo >= 300.0 &&
            fund->env_high > harm->env_high * 4.5) {
          for (int m = 2; m <= 4; m++) {
            if (fabs(fhi - flo * (double)m) <= 6.0) {
              if (harm->verified)
                flush_station_log(state, harm);
              cooldown_pruned_track(state, harm, bin_cooldown);
              break;
            }
          }
          if (!state->stations[i].active)
            break;
        }
      }
    }
  }
}

static void step_station_group(DecoderState *state, const double *raw_mags,
                               double *residual_mags, int *bin_cooldown,
                               uint8_t *fail_count, int nbins,
                               int verified_pass, double effective_sql,
                               double step_ms, double dt_s) {
  int active_idx[MAX_STATIONS], active_cnt = 0;
  StationSnap snap[MAX_STATIONS];
  for (int i = 0; i < MAX_STATIONS; i++) {
    snap[i].freq_hz = state->stations[i].kf_freq_hz;
    snap[i].iq_phase = state->stations[i].iq_phase;
    snap[i].env_high = state->stations[i].env_high;
    snap[i].env_low = state->stations[i].env_low;
    snap[i].active = (uint8_t)(state->stations[i].active != 0);
    snap[i].verified = (uint8_t)(state->stations[i].verified != 0);
    snap[i].confirmed_sig = (uint8_t)(state->stations[i].early_buf_len >= 3 &&
                                      state->stations[i].env_high >
                                          state->stations[i].env_low * 4.2);
    if (state->stations[i].active &&
        (state->stations[i].verified != 0) == verified_pass)
      active_idx[active_cnt++] = i;
  }
  if (active_cnt == 0)
    return;

  int is_dx_mode = (strstr(state->lua_path, "dx.lua") != NULL);
  int nn_throt = atomic_load_explicit(&state->nn_throttle_hold, memory_order_relaxed) > 0;
  int nn_active = (!nn_throt && state->use_nn_decoder && (nn_morse_weights_loaded() ||
                                             nn_morse_ctc_weights_loaded()));
  DspScratch *sc = get_dsp_scratch();
  if (!sc)
    return;
  int tone_det[MAX_STATIONS] = {0};
  double *snap_mags = sc->snap_mags;
  memcpy(snap_mags, residual_mags, sizeof(sc->snap_mags));

#pragma omp parallel for schedule(static) if (active_cnt >= 48)
  for (int k = 0; k < active_cnt; k++) {
    int i = active_idx[k];
    StationTracker *st = &state->stations[i];
    double fft_snr = 0.0;
    update_station_frequency(st, snap_mags, state->local_noise_floor, dt_s,
                             &fft_snr);
    st->qrm_collision = detect_adjacent_station_qrm(snap, i);
    double corr_snr = eval_station_correlator_snr(state, snap, i, st, dt_s);
    double nn_init_ratio = is_dx_mode ? 1.85 : 2.6;
    if (nn_active && (st->nn.enabled || st->env_high > st->env_low * nn_init_ratio)) {
      if (!st->nn.enabled)
        nn_morse_init(&st->nn);
      int b0 = st->tracked_bin - 2;
      if (b0 < 0)
        b0 = 0;
      if (b0 > nbins - 5)
        b0 = nbins - 5;
      nn_morse_push_frame(&st->nn, st->last_corr_mag, st->env_low, st->env_high,
                          &raw_mags[b0], step_ms, st->est_dot_ms);
    }
    double st_sql = (is_dx_mode && st->verified)
                        ? fmax(2.6, effective_sql * 0.85)
                        : effective_sql;
    tone_det[i] = bayesian_tone_detect(st, corr_snr, st_sql);
    if (tone_det[i] || st->last_frame_snr == 0.0)
      st->last_frame_snr = corr_snr;
  }
  for (int k = 0; k < active_cnt; k++) {
    int i = active_idx[k];
    StationTracker *st = &state->stations[i];
    process_station_morse(state, st, tone_det[i], step_ms);
    double env_contrast =
        (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 0.0;
    if (verified_pass && st->active &&
        (st->qrm_collision || env_contrast >= 6.5) &&
        (!state->monitor_audio || mon_out_buffered() == 0 || mon_out_buffered() > 24000))
      cochannel_shadow_step(state, st, step_ms);
    if (!verified_pass && !st->active) {
      int ab = (st->anchor_bin >= 0 && st->anchor_bin < NUM_BINS)
                   ? st->anchor_bin
                   : 0;
      uint8_t fc = fail_count[ab];
      int cd = (st->active_ms > 1200.0)
                   ? 4000
                   : ((st->early_buf_len == 0) ? 600 : 300);
      if (fc >= 1)
        cd += (fc >= 3) ? 4500 : (fc * 1400);
      if (cd > 6000)
        cd = 6000;
      for (int d = -4; d <= 4; d++) {
        int cb = st->anchor_bin + d;
        if (cb >= 0 && cb < NUM_BINS) {
          if (bin_cooldown[cb] < cd)
            bin_cooldown[cb] = cd;
          state->acq_accum[cb] = 0.0;
          if (d >= -2 && d <= 2 && fail_count[cb] < 12)
            fail_count[cb]++;
        }
      }
    } else if (st->active) {
      if (st->verified) {
        for (int d = -4; d <= 4; d++) {
          int cb = st->tracked_bin + d;
          if (cb >= 0 && cb < NUM_BINS)
            fail_count[cb] = 0;
        }
      }
      mask_guard_band(residual_mags, st->tracked_bin);
    }
  }
}

/* O(N) van Herk sliding min/max helper */
static void sliding_minmax_1d(const double *in, double *out, int n, int r,
                              int is_max) {
  static double pref[NUM_BINS];
  static double suff[NUM_BINS];
  int w = 2 * r + 1;
  for (int i = 0; i < n; i++) {
    if ((i % w) == 0)
      pref[i] = in[i];
    else
      pref[i] = is_max ? ((in[i] > pref[i - 1]) ? in[i] : pref[i - 1])
                       : ((in[i] < pref[i - 1]) ? in[i] : pref[i - 1]);
  }
  for (int i = n - 1; i >= 0; i--) {
    if (i == n - 1 || ((i + 1) % w) == 0)
      suff[i] = in[i];
    else
      suff[i] = is_max ? ((in[i] > suff[i + 1]) ? in[i] : suff[i + 1])
                       : ((in[i] < suff[i + 1]) ? in[i] : suff[i + 1]);
  }
  for (int i = 0; i < n; i++) {
    int lo = (i > r) ? (i - r) : 0;
    int hi = (i + r < n) ? (i + r) : (n - 1);
    double a = suff[lo], b = pref[hi];
    out[i] = is_max ? ((a > b) ? a : b) : ((a < b) ? a : b);
  }
}

/* O(N) morphological opening + smoothed multiplicative equalization */
static void subtract_spectral_background(double *mags, int nbins) {
  if (!mags || nbins < 64)
    return;

  static double temp_min[NUM_BINS];
  static double temp_max[NUM_BINS];
  static double bg_smooth[NUM_BINS];
  static double eq_gain[NUM_BINS];
  static int eq_nbins = 0;
  static unsigned int eq_tick = 0;

  int first_init = (eq_nbins != nbins);
  if (first_init || (eq_tick++ & 3u) == 0) {
    eq_nbins = nbins;
    const int r_morph = 14;
    const int r_box = 24;

    sliding_minmax_1d(mags, temp_min, nbins, r_morph, 0);
    sliding_minmax_1d(temp_min, temp_max, nbins, r_morph, 1);

    DspScratch *sc = get_dsp_scratch();
    if (!sc)
      return;
    double *prefix = sc->prefix;
    prefix[0] = 0.0;
    for (int b = 0; b < nbins; b++)
      prefix[b + 1] = prefix[b] + temp_max[b];
    for (int b = 0; b < nbins; b++) {
      int lo = (b > r_box) ? (b - r_box) : 0;
      int hi = (b + r_box < nbins) ? (b + r_box) : (nbins - 1);
      bg_smooth[b] = (prefix[hi + 1] - prefix[lo]) / (double)(hi - lo + 1);
    }

    double med_bg = estimate_band_noise(bg_smooth, nbins, NULL);
    if (med_bg < 1e-6)
      med_bg = 1e-6;
    double min_floor = med_bg * 0.03;
    if (min_floor < 1e-6)
      min_floor = 1e-6;
    for (int b = 0; b < nbins; b++) {
      double local_bg = (bg_smooth[b] > min_floor) ? bg_smooth[b] : min_floor;
      double target_eq = med_bg / local_bg;
      if (target_eq > 25.0)
        target_eq = 25.0;
      if (first_init)
        eq_gain[b] = target_eq;
      else
        eq_gain[b] = 0.85 * eq_gain[b] + 0.15 * target_eq;
    }
  }
  for (int b = 0; b < nbins; b++)
    mags[b] *= eq_gain[b];
}

void process_fft_frame(DecoderState *state, double step_ms) {
  int def_bins = (NUM_BINS < 413) ? NUM_BINS : 413;
  int nbins = (state->active_bins >= 160 && state->active_bins <= NUM_BINS)
                  ? state->active_bins
                  : def_bins;
  double span_hz = (double)nbins * BIN_HZ;
  state->frame_count++;
  if (state->qrn_hold_frames > 0)
    state->qrn_hold_frames--;

  int decay_fc = ((state->frame_count % 2400) == 0);
  for (int b = 0; b < nbins; b++) {
    if (state->bin_cooldown[b] > 0)
      state->bin_cooldown[b]--;
    if (decay_fc && state->fail_count[b] > 0)
      state->fail_count[b]--;
  }

  /* Decimate FFT rate to 100 Hz on ultra-wide (> 24 kHz) spans or when
   * live WAV monitor buffer dips below 400 ms on slower CPUs */
  static int mon_relief_active = 0;
  if (!state->is_wav_mode && state->monitor_audio) {
    unsigned int mb = mon_out_buffered();
    if (mb > 0 && mb < 24000)
      mon_relief_active = 1;
    else if (mb == 0 || mb >= 48000)
      mon_relief_active = 0;
  } else {
    mon_relief_active = 0;
  }
  int mon_starving = mon_relief_active;
  int run_fft = (state->avg_noise_floor == 0.0 ||
                 (span_hz <= 48000.0 && !mon_starving) ||
                 (state->frame_count & 1u) == 0);

  DspScratch *sc = get_dsp_scratch();
  if (!sc)
    return;
  static double cached_mags[NUM_BINS];
  static double cached_band_max = 0.0;
  double *mags = sc->mags, band_max_mag = cached_band_max;

  if (run_fft) {
    double *real = sc->real, *imag = sc->imag;
    memset(real, 0, sizeof(sc->real));
    memset(imag, 0, sizeof(sc->imag));
    for (int i = 0; i < WIN_SIZE; i++)
      real[i] = state->sample_ring[i] * state->hann_window[i];
    fft_radix2(real, imag, FFT_SIZE);

    double *disp_mags = sc->disp_mags;
    band_max_mag = 0.0;
    for (int b = 0; b < nbins; b++) {
      int fft_idx = MIN_BIN + b;
      mags[b] =
          sqrt(real[fft_idx] * real[fft_idx] + imag[fft_idx] * imag[fft_idx]);
      disp_mags[b] = mags[b];
      if (mags[b] > band_max_mag)
        band_max_mag = mags[b];
    }
    for (int b = nbins; b < NUM_BINS; b++) {
      mags[b] = 0.0;
      disp_mags[b] = 0.0;
    }

    subtract_spectral_background(disp_mags, nbins);

    for (int b = 0; b < nbins; b++) {
      state->display_spectrum[b] =
          (disp_mags[b] > state->display_spectrum[b])
              ? disp_mags[b]
              : ((0.72 * state->display_spectrum[b]) + (0.28 * disp_mags[b]));
    }
    memcpy(cached_mags, mags, sizeof(double) * (size_t)nbins);
    cached_band_max = band_max_mag;
  } else {
    memcpy(mags, cached_mags, sizeof(double) * (size_t)nbins);
    for (int b = nbins; b < NUM_BINS; b++)
      mags[b] = 0.0;
  }

  int noise_start =
      (state->iq_mode && span_hz > 24000.0) ? (int)llround(1350.0 / BIN_HZ) : 0;
  if (noise_start >= nbins)
    noise_start = 0;
  double effective_sql =
      state->squelch_snr +
      (state->auto_squelch ? state->dyn_squelch_offset : 0.0);
  if (effective_sql > 15.0)
    effective_sql = 15.0;

  if (run_fft) {
    static double cached_local[NUM_BINS];
    static int cached_local_nbins = 0;
    static unsigned int local_nf_tick = 0;
    double instant_noise =
        estimate_band_noise(mags + noise_start, nbins - noise_start, NULL);
    if (cached_local_nbins != nbins || (local_nf_tick++ & 3u) == 0) {
      estimate_local_band_noise(mags, cached_local, nbins, instant_noise);
      cached_local_nbins = nbins;
    }
    const double *instant_local = cached_local;

    if (state->avg_noise_floor == 0.0) {
      state->avg_noise_floor = instant_noise;
      memcpy(state->local_noise_floor, instant_local,
             sizeof(state->local_noise_floor));
    }

    int max_nb_bins = (int)llround(28000.0 / BIN_HZ);
    int active_end = (nbins < max_nb_bins) ? nbins : max_nb_bins;
    double nb_mult = (state->nb_thresh >= 2.0 && state->nb_thresh <= 8.0)
                         ? state->nb_thresh
                         : 3.5;
    int hot_bins = 0;
    for (int b = noise_start; b < active_end; b++)
      if (mags[b] > state->local_noise_floor[b] * nb_mult)
        hot_bins++;
    int span_bins = active_end - noise_start;
    int blank_thresh = (state->consecutive_blanked == 0)
                           ? ((span_bins * 13) / 20)
                           : ((span_bins * 3) / 4);
    int is_broadband_qrn = (hot_bins > blank_thresh);
    if (is_broadband_qrn && band_max_mag > state->avg_noise_floor * 50.0 &&
        instant_noise < state->avg_noise_floor * 2.0) {
      is_broadband_qrn = 0;
    }
    if (state->noise_blanker && is_broadband_qrn &&
        state->avg_noise_floor > 0.1 && state->consecutive_blanked < 2) {
      state->nb_blanked_frames++;
      state->consecutive_blanked++;
      state->qrn_hold_frames = 120;
      for (int i = 0; i < MAX_STATIONS; i++) {
        if (state->stations[i].active) {
          double dphi = (2.0 * M_PI * state->stations[i].kf_freq_hz) / SAMPLE_RATE;
          state->stations[i].iq_phase = fmod(state->stations[i].iq_phase - dphi * HOP_SIZE, 2.0 * M_PI);
          if (state->stations[i].iq_phase < 0.0) state->stations[i].iq_phase += 2.0 * M_PI;
          state->stations[i].has_prev_iq = 0;
          state->stations[i].p_tone =
              0.75 * state->stations[i].p_tone + 0.25 * 0.5;
          process_station_morse(state, &state->stations[i], 0, step_ms);
        }
      }
      return;
    }
    state->consecutive_blanked = 0;
    double global_alpha =
        (instant_noise < state->avg_noise_floor) ? 0.15 : 0.015;
    state->avg_noise_floor = ((1.0 - global_alpha) * state->avg_noise_floor) +
                             (global_alpha * instant_noise);

    if (span_hz <= 24000.0) {
      double max_local_nf = state->avg_noise_floor * 2.2;
      for (int b = 0; b < nbins; b++) {
        double alpha =
            (instant_local[b] < state->local_noise_floor[b]) ? 0.15 : 0.015;
        state->local_noise_floor[b] =
            ((1.0 - alpha) * state->local_noise_floor[b]) +
            (alpha * instant_local[b]);
        if (state->local_noise_floor[b] > max_local_nf)
          state->local_noise_floor[b] = max_local_nf;
      }
    } else {
      const int sub_w = (int)llround(5000.0 / BIN_HZ);
      for (int s0 = 0; s0 < nbins; s0 += sub_w) {
        int slen = (s0 + sub_w <= nbins) ? sub_w : (nbins - s0);
        double sub_nf = (slen >= 32)
                            ? estimate_band_noise(mags + s0, slen, NULL)
                            : state->avg_noise_floor;
        if (sub_nf < state->avg_noise_floor * 0.5)
          sub_nf = state->avg_noise_floor * 0.5;
        double max_sub_nf = sub_nf * 2.2;
        for (int b = s0; b < s0 + slen; b++) {
          double alpha =
              (instant_local[b] < state->local_noise_floor[b]) ? 0.15 : 0.015;
          state->local_noise_floor[b] =
              ((1.0 - alpha) * state->local_noise_floor[b]) +
              (alpha * instant_local[b]);
          if (state->local_noise_floor[b] > max_sub_nf)
            state->local_noise_floor[b] = max_sub_nf;
        }
      }
    }
  }

  prune_duplicate_stations(state, state->bin_cooldown);

  double *residual_mags = sc->residual_mags;
  memcpy(residual_mags, mags, sizeof(sc->residual_mags));

  double dt_s = step_ms / 1000.0;
  step_station_group(state, mags, residual_mags, state->bin_cooldown,
                     state->fail_count, nbins, 1, effective_sql, step_ms, dt_s);
  step_station_group(state, mags, residual_mags, state->bin_cooldown,
                       state->fail_count, nbins, 0, effective_sql, step_ms, dt_s);

  for (int b = 0; b < nbins; b++) {
    double safe_nf = (state->local_noise_floor[b] > 1e-6)
                         ? state->local_noise_floor[b]
                         : 1e-6;
    double inst_snr = residual_mags[b] / safe_nf;
    if (inst_snr > 12.0)
      inst_snr = 12.0;
    state->acq_accum[b] = (0.55 * state->acq_accum[b]) + (0.45 * inst_snr);
  }

  if (!run_fft)
    return;

  if ((unsigned long)state->frame_count >= state->acq_tf_due) {
    unsigned long fc = (unsigned long)state->frame_count;
    state->acq_tf_due += NN_ACQ_ROW_HOPS;
    if (state->acq_tf_due <= fc)
      state->acq_tf_due = fc + NN_ACQ_ROW_HOPS;
    if (state->acq_tf_rows < NN_ACQ_FRAMES)
      state->acq_tf_rows++;
    int row = state->acq_tf_head % NN_ACQ_FRAMES;
    for (int b = 0; b < nbins; b++) {
      double safe_nf = (state->local_noise_floor[b] > 1e-6)
                           ? state->local_noise_floor[b]
                           : 1e-6;
      double snr = residual_mags[b] / safe_nf;
      if (snr > 25.0)
        snr = 25.0;
      state->acq_tf_ring[row][b] = (float)log1p(snr);
    }
    state->acq_tf_head = (row + 1) % NN_ACQ_FRAMES;
  }

  double res_p75 = 0.0,
         res_noise = estimate_band_noise(residual_mags + noise_start,
                                         nbins - noise_start, &res_p75);
  double safe_rn = (res_noise > 1e-6) ? res_noise : 1e-6;
  double target_offset = ((res_p75 / safe_rn) - 1.75) * 1.1;
  if (target_offset < 0.0)
    target_offset = 0.0;
  if (target_offset > 1.8)
    target_offset = 1.8;
  state->dyn_squelch_offset =
      (0.998 * state->dyn_squelch_offset) + (0.002 * target_offset);
  if (state->dyn_squelch_offset > 0.75 && state->qrn_hold_frames < 40)
    state->qrn_hold_frames = 40;

  if (state->frame_count >= 20 && state->avg_noise_floor >= 1e-6) {
    if (span_hz <= 24000.0) {
      acquire_new_stations(state, residual_mags, state->bin_cooldown,
                           band_max_mag, effective_sql, step_ms);
    } else {
      const int win_w = (int)llround(5000.0 / BIN_HZ);
      const int step_w = (int)llround(4500.0 / BIN_HZ);
      int acq_start = (state->iq_mode && span_hz > 24000.0)
                          ? (int)llround(1050.0 / BIN_HZ)
                          : 0;
      int saved_active = state->active_bins;
      double *sub_res = sc->sub_res;
      for (int s0 = acq_start; s0 < nbins; s0 += step_w) {
        int send = s0 + win_w;
        if (send > nbins)
          send = nbins;
        if (send - s0 < 160)
          break;
        int has_cand = 0;
        for (int b = s0; b < send; b++) {
          double cand_accum_min = (strstr(state->lua_path, "dx.lua") != NULL) ? 2.55 : 3.2;
          if (state->bin_cooldown[b] == 0 && state->acq_accum[b] >= cand_accum_min) {
            has_cand = 1;
            break;
          }
        }
        if (!has_cand)
          continue;
        memset(sub_res, 0, sizeof(double) * (size_t)send);
        memcpy(sub_res + s0, residual_mags + s0,
               sizeof(double) * (size_t)(send - s0));
        double sub_max = 0.0;
        for (int b = s0; b < send; b++)
          if (mags[b] > sub_max)
            sub_max = mags[b];
        state->active_bins = send;
        acquire_new_stations(state, sub_res, state->bin_cooldown, sub_max,
                             effective_sql, step_ms);
        memcpy(residual_mags + s0, sub_res + s0,
               sizeof(double) * (size_t)(send - s0));
      }
      state->active_bins = saved_active;
    }
  }
}
