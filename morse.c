#include "morse_internal.h"
#include "nn_wpm.h"
#include <stdlib.h>
#include <string.h>

#define HANN_STRETCH_SHORT_MS 7.0
#define HANN_STRETCH_LONG_MS 10.0

static void clear_nn_valid(NNMorseState *nn) {
  memset(nn->elem_valid, 0, sizeof(nn->elem_valid));
  memset(nn->gap_valid, 0, sizeof(nn->gap_valid));
  memset(nn->char_valid, 0, sizeof(nn->char_valid));
}

static double interpolate_edge_fraction(const StationTracker *st, int rising) {
  double denom =
      rising ? (st->p_tone - st->prev_p_tone) : (st->prev_p_tone - st->p_tone);
  double frac = (denom > 1e-4) ? (rising ? ((st->p_tone - 0.50) / denom)
                                         : ((st->prev_p_tone - 0.50) / denom))
                               : 0.5;
  if (frac < 0.15)
    frac = 0.15;
  if (frac > 0.85)
    frac = 0.85;
  if (st->sub_edge_frac > 0.0 && st->sub_edge_frac != 0.5) {
    frac = 0.65 * st->sub_edge_frac + 0.35 * frac;
  }
  return frac;
}

static void update_farnsworth_char_gap(StationTracker *st, double gap_ms) {
  if (!st || st->est_dot_ms <= 1.0)
    return;
  int slow_or_farn = (st->est_dot_ms >= 54.0);
  double max_gate = slow_or_farn ? 7.20 : 4.65;
  double max_med = slow_or_farn ? 6.60 : 4.35;
  int min_samples = slow_or_farn ? 1 : 3;
  if (gap_ms < st->est_dot_ms * 2.2 || gap_ms > st->est_dot_ms * max_gate)
    return;

  st->gap_hist[st->gap_hist_idx] = gap_ms;
  st->gap_hist_idx = (st->gap_hist_idx + 1) % ELEM_HIST_LEN;
  if (st->gap_hist_count < ELEM_HIST_LEN)
    st->gap_hist_count++;

  if (st->gap_hist_count >= min_samples) {
    double sorted[ELEM_HIST_LEN];
    for (int k = 0; k < st->gap_hist_count; k++)
      sorted[k] = st->gap_hist[k];
    qsort(sorted, st->gap_hist_count, sizeof(double), compare_doubles);
    double med = sorted[st->gap_hist_count / 2];
    if (med < st->est_dot_ms * 3.0)
      med = st->est_dot_ms * 3.0;
    if (med > st->est_dot_ms * max_med)
      med = st->est_dot_ms * max_med;
    st->est_char_gap_ms = 0.75 * st->est_char_gap_ms + 0.25 * med;
  }
}

static double get_word_gap_threshold(const StationTracker *st) {
  double contrast = (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 10.0;
  double base_mult =
      (st->est_dot_ms >= 68.0) ? 3.55 : ((contrast < 5.2) ? 5.15 : 4.85);
  double std_thresh = st->est_dot_ms * base_mult;
  double farn_thresh =
      st->est_char_gap_ms * ((st->est_dot_ms >= 68.0) ? 1.24 : 1.45);
  double thresh = (farn_thresh > std_thresh) ? farn_thresh : std_thresh;
  if (st->est_dot_ms >= 68.0 && st->est_char_gap_ms <= st->est_dot_ms * 3.6 &&
      thresh > ((st->est_dot_ms * 3.65 > 285.0) ? (st->est_dot_ms * 3.65) : 285.0))
    thresh = (st->est_dot_ms * 3.65 > 285.0) ? (st->est_dot_ms * 3.65) : 285.0;
  return thresh;
}

static void handle_tone_onset(DecoderState *state, StationTracker *st,
                              double step_ms) {
  double off_ms = step_ms * interpolate_edge_fraction(st, 1);
  double gap = st->silence_ms + (step_ms - off_ms);
  st->is_tone_active = 1;
  st->active_ms = off_ms;
  st->silence_ms = 0.0;
  st->pending_gap_ms = gap;
  if (!st->early_redecoded && st->early_buf_len > 0 &&
      st->early_buf_len < NN_MAX_SLOTS) {
    nn_morse_on_tone_onset(&st->nn, st->early_buf_len, st->early_elem_durs,
                           st->early_elem_gaps, gap, st->est_dot_ms);
  } else if (st->early_redecoded && st->viterbi_len > 0 &&
             st->viterbi_len < NN_MAX_SLOTS) {
    nn_morse_on_tone_onset(&st->nn, st->viterbi_len, st->viterbi_durs,
                           st->viterbi_gaps, gap, st->est_dot_ms);
  }
  if (st->verified && gap >= 2200.0) {
    if (st->viterbi_len > 0) {
      flush_viterbi_window(state, st, 1);
      clear_nn_valid(&st->nn);
    }
    double fade_reset_ms = (strstr(state->lua_path, "dx.lua") != NULL) ? 15000.0 : 8000.0;
    if (gap >= fade_reset_ms) {
      st->last_callsign[0] = '\0';
      st->runner_callsign[0] = '\0';
      st->peak_mag = 0.0;
      st->early_redecoded = 0;
      st->early_buf_len = 0;
      st->locked_dot_ms = 0.0;
      st->est_char_gap_ms = st->est_dot_ms * 3.0;
      st->dot_hist_count = st->dot_hist_idx = 0;
      st->gap_hist_count = st->gap_hist_idx = 0;
    }
  }
}

/* The element that closes a word gap belongs to the NEXT word. Hide its frames
 * from the CTC decode of the previous word, then put them back. */
static void flush_before_current_element(DecoderState *state, StationTracker *st,
                                         double raw_dur, double gap,
                                         int add_space) {
  static _Thread_local float tail[NN_CTC_BUF_FRAMES][NN_CTC_FEAT_DIM];
  NNMorseState *nn = &st->nn;
  double lead = gap * 0.5, cap = st->est_dot_ms * 3.0;
  if (lead > cap)
    lead = cap;
  int n = (int)((raw_dur + lead) / 5.0) + 3;
  if (n > nn->ctc_len)
    n = nn->ctc_len;
  size_t row = sizeof(nn->ctc_frames[0]);
  memcpy(tail, nn->ctc_frames[nn->ctc_len - n], (size_t)n * row);
  nn->ctc_len -= n;
  flush_viterbi_window(state, st, add_space);
  if (nn->ctc_len + n <= NN_CTC_BUF_FRAMES) {
    memcpy(nn->ctc_frames[nn->ctc_len], tail, (size_t)n * row);
    nn->ctc_len += n;
  }
}

static void handle_element_end(DecoderState *state, StationTracker *st,
                               double raw_dur, double gap) {
  double contrast = (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
  int is_weak_sig = (contrast < 4.5 && st->est_dot_ms >= 58.0);
  int use_long_win = (st->verified && st->early_redecoded &&
                      (st->est_dot_ms >= 75.0 || is_weak_sig ||
                       (st->qrm_collision && st->est_dot_ms >= 58.0)));
  double base_stretch =
      use_long_win ? HANN_STRETCH_LONG_MS : HANN_STRETCH_SHORT_MS;
  double stretch = (base_stretch < st->est_dot_ms * 0.14)
                       ? base_stretch
                       : (st->est_dot_ms * 0.14);

  double snr_scale = (contrast - 2.8) / 3.5;
  if (snr_scale < 0.0)
    snr_scale = 0.0;
  if (snr_scale > 1.0)
    snr_scale = 1.0;
  stretch *= snr_scale;
  if (st->sub_edge_frac > 0.0 &&
      (st->sub_edge_frac <= 0.28 || st->sub_edge_frac >= 0.72))
    stretch *= 0.72;

  double dur = raw_dur - stretch;
  if (st->verified && gap >= 380.0) {
    dur += (st->est_dot_ms * 0.14 < 4.5) ? (st->est_dot_ms * 0.14) : 4.5;
  }
  if (dur < 14.0)
    dur = 14.0;

  if (st->sym_idx < (int)sizeof(st->current_symbol) - 1) {
    st->current_symbol[st->sym_idx++] = bayesian_classify_element(st, dur);
    st->current_symbol[st->sym_idx] = '\0';
  }
  if (st->early_buf_len < 32) {
    st->early_elem_durs[st->early_buf_len] = dur;
    st->early_elem_gaps[st->early_buf_len] = gap;
    st->early_buf_len++;
    if (!st->early_redecoded && st->verified && state->use_nn_wpm &&
        st->early_buf_len >= 10 && st->est_dot_ms < 68.0) {
      double max_d = 0.0, nn_dot = 0.0, nn_dah = 0.0;
      for (int k = 0; k < st->early_buf_len; k++)
        if (st->early_elem_durs[k] > max_d)
          max_d = st->early_elem_durs[k];
      if (max_d <= 135.0 &&
          nn_wpm_estimate(st->early_elem_durs, st->early_elem_gaps,
                          st->early_buf_len, &nn_dot, &nn_dah)) {
        st->est_dot_ms = nn_dot;
        st->est_dah_ms = nn_dah;
      }
    }
    if (!st->early_redecoded)
      nn_morse_on_element_end(&st->nn, st->early_buf_len - 1,
                              st->early_elem_durs, st->early_elem_gaps,
                              st->est_dot_ms);
  }

  int just_redecoded = 0;
  if (!st->early_redecoded) {
    if ((st->early_buf_len >= 9 && gap >= st->est_dot_ms * 2.6) ||
        st->early_buf_len >= 20) {
      redecode_early_characters(state, st);
      just_redecoded = 1;
    }
  } else {
    double speed_dur = dur + 0.65 * stretch;
    double dah_ref = (st->est_dah_ms > st->est_dot_ms * 2.0)
                         ? st->est_dah_ms
                         : (st->est_dot_ms * 3.0);
    if (dur >= st->est_dot_ms * 0.72 && dur <= st->est_dot_ms * 1.38)
      update_median_speed(st, speed_dur);
    else if (dur >= dah_ref * 0.78 && dur <= dah_ref * 1.28)
      update_median_speed(st, speed_dur * (st->est_dot_ms / dah_ref));
    update_farnsworth_char_gap(st, gap);
  }

  if (!just_redecoded) {
    double word_gap_thresh = get_word_gap_threshold(st);
    int is_farnsworth = (st->est_char_gap_ms > st->est_dot_ms * 3.55);
    int hold_lim = is_farnsworth ? 16 : 9;
    int is_de_4elem =
        (st->viterbi_len == 4 && st->viterbi_durs[0] > st->est_dot_ms * 1.9 &&
         st->viterbi_durs[1] < st->est_dot_ms * 1.9 &&
         st->viterbi_durs[2] < st->est_dot_ms * 1.9 &&
         st->viterbi_durs[3] < st->est_dot_ms * 1.9);
    int hold_2word =
        (st->verified && !is_de_4elem && st->viterbi_len <= hold_lim &&
         gap < word_gap_thresh * 1.45);
    if (st->viterbi_len > 0 && gap >= word_gap_thresh && !hold_2word) {
      flush_before_current_element(state, st, raw_dur, gap, 1);
      clear_nn_valid(&st->nn);
    } else if (st->viterbi_len >= 22 && gap >= st->est_dot_ms * 2.25) {
      flush_before_current_element(state, st, raw_dur, gap, 0);
      clear_nn_valid(&st->nn);
    } else if (st->viterbi_len >= NN_MAX_SLOTS - 1) {
      flush_before_current_element(state, st, raw_dur, gap, 0);
      clear_nn_valid(&st->nn);
    }
    if (st->viterbi_len == 0)
      st->viterbi_lead_gap_ms = gap;
    if (st->viterbi_len < NN_MAX_SLOTS) {
      st->viterbi_durs[st->viterbi_len] = dur;
      st->viterbi_gaps[st->viterbi_len] = gap;
      nn_morse_on_element_end(&st->nn, st->viterbi_len, st->viterbi_durs,
                              st->viterbi_gaps, st->est_dot_ms);
      st->viterbi_len++;
    }
  }
}

void drain_and_flush_stations(DecoderState *state) {
  for (int i = 0; i < MAX_STATIONS; i++) {
    StationTracker *st = &state->stations[i];
    if (!st->active)
      continue;
    /* Feed key-up frames so pending symbols and words get decoded. */
    for (int f = 0; f < 160 && st->active; f++) {
      st->prev_p_tone = st->p_tone;
      st->p_tone = 0.01;
      process_station_morse(state, st, 0, 5.0);
    }
    if (st->active)
      flush_station_log(state, st);
    st->active = 0;
  }
}

void process_station_morse(DecoderState *state, StationTracker *st,
                           int tone_detected, double step_ms) {
  if (!st || !st->active)
    return;

  if (tone_detected) {
    if (!st->is_tone_active)
      handle_tone_onset(state, st, step_ms);
    else
      st->active_ms += step_ms;
    st->time_since_last_tone = 0.0;
    if (!st->verified && st->active_ms > 1200.0)
      st->active = 0;
    return;
  }

  if (st->is_tone_active) {
    double on_ms = step_ms * interpolate_edge_fraction(st, 0);
    st->is_tone_active = 0;
    double raw_dur = st->active_ms + on_ms;
    double gap = st->pending_gap_ms;
    st->silence_ms = step_ms - on_ms;
    st->active_ms = 0.0;

    double min_valid_dur = st->early_redecoded
                               ? (st->est_dot_ms * 0.62)
                               : ((st->early_buf_len == 0) ? 20.0 : 15.0);
    if (min_valid_dur < 15.0)
      min_valid_dur = 15.0;
    if (raw_dur >= min_valid_dur)
      handle_element_end(state, st, raw_dur, gap);
  } else {
    st->silence_ms += step_ms;
    st->time_since_last_tone += step_ms;

    if (st->sym_idx > 0 && st->silence_ms >= st->est_dot_ms * 2.3) {
      st->sym_idx = 0;
      st->current_symbol[0] = '\0';
    }
    if (!st->early_redecoded && st->early_buf_len >= 8 &&
        st->silence_ms >= st->est_dot_ms * 3.1) {
      redecode_early_characters(state, st);
    }
    double w_thresh = get_word_gap_threshold(st);
    int is_farn_sil = (st->est_char_gap_ms > st->est_dot_ms * 3.55);
    double silence_flush_thresh =
        (st->verified && st->viterbi_len <= (is_farn_sil ? 40 : 15))
            ? (w_thresh * 1.35)
            : (w_thresh + st->est_dot_ms * 0.25);
    if (st->viterbi_len > 0 && st->silence_ms >= silence_flush_thresh) {
      if (st->verified && st->viterbi_len >= 3 &&
          st->viterbi_durs[st->viterbi_len - 1] < st->est_dot_ms * 0.55) {
        st->viterbi_len--;
        st->nn.elem_valid[st->viterbi_len] = 0;
        st->nn.gap_valid[st->viterbi_len] = 0;
        st->nn.char_valid[st->viterbi_len] = 0;
      }
      if (st->verified && st->viterbi_len >= 3 &&
          st->viterbi_durs[0] < st->est_dot_ms * 0.55) {
        size_t rem = (size_t)(st->viterbi_len - 1);
        st->viterbi_lead_gap_ms += st->viterbi_durs[0] + st->viterbi_gaps[1];
        memmove(st->viterbi_durs, st->viterbi_durs + 1, rem * sizeof(double));
        memmove(st->viterbi_gaps, st->viterbi_gaps + 1, rem * sizeof(double));
        memmove(st->nn.elem_valid, st->nn.elem_valid + 1, rem * sizeof(int));
        memmove(st->nn.gap_valid, st->nn.gap_valid + 1, rem * sizeof(int));
        memmove(st->nn.char_valid, st->nn.char_valid + 1, rem * sizeof(int));
        memmove(st->nn.elem_wgap_prob, st->nn.elem_wgap_prob + 1,
                rem * sizeof(float));
        memmove(st->nn.elem_mark_logp, st->nn.elem_mark_logp + 1,
                rem * sizeof(st->nn.elem_mark_logp[0]));
        memmove(st->nn.elem_gap_logp, st->nn.elem_gap_logp + 1,
                rem * sizeof(st->nn.elem_gap_logp[0]));
        memmove(st->nn.elem_logp, st->nn.elem_logp + 1,
                rem * sizeof(st->nn.elem_logp[0]));
        st->viterbi_len--;
        st->nn.elem_valid[st->viterbi_len] = 0;
        st->nn.gap_valid[st->viterbi_len] = 0;
        st->nn.char_valid[st->viterbi_len] = 0;
      }
      if (st->viterbi_len > 1 || (st->verified && st->viterbi_len == 1 &&
                                  st->viterbi_durs[0] >= st->est_dot_ms * 0.65))
        flush_viterbi_window(state, st, 1);
      else
        st->viterbi_len = 0;
      clear_nn_valid(&st->nn);
    }
    if (st->verified && st->log_idx >= 4 && st->silence_ms >= 2200.0)
      flush_station_log(state, st);
  }

  int general_mode = (nn_morse_get_beam_mode() == NN_BEAM_MODE_GENERAL);
  int is_dx_mode = (strstr(state->lua_path, "dx.lua") != NULL);
  static const double k_verified_timeout_ms =
      (TRACKER_TIMEOUT_MS > 9000.0) ? TRACKER_TIMEOUT_MS : 9000.0;
  double ver_to = (general_mode || is_dx_mode)
                      ? ((k_verified_timeout_ms > 16000.0) ? k_verified_timeout_ms
                                                           : 16000.0)
                      : k_verified_timeout_ms;
  double cand_to = is_dx_mode ? 6500.0 : (general_mode ? 5500.0 : 2400.0);
  double init_to = (is_dx_mode && CANDIDATE_TIMEOUT_MS < 3200.0)
                       ? 3200.0
                       : CANDIDATE_TIMEOUT_MS;
  double timeout_ms = st->verified
                          ? ver_to
                          : ((st->early_redecoded && st->valid_elements >= 2)
                                 ? cand_to
                                 : init_to);
  if (st->time_since_last_tone >= timeout_ms) {
    flush_station_log(state, st);
    st->active = 0;
  }
}
