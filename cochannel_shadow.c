#include "cochannel_shadow.h"
#include "calldb.h"
#include "morse_emit_internal.h"
#include "nn_morse.h"
#include "speed_lock_internal.h"
#include "viterbi_grid.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

void spotter_process_station_text(DecoderState *state, StationTracker *st);
void update_last_callsign(StationTracker *st, const char *w);

typedef struct {
  int track_id;
  uint64_t last_frame;
  int tone_active;
  int last_stored;
  int hist[3];
  double active_ms;
  double silence_ms;
  double pending_gap_ms;
  double dot_ms;
  double dah_ms;
  double durs[NN_MAX_SLOTS];
  double gaps[NN_MAX_SLOTS];
  int len;
  double lead_gap_ms;
  char last_spotted[16];
} ShadowChan;

static ShadowChan g_shadow[MAX_STATIONS][3];

static void shadow_flush_word(DecoderState *state, StationTracker *st,
                              ShadowChan *sh, ShadowChan *peer1,
                              ShadowChan *peer2) {
  if (sh->len < 4 || sh->len > 48) {
    sh->len = 0;
    return;
  }
  double dah = 0.0;
  double dot = find_bimodal_timing(sh->durs, sh->len, 26.0, 110.0, -1.0, &dah);
  if (dot <= 0.0) {
    sh->len = 0;
    return;
  }
  if (sh->dot_ms > 1.0 && fabs(dot - sh->dot_ms) <= sh->dot_ms * 0.15) {
    sh->dot_ms = 0.65 * sh->dot_ms + 0.35 * dot;
    sh->dah_ms = 0.65 * sh->dah_ms + 0.35 * dah;
  } else {
    sh->dot_ms = dot;
    sh->dah_ms = dah;
  }

  char word[64];
  nn_morse_bind_viterbi(NULL);
  viterbi_segment_elements(sh->durs, sh->gaps, sh->len, sh->dot_ms, sh->dah_ms,
                           sh->dot_ms * 3.0, sh->lead_gap_ms, word,
                           sizeof(word));
  sh->len = 0;

  if (word[0] == '\0' || !has_callsign_shape(word))
    return;
  if (strcmp(word, st->last_callsign) == 0 ||
      strcmp(word, st->runner_callsign) == 0 ||
      strcmp(word, sh->last_spotted) == 0 ||
      (peer1 && strcmp(word, peer1->last_spotted) == 0) ||
      (peer2 && strcmp(word, peer2->last_spotted) == 0))
    return;
  if (calldb_count() == 0 || !calldb_exists(word))
    return;

  size_t wlen = strlen(word);
  size_t rlen = strlen(st->runner_callsign);
  size_t llen = strlen(st->last_callsign);
  if ((rlen >= 3 && wlen >= 3 &&
       strcmp(word + wlen - 3, st->runner_callsign + rlen - 3) == 0) ||
      (llen >= 3 && wlen >= 3 &&
       strcmp(word + wlen - 3, st->last_callsign + llen - 3) == 0))
    return;

  if (st->est_dot_ms <= 1.0)
    return;
  double speed_diff = fabs(sh->dot_ms - st->est_dot_ms) / st->est_dot_ms;
  if (speed_diff < 0.14 && wlen < 5)
    return;

  snprintf(sh->last_spotted, sizeof(sh->last_spotted), "%.*s",
           (int)sizeof(sh->last_spotted) - 1, word);
  update_last_callsign(st, word);
  double saved_dot = st->est_dot_ms;
  st->est_dot_ms = sh->dot_ms;
  for (size_t i = 0; word[i]; i++) {
    append_char_display(st, word[i]);
    append_char_log(st, word[i]);
  }
  append_char_display(st, ' ');
  append_char_log(st, ' ');
  spotter_process_station_text(state, st);
  st->est_dot_ms = saved_dot;
}
static void shadow_step_signal(DecoderState *state, StationTracker *st,
                               ShadowChan *sh, ShadowChan *peer1,
                               ShadowChan *peer2, int raw_on, double step_ms) {
  sh->hist[0] = sh->hist[1];
  sh->hist[1] = sh->hist[2];
  sh->hist[2] = raw_on;
  int tone_on = (sh->hist[0] + sh->hist[1] + sh->hist[2]) >= 2;

  if (tone_on) {
    if (!sh->tone_active) {
      if (sh->last_stored && sh->len > 0 && sh->silence_ms > 0.0 &&
          sh->silence_ms <= 6.5) {
        sh->tone_active = 1;
        sh->last_stored = 0;
        sh->len--;
        sh->active_ms = sh->durs[sh->len] + sh->silence_ms + step_ms;
        sh->pending_gap_ms = sh->gaps[sh->len];
        sh->silence_ms = 0.0;
        return;
      }
      sh->tone_active = 1;
      sh->last_stored = 0;
      sh->pending_gap_ms = sh->silence_ms;
      sh->silence_ms = 0.0;
      sh->active_ms = step_ms;
    } else {
      sh->active_ms += step_ms;
      if (sh->active_ms > 650.0) {
        sh->len = 0;
        sh->last_stored = 0;
      }
    }
  } else {
    if (sh->tone_active) {
      sh->tone_active = 0;
      double dur = sh->active_ms - 5.0;
      double gap = sh->pending_gap_ms;
      sh->silence_ms = step_ms;
      sh->active_ms = 0.0;
      sh->last_stored = 0;

      if (dur >= 18.0 && dur <= 420.0) {
        double wgap = (sh->dot_ms > 1.0) ? (sh->dot_ms * 4.4) : 185.0;
        if (sh->len > 0 && gap >= wgap)
          shadow_flush_word(state, st, sh, peer1, peer2);
        if (sh->len == 0)
          sh->lead_gap_ms = gap;
        if (sh->len < NN_MAX_SLOTS) {
          sh->durs[sh->len] = dur;
          sh->gaps[sh->len] = gap;
          sh->len++;
          sh->last_stored = 1;
        }
      }
    } else {
      sh->silence_ms += step_ms;
      double wgap = (sh->dot_ms > 1.0) ? (sh->dot_ms * 4.6) : 195.0;
      if (sh->len > 0 && sh->silence_ms >= wgap)
        shadow_flush_word(state, st, sh, peer1, peer2);
    }
  }
}

void cochannel_shadow_step(DecoderState *state, StationTracker *st,
                           double step_ms) {
  if (!state || !st || !st->active || !st->verified || !st->early_redecoded)
    return;
  if (nn_morse_get_beam_mode() == NN_BEAM_MODE_GENERAL)
    return;
  int slot = (int)(st - state->stations);
  if (slot < 0 || slot >= MAX_STATIONS)
    return;

  for (int c = 0; c < 3; c++) {
    ShadowChan *sh = &g_shadow[slot][c];
    if (sh->track_id != st->track_id) {
      memset(sh, 0, sizeof(*sh));
      sh->track_id = st->track_id;
      sh->dot_ms = (c == 0)
                       ? (st->est_dot_ms * 1.25)
                       : ((c == 1) ? (st->est_dot_ms * 0.82) : st->est_dot_ms);
      sh->dah_ms = sh->dot_ms * 3.0;
    } else if (state->frame_count > sh->last_frame + 1) {
      sh->len = 0;
      sh->tone_active = 0;
      sh->last_stored = 0;
      sh->active_ms = 0.0;
      sh->silence_ms = 0.0;
      sh->hist[0] = sh->hist[1] = sh->hist[2] = 0;
    }
    sh->last_frame = state->frame_count;
  }

  double contrast = (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
  if (contrast >= 5.5) {
    double low_thresh = 0.19 * st->env_high + 0.81 * st->env_low;
    if (low_thresh < st->env_low * 3.1)
      low_thresh = st->env_low * 3.1;
    shadow_step_signal(state, st, &g_shadow[slot][0], &g_shadow[slot][1],
                       &g_shadow[slot][2],
                       (st->last_corr_mag > low_thresh) ? 1 : 0, step_ms);

    if (contrast >= 8.0) {
      double high_thresh = 0.58 * st->env_high + 0.42 * st->env_low;
      shadow_step_signal(state, st, &g_shadow[slot][1], &g_shadow[slot][0],
                         &g_shadow[slot][2],
                         (st->last_corr_mag > high_thresh) ? 1 : 0, step_ms);
    }
  }

  if (st->qrm_collision && st->last_neighbor_mag > st->env_low * 3.2) {
    int nb_on = (st->last_neighbor_mag > st->last_corr_mag * 0.88) ? 1 : 0;
    shadow_step_signal(state, st, &g_shadow[slot][2], &g_shadow[slot][0],
                       &g_shadow[slot][1], nb_on, step_ms);
  } else if (g_shadow[slot][2].len > 0 || g_shadow[slot][2].tone_active) {
    shadow_step_signal(state, st, &g_shadow[slot][2], &g_shadow[slot][0],
                       &g_shadow[slot][1], 0, step_ms);
  }
}
