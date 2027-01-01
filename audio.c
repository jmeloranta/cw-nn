#define _DEFAULT_SOURCE
#define MA_NO_ENGINE
#define MINIAUDIO_IMPLEMENTATION
#include "audio_internal.h"
#include "dsp.h"
#include "mon_out.h"
#include "wav_rec.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_switched_wav[4096];

void audio_process_chunk(DecoderState *state, const float *samples,
                         ma_uint32 frame_count, double step_ms) {

  wav_rec_push_f32(state, samples, frame_count, 1);
  mon_out_push(state, samples, frame_count);
  for (ma_uint32 i = 0; i < frame_count; i++) {
    float s = samples[i];
    state->corr_ring[state->corr_head] = s;
    if (++state->corr_head >= PRETRIG_RING_SIZE)
      state->corr_head = 0;
    state->sample_ring[state->ring_fill++] = s;
    if (state->ring_fill == WIN_SIZE) {
      double sum_sq = 0.0, max_abs = 0.0;
      for (int k = 0; k < WIN_SIZE; k++) {
        double v = fabs((double)state->sample_ring[k]);
        sum_sq += v * v;
        if (v > max_abs)
          max_abs = v;
      }
      double inst_rms = sqrt(sum_sq / WIN_SIZE);
      double inst_dbfs = (max_abs > 1e-5) ? (20.0 * log10(max_abs)) : -100.0;
      ma_mutex_lock(&state->state_mutex);
      state->running_rms = (0.85 * state->running_rms) + (0.15 * inst_rms);
      state->peak_dbfs = (inst_dbfs > state->peak_dbfs)
                             ? ((0.40 * state->peak_dbfs) + (0.60 * inst_dbfs))
                             : ((0.94 * state->peak_dbfs) + (0.06 * inst_dbfs));
      if (max_abs >= 0.985)
        state->clip_hold_frames = 40;
      else if (state->clip_hold_frames > 0)
        state->clip_hold_frames--;
      process_fft_frame(state, step_ms);
      ma_mutex_unlock(&state->state_mutex);
      memmove(state->sample_ring, state->sample_ring + HOP_SIZE,
              (WIN_SIZE - HOP_SIZE) * sizeof(float));
      state->ring_fill = WIN_SIZE - HOP_SIZE;
    }
  }
}

static void capture_data_callback(ma_device *pDevice, void *pOutput,
                                  const void *pInput, ma_uint32 frameCount) {
  (void)pOutput;
  DecoderState *state = (DecoderState *)pDevice->pUserData;
  if (!pInput || !state)
    return;
  if (state->monitor_audio && !state->quiet_mode && state->frame_count > 100 &&
      mon_out_buffered() < 1920)
    return;
  const float *in = (const float *)pInput;
  float scaled[4096];
  double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;
  ma_uint32 offset = 0;
  while (offset < frameCount) {
    ma_uint32 chunk = frameCount - offset;
    if (chunk > 4096)
      chunk = 4096;
    for (ma_uint32 i = 0; i < chunk; i++)
      scaled[i] = in[offset + i] * INPUT_SCALE;
    audio_process_chunk(state, scaled, chunk, step_ms);
    offset += chunk;
  }
}

static void ensure_capture_context(AudioSession *sess) {
  if (!sess || sess->has_context)
    return;
  if (ma_context_init(NULL, 0, NULL, &sess->context) == MA_SUCCESS) {
    sess->has_context = 1;
    ma_device_info *pPlayback = NULL;
    ma_uint32 playbackCount = 0;
    ma_context_get_devices(&sess->context, &pPlayback, &playbackCount,
                           &sess->capture_infos, &sess->capture_count);
  }
}

AudioSession *audio_session_create(DecoderState *state, const char *wav_path) {
  AudioSession *sess = calloc(1, sizeof(AudioSession));
  if (!sess)
    return NULL;
  sess->state = state;
  sess->wav_path = wav_path;
  atomic_init(&sess->stop_flag, 0);
  if (state->rtlsdr_mode || state->rtltcp_mode || state->kiwisdr_mode ||
      state->spyserver_mode) {
    state->is_wav_mode = 0;
    return sess;
  }
  if (wav_path != NULL) {
    state->is_wav_mode = 1;
    snprintf(state->source_name, sizeof(state->source_name), "WAV: %s",
             wav_path);
    return sess;
  }
  state->is_wav_mode = 0;
  ensure_capture_context(sess);
  return sess;
}

int audio_session_get_device_count(AudioSession *sess) {
  if (!sess)
    return 0;
  if (sess->state && (sess->state->kiwisdr_mode || sess->state->spyserver_mode))
    return 1;
  if (sess->state && (sess->state->rtlsdr_mode || sess->state->rtltcp_mode))
    return rtlsdr_in_get_rate_count();
  if (!sess->has_context)
    ensure_capture_context(sess);
  return (int)sess->capture_count;
}

const char *audio_session_get_device_name(AudioSession *sess, int index,
                                          int *is_default) {
  if (!sess)
    return NULL;
  if (sess->state && sess->state->spyserver_mode) {
    if (is_default)
      *is_default = 1;
    return "SpyServer IQ";
  }
  if (sess->state && sess->state->kiwisdr_mode) {
    if (is_default)
      *is_default = 1;
    return "KiwiSDR 12 kSPS IQ";
  }
  if (sess->state && (sess->state->rtlsdr_mode || sess->state->rtltcp_mode))
    return rtlsdr_in_get_rate_label(index, is_default);
  if (!sess->has_context)
    ensure_capture_context(sess);
  if (index < 0 || (ma_uint32)index >= sess->capture_count)
    return NULL;
  if (is_default)
    *is_default = sess->capture_infos[index].isDefault;
  return sess->capture_infos[index].name;
}
static ma_thread_result MA_THREADCALL wav_worker_thread(void *pUserData) {
  AudioSession *sess = (AudioSession *)pUserData;
  if (sess && sess->state)
    mon_out_start(sess->state);
  wav_worker_run(sess);
  return (ma_thread_result)0;
}

int audio_session_start(AudioSession *sess, int device_index) {
  if (!sess)
    return 0;
  audio_session_stop(sess);
  atomic_store(&sess->stop_flag, 0);
  if (sess->state)
    atomic_store(&sess->state->playback_finished, 0);
  if (sess->wav_path != NULL &&
      !(sess->state &&
        (sess->state->rtlsdr_mode || sess->state->rtltcp_mode ||
         sess->state->kiwisdr_mode || sess->state->spyserver_mode))) {
    if (!wav_worker_prepare(sess))
      return 0;
    if (ma_thread_create(&sess->wav_thread, ma_thread_priority_normal, 0,
                         wav_worker_thread, sess, NULL) != MA_SUCCESS) {
      if (sess->wav_dec_open) {
        ma_decoder_uninit(&sess->wav_dec);
        sess->wav_dec_open = 0;
      }
      return 0;
    }
    sess->wav_thread_running = 1;
    return 1;
  }
  mon_out_start(sess->state);
  if (sess->state && sess->state->spyserver_mode) {
    sess->spy_sess = spyserver_in_start(sess->state);
    return sess->spy_sess != NULL;
  }
  if (sess->state && sess->state->kiwisdr_mode) {
    sess->kiwi_sess = kiwisdr_in_start(sess->state);
    return sess->kiwi_sess != NULL;
  }
  if (sess->state && sess->state->rtltcp_mode) {
    sess->tcp_sess = rtltcp_in_start(sess->state, device_index);
    return sess->tcp_sess != NULL;
  }
  if (sess->state && sess->state->rtlsdr_mode) {
    sess->rtl_sess = rtlsdr_in_start(sess->state, device_index);
    return sess->rtl_sess != NULL;
  }
  ensure_capture_context(sess);
  if (!sess->has_context || sess->capture_count == 0)
    return 0;

  if (device_index < 0) {
    for (ma_uint32 i = 0; i < sess->capture_count; i++) {
      if (sess->capture_infos[i].isDefault) {
        device_index = (int)i;
        break;
      }
    }
    if (device_index < 0)
      device_index = 0;
  }

  ma_device_config dev_cfg = ma_device_config_init(ma_device_type_capture);
  dev_cfg.capture.format = ma_format_f32;
  dev_cfg.capture.channels = 1;
  dev_cfg.sampleRate = SAMPLE_RATE;
  dev_cfg.dataCallback = capture_data_callback;
  dev_cfg.pUserData = sess->state;
  if (device_index >= 0 && (ma_uint32)device_index < sess->capture_count) {
    dev_cfg.capture.pDeviceID = &sess->capture_infos[device_index].id;
    snprintf(sess->state->source_name, sizeof(sess->state->source_name), "%.*s",
             (int)(sizeof(sess->state->source_name) - 1),
             sess->capture_infos[device_index].name);
  } else {
    snprintf(sess->state->source_name, sizeof(sess->state->source_name),
             "DEFAULT CAPTURE");
  }
  if (ma_device_init(&sess->context, &dev_cfg, &sess->device) != MA_SUCCESS)
    return 0;
  if (ma_device_start(&sess->device) != MA_SUCCESS) {
    ma_device_uninit(&sess->device);
    return 0;
  }
  sess->device_open = 1;
  return 1;
}

int audio_session_switch_source(AudioSession *sess, const char *wav_path,
                                int device_index) {
  if (!sess || !sess->state)
    return 0;
  audio_session_stop(sess);
  wav_rec_stop(sess->state);

  DecoderState *st = sess->state;
  ma_mutex_lock(&st->state_mutex);
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (st->stations[i].active) {
      flush_station_log(st, &st->stations[i]);
      st->stations[i].active = 0;
    }
  }
  st->next_track_id = 1;
  st->ring_fill = WIN_SIZE / 2;
  st->corr_head = 0;
  memset(st->sample_ring, 0, sizeof(st->sample_ring));
  memset(st->corr_ring, 0, sizeof(st->corr_ring));
  memset(st->acq_accum, 0, sizeof(st->acq_accum));
  memset(st->bin_cooldown, 0, sizeof(st->bin_cooldown));
  if (wav_path != NULL && wav_path[0] != '\0' && st->iq_mode) {
    st->active_bins = 0;
    if (!st->iq_offset_explicit)
      st->iq_offset_khz = 0.0;
  }
  ma_mutex_unlock(&st->state_mutex);

  if (wav_path != NULL && wav_path[0] != '\0') {
    snprintf(g_switched_wav, sizeof(g_switched_wav), "%s", wav_path);
    sess->wav_path = g_switched_wav;
    st->is_wav_mode = 1;
    const char *base = strrchr(g_switched_wav, '/');
    base = base ? (base + 1) : g_switched_wav;
    snprintf(st->source_name, sizeof(st->source_name), "%s: %.118s",
             st->iq_mode ? "IQ WAV" : "WAV", base);
    return audio_session_start(sess, -1);
  }

  sess->wav_path = NULL;
  st->is_wav_mode = 0;
  if (st->rtlsdr_mode || st->rtltcp_mode || st->kiwisdr_mode ||
      st->spyserver_mode)
    return audio_session_start(sess, device_index);

  ensure_capture_context(sess);
  int dev = device_index;
  if (dev < 0) {
    int cnt = audio_session_get_device_count(sess);
    for (int i = 0; i < cnt; i++) {
      int def = 0;
      audio_session_get_device_name(sess, i, &def);
      if (def) {
        dev = i;
        break;
      }
    }
    if (dev < 0)
      dev = 0;
  }
  return audio_session_start(sess, dev);
}
void audio_session_set_freq_khz(AudioSession *sess, double user_khz) {
  if (!sess || !sess->state)
    return;
  if (sess->spy_sess) {
    spyserver_in_set_freq_khz(sess->spy_sess, user_khz);
  } else if (sess->kiwi_sess) {
    kiwisdr_in_set_freq_khz(sess->kiwi_sess, user_khz);
  } else if (sess->tcp_sess) {
    rtltcp_in_set_freq_khz(sess->tcp_sess, user_khz);
  } else if (sess->rtl_sess) {
    rtlsdr_in_set_freq_khz(sess->rtl_sess, user_khz);
  } else {
    ma_mutex_lock(&sess->state->state_mutex);
    sess->state->dial_khz = user_khz + sess->state->iq_offset_khz - 1.5;
    ma_mutex_unlock(&sess->state->state_mutex);
  }
}

int audio_session_get_gain_count(AudioSession *sess) {
  if (sess && sess->spy_sess)
    return spyserver_in_get_gain_count(sess->spy_sess);
  if (sess && sess->kiwi_sess)
    return kiwisdr_in_get_gain_count(sess->kiwi_sess);
  if (sess && sess->tcp_sess)
    return rtltcp_in_get_gain_count(sess->tcp_sess);
  return (sess && sess->rtl_sess) ? rtlsdr_in_get_gain_count(sess->rtl_sess)
                                  : 1;
}

const char *audio_session_get_gain_label(AudioSession *sess, int index,
                                         char *buf, size_t sz,
                                         int *is_selected) {
  if (sess && sess->spy_sess)
    return spyserver_in_get_gain_label(sess->spy_sess, index, buf, sz,
                                       is_selected);
  if (sess && sess->kiwi_sess)
    return kiwisdr_in_get_gain_label(sess->kiwi_sess, index, buf, sz,
                                     is_selected);
  if (sess && sess->tcp_sess)
    return rtltcp_in_get_gain_label(sess->tcp_sess, index, buf, sz,
                                    is_selected);
  return rtlsdr_in_get_gain_label(sess ? sess->rtl_sess : NULL, index, buf, sz,
                                  is_selected);
}

void audio_session_set_gain_index(AudioSession *sess, int index) {
  if (sess && sess->spy_sess)
    spyserver_in_set_gain_index(sess->spy_sess, index);
  else if (sess && sess->kiwi_sess)
    kiwisdr_in_set_gain_index(sess->kiwi_sess, index);
  else if (sess && sess->tcp_sess)
    rtltcp_in_set_gain_index(sess->tcp_sess, index);
  else if (sess && sess->rtl_sess)
    rtlsdr_in_set_gain_index(sess->rtl_sess, index);
}

void audio_session_stop(AudioSession *sess) {
  if (!sess)
    return;
  atomic_store(&sess->stop_flag, 1);
  if (sess->spy_sess) {
    spyserver_in_stop(sess->spy_sess);
    sess->spy_sess = NULL;
  }
  if (sess->kiwi_sess) {
    kiwisdr_in_stop(sess->kiwi_sess);
    sess->kiwi_sess = NULL;
  }
  if (sess->tcp_sess) {
    rtltcp_in_stop(sess->tcp_sess);
    sess->tcp_sess = NULL;
  }
  if (sess->rtl_sess) {
    rtlsdr_in_stop(sess->rtl_sess);
    sess->rtl_sess = NULL;
  }
  if (sess->wav_thread_running) {
    ma_thread_wait(&sess->wav_thread);
    sess->wav_thread_running = 0;
  }
  if (sess->device_open) {
    ma_device_uninit(&sess->device);
    sess->device_open = 0;
  }
  mon_out_stop();
}

void audio_session_destroy(AudioSession *sess) {
  if (!sess)
    return;
  audio_session_stop(sess);
  wav_rec_stop(sess->state);
  if (sess->has_context) {
    ma_context_uninit(&sess->context);
    sess->has_context = 0;
  }
  free(sess);
}
