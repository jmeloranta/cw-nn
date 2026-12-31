#define _DEFAULT_SOURCE
#include "audio_internal.h"
#include "dsp.h"
#include "mon_out.h"
#include "window.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

void detect_iq_wav_width(DecoderState *state, const char *wav_path) {
  if (!state || !state->iq_mode || state->active_bins > 0 || !wav_path)
    return;
  ma_decoder_config probe_cfg = ma_decoder_config_init(ma_format_f32, 0, 0);
  ma_decoder probe;
  double native_rate = SAMPLE_RATE;
  if (ma_decoder_init_file(wav_path, &probe_cfg, &probe) == MA_SUCCESS) {
    if (probe.outputSampleRate >= 8000)
      native_rate = (double)probe.outputSampleRate;
    ma_decoder_uninit(&probe);
  }
  double max_w = (fabs(state->iq_offset_khz) > 0.1) ? 44000.0 : 85000.0;
  double nyquist_w =
      native_rate * 0.5 + fabs(state->iq_offset_khz) * 1000.0 + 1500.0;
  double w_hz = fmin(max_w, fmax(2000.0, nyquist_w));
  int bins = (int)llround(w_hz / BIN_HZ) - MIN_BIN + 1;
  int clamped = (bins < 160) ? 160 : ((bins > NUM_BINS) ? NUM_BINS : bins);
  ma_mutex_lock(&state->state_mutex);
  state->active_bins = clamped;
  ma_mutex_unlock(&state->state_mutex);
}

static void feed_wav_decoder(DecoderState *state, ma_decoder *decoder,
                             int throttle, int (*should_continue)(void *),
                             void *ctx) {
  float raw_buf[1024];
  float mono_buf[512];
  double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;
  double iq_phase = 0.0, agc_peak = 1e-4;
  struct timespec t0;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  ma_uint64 paced_frames = 0;
  int prev_mon = state->monitor_audio;
  int mon_active = 0;

  while (should_continue(ctx)) {
    ma_uint64 frames_read = 0;
    ma_result res =
        ma_decoder_read_pcm_frames(decoder, raw_buf, 512, &frames_read);
    if (frames_read > 0) {
      if (state->iq_mode) {
        ma_mutex_lock(&state->state_mutex);
        double offset_khz = state->iq_offset_khz;
        ma_mutex_unlock(&state->state_mutex);
        mix_iq_to_if(raw_buf, mono_buf, (ma_uint32)frames_read, offset_khz,
                     &iq_phase, &agc_peak);
        audio_process_chunk(state, mono_buf, (ma_uint32)frames_read, step_ms);
      } else {
        audio_process_chunk(state, raw_buf, (ma_uint32)frames_read, step_ms);
      }

      if (throttle) {
        int cur_mon = state->monitor_audio;
        if (cur_mon != prev_mon) {
          clock_gettime(CLOCK_MONOTONIC, &t0);
          paced_frames = 0;
          mon_active = 0;
          prev_mon = cur_mon;
        }
        paced_frames += frames_read;
        if (cur_mon && mon_out_buffered() > 0)
          mon_active = 1;
        if (cur_mon && mon_active) {
          while (should_continue(ctx) && mon_out_buffered() > 105600)
            usleep(4000);
        } else {
          struct timespec now;
          clock_gettime(CLOCK_MONOTONIC, &now);
          double elapsed_us = (now.tv_sec - t0.tv_sec) * 1e6 +
                              (now.tv_nsec - t0.tv_nsec) * 1e-3;
          double target_us = ((double)paced_frames / SAMPLE_RATE) * 1e6;
          if (elapsed_us > target_us + 150000.0) {
            t0 = now;
            paced_frames = 0;
          } else if (target_us > elapsed_us + 2000.0) {
            usleep((useconds_t)(target_us - elapsed_us));
          }
        }
      }
    }
    if (res != MA_SUCCESS || frames_read == 0) {
      if (res != MA_SUCCESS && res != MA_AT_END)
        fprintf(stderr, "[WAV] Decoder stopped with error code %d\n", (int)res);
      break;
    }
  }

  float tail_silence[4096] = {0};
  for (int t = 0; t < 30 && should_continue(ctx); t++) {
    audio_process_chunk(state, tail_silence, 4096, step_ms);
  }
  atomic_store(&state->playback_finished, 1);
}

static int session_active(void *ctx) {
  return !atomic_load(&((AudioSession *)ctx)->stop_flag);
}

static int flag_active(void *ctx) { return *(volatile sig_atomic_t *)ctx != 0; }

int wav_name_is_iq(const char *wav_path) {
  const char *base = strrchr(wav_path, '/');
  return strstr(base ? (base + 1) : wav_path, "_iq_") != NULL;
}

void autodetect_iq_wav_filename(DecoderState *state, const char *wav_path,
                                int freq_explicit, int offset_explicit) {
  if (!state || !wav_path || !wav_path[0])
    return;
  const char *base = strrchr(wav_path, '/');
  base = base ? (base + 1) : wav_path;

  if (strstr(base, "_iq_") != NULL)
    state->iq_mode = 1;

  const char *p = base;
  double center_khz = 0.0;
  while ((p = strchr(p, '_')) != NULL) {
    p++;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end > p && v > 10.0 &&
        (strncmp(end, "kHz", 3) == 0 || strncmp(end, "khz", 3) == 0)) {
      center_khz = v;
      break;
    }
  }
  if (center_khz <= 10.0)
    return;

  int is_kiwi_cap = (strncmp(base, "cwcap_kiwisdr_", 14) == 0);
  int is_cwcap_sdr = (strncmp(base, "cwcap_spyserver_", 16) == 0 ||
                      strncmp(base, "cwcap_rtlsdr_", 13) == 0 ||
                      strncmp(base, "cwcap_rtltcp_", 13) == 0 || is_kiwi_cap);
  if (!offset_explicit && state->iq_offset_khz == 0.0 && is_cwcap_sdr) {
    if (is_kiwi_cap) {
      state->iq_offset_khz = -3.5;
    } else {
      static const double cw_edges[] = {
          1800.0,  3500.0,  5330.5,  5351.5,  7000.0,  10100.0,
          14000.0, 18068.0, 21000.0, 24890.0, 28000.0, 50000.0};
      for (size_t i = 0; i < sizeof(cw_edges) / sizeof(cw_edges[0]); i++) {
        double delta = center_khz - cw_edges[i];
        if (delta >= 5.0 && delta <= 105.0) {
          state->iq_offset_khz = -delta;
          break;
        }
      }
    }
  }

  if (!freq_explicit && state->dial_khz <= 0.0)
    state->dial_khz = is_kiwi_cap ? (center_khz + 3.5) : center_khz;
}

int wav_worker_prepare(AudioSession *sess) {
  if (!sess || !sess->state || !sess->wav_path)
    return 0;
  const char *base = strrchr(sess->wav_path, '/');
  base = base ? (base + 1) : sess->wav_path;
  int is_kiwi_cap = (strncmp(base, "cwcap_kiwisdr_", 14) == 0);

  ma_mutex_lock(&sess->state->state_mutex);
  double prev_dial = sess->state->dial_khz;
  sess->state->dial_khz = 0.0;
  if (!sess->state->iq_offset_explicit)
    sess->state->iq_offset_khz = 0.0;
  autodetect_iq_wav_filename(sess->state, sess->wav_path, 0,
                             sess->state->iq_offset_explicit);
  ma_mutex_unlock(&sess->state->state_mutex);

  detect_iq_wav_width(sess->state, sess->wav_path);
  if (is_kiwi_cap) {
    int bins = (int)llround(10000.0 / BIN_HZ);
    if (bins < 160)
      bins = 160;
    ma_mutex_lock(&sess->state->state_mutex);
    sess->state->active_bins = bins;
    ma_mutex_unlock(&sess->state->state_mutex);
  }

  ma_mutex_lock(&sess->state->state_mutex);
  if (sess->state->dial_khz > 0.0) {
    if (sess->state->iq_mode && !is_kiwi_cap &&
        sess->state->dial_khz > IF_CENTER_KHZ) {
      int ab = (sess->state->active_bins >= 160 &&
                sess->state->active_bins <= NUM_BINS)
                   ? sess->state->active_bins
                   : 413;
      double vis_center_khz =
          0.5 * (bin_to_hz(0) + bin_to_hz(ab - 1)) / 1000.0;
      sess->state->dial_khz += sess->state->iq_offset_khz - vis_center_khz;
    }
  } else {
    sess->state->dial_khz = prev_dial;
  }
  ma_mutex_unlock(&sess->state->state_mutex);

  ma_uint32 ch = sess->state->iq_mode ? 2 : 1;
  ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, ch, SAMPLE_RATE);
  if (ma_decoder_init_file(sess->wav_path, &cfg, &sess->wav_dec) != MA_SUCCESS) {
    fprintf(stderr, "[WAV] Failed to open %s\n", sess->wav_path);
    return 0;
  }
  sess->wav_dec_open = 1;
  return 1;
}

void wav_worker_run(AudioSession *sess) {
  if (!sess || !sess->state || !sess->wav_dec_open)
    return;
  feed_wav_decoder(sess->state, &sess->wav_dec, 1, session_active, sess);
  ma_decoder_uninit(&sess->wav_dec);
  sess->wav_dec_open = 0;
}

int run_wav_playback_quiet(DecoderState *state, const char *wav_path,
                           volatile sig_atomic_t *keep_running) {
  if (!state || !wav_path || !keep_running)
    return 0;
  state->is_wav_mode = 1;
  const char *base = strrchr(wav_path, '/');
  base = base ? (base + 1) : wav_path;
  snprintf(state->source_name, sizeof(state->source_name), "%s: %.118s",
           state->iq_mode ? "IQ WAV" : "WAV", base);
  detect_iq_wav_width(state, wav_path);

  ma_uint32 ch = state->iq_mode ? 2 : 1;
  ma_decoder_config dec_cfg =
      ma_decoder_config_init(ma_format_f32, ch, SAMPLE_RATE);
  ma_decoder decoder;
  if (ma_decoder_init_file(wav_path, &dec_cfg, &decoder) != MA_SUCCESS) {
    fprintf(stderr, "Failed to open WAV file: %s\n", wav_path);
    return 0;
  }
  feed_wav_decoder(state, &decoder, 0, flag_active, (void *)keep_running);
  ma_decoder_uninit(&decoder);
  return 1;
}

int run_live_capture_quiet(DecoderState *state,
                           volatile sig_atomic_t *keep_running) {
  if (!state || !keep_running)
    return 0;
  AudioSession *sess = audio_session_create(state, NULL);
  if (!sess || !audio_session_start(sess, -1)) {
    fprintf(stderr, "Failed to start audio capture device.\n");
    audio_session_destroy(sess);
    return 0;
  }
  while (*keep_running)
    usleep(65000);
  audio_session_destroy(sess);
  return 1;
}
