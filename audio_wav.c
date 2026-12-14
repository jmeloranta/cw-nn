#define _DEFAULT_SOURCE
#include "audio_internal.h"
#include "mon_out.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void detect_iq_wav_width(DecoderState *state, const char *wav_path) {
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
  double w_hz = fmin(85000.0, fmax(2000.0, native_rate * 0.5));
  int bins = (int)llround(w_hz / BIN_HZ) - MIN_BIN + 1;
  int clamped = (bins < 160) ? 160 : ((bins > NUM_BINS) ? NUM_BINS : bins);
  ma_mutex_lock(&state->state_mutex);
  state->active_bins = clamped;
  ma_mutex_unlock(&state->state_mutex);
}

void mix_iq_to_if(const float *iq_in, float *mono_out, ma_uint32 frames,
                  double offset_khz, double *phase, double *agc_peak) {
  const double shift_hz = 1500.0 - (offset_khz * 1000.0);
  const double dphi = (2.0 * M_PI * shift_hz) / SAMPLE_RATE;
  double step_r = cos(dphi), step_i = sin(dphi);
  double wr = cos(*phase), wi = sin(*phase);

  for (ma_uint32 i = 0; i < frames; i++) {
    double si = (double)iq_in[2 * i];
    double sq = (double)iq_in[2 * i + 1];
    double y = si * wr - sq * wi;

    double ay = fabs(y);
    if (ay > *agc_peak)
      *agc_peak = 0.99 * (*agc_peak) + 0.01 * ay;
    else
      *agc_peak *= 0.9999998;
    if (*agc_peak < 1e-4)
      *agc_peak = 1e-4;

    double gain = 0.35 / (*agc_peak);
    if (gain > 2500.0)
      gain = 2500.0;
    mono_out[i] = (float)(y * gain);

    double nwr = wr * step_r - wi * step_i;
    wi = wr * step_i + wi * step_r;
    wr = nwr;
    if ((i & 63) == 63) {
      double inv_norm = 1.5 - 0.5 * (wr * wr + wi * wi);
      wr *= inv_norm;
      wi *= inv_norm;
    }
  }
  *phase = fmod(*phase + dphi * frames, 2.0 * M_PI);
  if (*phase < 0.0)
    *phase += 2.0 * M_PI;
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
          prev_mon = cur_mon;
        }
        paced_frames += frames_read;
        if (cur_mon) {
          while (should_continue(ctx) && mon_out_buffered() > 4800)
            usleep(2000);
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
    if (res != MA_SUCCESS || frames_read == 0)
      break;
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

void wav_worker_run(AudioSession *sess) {
  detect_iq_wav_width(sess->state, sess->wav_path);
  ma_uint32 ch = sess->state->iq_mode ? 2 : 1;
  ma_decoder_config dec_cfg =
      ma_decoder_config_init(ma_format_f32, ch, SAMPLE_RATE);
  ma_decoder decoder;
  if (ma_decoder_init_file(sess->wav_path, &dec_cfg, &decoder) != MA_SUCCESS) {
    fprintf(stderr, "Failed to open WAV file: %s\n", sess->wav_path);
    atomic_store(&sess->state->playback_finished, 1);
    return;
  }
  feed_wav_decoder(sess->state, &decoder, 1, session_active, sess);
  ma_decoder_uninit(&decoder);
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
