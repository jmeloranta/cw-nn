#define _DEFAULT_SOURCE
#include "rtlsdr_in.h"
#include "audio_internal.h"
#include "morse.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const uint32_t k_rtl_rates[] = {256000, 960000, 1536000, 1920000};
static const char *k_rtl_labels[] = {
    "RTL-SDR 256 kSPS (max 40k)", "RTL-SDR 960 kSPS (5x)",
    "RTL-SDR 1536 kSPS (8x)", "RTL-SDR 1920 kSPS (10x)"};
#define DEFAULT_RATE_IDX 1

int rtlsdr_in_get_rate_count(void) { return 4; }

const char *rtlsdr_in_get_rate_label(int rate_index, int *is_default) {
  if (rate_index < 0 || rate_index >= 4)
    return NULL;
  if (is_default)
    *is_default = (rate_index == DEFAULT_RATE_IDX);
  return k_rtl_labels[rate_index];
}

uint32_t rtlsdr_in_get_rate_hz(int rate_index) {
  return k_rtl_rates[(rate_index < 0 || rate_index >= 4) ? DEFAULT_RATE_IDX
                                                         : rate_index];
}

#if defined(HAVE_RTLSDR) || defined(HAVE_LIBRTLSDR)
#include <rtl-sdr.h>

struct RtlSdrSession {
  DecoderState *state;
  rtlsdr_dev_t *dev;
  pthread_t thread;
  atomic_int stop_flag;
  int thread_running, num_gains, gains[64];
  uint32_t fs_hz, resamp_acc, count_in;
  double dc_i, dc_q, acc_i, acc_q, stg1_i, stg1_q, iq_phase, agc_peak;
};

int rtlsdr_in_get_gain_count(RtlSdrSession *rtl) {
  return rtl ? (rtl->num_gains + 1) : 1;
}

const char *rtlsdr_in_get_gain_label(RtlSdrSession *rtl, int index, char *buf,
                                     size_t sz, int *is_selected) {
  if (is_selected)
    *is_selected = 0;
  int cur_gain = -1;
  if (rtl && rtl->state) {
    ma_mutex_lock(&rtl->state->state_mutex);
    cur_gain = rtl->state->rtlsdr_gain_tenths;
    ma_mutex_unlock(&rtl->state->state_mutex);
  }
  if (index <= 0 || !rtl || index > rtl->num_gains) {
    if (is_selected && index <= 0 && (!rtl || cur_gain < 0))
      *is_selected = 1;
    snprintf(buf, sz, "Auto Gain");
    return buf;
  }
  int g = rtl->gains[index - 1];
  if (is_selected && cur_gain >= 0 && rtl->num_gains > 0) {
    int best = 0, best_d = abs(rtl->gains[0] - cur_gain);
    for (int i = 1; i < rtl->num_gains; i++) {
      int d = abs(rtl->gains[i] - cur_gain);
      if (d < best_d) {
        best = i;
        best_d = d;
      }
    }
    if (best == index - 1)
      *is_selected = 1;
  }
  snprintf(buf, sz, "%.1f dB", g / 10.0);
  return buf;
}

void rtlsdr_in_set_gain_index(RtlSdrSession *rtl, int index) {
  if (!rtl || !rtl->dev || !rtl->state)
    return;
  if (index <= 0 || index > rtl->num_gains) {
    ma_mutex_lock(&rtl->state->state_mutex);
    rtl->state->rtlsdr_gain_tenths = -1;
    ma_mutex_unlock(&rtl->state->state_mutex);
    rtlsdr_set_tuner_gain_mode(rtl->dev, 0);
  } else {
    int g = rtl->gains[index - 1];
    ma_mutex_lock(&rtl->state->state_mutex);
    rtl->state->rtlsdr_gain_tenths = g;
    ma_mutex_unlock(&rtl->state->state_mutex);
    rtlsdr_set_tuner_gain_mode(rtl->dev, 1);
    rtlsdr_set_tuner_gain(rtl->dev, g);
  }
}

void rtlsdr_in_set_freq_khz(RtlSdrSession *rtl, double user_khz) {
  if (!rtl || !rtl->dev || !rtl->state)
    return;
  if (user_khz < 10.0)
    user_khz = 10.0;
  ma_mutex_lock(&rtl->state->state_mutex);
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (rtl->state->stations[i].active) {
      flush_station_log(rtl->state, &rtl->state->stations[i]);
      rtl->state->stations[i].active = 0;
    }
  }
  memset(rtl->state->acq_accum, 0, sizeof(rtl->state->acq_accum));
  rtl->state->spot_count = 0;
  rtl->state->dial_khz = user_khz + rtl->state->iq_offset_khz - 1.5;
  double up_khz = rtl->state->upconverter_khz;
  ma_mutex_unlock(&rtl->state->state_mutex);
  rtlsdr_set_center_freq(rtl->dev,
                         (uint32_t)llround((user_khz + up_khz) * 1000.0));
}

static void rtlsdr_rx_cb(unsigned char *buf, uint32_t len, void *ctx) {
  RtlSdrSession *rtl = (RtlSdrSession *)ctx;
  if (!rtl || !rtl->dev || !rtl->state)
    return;
  if (atomic_load(&rtl->stop_flag)) {
    rtlsdr_cancel_async(rtl->dev);
    return;
  }
  ma_mutex_lock(&rtl->state->state_mutex);
  double offset_khz = rtl->state->iq_offset_khz;
  ma_mutex_unlock(&rtl->state->state_mutex);

  uint32_t total_iq = len / 2, out_n = 0;
  float iq_dec[2048], mono[1024];
  double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;
  for (uint32_t n = 0; n < total_iq; n++) {
    double vi = ((double)buf[2 * n] - 127.5) * (1.0 / 127.5),
           vq = ((double)buf[2 * n + 1] - 127.5) * (1.0 / 127.5);
    rtl->dc_i += 0.0005 * (vi - rtl->dc_i);
    rtl->dc_q += 0.0005 * (vq - rtl->dc_q);
    rtl->acc_i += (vi - rtl->dc_i);
    rtl->acc_q += (vq - rtl->dc_q);
    rtl->count_in++;
    rtl->resamp_acc += SAMPLE_RATE;
    if (rtl->resamp_acc >= rtl->fs_hz) {
      rtl->resamp_acc -= rtl->fs_hz;
      if (rtl->count_in == 0)
        continue;
      double inv_c = 1.0 / (double)rtl->count_in;
      double d1_i = rtl->acc_i * inv_c, d1_q = rtl->acc_q * inv_c;
      rtl->acc_i = 0.0;
      rtl->acc_q = 0.0;
      rtl->count_in = 0;
      iq_dec[2 * out_n] = (float)(0.5 * (d1_i + rtl->stg1_i));
      iq_dec[2 * out_n + 1] = (float)(0.5 * (d1_q + rtl->stg1_q));
      rtl->stg1_i = d1_i;
      rtl->stg1_q = d1_q;
      if (++out_n == 1024) {
        mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &rtl->iq_phase,
                     &rtl->agc_peak);
        audio_process_chunk(rtl->state, mono, out_n, step_ms);
        out_n = 0;
      }
    }
  }
  if (out_n > 0) {
    mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &rtl->iq_phase,
                 &rtl->agc_peak);
    audio_process_chunk(rtl->state, mono, out_n, step_ms);
  }
}
static void *rtlsdr_worker(void *p) {
  RtlSdrSession *rtl = (RtlSdrSession *)p;
  if (!atomic_load(&rtl->stop_flag))
    rtlsdr_read_async(rtl->dev, rtlsdr_rx_cb, p, 0, 16384);
  return NULL;
}

RtlSdrSession *rtlsdr_in_start(DecoderState *state, int rate_index) {
  if (!state)
    return NULL;
  uint32_t dev_count = rtlsdr_get_device_count();
  if (dev_count == 0 || (uint32_t)state->rtlsdr_dev_index >= dev_count) {
    fprintf(stderr, "[RTL-SDR] No device #%d.\n", state->rtlsdr_dev_index);
    return NULL;
  }
  RtlSdrSession *rtl = calloc(1, sizeof(RtlSdrSession));
  if (!rtl)
    return NULL;
  rtl->state = state;
  rtl->agc_peak = 1e-4;
  atomic_init(&rtl->stop_flag, 0);
  if (rtlsdr_open(&rtl->dev, (uint32_t)state->rtlsdr_dev_index) < 0) {
    free(rtl);
    return NULL;
  }

  int ng = rtlsdr_get_tuner_gains(rtl->dev, NULL);
  if (ng > 0) {
    rtl->num_gains = (ng > 64) ? 64 : ng;
    rtlsdr_get_tuner_gains(rtl->dev, rtl->gains);
  }

  rtl->fs_hz = rtlsdr_in_get_rate_hz(rate_index);
  if (state->rtlsdr_ppm != 0)
    rtlsdr_set_freq_correction(rtl->dev, state->rtlsdr_ppm);
  if (state->rtlsdr_direct > 0)
    rtlsdr_set_direct_sampling(rtl->dev, state->rtlsdr_direct);
  rtlsdr_set_agc_mode(rtl->dev, 0);
  if (rtlsdr_set_sample_rate(rtl->dev, rtl->fs_hz) < 0) {
    rtlsdr_close(rtl->dev);
    free(rtl);
    return NULL;
  }
  rtlsdr_set_tuner_bandwidth(rtl->dev,
                             (state->rtlsdr_bw_khz > 0)
                                 ? ((uint32_t)state->rtlsdr_bw_khz * 1000u)
                                 : 0u);

  ma_mutex_lock(&state->state_mutex);
  double user_khz = (state->dial_khz > 0.0)
                        ? (state->dial_khz - state->iq_offset_khz + 1.5)
                        : 7020.0;
  int init_gain = state->rtlsdr_gain_tenths;
  ma_mutex_unlock(&state->state_mutex);

  rtlsdr_in_set_freq_khz(rtl, user_khz);
  int g_idx = 0;
  if (init_gain >= 0 && rtl->num_gains > 0) {
    int best = 0, best_d = abs(rtl->gains[0] - init_gain);
    for (int i = 1; i < rtl->num_gains; i++) {
      int d = abs(rtl->gains[i] - init_gain);
      if (d < best_d) {
        best = i;
        best_d = d;
      }
    }
    g_idx = best + 1;
  }
  rtlsdr_in_set_gain_index(rtl, g_idx);
  rtlsdr_reset_buffer(rtl->dev);

  snprintf(state->source_name, sizeof(state->source_name),
           "RTL-SDR #%d (%.0f kSPS)", state->rtlsdr_dev_index,
           rtl->fs_hz / 1000.0);
  if (pthread_create(&rtl->thread, NULL, rtlsdr_worker, rtl) != 0) {
    rtlsdr_close(rtl->dev);
    free(rtl);
    return NULL;
  }
  rtl->thread_running = 1;
  return rtl;
}

void rtlsdr_in_stop(RtlSdrSession *rtl) {
  if (!rtl)
    return;
  atomic_store(&rtl->stop_flag, 1);
  if (rtl->dev)
    rtlsdr_cancel_async(rtl->dev);
  if (rtl->thread_running) {
    pthread_join(rtl->thread, NULL);
    rtl->thread_running = 0;
  }
  if (rtl->dev) {
    rtlsdr_close(rtl->dev);
    rtl->dev = NULL;
  }
  free(rtl);
}

int run_rtlsdr_quiet(DecoderState *state, volatile sig_atomic_t *keep_running) {
  RtlSdrSession *rtl = rtlsdr_in_start(state, DEFAULT_RATE_IDX);
  if (!rtl)
    return 0;
  while (*keep_running)
    usleep(65000);
  rtlsdr_in_stop(rtl);
  return 1;
}
#else
int rtlsdr_in_get_gain_count(RtlSdrSession *rtl) {
  (void)rtl;
  return 1;
}

const char *rtlsdr_in_get_gain_label(RtlSdrSession *rtl, int index, char *buf,
                                     size_t sz, int *is_selected) {
  (void)rtl;
  (void)index;
  if (is_selected)
    *is_selected = 1;
  snprintf(buf, sz, "Auto Gain");
  return buf;
}

void rtlsdr_in_set_gain_index(RtlSdrSession *rtl, int index) {
  (void)rtl;
  (void)index;
}

void rtlsdr_in_set_freq_khz(RtlSdrSession *rtl, double user_khz) {
  (void)rtl;
  (void)user_khz;
}

RtlSdrSession *rtlsdr_in_start(DecoderState *state, int rate_index) {
  (void)state;
  (void)rate_index;
  return NULL;
}

void rtlsdr_in_stop(RtlSdrSession *rtl) { (void)rtl; }

int run_rtlsdr_quiet(DecoderState *state, volatile sig_atomic_t *keep_running) {
  (void)state;
  (void)keep_running;
  return 0;
}
#endif
