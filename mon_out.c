#define _DEFAULT_SOURCE
#include "mon_out.h"
#include "miniaudio.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#define MON_RATE 48000
#define MON_RING 262144
#define MON_MASK (MON_RING - 1)
#define MON_IN_RING 524288
#define MON_IN_MASK (MON_IN_RING - 1)
#define MON_DECIM (SAMPLE_RATE / MON_RATE)
#define MON_PITCH_HZ 650.0
#define MON_PREFILL 12000    /* 250 ms initial jitter buffer at 48 kHz */
#define MON_REBUFFER 3840    /* 80 ms recovery cushion after underrun */
#define MON_LOW_WATER 6000   /* 125 ms: gently expand to prevent drain */
#define MON_HIGH_WATER 18000 /* 375 ms: gently contract to prevent lag */

static pthread_mutex_t g_mon_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_in_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_in_cond = PTHREAD_COND_INITIALIZER;
static pthread_t g_mon_thread;
static int g_thread_running = 0;
static atomic_int g_thread_stop = 0;

static ma_device g_dev;
static atomic_int g_open = 0;
static atomic_int g_started = 0;
static atomic_int g_init_failed = 0;
static atomic_int g_flush_req = 0;

static float g_in_ring[MON_IN_RING];
static atomic_uint g_in_head = 0;
static atomic_uint g_in_tail = 0;

static atomic_uint g_cfg_mon_hz_x10 = 15000;
static atomic_uint g_cfg_bw_hz_x10 = 1500;
static atomic_int g_cfg_nb_on = 1;
static atomic_uint g_cfg_nb_thresh_x100 = 350;

static float g_ring[MON_RING];
static atomic_uint g_head = 0;
static atomic_uint g_tail = 0;
static float g_last_sample = 0.0f;
static int g_drift_div = 0;

static double g_prev_mon_hz = 0.0;
static double g_lo_phase = 0.0;
static double g_bfo_phase = 0.0;
static double g_bq1_z1_i = 0.0, g_bq1_z2_i = 0.0, g_bq1_z1_q = 0.0, g_bq1_z2_q = 0.0;
static double g_bq2_z1_i = 0.0, g_bq2_z2_i = 0.0, g_bq2_z1_q = 0.0, g_bq2_z2_q = 0.0;
static double g_acc_i = 0.0, g_acc_q = 0.0;
static double g_agc = 0.024;
static double g_nb_env = 0.0;
static int g_nb_hold = 0;
static int g_cnt = 0;

int mon_out_is_open(void) {
  return atomic_load_explicit(&g_open, memory_order_acquire);
}

unsigned int mon_out_buffered(void) {
  if (!atomic_load_explicit(&g_open, memory_order_acquire))
    return 0;
  unsigned int h = atomic_load_explicit(&g_head, memory_order_acquire);
  unsigned int t = atomic_load_explicit(&g_tail, memory_order_acquire);
  return h - t;
}

static void mon_cb(ma_device *dev, void *pOut, const void *pIn,
                   ma_uint32 frameCount) {
  (void)dev;
  (void)pIn;
  float *out = (float *)pOut;
  if (!atomic_load_explicit(&g_open, memory_order_acquire)) {
    memset(out, 0, frameCount * sizeof(float));
    return;
  }
  unsigned int h = atomic_load_explicit(&g_head, memory_order_acquire);
  unsigned int t = atomic_load_explicit(&g_tail, memory_order_relaxed);
  if (atomic_exchange_explicit(&g_flush_req, 0, memory_order_acq_rel)) {
    t = h;
    atomic_store_explicit(&g_tail, t, memory_order_release);
    atomic_store_explicit(&g_started, 0, memory_order_relaxed);
  }
  unsigned int avail = h - t;
  int st = atomic_load_explicit(&g_started, memory_order_relaxed);

  if (st != 1) {
    unsigned int need = (st == 2) ? MON_REBUFFER : MON_PREFILL;
    if (avail < need) {
      memset(out, 0, frameCount * sizeof(float));
      return;
    }
    atomic_store_explicit(&g_started, 1, memory_order_relaxed);
  }

  if (avail < frameCount) {
    for (ma_uint32 i = 0; i < avail; i++) {
      g_last_sample = g_ring[(t + i) & MON_MASK];
      out[i] = g_last_sample;
    }
    for (ma_uint32 i = avail; i < frameCount; i++) {
      g_last_sample *= 0.94f;
      out[i] = g_last_sample;
    }
    atomic_store_explicit(&g_tail, t + avail, memory_order_release);
    atomic_store_explicit(&g_started, 2, memory_order_relaxed);
    return;
  }

  for (ma_uint32 i = 0; i < frameCount; i++) {
    out[i] = g_ring[(t + i) & MON_MASK];
  }
  g_last_sample = out[frameCount - 1];
  atomic_store_explicit(&g_tail, t + frameCount, memory_order_release);
}

static void mon_process_block(const float *samples, unsigned int frame_count) {
  unsigned int h = atomic_load_explicit(&g_head, memory_order_relaxed);
  unsigned int t = atomic_load_explicit(&g_tail, memory_order_acquire);

  double mon_hz =
      (double)atomic_load_explicit(&g_cfg_mon_hz_x10, memory_order_relaxed) *
      0.1;
  if (mon_hz < 150.0 || mon_hz > 85000.0)
    mon_hz = 1500.0;

  if (g_prev_mon_hz > 0.0 && fabs(mon_hz - g_prev_mon_hz) > 1.0) {
    atomic_store_explicit(&g_flush_req, 1, memory_order_release);
    t = h;
    g_drift_div = 0;
    g_agc = 0.024;
    g_bq1_z1_i = g_bq1_z2_i = g_bq1_z1_q = g_bq1_z2_q = 0.0;
    g_bq2_z1_i = g_bq2_z2_i = g_bq2_z1_q = g_bq2_z2_q = 0.0;
    g_acc_i = g_acc_q = 0.0;
    g_cnt = 0;
  }
  g_prev_mon_hz = mon_hz;

  double dphi = (2.0 * M_PI * mon_hz) / SAMPLE_RATE;
  double step_r = cos(dphi), step_i = sin(dphi);
  double wr = cos(g_lo_phase), wi = sin(g_lo_phase);

  const double bfo_dphi = (2.0 * M_PI * MON_PITCH_HZ) / MON_RATE;
  double bfo_sr = cos(bfo_dphi), bfo_si = sin(bfo_dphi);
  double br = cos(g_bfo_phase), bi = sin(g_bfo_phase);

  double bw_hz =
      (double)atomic_load_explicit(&g_cfg_bw_hz_x10, memory_order_relaxed) *
      0.1;
  if (bw_hz < 40.0 || bw_hz > 1000.0)
    bw_hz = 150.0;

  /* 4th-order Butterworth complex lowpass (2 cascaded biquads at fc = bw_hz/2) */
  double fc = bw_hz * 0.5;
  double w0 = (2.0 * M_PI * fc) / SAMPLE_RATE;
  double sw = sin(w0), cw = cos(w0);
  double a1 = sw / (2.0 * 0.541196100146197);
  double inv1 = 1.0 / (1.0 + a1);
  double b1_0 = ((1.0 - cw) * 0.5) * inv1;
  double b1_1 = (1.0 - cw) * inv1;
  double a1_1 = (-2.0 * cw) * inv1;
  double a1_2 = (1.0 - a1) * inv1;

  double a2 = sw / (2.0 * 1.3065629648763766);
  double inv2 = 1.0 / (1.0 + a2);
  double b2_0 = ((1.0 - cw) * 0.5) * inv2;
  double b2_1 = (1.0 - cw) * inv2;
  double a2_1 = (-2.0 * cw) * inv2;
  double a2_2 = (1.0 - a2) * inv2;

  int nb_on = atomic_load_explicit(&g_cfg_nb_on, memory_order_relaxed) != 0;
  double nb_level = (double)atomic_load_explicit(&g_cfg_nb_thresh_x100,
                                                 memory_order_relaxed) *
                    0.01;
  if (nb_level < 2.0 || nb_level > 8.0)
    nb_level = 3.5;
  double nb_sq_mult = (nb_level * 0.95) * (nb_level * 0.95);

  if (g_nb_env <= 0.0 && frame_count > 0) {
    double sum_x2 = 0.0;
    for (unsigned int i = 0; i < frame_count; i++) {
      double v = (double)samples[i];
      sum_x2 += v * v;
    }
    double mean_x2 = sum_x2 / (double)frame_count;
    g_nb_env = (mean_x2 > 1e-8) ? mean_x2 : 1e-6;
  }

  int bfo_steps = 0;
  int blanked_in_decim = 0;
  int started = atomic_load_explicit(&g_started, memory_order_relaxed);
  static float prev_out_s = 0.0f;
  static double resamp_phase = 0.0;
  if (g_cnt == 0 && g_acc_i == 0.0 && g_acc_q == 0.0 && (h - t) == 0) {
    prev_out_s = 0.0f;
    resamp_phase = 0.0;
  }

  for (unsigned int i = 0; i < frame_count; i++) {
    double x = (double)samples[i];
    double x2 = x * x;

    double eff_nb_env = (g_nb_env > 0.0025) ? g_nb_env : 0.0025;
    int is_impulse = (x2 > eff_nb_env * nb_sq_mult);
    double tracked_x2 = is_impulse ? (eff_nb_env * nb_sq_mult) : x2;
    double env_a = (tracked_x2 < g_nb_env) ? 0.002 : 0.0008;
    g_nb_env += env_a * (tracked_x2 - g_nb_env);

    if (nb_on) {
      if (is_impulse)
        g_nb_hold = 32;
      if (g_nb_hold > 0) {
        g_nb_hold--;
        x = 0.0;
        blanked_in_decim++;
      }
    } else {
      g_nb_hold = 0;
    }

    double mix_i = x * wr;
    double mix_q = -x * wi;

    double nwr = wr * step_r - wi * step_i;
    wi = wr * step_i + wi * step_r;
    wr = nwr;
    if ((i & 63) == 63) {
      double inv_w = 1.5 - 0.5 * (wr * wr + wi * wi);
      wr *= inv_w;
      wi *= inv_w;
    }

    double y1_i = b1_0 * mix_i + g_bq1_z1_i;
    g_bq1_z1_i = b1_1 * mix_i - a1_1 * y1_i + g_bq1_z2_i;
    g_bq1_z2_i = b1_0 * mix_i - a1_2 * y1_i;

    double y1_q = b1_0 * mix_q + g_bq1_z1_q;
    g_bq1_z1_q = b1_1 * mix_q - a1_1 * y1_q + g_bq1_z2_q;
    g_bq1_z2_q = b1_0 * mix_q - a1_2 * y1_q;

    double y2_i = b2_0 * y1_i + g_bq2_z1_i;
    g_bq2_z1_i = b2_1 * y1_i - a2_1 * y2_i + g_bq2_z2_i;
    g_bq2_z2_i = b2_0 * y1_i - a2_2 * y2_i;

    double y2_q = b2_0 * y1_q + g_bq2_z1_q;
    g_bq2_z1_q = b2_1 * y1_q - a2_1 * y2_q + g_bq2_z2_q;
    g_bq2_z2_q = b2_0 * y1_q - a2_2 * y2_q;

    g_acc_i += y2_i;
    g_acc_q += y2_q;
    if (++g_cnt == MON_DECIM) {
      double fi = g_acc_i * (1.0 / MON_DECIM);
      double fq = g_acc_q * (1.0 / MON_DECIM);
      double audio = (fi * br - fq * bi) * 2.0;

      double nbr = br * bfo_sr - bi * bfo_si;
      bi = br * bfo_si + bi * bfo_sr;
      br = nbr;
      if ((++bfo_steps & 63) == 0) {
        double inv_b = 1.5 - 0.5 * (br * br + bi * bi);
        br *= inv_b;
        bi *= inv_b;
      }

      if (blanked_in_decim == 0) {
        double aa = fabs(audio);
        if (aa > g_agc)
          g_agc = 0.992 * g_agc + 0.008 * aa;
        else
          g_agc *= 0.999965;
        if (g_agc < 0.008)
          g_agc = 0.008;
      }
      blanked_in_decim = 0;

      float s = (float)(audio * (0.28 / g_agc));
      if (s > 0.85f || s < -0.85f)
        s = tanhf(s);

      unsigned int used = h - t;
      double rate_step = 1.0;
      if (started >= 1) {
        double target = 12000.0;
        double err = (target - (double)used) / target;
        if (err > 1.0)
          err = 1.0;
        if (err < -1.0)
          err = -1.0;
        double gain = (err > 0.35) ? 0.015 : ((err > 0.0) ? 0.006 : 0.004);
        rate_step = 1.0 - (gain * err);
      }

      while (resamp_phase < 1.0) {
        float interp = prev_out_s + (float)resamp_phase * (s - prev_out_s);
        if ((h - t) < MON_RING) {
          g_ring[h & MON_MASK] = interp;
          h++;
        }
        resamp_phase += rate_step;
      }
      resamp_phase -= 1.0;
      prev_out_s = s;
      g_acc_i = 0.0;
      g_acc_q = 0.0;
      g_cnt = 0;
    }
  }
  g_lo_phase = fmod(g_lo_phase + dphi * frame_count, 2.0 * M_PI);
  g_bfo_phase = atan2(bi, br);
  atomic_store_explicit(&g_head, h, memory_order_release);
}

static void *mon_worker(void *arg) {
  (void)arg;
  (void)setpriority(PRIO_PROCESS, 0, -5);
  float chunk[4096];
  while (!atomic_load_explicit(&g_thread_stop, memory_order_acquire)) {
    unsigned int h = atomic_load_explicit(&g_in_head, memory_order_acquire);
    unsigned int t = atomic_load_explicit(&g_in_tail, memory_order_relaxed);
    unsigned int avail = h - t;

    if (avail < 480u) {
      pthread_mutex_lock(&g_in_lock);
      while (!atomic_load_explicit(&g_thread_stop, memory_order_acquire)) {
        h = atomic_load_explicit(&g_in_head, memory_order_acquire);
        t = atomic_load_explicit(&g_in_tail, memory_order_relaxed);
        if ((h - t) >= 480u)
          break;
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 5000000L;
        if (ts.tv_nsec >= 1000000000L) {
          ts.tv_sec += 1;
          ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&g_in_cond, &g_in_lock, &ts);
      }
      pthread_mutex_unlock(&g_in_lock);
      continue;
    }

    unsigned int take = (avail > 4096u) ? 4096u : avail;
    unsigned int idx = t & MON_IN_MASK;
    unsigned int first = MON_IN_RING - idx;
    if (first >= take) {
      memcpy(chunk, g_in_ring + idx, take * sizeof(float));
    } else {
      memcpy(chunk, g_in_ring + idx, first * sizeof(float));
      memcpy(chunk + first, g_in_ring, (take - first) * sizeof(float));
    }
    atomic_store_explicit(&g_in_tail, t + take, memory_order_release);
    mon_process_block(chunk, take);
  }
  return NULL;
}
static void mon_out_start_locked(DecoderState *state) {
  if (atomic_load(&g_open) || !state || !state->monitor_audio ||
      state->quiet_mode)
    return;
  atomic_store(&g_in_head, 0);
  atomic_store(&g_in_tail, 0);
  atomic_store(&g_head, 0);
  atomic_store(&g_tail, 0);
  atomic_store(&g_started, 0);
  atomic_store(&g_flush_req, 0);
  atomic_store(&g_thread_stop, 0);
  g_last_sample = 0.0f;
  g_drift_div = 0;
  g_prev_mon_hz = 0.0;
  g_lo_phase = 0.0;
  g_bfo_phase = 0.0;
  g_bq1_z1_i = g_bq1_z2_i = g_bq1_z1_q = g_bq1_z2_q = 0.0;
  g_bq2_z1_i = g_bq2_z2_i = g_bq2_z1_q = g_bq2_z2_q = 0.0;
  g_acc_i = 0.0;
  g_acc_q = 0.0;
  g_agc = 0.003;
  g_nb_env = 0.0;
  g_nb_hold = 0;
  g_cnt = 0;
  ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
  cfg.playback.format = ma_format_f32;
  cfg.playback.channels = 1;
  cfg.sampleRate = MON_RATE;
  cfg.periodSizeInMilliseconds = 40;
  cfg.periods = 4;
  cfg.performanceProfile = ma_performance_profile_conservative;
  cfg.dataCallback = mon_cb;
  if (ma_device_init(NULL, &cfg, &g_dev) != MA_SUCCESS) {
    atomic_store(&g_init_failed, 1);
    fprintf(stderr, "[MON] Failed to init audio playback device.\n");
    return;
  }
  atomic_store(&g_init_failed, 0);
  if (ma_device_start(&g_dev) != MA_SUCCESS) {
    atomic_store(&g_init_failed, 1);
    fprintf(stderr, "[MON] Failed to start audio playback device.\n");
    ma_device_uninit(&g_dev);
    return;
  }
  atomic_store_explicit(&g_open, 1, memory_order_release);
  if (!g_thread_running) {
    if (pthread_create(&g_mon_thread, NULL, mon_worker, NULL) == 0) {
      g_thread_running = 1;
    } else {
      atomic_store_explicit(&g_open, 0, memory_order_release);
      ma_device_uninit(&g_dev);
      atomic_store(&g_init_failed, 1);
    }
  }
}
void mon_out_push(const DecoderState *state, const float *samples,
                  ma_uint32 frame_count) {
  if (!state || !state->monitor_audio || state->quiet_mode || !samples ||
      frame_count == 0)
    return;
  if (!atomic_load_explicit(&g_open, memory_order_acquire)) {
    if (!atomic_load(&g_init_failed) &&
        pthread_mutex_trylock(&g_mon_lock) == 0) {
      if (!atomic_load(&g_init_failed))
        mon_out_start_locked((DecoderState *)state);
      pthread_mutex_unlock(&g_mon_lock);
    }
    if (!atomic_load_explicit(&g_open, memory_order_acquire))
      return;
  }
  atomic_store_explicit(&g_cfg_mon_hz_x10,
                        (unsigned int)llround(state->monitor_hz * 10.0),
                        memory_order_relaxed);
  atomic_store_explicit(&g_cfg_bw_hz_x10,
                        (unsigned int)llround(state->monitor_bw_hz * 10.0),
                        memory_order_relaxed);
  atomic_store_explicit(&g_cfg_nb_on, state->noise_blanker ? 1 : 0,
                        memory_order_relaxed);
  atomic_store_explicit(&g_cfg_nb_thresh_x100,
                        (unsigned int)llround(state->nb_thresh * 100.0),
                        memory_order_relaxed);
  unsigned int h = atomic_load_explicit(&g_in_head, memory_order_relaxed);
  unsigned int t = atomic_load_explicit(&g_in_tail, memory_order_acquire);
  unsigned int used = h - t;
  if (used + frame_count > MON_IN_RING)
    return;
  unsigned int idx = h & MON_IN_MASK;
  unsigned int first = MON_IN_RING - idx;
  if (first >= frame_count) {
    memcpy(g_in_ring + idx, samples, frame_count * sizeof(float));
  } else {
    memcpy(g_in_ring + idx, samples, first * sizeof(float));
    memcpy(g_in_ring, samples + first, (frame_count - first) * sizeof(float));
  }
  atomic_store_explicit(&g_in_head, h + frame_count, memory_order_release);
  if (used < 32768u || mon_out_buffered() < 9600u) {
    pthread_mutex_lock(&g_in_lock);
    pthread_cond_signal(&g_in_cond);
    pthread_mutex_unlock(&g_in_lock);
  }
}
void mon_out_start(DecoderState *state) {
  pthread_mutex_lock(&g_mon_lock);
  mon_out_start_locked(state);
  pthread_mutex_unlock(&g_mon_lock);
}
void mon_out_stop(void) {
  pthread_mutex_lock(&g_mon_lock);
  atomic_store(&g_init_failed, 0);
  if (g_thread_running) {
    atomic_store_explicit(&g_thread_stop, 1, memory_order_release);
    pthread_mutex_lock(&g_in_lock);
    pthread_cond_broadcast(&g_in_cond);
    pthread_mutex_unlock(&g_in_lock);
    pthread_join(g_mon_thread, NULL);
    g_thread_running = 0;
  }
  if (atomic_exchange_explicit(&g_open, 0, memory_order_acq_rel))
    ma_device_uninit(&g_dev);
  pthread_mutex_unlock(&g_mon_lock);
}
