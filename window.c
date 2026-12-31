#define _DEFAULT_SOURCE
#include "window.h"
#include "audio_internal.h"
#include "morse.h"
#include "wav_rec.h"
#include <math.h>
#include <pthread.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void compute_sinc_weights(double frac, double fc, double *weights, int taps) {
  if (!weights || taps <= 0)
    return;
  const int half = taps / 2;
  double wsum = 0.0;

  for (int m = 0; m < taps; m++) {
    int tap = m - (half - 1);
    double x = (double)tap - frac;
    double arg = 2.0 * M_PI * fc * x;
    double s = (fabs(x) < 1e-9) ? 1.0 : (sin(arg) / arg);

    double u = (taps > 1) ? (((double)m - frac) / (double)(taps - 1)) : 0.5;
    double w =
        (u >= 0.0 && u <= 1.0)
            ? (0.42 - 0.5 * cos(2.0 * M_PI * u) + 0.08 * cos(4.0 * M_PI * u))
            : 0.0;
    weights[m] = s * w;
    wsum += weights[m];
  }

  if (wsum != 0.0) {
    double inv_wsum = 1.0 / wsum;
    for (int m = 0; m < taps; m++)
      weights[m] *= inv_wsum;
  }
}

enum { IQ_FIR_TAPS = 63, IQ_FIR_HALF = 31 };
static double g_iq_fir_r[IQ_FIR_TAPS], g_iq_fir_i[IQ_FIR_TAPS];
static pthread_once_t g_iq_fir_once = PTHREAD_ONCE_INIT;

static void init_iq_fir(void) {
  const double fc = 41000.0 / SAMPLE_RATE;
  const double f0 = 42000.0 / SAMPLE_RATE;
  double wsum = 0.0;
  for (int m = 0; m < IQ_FIR_TAPS; m++) {
    int k = m - IQ_FIR_HALF;
    double sinc = (k == 0) ? (2.0 * fc)
                           : (sin(2.0 * M_PI * fc * k) / (M_PI * k));
    double u = (double)m / (double)(IQ_FIR_TAPS - 1);
    double win = 0.42 - 0.5 * cos(2.0 * M_PI * u) + 0.08 * cos(4.0 * M_PI * u);
    double h = sinc * win;
    wsum += h;
    double ang = 2.0 * M_PI * f0 * k;
    g_iq_fir_r[m] = h * cos(ang);
    g_iq_fir_i[m] = h * sin(ang);
  }
  if (wsum > 0.0) {
    for (int m = 0; m < IQ_FIR_TAPS; m++) {
      g_iq_fir_r[m] /= wsum;
      g_iq_fir_i[m] /= wsum;
    }
  }
}

static void mix_iq_to_if_state(const float *iq_in, float *mono_out,
                               uint32_t frames, double offset_khz,
                               double *phase, double *agc_peak,
                               double *hist_r, double *hist_i,
                               unsigned int *hpos_ptr) {
  const double shift_hz = IF_CENTER_HZ - (offset_khz * 1000.0);
  const double dphi = (2.0 * M_PI * shift_hz) / SAMPLE_RATE;
  double step_r = cos(dphi), step_i = sin(dphi);
  double wr = cos(*phase), wi = sin(*phase);

  /* 63-tap Blackman-windowed complex bandpass FIR centered at +42 kHz
   * (half-BW = 41 kHz -> passband +1..+83 kHz, -8.7 dB at 0 Hz,
   * >55 dB image rejection below -7 kHz). */
  pthread_once(&g_iq_fir_once, init_iq_fir);

  unsigned int hpos = *hpos_ptr;
  if (*phase == 0.0 && *agc_peak <= 0.0035) {
    memset(hist_r, 0, 64 * sizeof(double));
    memset(hist_i, 0, 64 * sizeof(double));
    hpos = 0;
  }

  double peak = (*agc_peak > 0.0035) ? *agc_peak : 0.0035;

  for (uint32_t i = 0; i < frames; i++) {
    double si = (double)iq_in[2 * i];
    double sq = (double)iq_in[2 * i + 1];

    double ri = si * wr - sq * wi;
    double rq = si * wi + sq * wr;

    hpos = (hpos + 1u) & 63u;
    hist_r[hpos] = ri;
    hist_i[hpos] = rq;

    double y = 0.0;
    for (int m = 0; m < IQ_FIR_TAPS; m++) {
      unsigned int idx = (hpos - (unsigned int)m) & 63u;
      y += hist_r[idx] * g_iq_fir_r[m] - hist_i[idx] * g_iq_fir_i[m];
    }

    /* Auto-gain up to ~15.4x (peak floor 0.35) + slow-release limiter (~1.7s) */
    double ay = fabs(y) * 4.0;
    if (ay > peak)
      peak = 0.98 * peak + 0.02 * ay;
    else
      peak = 0.999997 * peak + 0.000003 * ay;
    if (peak < 0.35)
      peak = 0.35;

    double gain = 4.0 * (0.55 / peak);
    double out = y * gain;
    if (out > 1.0)
      out = 1.0;
    else if (out < -1.0)
      out = -1.0;
    mono_out[i] = (float)out;

    double nwr = wr * step_r - wi * step_i;
    wi = wr * step_i + wi * step_r;
    wr = nwr;
    if ((i & 63) == 63) {
      double inv_norm = 1.5 - 0.5 * (wr * wr + wi * wi);
      wr *= inv_norm;
      wi *= inv_norm;
    }
  }
  *hpos_ptr = hpos;
  *agc_peak = peak;
  *phase = fmod(*phase + dphi * frames, 2.0 * M_PI);
  if (*phase < 0.0)
    *phase += 2.0 * M_PI;
}

void mix_iq_to_if(const float *iq_in, float *mono_out, uint32_t frames,
                  double offset_khz, double *phase, double *agc_peak) {
  static _Thread_local double tls_hist_r[64], tls_hist_i[64];
  static _Thread_local unsigned int tls_hpos = 0;
  mix_iq_to_if_state(iq_in, mono_out, frames, offset_khz, phase, agc_peak,
                     tls_hist_r, tls_hist_i, &tls_hpos);
}

static inline double sdr_decim_clamp_fc(const SdrPolyDecimator *d,
                                          double max_pass_hz) {
  double nyq_limit = (d->phase_step > 1.0) ? (0.42 / d->phase_step) : 0.42;
  double fc = max_pass_hz / (double)d->fs_hz;
  if (fc > nyq_limit)
    fc = nyq_limit;
  if (fc < 0.005)
    fc = 0.005;
  return fc;
}

static void sdr_decim_build_poly(SdrPolyDecimator *d, double max_pass_hz) {
  double fc = sdr_decim_clamp_fc(d, max_pass_hz);
  d->cur_fc = fc;

  double tmp[SDR_DECIM_TAPS];
  for (int p = 0; p < SDR_DECIM_PHASES; p++) {
    double frac = (double)p / (double)SDR_DECIM_PHASES;
    compute_sinc_weights(frac, fc, tmp, SDR_DECIM_TAPS);
    for (int m = 0; m < SDR_DECIM_TAPS; m++)
      d->poly[p][m] = (float)tmp[m];
  }
}

static inline void sdr_decim_ensure_passband(SdrPolyDecimator *d,
                                             double offset_khz) {
  double need_hz = (fabs(offset_khz) + 48.0) * 1000.0;
  if (need_hz < 52000.0)
    need_hz = 52000.0;
  double want_fc = sdr_decim_clamp_fc(d, need_hz);
  if (fabs(want_fc - d->cur_fc) > 0.0005)
    sdr_decim_build_poly(d, need_hz);
}

void sdr_decim_init(SdrPolyDecimator *d, uint32_t fs_hz,
                    uint32_t target_rate_hz) {
  if (!d)
    return;
  memset(d, 0, sizeof(*d));
  if (fs_hz == 0)
    fs_hz = target_rate_hz;
  d->fs_hz = fs_hz;
  d->phase_step = (double)fs_hz / (double)target_rate_hz;
  d->agc_peak = 1e-4;
  sdr_decim_build_poly(d, 52000.0);
}

static void sdr_decim_process_core(SdrPolyDecimator *d, DecoderState *state,
                                   const void *iq_ptr, int fmt_kind,
                                   size_t num_pairs, double offset_khz,
                                   double step_ms) {
  if (!d || !state || !iq_ptr || num_pairs == 0)
    return;
  sdr_decim_ensure_passband(d, offset_khz);

  float iq_dec[2048], mono[1024];
  uint32_t out_n = 0;
  const uint8_t *u8 = (const uint8_t *)iq_ptr;
  const int16_t *s16 = (const int16_t *)iq_ptr;
  const float *f32 = (const float *)iq_ptr;
  double dc_alpha = 0.0005 * ((double)SAMPLE_RATE / (double)d->fs_hz);
  if (dc_alpha < 1e-5)
    dc_alpha = 1e-5;
  else if (dc_alpha > 0.002)
    dc_alpha = 0.002;

  for (size_t n = 0; n < num_pairs; n++) {
    double vi, vq;
    if (fmt_kind == 0) {
      vi = ((double)u8[2 * n] - 127.5) * (1.0 / 127.5);
      vq = ((double)u8[2 * n + 1] - 127.5) * (1.0 / 127.5);
    } else if (fmt_kind == 1) {
      vi = (double)s16[2 * n] * (1.0 / 32768.0);
      vq = (double)s16[2 * n + 1] * (1.0 / 32768.0);
    } else {
      vi = (double)f32[2 * n];
      vq = (double)f32[2 * n + 1];
    }

    d->dc_i += dc_alpha * (vi - d->dc_i);
    d->dc_q += dc_alpha * (vq - d->dc_q);

    d->hist_head = (d->hist_head + 1) & SDR_DECIM_MASK;
    d->hist_i[d->hist_head] = vi - d->dc_i;
    d->hist_q[d->hist_head] = vq - d->dc_q;

    while (d->phase_pos < 1.0) {
      int p = (int)(d->phase_pos * (double)SDR_DECIM_PHASES);
      if (p < 0)
        p = 0;
      else if (p >= SDR_DECIM_PHASES)
        p = SDR_DECIM_PHASES - 1;

      const float *w = d->poly[p];
      double acc_i = 0.0, acc_q = 0.0;
      for (int m = 0; m < SDR_DECIM_TAPS; m++) {
        int idx = (d->hist_head - (SDR_DECIM_TAPS - 1) + m) & SDR_DECIM_MASK;
        acc_i += d->hist_i[idx] * (double)w[m];
        acc_q += d->hist_q[idx] * (double)w[m];
      }

      iq_dec[2 * out_n] = (float)acc_i;
      iq_dec[2 * out_n + 1] = (float)acc_q;
      d->phase_pos += d->phase_step;

      if (++out_n == 1024) {
        wav_rec_push_f32(state, iq_dec, out_n, 2);
        mix_iq_to_if_state(iq_dec, mono, out_n, offset_khz, &d->iq_phase,
                           &d->agc_peak, d->mix_hist_r, d->mix_hist_i,
                           &d->mix_hpos);
        audio_process_chunk(state, mono, out_n, step_ms);
        out_n = 0;
      }
    }
    d->phase_pos -= 1.0;
  }

  if (out_n > 0) {
    wav_rec_push_f32(state, iq_dec, out_n, 2);
    mix_iq_to_if_state(iq_dec, mono, out_n, offset_khz, &d->iq_phase,
                       &d->agc_peak, d->mix_hist_r, d->mix_hist_i,
                       &d->mix_hpos);
    audio_process_chunk(state, mono, out_n, step_ms);
  }
}

void sdr_decim_process_u8(SdrPolyDecimator *d, DecoderState *state,
                          const uint8_t *iq_u8, size_t num_pairs,
                          double offset_khz, double step_ms) {
  sdr_decim_process_core(d, state, iq_u8, 0, num_pairs, offset_khz, step_ms);
}

void sdr_decim_process_s16(SdrPolyDecimator *d, DecoderState *state,
                           const int16_t *iq_s16, size_t num_pairs,
                           double offset_khz, double step_ms) {
  sdr_decim_process_core(d, state, iq_s16, 1, num_pairs, offset_khz, step_ms);
}

void sdr_decim_process_f32(SdrPolyDecimator *d, DecoderState *state,
                           const float *iq_f32, size_t num_pairs,
                           double offset_khz, double step_ms) {
  sdr_decim_process_core(d, state, iq_f32, 2, num_pairs, offset_khz, step_ms);
}

void window_init_hann(double *dst, int len) {
  if (!dst || len <= 0)
    return;
  if (len == 1) {
    dst[0] = 1.0;
    return;
  }
  const double scale = (2.0 * M_PI) / (double)(len - 1);
  for (int i = 0; i < len; i++)
    dst[i] = 0.5 * (1.0 - cos(scale * (double)i));
}
