#define _DEFAULT_SOURCE
#include "window.h"
#include "audio_internal.h"
#include "morse.h"
#include "wav_rec.h"
#include <math.h>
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

void mix_iq_to_if(const float *iq_in, float *mono_out, uint32_t frames,
                  double offset_khz, double *phase, double *agc_peak) {
  const double shift_hz = 1500.0 - (offset_khz * 1000.0);
  const double dphi = (2.0 * M_PI * shift_hz) / SAMPLE_RATE;
  double step_r = cos(dphi), step_i = sin(dphi);
  double wr = cos(*phase), wi = sin(*phase);

  /* Complex 2-pole image-reject filter centered at +26 kHz (passes 0..+52 kHz
   * at unity gain while attenuating the negative-frequency image sideband). */
  const double c_hz = 26000.0;
  const double bw_hz = 26000.0;
  const double alpha = 1.0 - exp(-2.0 * M_PI * bw_hz / SAMPLE_RATE);
  const double rot = (2.0 * M_PI * c_hz) / SAMPLE_RATE;
  const double rot_r = cos(rot), rot_i = sin(rot);
  static _Thread_local double z1_r = 0.0, z1_i = 0.0, z2_r = 0.0, z2_i = 0.0;

  double peak = (*agc_peak > 0.0035) ? *agc_peak : 0.0035;

  for (uint32_t i = 0; i < frames; i++) {
    double si = (double)iq_in[2 * i];
    double sq = (double)iq_in[2 * i + 1];

    /* Complex frequency translation */
    double ri = si * wr - sq * wi;
    double rq = si * wi + sq * wr;

    /* Shift center (-26 kHz) -> 2-pole lowpass -> shift back (+26 kHz) */
    double dr = ri * rot_r + rq * rot_i;
    double di = rq * rot_r - ri * rot_i;
    z1_r += alpha * (dr - z1_r);
    z1_i += alpha * (di - z1_i);
    z2_r += alpha * (z1_r - z2_r);
    z2_i += alpha * (z1_i - z2_i);
    double y = z2_r * rot_r - z2_i * rot_i;

    /* Quiet-band AGC threshold (peak >= 0.0035, max gain 80x) keeps 10m/15m
     * in linear fixed gain unless a genuinely strong signal arrives */
    double ay = fabs(y);
    if (ay > peak)
      peak = 0.99985 * peak + 0.00015 * ay;
    else
      peak *= 0.9999992;
    if (peak < 0.0035)
      peak = 0.0035;

    double gain = 0.28 / peak;
    if (gain > 80.0)
      gain = 80.0;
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
  *agc_peak = peak;
  *phase = fmod(*phase + dphi * frames, 2.0 * M_PI);
  if (*phase < 0.0)
    *phase += 2.0 * M_PI;
}

static void sdr_decim_build_poly(SdrPolyDecimator *d, double max_pass_hz) {
  double nyq_limit = (d->phase_step > 1.0) ? (0.42 / d->phase_step) : 0.42;
  double fc = max_pass_hz / (double)d->fs_hz;
  if (fc > nyq_limit)
    fc = nyq_limit;
  if (fc < 0.05)
    fc = 0.05;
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
  double nyq_limit = (d->phase_step > 1.0) ? (0.42 / d->phase_step) : 0.42;
  double want_fc = need_hz / (double)d->fs_hz;
  if (want_fc > nyq_limit)
    want_fc = nyq_limit;
  if (fabs(want_fc - d->cur_fc) > 0.005)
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

void sdr_decim_process_u8(SdrPolyDecimator *d, DecoderState *state,
                          const uint8_t *iq_u8, size_t num_pairs,
                          double offset_khz, double step_ms) {
  if (!d || !state || !iq_u8 || num_pairs == 0)
    return;
  sdr_decim_ensure_passband(d, offset_khz);

  float iq_dec[2048], mono[1024];
  uint32_t out_n = 0;

  for (size_t n = 0; n < num_pairs; n++) {
    double vi = ((double)iq_u8[2 * n] - 127.5) * (1.0 / 127.5);
    double vq = ((double)iq_u8[2 * n + 1] - 127.5) * (1.0 / 127.5);

    d->dc_i += 0.0005 * (vi - d->dc_i);
    d->dc_q += 0.0005 * (vq - d->dc_q);

    d->hist_head = (d->hist_head + 1) & SDR_DECIM_MASK;
    d->hist_i[d->hist_head] = vi - d->dc_i;
    d->hist_q[d->hist_head] = -(vq - d->dc_q);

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
        mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &d->iq_phase,
                     &d->agc_peak);
        audio_process_chunk(state, mono, out_n, step_ms);
        out_n = 0;
      }
    }
    d->phase_pos -= 1.0;
  }

  if (out_n > 0) {
    wav_rec_push_f32(state, iq_dec, out_n, 2);
    mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &d->iq_phase, &d->agc_peak);
    audio_process_chunk(state, mono, out_n, step_ms);
  }
}

void sdr_decim_process_s16(SdrPolyDecimator *d, DecoderState *state,
                           const int16_t *iq_s16, size_t num_pairs,
                           double offset_khz, double step_ms) {
  if (!d || !state || !iq_s16 || num_pairs == 0)
    return;
  sdr_decim_ensure_passband(d, offset_khz);

  float iq_dec[2048], mono[1024];
  uint32_t out_n = 0;

  for (size_t n = 0; n < num_pairs; n++) {
    double vi = (double)iq_s16[2 * n] * (1.0 / 32768.0);
    double vq = (double)iq_s16[2 * n + 1] * (1.0 / 32768.0);

    d->dc_i += 0.0005 * (vi - d->dc_i);
    d->dc_q += 0.0005 * (vq - d->dc_q);

    d->hist_head = (d->hist_head + 1) & SDR_DECIM_MASK;
    d->hist_i[d->hist_head] = vi - d->dc_i;
    d->hist_q[d->hist_head] = -(vq - d->dc_q);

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
        mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &d->iq_phase,
                     &d->agc_peak);
        audio_process_chunk(state, mono, out_n, step_ms);
        out_n = 0;
      }
    }
    d->phase_pos -= 1.0;
  }

  if (out_n > 0) {
    wav_rec_push_f32(state, iq_dec, out_n, 2);
    mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &d->iq_phase, &d->agc_peak);
    audio_process_chunk(state, mono, out_n, step_ms);
  }
}

void sdr_decim_process_f32(SdrPolyDecimator *d, DecoderState *state,
                           const float *iq_f32, size_t num_pairs,
                           double offset_khz, double step_ms) {
  if (!d || !state || !iq_f32 || num_pairs == 0)
    return;
  sdr_decim_ensure_passband(d, offset_khz);

  float iq_dec[2048], mono[1024];
  uint32_t out_n = 0;

  for (size_t n = 0; n < num_pairs; n++) {
    double vi = (double)iq_f32[2 * n];
    double vq = (double)iq_f32[2 * n + 1];

    d->dc_i += 0.0005 * (vi - d->dc_i);
    d->dc_q += 0.0005 * (vq - d->dc_q);

    d->hist_head = (d->hist_head + 1) & SDR_DECIM_MASK;
    d->hist_i[d->hist_head] = vi - d->dc_i;
    d->hist_q[d->hist_head] = -(vq - d->dc_q);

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
        mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &d->iq_phase,
                     &d->agc_peak);
        audio_process_chunk(state, mono, out_n, step_ms);
        out_n = 0;
      }
    }
    d->phase_pos -= 1.0;
  }

  if (out_n > 0) {
    wav_rec_push_f32(state, iq_dec, out_n, 2);
    mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &d->iq_phase, &d->agc_peak);
    audio_process_chunk(state, mono, out_n, step_ms);
  }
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
