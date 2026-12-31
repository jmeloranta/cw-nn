#ifndef WINDOW_H
#define WINDOW_H

#include "skimmer.h"
#include <stddef.h>
#include <stdint.h>

#define SDR_DECIM_PHASES 64
#define SDR_DECIM_TAPS 64
#define SDR_DECIM_HIST 64 /* power of 2 >= SDR_DECIM_TAPS */
#define SDR_DECIM_MASK (SDR_DECIM_HIST - 1)

typedef struct {
  uint32_t fs_hz;
  double phase_pos;
  double phase_step;
  double dc_i, dc_q;
  double hist_i[SDR_DECIM_HIST];
  double hist_q[SDR_DECIM_HIST];
  int hist_head;
  double iq_phase;
  double agc_peak;
  double cur_fc;
  double mix_hist_r[64];
  double mix_hist_i[64];
  unsigned int mix_hpos;
  float poly[SDR_DECIM_PHASES][SDR_DECIM_TAPS];
} SdrPolyDecimator;

/* Computes normalized Blackman-windowed sinc tap weights for fractional delay
 * `frac` in [0, 1) and normalized cutoff `fc` (cycles/sample). */
void compute_sinc_weights(double frac, double fc, double *weights, int taps);

void sdr_decim_init(SdrPolyDecimator *d, uint32_t fs_hz,
                    uint32_t target_rate_hz);
void sdr_decim_process_u8(SdrPolyDecimator *d, DecoderState *state,
                          const uint8_t *iq_u8, size_t num_pairs,
                          double offset_khz, double step_ms);

/* Shared I/Q -> 1.5 kHz IF mixer + slow envelope AGC */
void mix_iq_to_if(const float *iq_in, float *mono_out, uint32_t frames,
                  double offset_khz, double *phase, double *agc_peak);

/* Initializes a periodic/symmetric Hann window of length `len` in `dst`. */
void window_init_hann(double *dst, int len);

void sdr_decim_process_s16(SdrPolyDecimator *d, DecoderState *state,
                           const int16_t *iq_s16, size_t num_pairs,
                           double offset_khz, double step_ms);
void sdr_decim_process_f32(SdrPolyDecimator *d, DecoderState *state,
                           const float *iq_f32, size_t num_pairs,
                           double offset_khz, double step_ms);

#endif // WINDOW_H
