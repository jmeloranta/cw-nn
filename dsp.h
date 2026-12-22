#ifndef DSP_H
#define DSP_H

#include "skimmer.h"

typedef struct {
  double freq_hz;
  double iq_phase;
  double env_high;
  double env_low;
  uint8_t active;
  uint8_t verified;
  uint8_t confirmed_sig;
} StationSnap;

void fft_radix2(double *real, double *imag, int n);
double bin_to_hz(int bin_idx);
double interpolate_subbin_hz(const double *mags, int bin_idx);
double estimate_band_noise(const double *mags, int nbins, double *out_p75);
void estimate_local_band_noise(const double *mags, double *out_local, int nbins,
                               double global_fallback);
void mask_guard_band(double *mags, int center_bin);

void kalman_update_freq(StationTracker *st, double z_hz, double dt_s);
void init_tracker(StationTracker *st, int track_id, int initial_bin,
                  const double *mags);
void update_station_frequency(StationTracker *st, const double *masked_mags,
                              const double *local_noise, double dt_s,
                              double *out_eff_snr);

double eval_station_correlator_snr(const DecoderState *state,
                                   const StationSnap *snap, int st_idx,
                                   StationTracker *st, double dt_s);
int bayesian_tone_detect(StationTracker *st, double snr, double squelch_snr);

void process_fft_frame(DecoderState *state, double step_ms);
void dsp_lock_station_hz(DecoderState *state, double freq_hz);

#endif // DSP_H
