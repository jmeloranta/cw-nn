#include "correlator_internal.h"
#include <math.h>

#define PROBE_DF_HZ 9.0

static void correlate_samples(const float *buf, const double *win, int len,
                              int start_idx, int ring_cap, double start_phase,
                              double dphi, double *out_i, double *out_q) {
  const int stride = 4;
  double step_phi = dphi * stride;
  double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
  double w_r = cos(start_phase), w_i = sin(start_phase);
  double sum_i = 0.0, sum_q = 0.0;

  int idx = start_idx, step_cnt = 0;
  for (int n = 0; n < len; n += stride) {
    double x = (double)buf[idx] * (win ? win[n] : 1.0);
    sum_i += x * w_r;
    sum_q += x * w_i;

    double next_w_r = w_r * w_step_r - w_i * w_step_i;
    w_i = w_r * w_step_i + w_i * w_step_r;
    w_r = next_w_r;

    if ((++step_cnt & 63) == 0) {
      double inv_norm = 1.5 - 0.5 * (w_r * w_r + w_i * w_i);
      w_r *= inv_norm;
      w_i *= inv_norm;
    }
    idx += stride;
    if (idx >= ring_cap)
      idx -= ring_cap;
  }
  *out_i = sum_i * stride;
  *out_q = sum_q * stride;
}

static double eval_subhop_on_frac(const DecoderState *state, double freq_hz,
                                  double iq_phase, int was_active) {
  const int slices = 8;
  const int slen = HOP_SIZE / slices;
  const int c0 = (WIN_SIZE / 2) - (HOP_SIZE / 2);
  double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
  double e_sum = 0.0, mom_sum = 0.0;

  for (int s = 0; s < slices; s++) {
    int off = c0 + s * slen;
    double si = 0.0, sq = 0.0;
    correlate_samples(state->sample_ring, NULL, slen, off, WIN_SIZE,
                      iq_phase + dphi * off, dphi, &si, &sq);
    double e = si * si + sq * sq;
    e_sum += e;
    mom_sum += (double)s * e;
  }
  if (e_sum < 1e-10)
    return 0.5;
  double norm_c = (mom_sum / e_sum) / (double)(slices - 1);
  double frac = was_active ? (2.0 * (1.0 - norm_c)) : (2.0 * norm_c);
  return (frac < 0.08) ? 0.08 : ((frac > 0.92) ? 0.92 : frac);
}

static double eval_probe_mag(const DecoderState *state, int use_long_win,
                             double freq_hz, double iq_phase, double *out_i,
                             double *out_q) {
  double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
  double sum_i = 0.0, sum_q = 0.0;

  if (use_long_win) {
    double start_phase = iq_phase - dphi * (CORR_WIN_SIZE - WIN_SIZE);
    int start_idx = (state->corr_head + PRETRIG_RING_SIZE - CORR_WIN_SIZE) %
                    PRETRIG_RING_SIZE;
    correlate_samples(state->corr_ring, state->corr_hann_window, CORR_WIN_SIZE,
                      start_idx, PRETRIG_RING_SIZE, start_phase, dphi, &sum_i,
                      &sum_q);
    double scale = (double)WIN_SIZE / (double)CORR_WIN_SIZE;
    sum_i *= scale;
    sum_q *= scale;
  } else {
    correlate_samples(state->sample_ring, state->hann_window, WIN_SIZE, 0,
                      WIN_SIZE, iq_phase, dphi, &sum_i, &sum_q);
  }
  if (out_i)
    *out_i = sum_i;
  if (out_q)
    *out_q = sum_q;
  return hypot(sum_i, sum_q);
}

static double hann_kernel_rho(double u) {
  double au = fabs(u);
  if (au < 1e-4)
    return 1.0;
  if (fabs(au - 1.0) < 1e-4)
    return 0.5;
  return sin(M_PI * u) / (M_PI * u * (1.0 - u * u));
}

static void apply_sic_nulling(const DecoderState *state,
                              const StationTracker *st, int use_long_win,
                              double *io_i, double *io_q) {
  int win_len = use_long_win ? CORR_WIN_SIZE : WIN_SIZE;
  double win_sec = (double)win_len / SAMPLE_RATE;
  double start_shift = use_long_win ? (double)(CORR_WIN_SIZE - WIN_SIZE) : 0.0;

  for (int j = 0; j < MAX_STATIONS; j++) {
    const StationTracker *qrm = &state->stations[j];
    if (qrm == st || !qrm->active || !qrm->verified)
      continue;
    double df = qrm->kf_freq_hz - st->kf_freq_hz;
    double adf = fabs(df);
    if (adf < 6.0 || adf > 220.0)
      continue;
    double min_env =
        (adf < 25.0) ? (st->env_high * 1.15) : (st->env_high * 0.45);
    if (qrm->env_high < min_env)
      continue;

    double rho = hann_kernel_rho(df * win_sec);
    if (fabs(rho) < 0.01)
      continue;

    double qi = 0.0, qq = 0.0;
    double qmag = eval_probe_mag(state, use_long_win, qrm->kf_freq_hz,
                                 qrm->iq_phase, &qi, &qq);
    if (qmag <= qrm->env_low * 3.0)
      continue;

    double dphi_start = (2.0 * M_PI * df * start_shift) / SAMPLE_RATE;
    double rot =
        (qrm->iq_phase - st->iq_phase) - dphi_start + (M_PI * df * win_sec);
    double cr = cos(rot) * rho, ci = -sin(rot) * rho;
    *io_i -= (qi * cr - qq * ci);
    *io_q -= (qi * ci + qq * cr);
  }
}

double correlator_eval_3probe(const DecoderState *state, StationTracker *st,
                              int use_long_win, int close_qrm, double *out_i,
                              double *out_q, double *out_mag_l,
                              double *out_mag_c, double *out_mag_r) {
  double ci = 0.0, cq = 0.0;
  double mag_c = eval_probe_mag(state, use_long_win, st->kf_freq_hz,
                                st->iq_phase, &ci, &cq);
  if (close_qrm) {
    apply_sic_nulling(state, st, use_long_win, &ci, &cq);
    mag_c = hypot(ci, cq);
  }
  if (out_i)
    *out_i = ci;
  if (out_q)
    *out_q = cq;

  double mag = mag_c, mag_l = 0.0, mag_r = 0.0;
  st->sub_edge_frac = 0.5;

  if (st->verified) {
    mag_l = eval_probe_mag(state, use_long_win, st->kf_freq_hz - PROBE_DF_HZ,
                           st->iq_phase, NULL, NULL);
    mag_r = eval_probe_mag(state, use_long_win, st->kf_freq_hz + PROBE_DF_HZ,
                           st->iq_phase, NULL, NULL);

    if (!close_qrm && mag_c > mag_l && mag_c > mag_r) {
      double denom = mag_l - 2.0 * mag_c + mag_r;
      if (denom < -1e-6) {
        double delta = 0.5 * (mag_l - mag_r) / denom;
        if (delta < -0.5)
          delta = -0.5;
        if (delta > 0.5)
          delta = 0.5;
        mag = mag_c - 0.25 * (mag_l - mag_r) * delta;
      }
    } else if (!close_qrm) {
      if (mag_l > mag)
        mag = mag_l;
      if (mag_r > mag)
        mag = mag_r;
    }
    if (!close_qrm && st->env_low > 1e-6 &&
        (st->env_high / st->env_low) > 6.5) {
      st->sub_edge_frac = eval_subhop_on_frac(state, st->kf_freq_hz,
                                              st->iq_phase, st->is_tone_active);
    }
  }
  *out_mag_l = mag_l;
  *out_mag_c = mag_c;
  *out_mag_r = mag_r;
  return mag;
}

void correlator_pull_afc(StationTracker *st, int close_qrm, double mag_l,
                         double mag_c, double mag_r, double sum_i, double sum_q,
                         double dt_s) {
  (void)sum_i;
  (void)sum_q;
  if (!close_qrm && (mag_l > 0.0 || mag_r > 0.0)) {
    double peak_m = mag_c, offset_hz = 0.0;
    if (mag_l > peak_m) {
      peak_m = mag_l;
      offset_hz = -PROBE_DF_HZ;
    }
    if (mag_r > peak_m) {
      peak_m = mag_r;
      offset_hz = PROBE_DF_HZ;
    }
    if (offset_hz == 0.0) {
      double denom = mag_l - 2.0 * mag_c + mag_r;
      if (denom < -1e-6) {
        double delta = 0.5 * (mag_l - mag_r) / denom;
        if (delta < -0.5)
          delta = -0.5;
        if (delta > 0.5)
          delta = 0.5;
        offset_hz = delta * PROBE_DF_HZ;
      }
    }
    double target_hz = st->kf_freq_hz + offset_hz * 0.35;
    if (fabs(target_hz - bin_to_hz(st->anchor_bin)) <= 18.0)
      kalman_update_freq(st, target_hz, dt_s);
  }
}
