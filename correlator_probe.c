#include "correlator_internal.h"
#include "nn_config.h"
#include <math.h>
#include <string.h>

#define PROBE_DF_HZ NN_CFG_PROBE_DF_HZ
static _Thread_local int tls_corr_stride = 4;
static inline void set_corr_stride(const DecoderState *state) {
  tls_corr_stride = (state && state->active_bins > 413) ? 1 : 4;
}
#define SIC_SUB_BLOCKS 4
#define SIC_SUB_LEN (WIN_SIZE / SIC_SUB_BLOCKS)

static void correlate_samples(const float *buf, const double *win, int len,
                              int start_idx, int ring_cap, double start_phase,
                              double dphi, double *out_i, double *out_q) {
  const int stride = tls_corr_stride;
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

    if ((++step_cnt & 31) == 0) {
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

static int find_qrm_interferers(const StationSnap *snap, int st_idx,
                                const StationTracker *st,
                                const StationSnap *cands[2]) {
  double c_env[2] = {0.0};
  int n_cands = 0;
  cands[0] = cands[1] = NULL;

  for (int j = 0; j < MAX_STATIONS; j++) {
    if (j == st_idx || !snap[j].active ||
        (!snap[j].verified && !snap[j].confirmed_sig))
      continue;
    double adf = fabs(snap[j].freq_hz - st->kf_freq_hz);
    double min_adf = snap[j].verified ? 8.0 : 18.0;
    if (adf < min_adf || adf > 220.0)
      continue;
    double min_env =
        !snap[j].verified
            ? (st->env_high * 1.15)
            : ((adf < 14.0) ? (st->env_high * 1.35)
                            : ((adf < 25.0) ? (st->env_high * 1.15)
                                            : (st->env_high * 0.55)));
    if (snap[j].env_high < min_env)
      continue;

    int pos = n_cands;
    while (pos > 0 && snap[j].env_high > c_env[pos - 1]) {
      if (pos < 2) {
        cands[pos] = cands[pos - 1];
        c_env[pos] = c_env[pos - 1];
      }
      pos--;
    }
    if (pos < 2) {
      cands[pos] = &snap[j];
      c_env[pos] = snap[j].env_high;
      if (n_cands < 2)
        n_cands++;
    }
  }
  return n_cands;
}

static double eval_subhop_on_frac(const float *win_buf, double freq_hz,
                                  double iq_phase, int was_active) {
  const int slices = 8;
  const int slen = HOP_SIZE / slices;
  const int c0 = (WIN_SIZE / 2) - (HOP_SIZE / 2);
  double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
  double e_sum = 0.0, mom_sum = 0.0;

  for (int s = 0; s < slices; s++) {
    int off = c0 + s * slen;
    double si = 0.0, sq = 0.0;
    correlate_samples(win_buf, NULL, slen, off, WIN_SIZE, iq_phase + dphi * off,
                      dphi, &si, &sq);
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

static void subtract_long_win_qrm(const DecoderState *state,
                                  const StationSnap *snap, int st_idx,
                                  const StationTracker *st, int start_idx,
                                  double target_dphi, double target_p0,
                                  double *sum_i, double *sum_q) {
  const StationSnap *cands[2];
  int n_cands = find_qrm_interferers(snap, st_idx, st, cands);
  if (n_cands <= 0)
    return;

  const double amp_scale = 4.0 / (double)CORR_WIN_SIZE;
  for (int c = 0; c < n_cands; c++) {
    const StationSnap *qrm = cands[c];
    double q_dphi = (2.0 * M_PI * qrm->freq_hz) / SAMPLE_RATE;
    double q_p0 = qrm->iq_phase + q_dphi * (CORR_WIN_SIZE - WIN_SIZE);
    double qi = 0.0, qq = 0.0;
    correlate_samples(state->corr_ring, state->corr_hann_window, CORR_WIN_SIZE,
                      start_idx, PRETRIG_RING_SIZE, q_p0, q_dphi, &qi, &qq);
    if (hypot(qi, qq) <= qrm->env_low * 0.65)
      continue;

    double amp_i = qi * amp_scale;
    double amp_q = qq * amp_scale;
    double delta_dphi = q_dphi - target_dphi;
    double step_phi = delta_dphi * tls_corr_stride;
    double c_step_r = cos(step_phi), c_step_i = sin(step_phi);
    double cr = cos(q_p0 - target_p0), ci = sin(q_p0 - target_p0);
    double kr = 0.0, ki = 0.0;
    for (int n = 0; n < CORR_WIN_SIZE; n += tls_corr_stride) {
      double w = state->corr_hann_window[n];
      kr += w * cr;
      ki += w * ci;
      double ncr = cr * c_step_r - ci * c_step_i;
      ci = cr * c_step_i + ci * c_step_r;
      cr = ncr;
    }
    kr *= (double)tls_corr_stride * 0.5;
    ki *= (double)tls_corr_stride * 0.5;
    *sum_i -= (amp_i * kr - amp_q * ki);
    *sum_q -= (amp_i * ki + amp_q * kr);
  }
}

static double eval_probe_mag_buf(const DecoderState *state,
                                 const StationSnap *snap, int st_idx,
                                 const StationTracker *st,
                                 const float *short_buf, int use_long_win,
                                 int close_qrm, double freq_hz, double iq_phase,
                                 double *out_i, double *out_q) {
  double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
  double sum_i = 0.0, sum_q = 0.0;

  if (use_long_win > 0) {
    int use_narrow = (use_long_win == 2 &&
                      state->dx_narrow_hann_window[DX_NARROW_WIN_SIZE / 2] > 0.0);
    int wlen = use_narrow ? DX_NARROW_WIN_SIZE : CORR_WIN_SIZE;
    const double *wtab = use_narrow ? state->dx_narrow_hann_window
                                    : state->corr_hann_window;
    double start_phase = iq_phase + dphi * (wlen - WIN_SIZE);
    int start_idx = (state->corr_head + PRETRIG_RING_SIZE - wlen) %
                    PRETRIG_RING_SIZE;
    correlate_samples(state->corr_ring, wtab, wlen,
                      start_idx, PRETRIG_RING_SIZE, start_phase, dphi, &sum_i,
                      &sum_q);
    if (close_qrm)
      subtract_long_win_qrm(state, snap, st_idx, st, start_idx, dphi,
                            start_phase, &sum_i, &sum_q);
    double scale = (double)WIN_SIZE / (double)wlen;
    sum_i *= scale;
    sum_q *= scale;
  } else {
    correlate_samples(short_buf, state->hann_window, WIN_SIZE, 0, WIN_SIZE,
                      iq_phase, dphi, &sum_i, &sum_q);
  }
  if (out_i)
    *out_i = sum_i;
  if (out_q)
    *out_q = sum_q;
  return hypot(sum_i, sum_q);
}

static void build_clean_waveform(const DecoderState *state,
                                 const StationSnap *snap, int st_idx,
                                 const StationTracker *st,
                                 float clean_buf[WIN_SIZE]) {
  memcpy(clean_buf, state->sample_ring, sizeof(float) * WIN_SIZE);

  const StationSnap *cands[2];
  int n_cands = find_qrm_interferers(snap, st_idx, st, cands);
  if (n_cands <= 0)
    return;

  const double sub_scale = 2.0 / (double)SIC_SUB_LEN;
  int passes = (n_cands > 1) ? 2 : 1;
  for (int pass = 0; pass < passes; pass++) {
    for (int c = 0; c < n_cands; c++) {
      const StationSnap *qrm = cands[c];
      double dphi = (2.0 * M_PI * qrm->freq_hz) / SAMPLE_RATE;
      double step_phi = dphi * tls_corr_stride;
      double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
      double sub_gate = qrm->env_low * (0.65 / (double)SIC_SUB_BLOCKS);

      for (int b = 0; b < SIC_SUB_BLOCKS; b++) {
        int off = b * SIC_SUB_LEN;
        double p0 = qrm->iq_phase + dphi * off;
        double qi = 0.0, qq = 0.0;
        correlate_samples(clean_buf, NULL, SIC_SUB_LEN, off, WIN_SIZE, p0, dphi,
                          &qi, &qq);
        double qmag = hypot(qi, qq);
        if (qmag <= sub_gate)
          continue;

        double amp_i = qi * sub_scale;
        double amp_q = qq * sub_scale;
        double wr = cos(p0), wi = sin(p0);
        for (int n = 0; n < SIC_SUB_LEN; n += tls_corr_stride) {
          clean_buf[off + n] -= (float)(amp_i * wr + amp_q * wi);
          double nr = wr * w_step_r - wi * w_step_i;
          wi = wr * w_step_i + wi * w_step_r;
          wr = nr;
        }
      }
    }
  }
}

double correlator_eval_3probe(const DecoderState *state,
                              const StationSnap *snap, int st_idx,
                              StationTracker *st, int use_long_win,
                              int close_qrm, double *out_i, double *out_q,
                              double *out_mag_l, double *out_mag_c,
                              double *out_mag_r, double *out_subhop_par,
                              float out_sub_iq[8]) {
  set_corr_stride(state);
  float clean_buf[WIN_SIZE];
  const float *win_buf = state->sample_ring;
  if (close_qrm) {
    build_clean_waveform(state, snap, st_idx, st, clean_buf);
    win_buf = clean_buf;
  }

  double ci = 0.0, cq = 0.0;
  double mag_c =
      eval_probe_mag_buf(state, snap, st_idx, st, win_buf, use_long_win,
                         close_qrm, st->kf_freq_hz, st->iq_phase, &ci, &cq);
  if (out_i)
    *out_i = ci;
  if (out_q)
    *out_q = cq;

  double subhop_par = 0.0;
  if (out_sub_iq)
    memset(out_sub_iq, 0, sizeof(float) * 8);
  if (st->nn.enabled) {
    double dphi = (2.0 * M_PI * st->kf_freq_hz) / SAMPLE_RATE;
    double max_m = 0.0, sum_m = 0.0, si_arr[4], sq_arr[4], tot_i = 0.0,
           tot_q = 0.0;
    for (int b = 0; b < SIC_SUB_BLOCKS; b++) {
      int off = b * SIC_SUB_LEN;
      double si = 0.0, sq = 0.0;
      correlate_samples(win_buf, NULL, SIC_SUB_LEN, off, WIN_SIZE,
                        st->iq_phase - dphi * off, dphi, &si, &sq);
      si_arr[b] = si;
      sq_arr[b] = sq;
      tot_i += si;
      tot_q += sq;
      double m = hypot(si, sq);
      if (m > max_m)
        max_m = m;
      sum_m += m;
    }
    double mean_m = sum_m * (1.0 / (double)SIC_SUB_BLOCKS);
    if (mean_m > 1e-6)
      subhop_par = (max_m / mean_m) - 1.0;
    if (out_sub_iq) {
      double tot_m = hypot(tot_i, tot_q);
      double ur = (tot_m > 1e-6) ? (tot_i / tot_m) : 1.0;
      double ui = (tot_m > 1e-6) ? (tot_q / tot_m) : 0.0;
      double nl = (st->env_low > 1e-6) ? st->env_low : 1e-4;
      double nh = (st->env_high > nl * 2.1) ? st->env_high : (nl * 2.1);
      double sub_span = (nh - nl) * 0.25;
      if (sub_span < 1e-4)
        sub_span = 1e-4;
      for (int b = 0; b < SIC_SUB_BLOCKS; b++) {
        double rot_i = si_arr[b] * ur + sq_arr[b] * ui;
        double rot_q = sq_arr[b] * ur - si_arr[b] * ui;
        out_sub_iq[2 * b] = (float)(rot_i / sub_span);
        out_sub_iq[2 * b + 1] = (float)(rot_q / sub_span);
      }
    }
  }
  if (out_subhop_par)
    *out_subhop_par = subhop_par;

  double mag = mag_c, mag_l = 0.0, mag_r = 0.0;
  st->sub_edge_frac = 0.5;

  if (st->verified || st->nn.enabled) {
    mag_l = eval_probe_mag_buf(state, snap, st_idx, st, win_buf, use_long_win,
                               close_qrm, st->kf_freq_hz - PROBE_DF_HZ,
                               st->iq_phase, NULL, NULL);
    mag_r = eval_probe_mag_buf(state, snap, st_idx, st, win_buf, use_long_win,
                               close_qrm, st->kf_freq_hz + PROBE_DF_HZ,
                               st->iq_phase, NULL, NULL);
  }
  if (st->verified) {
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
    if (st->env_low > 1e-6 && (st->env_high / st->env_low) > 6.5) {
      st->sub_edge_frac = eval_subhop_on_frac(win_buf, st->kf_freq_hz,
                                              st->iq_phase, st->is_tone_active);
    }
  }
  *out_mag_l = mag_l;
  *out_mag_c = mag_c;
  *out_mag_r = mag_r;
  return mag;
}

void correlator_eval_5probe_iq(const DecoderState *state,
                               const StationSnap *snap,
                               const StationTracker *st, int use_long_win,
                               float out_probe5_iq[10]) {
  set_corr_stride(state);
  static const double offsets[5] = {-2.0 * PROBE_DF_HZ, -PROBE_DF_HZ, 0.0,
                                    PROBE_DF_HZ, 2.0 * PROBE_DF_HZ};
  int st_idx = (int)(st - state->stations);
  if (st_idx < 0 || st_idx >= MAX_STATIONS)
    st_idx = -1;
  int close_qrm = (st->qrm_collision && snap && st_idx >= 0);

  float clean_buf[WIN_SIZE];
  const float *short_buf = state->sample_ring;
  if (close_qrm && !use_long_win) {
    build_clean_waveform(state, snap, st_idx, st, clean_buf);
    short_buf = clean_buf;
  }

  double nl = (st->env_low > 1e-6) ? st->env_low : 1e-4;
  double nh = (st->env_high > nl * (double)NN_CFG_ENV_HIGH_MIN_RATIO)
                  ? st->env_high
                  : (nl * (double)NN_CFG_ENV_HIGH_MIN_RATIO);
  double span = nh - nl;
  if (span < 1e-4)
    span = 1e-4;

  const double clamp = (double)NN_CFG_PROBE5_IQ_CLAMP;
  for (int k = 0; k < 5; k++) {
    double f = st->kf_freq_hz + offsets[k];
    double dphi = (2.0 * M_PI * f) / SAMPLE_RATE;
    double si = 0.0, sq = 0.0;
    if (use_long_win > 0) {
      int use_narrow = (use_long_win == 2 &&
                        state->dx_narrow_hann_window[DX_NARROW_WIN_SIZE / 2] > 0.0);
      int wlen = use_narrow ? DX_NARROW_WIN_SIZE : CORR_WIN_SIZE;
      const double *wtab = use_narrow ? state->dx_narrow_hann_window
                                      : state->corr_hann_window;
      double start_phase = st->iq_phase + dphi * (wlen - WIN_SIZE);
      int start_idx = (state->corr_head + PRETRIG_RING_SIZE - wlen) %
                      PRETRIG_RING_SIZE;
      correlate_samples(state->corr_ring, wtab,
                        wlen, start_idx, PRETRIG_RING_SIZE,
                        start_phase, dphi, &si, &sq);
      if (close_qrm)
        subtract_long_win_qrm(state, snap, st_idx, st, start_idx, dphi,
                              start_phase, &si, &sq);
      double scale = (double)WIN_SIZE / (double)wlen;
      si *= scale;
      sq *= scale;
    } else {
      correlate_samples(short_buf, state->hann_window, WIN_SIZE, 0, WIN_SIZE,
                        st->iq_phase, dphi, &si, &sq);
    }
    double norm_i = si / span;
    double norm_q = sq / span;
    if (norm_i < -clamp)
      norm_i = -clamp;
    else if (norm_i > clamp)
      norm_i = clamp;
    if (norm_q < -clamp)
      norm_q = -clamp;
    else if (norm_q > clamp)
      norm_q = clamp;
    out_probe5_iq[2 * k] = (float)norm_i;
    out_probe5_iq[2 * k + 1] = (float)norm_q;
  }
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
    double prev_hz = st->kf_freq_hz;
    double afc_gain = (st->prev_long_win == 2) ? 0.14 : 0.35;
    double target_hz = prev_hz + offset_hz * afc_gain;
    if (fabs(target_hz - bin_to_hz(st->anchor_bin)) <= 18.0) {
      kalman_update_freq(st, target_hz, dt_s);
      (void)prev_hz;
    }
  }
}
