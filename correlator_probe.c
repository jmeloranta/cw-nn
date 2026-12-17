#include "correlator_internal.h"
#include <math.h>
#include <string.h>

#define MAX_SIC_QRM 2
#define SIC_SUBS 4
#define SIC_SUB_LEN (WIN_SIZE / SIC_SUBS)

typedef struct {
  double freq_hz;
  double score;
} QrmCand;

static void correlate_samples(const float *buf, int len, double freq_hz,
                              double *out_i, double *out_q) {
  const int stride = 4;
  double step = (2.0 * M_PI * freq_hz * stride) / SAMPLE_RATE;
  double sr = cos(step), si = -sin(step);
  double wr = 1.0, wi = 0.0, ci = 0.0, cq = 0.0;
  int n_pts = 0;
  for (int n = 0; n < len; n += stride) {
    double x = (double)buf[n];
    ci += x * wr;
    cq += x * wi;
    double nr = wr * sr - wi * si;
    wi = wr * si + wi * sr;
    wr = nr;
    n_pts++;
  }
  double scale = (n_pts > 0) ? (2.0 / (double)n_pts) : 0.0;
  *out_i = ci * scale;
  *out_q = cq * scale;
}

static void gram_kernel_subblock(double df_hz, int len, double *out_gr,
                                 double *out_gi) {
  const int stride = 4;
  double step = (2.0 * M_PI * df_hz * stride) / SAMPLE_RATE;
  double sr = cos(step), si = sin(step);
  double wr = 1.0, wi = 0.0, cr = 0.0, ci = 0.0;
  int n_pts = 0;
  for (int n = 0; n < len; n += stride) {
    cr += wr;
    ci += wi;
    double nr = wr * sr - wi * si;
    wi = wr * si + wi * sr;
    wr = nr;
    n_pts++;
  }
  double inv = (n_pts > 0) ? (1.0 / (double)n_pts) : 0.0;
  *out_gr = cr * inv;
  *out_gi = ci * inv;
}

static void hann_corr_kernel(double df_hz, double *out_kr, double *out_ki) {
  const int stride = 8;
  double step = (2.0 * M_PI * df_hz * stride) / SAMPLE_RATE;
  double sr = cos(step), si = sin(step);
  double wr = 1.0, wi = 0.0, cr = 0.0, ci = 0.0;
  for (int n = 0; n < CORR_WIN_SIZE; n += stride) {
    double u = (double)n / (double)(CORR_WIN_SIZE - 1);
    double w = 0.5 * (1.0 - cos(2.0 * M_PI * u));
    double w2 = w * w;
    cr += w2 * wr;
    ci += w2 * wi;
    double nr = wr * sr - wi * si;
    wi = wr * si + wi * sr;
    wr = nr;
  }
  *out_kr = cr * stride;
  *out_ki = ci * stride;
}

static double eval_long_win_probe(const DecoderState *state, double freq_hz,
                                  double phase, double *out_i, double *out_q) {
  const int stride = 8;
  double step_phi = (2.0 * M_PI * freq_hz * stride) / SAMPLE_RATE;
  double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
  double w_r = cos(phase), w_i = sin(phase);
  double sum_i = 0.0, sum_q = 0.0;
  int idx = state->corr_head - CORR_WIN_SIZE;
  if (idx < 0)
    idx += PRETRIG_RING_SIZE;
  for (int n = 0; n < CORR_WIN_SIZE; n += stride) {
    double x = (double)state->corr_ring[idx] * state->corr_hann_window[n];
    sum_i += x * w_r;
    sum_q += x * w_i;
    double next_w_r = w_r * w_step_r - w_i * w_step_i;
    w_i = w_r * w_step_i + w_i * w_step_r;
    w_r = next_w_r;
    idx += stride;
    if (idx >= PRETRIG_RING_SIZE)
      idx -= PRETRIG_RING_SIZE;
  }
  sum_i *= stride;
  sum_q *= stride;
  if (out_i)
    *out_i = sum_i;
  if (out_q)
    *out_q = sum_q;
  return sqrt(sum_i * sum_i + sum_q * sum_q);
}

static void subtract_long_win_qrm(const DecoderState *state, double target_hz,
                                  double target_phase, const QrmCand *cands,
                                  int n_cands, double *sum_i, double *sum_q) {
  double q_amp_i[MAX_SIC_QRM] = {0.0}, q_amp_q[MAX_SIC_QRM] = {0.0};
  for (int c = 0; c < n_cands; c++) {
    double qi = 0.0, qq = 0.0, k0_r = 0.0, k0_i = 0.0;
    eval_long_win_probe(state, cands[c].freq_hz, target_phase, &qi, &qq);
    if (c == 1) {
      double k10_r = 0.0, k10_i = 0.0;
      hann_corr_kernel(cands[1].freq_hz - cands[0].freq_hz, &k10_r, &k10_i);
      qi -= (q_amp_i[0] * k10_r - q_amp_q[0] * k10_i);
      qq -= (q_amp_i[0] * k10_i + q_amp_q[0] * k10_r);
    }
    hann_corr_kernel(0.0, &k0_r, &k0_i);
    if (k0_r > 1e-6) {
      q_amp_i[c] = qi / k0_r;
      q_amp_q[c] = qq / k0_r;
      double kr = 0.0, ki = 0.0;
      hann_corr_kernel(target_hz - cands[c].freq_hz, &kr, &ki);
      *sum_i -= (q_amp_i[c] * kr - q_amp_q[c] * ki);
      *sum_q -= (q_amp_i[c] * ki + q_amp_q[c] * kr);
    }
  }
}

static int collect_qrm_candidates(const DecoderState *state,
                                  const StationTracker *st,
                                  QrmCand out[MAX_SIC_QRM]) {
  int n_cands = 0;
  double my_sig =
      (st->env_high > st->last_corr_mag) ? st->env_high : st->last_corr_mag;
  for (int j = 0; j < MAX_STATIONS; j++) {
    const StationTracker *other = &state->stations[j];
    if (other == st || !other->active || !other->verified)
      continue;
    double adf = fabs(other->kf_freq_hz - st->kf_freq_hz);
    if (adf < 8.0 || adf > 75.0)
      continue;
    double q_sig = (other->env_high > other->last_corr_mag)
                       ? other->env_high
                       : other->last_corr_mag;
    if (q_sig <= my_sig * 0.45)
      continue;
    QrmCand qc = {other->kf_freq_hz, q_sig};
    if (n_cands == 0) {
      out[n_cands++] = qc;
    } else if (qc.score > out[0].score) {
      out[1] = out[0];
      out[0] = qc;
      n_cands = 2;
    } else if (n_cands < MAX_SIC_QRM) {
      out[n_cands++] = qc;
    }
  }
  return n_cands;
}

static void build_clean_waveform(const float *raw, float *clean_buf,
                                 double target_hz, const QrmCand *cands,
                                 int n_cands) {
  memcpy(clean_buf, raw, WIN_SIZE * sizeof(float));
  for (int c = 0; c < n_cands; c++) {
    double qf = cands[c].freq_hz;
    double df = target_hz - qf;
    double adf = fabs(df);
    double step = (2.0 * M_PI * qf) / SAMPLE_RATE;
    double sr = cos(step), si = sin(step);
    double gr = 0.0, gi = 0.0, g2 = 0.0;
    int use_gram = (adf >= 8.0 && adf <= 75.0);
    if (use_gram) {
      gram_kernel_subblock(df, SIC_SUB_LEN, &gr, &gi);
      g2 = gr * gr + gi * gi;
      if (g2 >= 0.85)
        use_gram = 0;
    }
    for (int s = 0; s < SIC_SUBS; s++) {
      int off = s * SIC_SUB_LEN;
      double amp_i = 0.0, amp_q = 0.0;
      correlate_samples(clean_buf + off, SIC_SUB_LEN, qf, &amp_i, &amp_q);
      if (use_gram) {
        double st_i = 0.0, st_q = 0.0;
        correlate_samples(clean_buf + off, SIC_SUB_LEN, target_hz, &st_i,
                          &st_q);
        /* Subtract G* * y_st = (gr - j*gi)*(st_i + j*st_q) */
        double num_i = amp_i - (gr * st_i + gi * st_q);
        double num_q = amp_q - (gr * st_q - gi * st_i);
        double inv_den = 1.0 / (1.0 - g2);
        amp_i = num_i * inv_den;
        amp_q = num_q * inv_den;
      }
      double ph = step * (double)off;
      double wr = cos(ph), wi = sin(ph);
      for (int n = 0; n < SIC_SUB_LEN; n++) {
        clean_buf[off + n] -= (float)(amp_i * wr - amp_q * wi);
        double nr = wr * sr - wi * si;
        wi = wr * si + wi * sr;
        wr = nr;
      }
    }
  }
}

static double eval_subhop_on_frac(const float *buf, double freq_hz,
                                  double thresh_mag) {
  const int sub_n = WIN_SIZE / 4;
  const int stride = 4;
  double step = (2.0 * M_PI * freq_hz * stride) / SAMPLE_RATE;
  double sr = cos(step), si = -sin(step);
  double wr = 1.0, wi = 0.0;
  double m[4];
  for (int s = 0; s < 4; s++) {
    double ci = 0.0, cq = 0.0;
    int off = s * sub_n;
    for (int n = 0; n < sub_n; n += stride) {
      double x = (double)buf[off + n];
      ci += x * wr;
      cq += x * wi;
      double nr = wr * sr - wi * si;
      wi = wr * si + wi * sr;
      wr = nr;
    }
    m[s] = hypot(ci, cq) * (double)stride * 2.0;
  }
  double on_w = 0.0;
  for (int s = 0; s < 4; s++) {
    double frac = (m[s] - thresh_mag * 0.65) / (thresh_mag * 0.70 + 1e-6);
    if (frac < 0.0)
      frac = 0.0;
    if (frac > 1.0)
      frac = 1.0;
    on_w += frac;
  }
  return on_w * 0.25;
}

static double eval_probe_on_buf(const float *buf, const double *win,
                                double freq_hz, double phase, double *out_i,
                                double *out_q) {
  const int stride = 4;
  double step_phi = (2.0 * M_PI * freq_hz * stride) / SAMPLE_RATE;
  double w_step_r = cos(step_phi), w_step_i = -sin(step_phi);
  double w_r = cos(phase), w_i = sin(phase);
  double sum_i = 0.0, sum_q = 0.0;
  for (int n = 0; n < WIN_SIZE; n += stride) {
    double x = (double)buf[n] * win[n];
    sum_i += x * w_r;
    sum_q += x * w_i;
    double next_w_r = w_r * w_step_r - w_i * w_step_i;
    w_i = w_r * w_step_i + w_i * w_step_r;
    w_r = next_w_r;
  }
  sum_i *= stride;
  sum_q *= stride;
  if (out_i)
    *out_i = sum_i;
  if (out_q)
    *out_q = sum_q;
  return sqrt(sum_i * sum_i + sum_q * sum_q);
}

double correlator_eval_3probe(const DecoderState *state, StationTracker *st,
                              int use_long_win, int close_qrm, double *sum_i,
                              double *sum_q, double *mag_l, double *mag_c,
                              double *mag_r) {
  QrmCand cands[MAX_SIC_QRM];
  int n_cands = close_qrm ? collect_qrm_candidates(state, st, cands) : 0;

  if (use_long_win) {
    *mag_l = eval_long_win_probe(state, st->kf_freq_hz - 4.5, 0.0, NULL, NULL);
    *mag_c =
        eval_long_win_probe(state, st->kf_freq_hz, st->iq_phase, sum_i, sum_q);
    *mag_r = eval_long_win_probe(state, st->kf_freq_hz + 4.5, 0.0, NULL, NULL);
    if (n_cands > 0) {
      subtract_long_win_qrm(state, st->kf_freq_hz, st->iq_phase, cands, n_cands,
                            sum_i, sum_q);
      *mag_c = hypot(*sum_i, *sum_q);
    }
    st->sub_edge_frac = 0.5;
    return *mag_c;
  }

  float clean_buf[WIN_SIZE];
  const float *work_buf = state->sample_ring;
  if (n_cands > 0) {
    build_clean_waveform(state->sample_ring, clean_buf, st->kf_freq_hz, cands,
                         n_cands);
    work_buf = clean_buf;
  }

  *mag_l = eval_probe_on_buf(work_buf, state->hann_window, st->kf_freq_hz - 9.0,
                             0.0, NULL, NULL);
  *mag_c = eval_probe_on_buf(work_buf, state->hann_window, st->kf_freq_hz,
                             st->iq_phase, sum_i, sum_q);
  *mag_r = eval_probe_on_buf(work_buf, state->hann_window, st->kf_freq_hz + 9.0,
                             0.0, NULL, NULL);
  double edge_th = (st->env_high > st->env_low * 2.5)
                       ? (0.35 * st->env_high + 0.65 * st->env_low)
                       : (st->env_low * 3.2);
  st->sub_edge_frac = eval_subhop_on_frac(work_buf, st->kf_freq_hz, edge_th);
  return *mag_c;
}

void correlator_pull_afc(StationTracker *st, int close_qrm, double mag_l,
                         double mag_c, double mag_r, double sum_i, double sum_q,
                         double dt_s) {
  if (close_qrm)
    return;
  double denom = mag_l - 2.0 * mag_c + mag_r;
  if (denom < -1e-6) {
    double delta = 0.5 * (mag_l - mag_r) / denom;
    if (delta > -0.6 && delta < 0.6) {
      double probe_hz = st->kf_freq_hz + delta * 9.0;
      double max_pull = st->verified ? 3.5 : 5.0;
      double diff = probe_hz - st->kf_freq_hz;
      if (diff > max_pull)
        diff = max_pull;
      if (diff < -max_pull)
        diff = -max_pull;
      st->kf_freq_hz += 0.12 * diff;
    }
  }
  if (st->has_prev_iq) {
    double cross = st->prev_iq_i * sum_q - st->prev_iq_q * sum_i;
    double dotp = st->prev_iq_i * sum_i + st->prev_iq_q * sum_q;
    double dtheta = atan2(cross, dotp);
    double freq_err = dtheta / (2.0 * M_PI * dt_s);
    if (fabs(freq_err) < 8.0) {
      double gain = st->verified ? 0.035 : 0.06;
      st->kf_freq_hz += gain * freq_err;
    }
  }
}
