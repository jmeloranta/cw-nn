#include "nn_morse.h"
#include <math.h>
#include <string.h>

#if defined(USE_NN_WEIGHTS) || __has_include("nn_weights.h")
#include "nn_weights.h"
#if !defined(NN_WEIGHTS_VERSION) || NN_WEIGHTS_VERSION != 3
#error "nn_weights.h is out of date — run 'make train' before 'make'"
#endif
#else
static const int NN_HAS_WEIGHTS = 0;
static const float W_C1[NN_C1_CH][5][NN_FEAT_DIM] = {{{0}}};
static const float B_C1[NN_C1_CH] = {0};
static const float W_C2[NN_C2_CH][5][NN_C1_CH] = {{{0}}};
static const float B_C2[NN_C2_CH] = {0};
static const float W_C3[NN_C3_CH][5][NN_C2_CH] = {{{0}}};
static const float B_C3[NN_C3_CH] = {0};
static const float W_SE1[NN_SE_CH][NN_C3_CH] = {{0}};
static const float B_SE1[NN_SE_CH] = {0};
static const float W_SE2[NN_C3_CH][NN_SE_CH] = {{0}};
static const float B_SE2[NN_C3_CH] = {0};
static const float W_OUT[NN_NUM_CLASSES][NN_POOL_DIM] = {{0}};
static const float B_OUT[NN_NUM_CLASSES] = {0};
static const float W_KEY[NN_KEY_CLASSES][NN_KEY_IN] = {{0}};
static const float B_KEY[NN_KEY_CLASSES] = {0};
static const float W_CTC[NN_CTC_CLASSES][NN_C3_CH] = {{0}};
static const float B_CTC[NN_CTC_CLASSES] = {0};
#endif

static _Thread_local const NNMorseState *g_bound_nn = NULL;
static inline float clampf(float x, float lo, float hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}
static inline float lrelu(float x) { return (x > 0.0f) ? x : (0.05f * x); }

static int char_to_nn_idx(char ch) {
  if (ch >= 'A' && ch <= 'Z')
    return ch - 'A';
  if (ch >= '0' && ch <= '9')
    return 26 + (ch - '0');
  return (ch == '/') ? 36 : ((ch == '?') ? 37 : -1);
}

static char nn_idx_to_char(int idx) {
  if (idx >= 0 && idx < 26)
    return (char)('A' + idx);
  if (idx >= 26 && idx < 36)
    return (char)('0' + (idx - 26));
  return (idx == 36) ? '/' : ((idx == 37) ? '?' : '\0');
}

int nn_morse_weights_loaded(void) { return NN_HAS_WEIGHTS; }
void nn_morse_set_phase_coh(NNMorseState *nn, double coh) {
  if (nn)
    nn->cur_coh = clampf((float)coh, -1.0f, 1.0f);
}
void nn_morse_set_qrm(NNMorseState *nn, int qrm) {
  if (nn)
    nn->qrm_collision = qrm ? 1 : 0;
}

void nn_morse_reset(NNMorseState *nn) {
  if (!nn)
    return;
  memset(nn, 0, offsetof(NNMorseState, c3_cache));
  nn->enabled = NN_HAS_WEIGHTS;
  nn->p_key_down = 0.5f;
  memset(nn->elem_valid, 0, sizeof(nn->elem_valid));
}

void nn_morse_init(NNMorseState *nn) {
  if (nn)
    nn_morse_reset(nn);
}

void nn_morse_export_window(const NNMorseState *nn,
                            float out_seq[NN_WIN_TICKS][NN_FEAT_DIM]) {
  for (int t = 0; t < NN_WIN_TICKS; t++)
    memcpy(out_seq[t], nn->ring[(nn->ring_head + t) % NN_WIN_TICKS],
           sizeof(float) * NN_FEAT_DIM);
}

static void nn_run_conv_backbone(const float seq[NN_WIN_TICKS][NN_FEAT_DIM],
                                 float c1[48][NN_C1_CH], float c2[24][NN_C2_CH],
                                 float c3[24][NN_C3_CH]) {
  for (int t = 0; t < 48; t++)
    for (int o = 0; o < NN_C1_CH; o++) {
      float a = B_C1[o];
      for (int k = 0; k < 5; k++) {
        int ti = t * 2 + k - 2;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_FEAT_DIM; c++)
            a += W_C1[o][k][c] * seq[ti][c];
      }
      c1[t][o] = lrelu(a);
    }
  for (int t = 0; t < 24; t++)
    for (int o = 0; o < NN_C2_CH; o++) {
      float a = B_C2[o];
      for (int k = 0; k < 5; k++) {
        int ti = t * 2 + (k - 2) * 2;
        if ((unsigned)ti < 48)
          for (int c = 0; c < NN_C1_CH; c++)
            a += W_C2[o][k][c] * c1[ti][c];
      }
      c2[t][o] = lrelu(a);
    }
  for (int t = 0; t < 24; t++)
    for (int o = 0; o < NN_C3_CH; o++) {
      float a = B_C3[o];
      for (int k = 0; k < 5; k++) {
        int ti = t + (k - 2) * 4;
        if ((unsigned)ti < 24)
          for (int c = 0; c < NN_C2_CH; c++)
            a += W_C3[o][k][c] * c2[ti][c];
      }
      if (o < NN_C2_CH)
        a += c2[t][o];
      c3[t][o] = lrelu(a);
    }
}

static void nn_eval_key_state(NNMorseState *nn) {
  if (!NN_HAS_WEIGHTS)
    return;
  float seq[NN_WIN_TICKS][NN_FEAT_DIM], c1[48][NN_C1_CH], c2[24][NN_C2_CH],
      kf[NN_KEY_IN];
  nn_morse_export_window(nn, seq);
  nn_run_conv_backbone(seq, c1, c2, nn->c3_cache);
  nn->c3_valid = 1;
  static const int t1[3] = {42, 45, 47}, t2[3] = {20, 22, 23};
  int p = 0;
  for (int s = 0; s < 3; s++) {
    memcpy(kf + p, c1[t1[s]], sizeof(float) * NN_C1_CH);
    p += NN_C1_CH;
    memcpy(kf + p, c2[t2[s]], sizeof(float) * NN_C2_CH);
    p += NN_C2_CH;
    memcpy(kf + p, nn->c3_cache[t2[s]], sizeof(float) * NN_C3_CH);
    p += NN_C3_CH;
  }
  float logits[NN_KEY_CLASSES], max_l = -1e9f, sum_e = 0.0f;
  for (int cls = 0; cls < NN_KEY_CLASSES; cls++) {
    float acc = B_KEY[cls];
    for (int i = 0; i < NN_KEY_IN; i++)
      acc += W_KEY[cls][i] * kf[i];
    logits[cls] = acc;
    if (acc > max_l)
      max_l = acc;
  }
  for (int cls = 0; cls < NN_KEY_CLASSES; cls++)
    sum_e += (logits[cls] = expf(logits[cls] - max_l));
  float inv_s = 1.0f / (sum_e + 1e-12f);
  nn->p_key_down = logits[0] * inv_s;
  nn->p_char_gap = logits[2] * inv_s;
  nn->p_word_gap = logits[3] * inv_s;
  nn->has_key_prob = 1;
}

static void nn_eval_logprobs(NNMorseState *nn, const float tfeat[NN_TIMING_DIM],
                             float out_logp[NN_NUM_CLASSES]) {
  if (!NN_HAS_WEIGHTS) {
    for (int c = 0; c < NN_NUM_CLASSES; c++)
      out_logp[c] = -3.637586f;
    return;
  }
  if (!nn->c3_valid) {
    float seq[NN_WIN_TICKS][NN_FEAT_DIM], c1[48][NN_C1_CH], c2[24][NN_C2_CH];
    nn_morse_export_window(nn, seq);
    nn_run_conv_backbone(seq, c1, c2, nn->c3_cache);
    nn->c3_valid = 1;
  }
  float avg[NN_C3_CH] = {0}, mx3[NN_C3_CH] = {0}, seh[NN_SE_CH], seg[NN_C3_CH],
        pool[NN_POOL_DIM];
  for (int t = 0; t < 24; t++)
    for (int o = 0; o < NN_C3_CH; o++) {
      float v = nn->c3_cache[t][o];
      avg[o] += v * (1.0f / 24.0f);
      if (t >= 10 && v > mx3[o])
        mx3[o] = v;
    }
  for (int r = 0; r < NN_SE_CH; r++) {
    float a = B_SE1[r];
    for (int o = 0; o < NN_C3_CH; o++)
      a += W_SE1[r][o] * avg[o];
    seh[r] = lrelu(a);
  }
  for (int o = 0; o < NN_C3_CH; o++) {
    float a = B_SE2[o];
    for (int r = 0; r < NN_SE_CH; r++)
      a += W_SE2[o][r] * seh[r];
    seg[o] = 1.0f / (1.0f + expf(-a));
  }
  int start_t = 24 - NN_POOL_SLOTS;
  for (int s = 0; s < NN_POOL_SLOTS; s++)
    for (int o = 0; o < NN_C3_CH; o++)
      pool[s * NN_C3_CH + o] = nn->c3_cache[start_t + s][o] * seg[o];
  for (int o = 0; o < NN_C3_CH; o++)
    pool[NN_POOL_SLOTS * NN_C3_CH + o] = mx3[o] * seg[o];
  memcpy(pool + NN_C3_CH * (NN_POOL_SLOTS + 1), tfeat,
         sizeof(float) * NN_TIMING_DIM);
  float logits[NN_NUM_CLASSES], max_l = -1e9f, sum_exp = 0.0f;
  for (int c = 0; c < NN_NUM_CLASSES; c++) {
    float acc = B_OUT[c];
    for (int j = 0; j < NN_POOL_DIM; j++)
      acc += W_OUT[c][j] * pool[j];
    if ((logits[c] = acc) > max_l)
      max_l = acc;
  }
  for (int c = 0; c < NN_NUM_CLASSES; c++)
    sum_exp += expf(logits[c] - max_l);
  float log_z = max_l + logf(sum_exp + 1e-12f);
  for (int c = 0; c < NN_NUM_CLASSES; c++)
    out_logp[c] = logits[c] - log_z;
}

int nn_morse_ctc_decode(const NNMorseState *nn, char *out_word,
                        size_t out_cap) {
  if (!nn || !nn->enabled || !NN_HAS_WEIGHTS || !nn->c3_valid || !out_word ||
      out_cap < 2)
    return 0;
  int prev = NN_CTC_CLASSES - 1, pos = 0;
  for (int t = 0; t < 24 && pos + 1 < (int)out_cap; t++) {
    int best = NN_CTC_CLASSES - 1;
    float best_l = -1e9f;
    for (int c = 0; c < NN_CTC_CLASSES; c++) {
      float a = B_CTC[c];
      for (int o = 0; o < NN_C3_CH; o++)
        a += W_CTC[c][o] * nn->c3_cache[t][o];
      if (a > best_l) {
        best_l = a;
        best = c;
      }
    }
    if (best != NN_CTC_CLASSES - 1 && best != prev)
      out_word[pos++] = nn_idx_to_char(best);
    prev = best;
  }
  out_word[pos] = '\0';
  return pos;
}

void nn_morse_push_frame(NNMorseState *nn, double mag, double env_low,
                         double env_high, const double bins5[5], double step_ms,
                         double est_dot_ms) {
  if (!nn || !nn->enabled)
    return;
  float nl = (env_low > 1e-6) ? (float)env_low : 1e-4f, cur_m = (float)mag;
  float nh = (env_high > (double)cur_m) ? (float)env_high : cur_m;
  if (nh < nl * 2.1f)
    nh = nl * 2.1f;
  float span = nh - nl, f[9];
  const float inv_log_norm = 1.0f / 1.6094379f;
  f[0] = clampf((cur_m - nl) / span, 0.0f, 1.35f);
  f[1] = tanhf(((cur_m > nl) ? (cur_m - nl) : 0.0f) / (nl * 3.5f));
  f[2] = nn->cur_coh;
  f[3] = tanhf(logf((nh / nl) + 1e-4f) * 0.50f);
  for (int b = 0; b < 5; b++) {
    float bm = bins5 ? (float)bins5[b] : nl,
          rel = (bm > nl) ? ((bm - nl) / span) : 0.0f;
    f[4 + b] = clampf(log1pf(rel) * inv_log_norm, 0.0f, 1.35f);
  }
  double dot = (est_dot_ms > 20.0) ? est_dot_ms : 60.0;
  float d_ticks = (float)((step_ms / dot) * 4.0);
  for (int j = 0; j < 9; j++)
    nn->win_sum[j] += f[j] * d_ticks;
  nn->win_weight += d_ticks;
  nn->phase_accum += d_ticks;
  int advanced = 0;
  while (nn->phase_accum >= 1.0f) {
    nn->phase_accum -= 1.0f;
    float inv_w = (nn->win_weight > 1e-5f) ? (1.0f / nn->win_weight) : 1.0f,
          af0 = nn->win_sum[0] * inv_w;
    float feat[NN_FEAT_DIM] = {af0,
                               af0 - nn->prev_f0,
                               nn->win_sum[1] * inv_w,
                               nn->win_sum[2] * inv_w,
                               nn->win_sum[3] * inv_w,
                               nn->win_sum[4] * inv_w,
                               nn->win_sum[5] * inv_w,
                               nn->win_sum[6] * inv_w,
                               nn->win_sum[7] * inv_w,
                               nn->win_sum[8] * inv_w};
    nn->prev_f0 = af0;
    memcpy(nn->ring[nn->ring_head], feat, sizeof(float) * NN_FEAT_DIM);
    nn->ring_head = (nn->ring_head + 1) % NN_WIN_TICKS;
    nn->c3_valid = 0;
    advanced = 1;
    for (int j = 0; j < 9; j++)
      nn->win_sum[j] = f[j];
    nn->win_weight = 1.0f;
  }
  if (advanced)
    nn_eval_key_state(nn);
  if (nn->win_weight > 0.0f) {
    for (int j = 0; j < 9; j++)
      nn->win_sum[j] = f[j] * nn->phase_accum;
    nn->win_weight = nn->phase_accum;
  }
}

void nn_morse_on_element_end(NNMorseState *nn, int viterbi_slot,
                             const double *durs, const double *gaps,
                             double est_dot_ms) {
  if (!nn || !nn->enabled || viterbi_slot < 0 || viterbi_slot >= 32)
    return;
  float tfeat[NN_TIMING_DIM] = {0}, inv_d = (est_dot_ms > 15.0)
                                                ? (1.0f / (float)est_dot_ms)
                                                : (1.0f / 60.0f);
  for (int k = 0; k < 6 && viterbi_slot - k >= 0 && durs && gaps; k++) {
    tfeat[2 * k] =
        clampf((float)durs[viterbi_slot - k] * inv_d * 0.33f, 0.0f, 1.5f);
    tfeat[2 * k + 1] =
        clampf((float)gaps[viterbi_slot - k] * inv_d * 0.20f, 0.0f, 1.5f);
  }
  nn_eval_logprobs(nn, tfeat, nn->elem_logp[viterbi_slot]);
  nn->elem_wgap_prob[viterbi_slot] = 0.0f;
  nn->elem_valid[viterbi_slot] = 1;
}

void nn_morse_on_tone_onset(NNMorseState *nn, int prev_viterbi_slot) {
  if (!nn || !nn->enabled || prev_viterbi_slot < 0 || prev_viterbi_slot >= 32 ||
      !nn->elem_valid[prev_viterbi_slot])
    return;
  nn_eval_key_state(nn);
  nn->elem_wgap_prob[prev_viterbi_slot] =
      nn->has_key_prob ? nn->p_word_gap : 0.0f;
}

void nn_morse_bind_viterbi(const NNMorseState *nn) {
  g_bound_nn = (nn && nn->enabled) ? nn : NULL;
}

double nn_morse_viterbi_char_cost(int end_elem_idx, char ch) {
  if (!g_bound_nn || end_elem_idx < 0 || end_elem_idx >= 32 ||
      !g_bound_nn->elem_valid[end_elem_idx])
    return 0.0;
  int cls = char_to_nn_idx(ch);
  if (cls < 0)
    return 0.0;
  const float *lp = g_bound_nn->elem_logp[end_elem_idx];
  float best_lp = lp[0];
  for (int c = 1; c < NN_NUM_CLASSES; c++)
    if (lp[c] > best_lp)
      best_lp = lp[c];
  double scale = g_bound_nn->qrm_collision ? 0.36 : 0.26;
  double rel = (double)(best_lp - lp[cls]);
  double delta = (rel - 0.55) * scale;
  return (delta < -0.55) ? -0.55 : ((delta > 0.65) ? 0.65 : delta);
}

double nn_morse_viterbi_word_bonus(int elem_idx) {
  if (!g_bound_nn || elem_idx < 3 || elem_idx >= 32 ||
      !g_bound_nn->elem_valid[elem_idx - 1])
    return 0.0;
  double pw = (double)g_bound_nn->elem_wgap_prob[elem_idx - 1];
  if (pw <= 0.01)
    return 0.0;
  return (pw > 0.65) ? (-0.55 * ((pw - 0.65) / 0.35))
                     : ((pw < 0.25) ? (0.25 * ((0.25 - pw) / 0.25)) : 0.0);
}
