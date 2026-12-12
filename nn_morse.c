#include "nn_morse.h"
#include <math.h>
#include <string.h>

const char *encode_symbol(char c);

#if __has_include("nn_weights.h")
#include "nn_weights.h"
#if !defined(NN_WEIGHTS_VERSION) || NN_WEIGHTS_VERSION != 9
#warning "nn_weights.h is out of date — disabling Morse NN (run 'make train')"
#define NN_DISABLE_STALE_WEIGHTS 1
#endif
#else
#define NN_DISABLE_STALE_WEIGHTS 1
#endif

#ifdef NN_DISABLE_STALE_WEIGHTS
static const int NN_HAS_WEIGHTS = 0;
static const float W_C1[NN_C1_CH][3][NN_FEAT_DIM] = {{{0}}};
static const float B_C1[NN_C1_CH] = {0};
static const float W_C2[NN_C2_CH][3][NN_C1_CH] = {{{0}}};
static const float B_C2[NN_C2_CH] = {0};
static const float W_C3[NN_C3_CH][3][NN_C2_CH] = {{{0}}};
static const float B_C3[NN_C3_CH] = {0};
static const float W_H[NN_HID_DIM][NN_POOL_DIM] = {{0}};
static const float B_H[NN_HID_DIM] = {0};
static const float W_M[NN_MARK_CLASSES][NN_HID_DIM] = {{0}};
static const float B_M[NN_MARK_CLASSES] = {0};
static const float W_G[NN_GAP_CLASSES][NN_HID_DIM] = {{0}};
static const float B_G[NN_GAP_CLASSES] = {0};
static const float W_C[NN_CHAR_CLASSES][NN_HID_DIM] = {{0}};
static const float B_C[NN_CHAR_CLASSES] = {0};
static const float W_TC1[NN_TONE_CH][3][NN_FEAT_DIM] = {{{0}}};
static const float B_TC1[NN_TONE_CH] = {0};
static const float W_TC2[NN_TONE_CH][3][NN_TONE_CH] = {{{0}}};
static const float B_TC2[NN_TONE_CH] = {0};
static const float W_TO[NN_TONE_CH * 2] = {0};
static const float B_TO = 0.0f;
#endif

static _Thread_local const NNMorseState *g_bound_nn = NULL;
static inline float clampf(float x, float lo, float hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}
static inline float lrelu(float x) { return (x > 0.0f) ? x : (0.05f * x); }

static int char_class_id(char ch) {
  if (ch >= 'A' && ch <= 'Z')
    return ch - 'A';
  if (ch >= '0' && ch <= '9')
    return 26 + (ch - '0');
  if (ch == '/')
    return 36;
  if (ch == '?')
    return 37;
  return -1;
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
void nn_morse_set_probes(NNMorseState *nn, double mag_l, double mag_c,
                         double mag_r) {
  if (!nn)
    return;
  nn->probe_l = (float)mag_l;
  nn->probe_c = (float)mag_c;
  nn->probe_r = (float)mag_r;
}

void nn_morse_reset(NNMorseState *nn) {
  if (!nn)
    return;
  memset(nn, 0, sizeof(*nn));
  nn->enabled = NN_HAS_WEIGHTS;
  nn->p_key_down = 0.5f;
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

void nn_morse_export_tone_win(const NNMorseState *nn,
                              float out_seq[NN_TONE_WIN][NN_FEAT_DIM]) {
  int start = (nn->ring_head + NN_WIN_TICKS - NN_TONE_WIN) % NN_WIN_TICKS;
  for (int t = 0; t < NN_TONE_WIN; t++)
    memcpy(out_seq[t], nn->ring[(start + t) % NN_WIN_TICKS],
           sizeof(float) * NN_FEAT_DIM);
}

static float eval_tone_slicer(const NNMorseState *nn) {
  float seq[NN_TONE_WIN][NN_FEAT_DIM], h1[NN_TONE_WIN][NN_TONE_CH],
      h2[NN_TONE_WIN][NN_TONE_CH];
  nn_morse_export_tone_win(nn, seq);
  for (int t = 0; t < NN_TONE_WIN; t++)
    for (int o = 0; o < NN_TONE_CH; o++) {
      float a = B_TC1[o];
      for (int k = 0; k < 3; k++) {
        int ti = t - k;
        if ((unsigned)ti < NN_TONE_WIN)
          for (int c = 0; c < NN_FEAT_DIM; c++)
            a += W_TC1[o][k][c] * seq[ti][c];
      }
      h1[t][o] = lrelu(a);
    }
  for (int t = 0; t < NN_TONE_WIN; t++)
    for (int o = 0; o < NN_TONE_CH; o++) {
      float a = B_TC2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t - k * 2;
        if ((unsigned)ti < NN_TONE_WIN)
          for (int c = 0; c < NN_TONE_CH; c++)
            a += W_TC2[o][k][c] * h1[ti][c];
      }
      h2[t][o] = lrelu(a);
    }
  float z = B_TO;
  for (int o = 0; o < NN_TONE_CH; o++)
    z += W_TO[o] * h2[NN_TONE_WIN - 1][o] +
         W_TO[NN_TONE_CH + o] * h2[NN_TONE_WIN - 3][o];
  return 1.0f / (1.0f + expf(-clampf(z, -16.0f, 16.0f)));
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
  float span = nh - nl, f0 = clampf((cur_m - nl) / span, 0.0f, 1.35f);
  float pc = (nn->probe_c > 1e-5f) ? nn->probe_c : cur_m;
  float pl = (nn->probe_c > 1e-5f) ? nn->probe_l : (cur_m * 0.65f);
  float pr = (nn->probe_c > 1e-5f) ? nn->probe_r : (cur_m * 0.65f);
  float tpd = (step_ms > 0.1 && est_dot_ms > 5.0)
                  ? (float)(est_dot_ms / step_ms)
                  : 8.0f;
  const float inv_ln = 1.0f / 1.6094379f;
  float feat[NN_FEAT_DIM] = {f0,
                             f0 - nn->prev_f0,
                             nn->cur_coh,
                             tanhf(logf((nh / nl) + 1e-4f) * 0.50f),
                             0,
                             0,
                             0,
                             0,
                             0,
                             tanhf(((pc - pl) / (pc + pl + 1e-4f)) * 2.5f),
                             tanhf(((pc - pr) / (pc + pr + 1e-4f)) * 2.5f),
                             clampf((logf(tpd) - 2.1f) * 0.8f, -1.2f, 1.5f)};
  for (int b = 0; b < 5; b++) {
    float bm = bins5 ? (float)bins5[b] : nl,
          rel = (bm > nl) ? ((bm - nl) / span) : 0.0f;
    feat[4 + b] = clampf(log1pf(rel) * inv_ln, 0.0f, 1.35f);
  }
  nn->prev_f0 = f0;
  memcpy(nn->ring[nn->ring_head], feat, sizeof(float) * NN_FEAT_DIM);
  nn->ring_head = (nn->ring_head + 1) % NN_WIN_TICKS;
  if (NN_HAS_WEIGHTS) {
    nn->p_key_down = eval_tone_slicer(nn);
    nn->has_key_prob = 1;
  } else {
    nn->p_key_down = f0;
  }
}

static void softmax_logp(const float *logits, int n, float *out_lp) {
  float mx = logits[0], sum_e = 0.0f;
  for (int i = 1; i < n; i++)
    if (logits[i] > mx)
      mx = logits[i];
  for (int i = 0; i < n; i++)
    sum_e += expf(logits[i] - mx);
  float lz = mx + logf(sum_e + 1e-12f);
  for (int i = 0; i < n; i++)
    out_lp[i] = logits[i] - lz;
}

static void eval_backbone_hid(const NNMorseState *nn,
                              const float tf[NN_TIMING_DIM],
                              float hid[NN_HID_DIM]) {
  float seq[NN_WIN_TICKS][NN_FEAT_DIM], c1[NN_WIN_TICKS][NN_C1_CH],
      c2[NN_WIN_TICKS][NN_C2_CH], c3[NN_WIN_TICKS][NN_C3_CH], pool[NN_POOL_DIM];
  nn_morse_export_window(nn, seq);
  for (int t = 0; t < NN_WIN_TICKS; t++)
    for (int o = 0; o < NN_C1_CH; o++) {
      float a = B_C1[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_FEAT_DIM; c++)
            a += W_C1[o][k][c] * seq[ti][c];
      }
      c1[t][o] = lrelu(a);
    }
  for (int t = 0; t < NN_WIN_TICKS; t++)
    for (int o = 0; o < NN_C2_CH; o++) {
      float a = B_C2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 2;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_C1_CH; c++)
            a += W_C2[o][k][c] * c1[ti][c];
      }
      c2[t][o] = lrelu(a);
    }
  for (int o = 0; o < NN_C3_CH; o++) {
    float avg_rec = 0.0f, avg_ctx = 0.0f, mx = -1e9f;
    for (int t = 0; t < NN_WIN_TICKS; t++) {
      float a = B_C3[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 4;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_C2_CH; c++)
            a += W_C3[o][k][c] * c2[ti][c];
      }
      c3[t][o] = lrelu(a);
      if (t >= 24)
        avg_rec += c3[t][o] * 0.125f;
      else if (t >= 12)
        avg_ctx += c3[t][o] * (1.0f / 12.0f);
      if (t >= 16 && c3[t][o] > mx)
        mx = c3[t][o];
    }
    pool[o] = avg_rec;
    pool[NN_C3_CH + o] = avg_ctx;
    pool[NN_C3_CH * 2 + o] = mx;
  }
  memcpy(pool + NN_C3_CH * 3, tf, sizeof(float) * NN_TIMING_DIM);
  for (int h = 0; h < NN_HID_DIM; h++) {
    float a = B_H[h];
    for (int j = 0; j < NN_POOL_DIM; j++)
      a += W_H[h][j] * pool[j];
    hid[h] = lrelu(a);
  }
}

void nn_morse_on_element_end(NNMorseState *nn, int viterbi_slot,
                             const double *durs, const double *gaps,
                             double est_dot_ms) {
  if (!nn || !nn->enabled || !NN_HAS_WEIGHTS || viterbi_slot < 0 ||
      viterbi_slot >= 32 || !durs || !gaps)
    return;
  double dot = (est_dot_ms > 20.0) ? est_dot_ms : 50.0;
  float inv_d = 1.0f / (float)dot, tf[NN_TIMING_DIM] = {0}, hid[NN_HID_DIM];
  tf[0] = logf((float)dot) - 3.9f;
  tf[1] = nn->qrm_collision ? 1.0f : 0.0f;
  for (int k = 0; k < 6 && viterbi_slot - k >= 0; k++) {
    tf[2 + 2 * k] =
        clampf((float)durs[viterbi_slot - k] * inv_d * 0.33f, 0.0f, 1.8f);
    tf[2 + 2 * k + 1] =
        clampf((float)gaps[viterbi_slot - k] * inv_d * 0.20f, 0.0f, 1.8f);
  }
  eval_backbone_hid(nn, tf, hid);
  float ml[NN_MARK_CLASSES];
  for (int c = 0; c < NN_MARK_CLASSES; c++) {
    float a = B_M[c];
    for (int h = 0; h < NN_HID_DIM; h++)
      a += W_M[c][h] * hid[h];
    ml[c] = a;
  }
  softmax_logp(ml, NN_MARK_CLASSES, nn->elem_mark_logp[viterbi_slot]);
  nn->elem_valid[viterbi_slot] = 1;

  float cl[NN_CHAR_CLASSES];
  for (int c = 0; c < NN_CHAR_CLASSES; c++) {
    float a = B_C[c];
    for (int h = 0; h < NN_HID_DIM; h++)
      a += W_C[c][h] * hid[h];
    cl[c] = a;
  }
  softmax_logp(cl, NN_CHAR_CLASSES, nn->elem_logp[viterbi_slot]);
  nn->char_valid[viterbi_slot] = 1;
}

void nn_morse_on_tone_onset(NNMorseState *nn, int next_viterbi_slot,
                            const double *durs, const double *gaps,
                            double gap_ms, double est_dot_ms) {
  if (!nn || !nn->enabled || !NN_HAS_WEIGHTS || next_viterbi_slot < 0 ||
      next_viterbi_slot >= 32)
    return;
  double dot = (est_dot_ms > 20.0) ? est_dot_ms : 50.0;
  float inv_d = 1.0f / (float)dot, tf[NN_TIMING_DIM] = {0}, hid[NN_HID_DIM];
  tf[0] = logf((float)dot) - 3.9f;
  tf[1] = nn->qrm_collision ? 1.0f : 0.0f;
  tf[3] = clampf((float)gap_ms * inv_d * 0.20f, 0.0f, 1.8f);
  for (int k = 0; k < 5 && next_viterbi_slot - 1 - k >= 0; k++) {
    int idx = next_viterbi_slot - 1 - k;
    if (durs)
      tf[2 + 2 * k] = clampf((float)durs[idx] * inv_d * 0.33f, 0.0f, 1.8f);
    if (gaps && k > 0)
      tf[2 + 2 * k + 1] = clampf((float)gaps[idx] * inv_d * 0.20f, 0.0f, 1.8f);
  }
  eval_backbone_hid(nn, tf, hid);
  float gl[NN_GAP_CLASSES];
  for (int c = 0; c < NN_GAP_CLASSES; c++) {
    float a = B_G[c];
    for (int h = 0; h < NN_HID_DIM; h++)
      a += W_G[c][h] * hid[h];
    gl[c] = a;
  }
  softmax_logp(gl, NN_GAP_CLASSES, nn->elem_gap_logp[next_viterbi_slot]);
  nn->elem_wgap_prob[next_viterbi_slot] =
      expf(nn->elem_gap_logp[next_viterbi_slot][2]);
  nn->gap_valid[next_viterbi_slot] = 1;
}

int nn_morse_ctc_decode(const NNMorseState *nn, char *out_word,
                        size_t out_cap) {
  (void)nn;
  if (out_word && out_cap > 0)
    out_word[0] = '\0';
  return 0;
}

void nn_morse_bind_viterbi(const NNMorseState *nn) {
  g_bound_nn = (nn && nn->enabled && NN_HAS_WEIGHTS) ? nn : NULL;
}

int nn_morse_viterbi_active(void) { return g_bound_nn != NULL; }

double nn_morse_viterbi_mark_cost(int elem_idx, int is_dah) {
  if (!g_bound_nn || elem_idx < 0 || elem_idx >= 32 ||
      !g_bound_nn->elem_valid[elem_idx])
    return 0.0;
  const float *lp = g_bound_nn->elem_mark_logp[elem_idx];
  float adv = lp[is_dah ? 1 : 0] - lp[is_dah ? 0 : 1];
  return (adv > 1.25f) ? (double)clampf(-0.16f * adv, -0.32f, 0.0f) : 0.0;
}

double nn_morse_viterbi_glitch_cost(int elem_idx) {
  if (!g_bound_nn || elem_idx < 0 || elem_idx >= 32 ||
      !g_bound_nn->elem_valid[elem_idx])
    return 0.0;
  double pg = exp((double)g_bound_nn->elem_mark_logp[elem_idx][2]);
  return (pg > 0.55) ? (-0.95 * ((pg - 0.55) / 0.45)) : 0.0;
}

double nn_morse_viterbi_char_cost(int end_elem_idx, char ch) {
  if (!g_bound_nn || end_elem_idx < 0 || end_elem_idx >= 32)
    return 0.0;
  const char *pat = encode_symbol(ch);
  if (!pat || !pat[0])
    return 0.0;
  int len = (int)strlen(pat), start = end_elem_idx - len + 1;
  if (start < 0)
    return 0.0;
  float cost = 0.0f;
  for (int k = start + 1; k <= end_elem_idx; k++) {
    if (g_bound_nn->gap_valid[k]) {
      const float *glp = g_bound_nn->elem_gap_logp[k];
      float non_intra = (glp[1] > glp[2]) ? glp[1] : glp[2];
      if (glp[0] > non_intra)
        cost += clampf(0.14f * (non_intra - glp[0]), -0.18f, 0.0f);
    }
  }
  int cid = char_class_id(ch);
  if (cid >= 0 && g_bound_nn->char_valid[end_elem_idx]) {
    float p_char = expf(g_bound_nn->elem_logp[end_elem_idx][cid]);
    if (p_char > 0.65f)
      cost -= clampf(0.28f * ((p_char - 0.35f) / 0.65f), 0.0f, 0.28f);
  }
  return (double)clampf(cost, -0.55f, 0.0f);
}

double nn_morse_viterbi_word_bonus(int elem_idx) {
  if (!g_bound_nn || elem_idx < 3 || elem_idx >= 32 ||
      !g_bound_nn->gap_valid[elem_idx])
    return 0.0;
  const float *glp = g_bound_nn->elem_gap_logp[elem_idx];
  float adv = glp[2] - glp[1];
  return (double)clampf(-0.28f * adv, -0.25f, 0.35f);
}
