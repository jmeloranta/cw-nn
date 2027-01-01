#include "nn_morse.h"
#include "skimmer.h"
#include "nn_ctc_v10.h"
#include "nn_ggml.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *encode_symbol(char c);

#if __has_include("nn_weights.h")
#include "nn_weights.h"
#if !defined(NN_WEIGHTS_VERSION) || NN_WEIGHTS_VERSION != 12
#warning "nn_weights.h is out of date — disabling Morse NN (run 'make train')"
#define NN_DISABLE_STALE_WEIGHTS 1
#endif
#else
#define NN_DISABLE_STALE_WEIGHTS 1
#endif

#if __has_include("nn_ctc_weights.h")
#define NN_CTC_BLOB NN_CTC_RAW_BLOB
#include "nn_ctc_weights.h"
#undef NN_CTC_BLOB
#if !defined(NN_CTC_WEIGHTS_VERSION) || NN_CTC_WEIGHTS_VERSION != 11
#warning                                                                       \
    "nn_ctc_weights.h is out of date — disabling CTC NN (run 'make train-ctc')"
#define NN_DISABLE_STALE_CTC 1
#else
#define NN_CTC_BLOB NN_CTC_RAW_BLOB
#endif
#else
#define NN_DISABLE_STALE_CTC 1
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

#ifdef NN_DISABLE_STALE_CTC
#undef NN_CTC_MAX_FRAMES
#undef NN_CTC_T
#define NN_CTC_MAX_FRAMES CTC10_T
#define NN_CTC_T CTC10_T
static const float NN_CTC_BLOB[1] = {0.0f};
#define NN_CTC_HAVE_WEIGHTS 0
#else
#define NN_CTC_HAVE_WEIGHTS                                                    \
  (NN_CTC_HAS_WEIGHTS && sizeof(NN_CTC_BLOB) == sizeof(CtcNetV10))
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

static char id_to_char(int id) {
  if (id >= 0 && id < 26)
    return (char)('A' + id);
  if (id >= 26 && id < 36)
    return (char)('0' + (id - 26));
  if (id == 36)
    return '/';
  if (id == 37)
    return '?';
  if (id == NN_CTC_SPACE_ID)
    return ' ';
  return '\0';
}

void nn_morse_set_probe5_iq(NNMorseState *nn, const float probe5_iq[10]) {
  if (!nn)
    return;
  if (probe5_iq) {
    for (int i = 0; i < 10; i++)
      nn->cur_probe5_iq[i] =
          clampf(probe5_iq[i], -NN_CFG_PROBE5_IQ_CLAMP, NN_CFG_PROBE5_IQ_CLAMP);
  } else {
    memset(nn->cur_probe5_iq, 0, sizeof(nn->cur_probe5_iq));
  }
}

void nn_morse_set_narrow5_iq(NNMorseState *nn, const float narrow5_iq[10]) {
  if (!nn)
    return;
  if (narrow5_iq) {
    for (int i = 0; i < 10; i++)
      nn->cur_narrow5_iq[i] =
          clampf(narrow5_iq[i], -NN_CFG_PROBE5_IQ_CLAMP, NN_CFG_PROBE5_IQ_CLAMP);
  } else {
    memset(nn->cur_narrow5_iq, 0, sizeof(nn->cur_narrow5_iq));
  }
}

int nn_morse_weights_loaded(void) { return NN_HAS_WEIGHTS; }
_Static_assert(sizeof(CtcNetV10) == CTC10_N_PARAMS * sizeof(float),
               "CtcNetV10 layout mismatch");
#define CTC_FILE_VERSION 11u

typedef struct {
  char magic[8];
  uint32_t version;
  uint32_t n_params;
  float val_acc;
  float cer;
  uint64_t reserved;
} CtcFileHeader;

static pthread_mutex_t g_ctc_weights_lock = PTHREAD_MUTEX_INITIALIZER;
static CtcNetV10 g_ext_ctc_net;
static _Atomic int g_ext_ctc_active = 0;
static _Atomic uint32_t g_ctc_weights_gen = 1;
static char g_active_ctc_path[512] = "built-in";

static void copy_active_ctc_net(CtcNetV10 *dst) {
  pthread_mutex_lock(&g_ctc_weights_lock);
  if (atomic_load(&g_ext_ctc_active))
    memcpy(dst, &g_ext_ctc_net, sizeof(CtcNetV10));
  else if (NN_CTC_HAVE_WEIGHTS)
    memcpy(dst, NN_CTC_BLOB, sizeof(CtcNetV10));
  else
    memset(dst, 0, sizeof(CtcNetV10));
  pthread_mutex_unlock(&g_ctc_weights_lock);
}

int nn_morse_ctc_weights_loaded(void) {
  return atomic_load(&g_ext_ctc_active) ? 1 : NN_CTC_HAVE_WEIGHTS;
}

const char *nn_morse_active_ctc_path(void) { return g_active_ctc_path; }

void nn_morse_reset_ctc_weights(void) {
  pthread_mutex_lock(&g_ctc_weights_lock);
  if (atomic_exchange(&g_ext_ctc_active, 0) != 0) {
    atomic_fetch_add(&g_ctc_weights_gen, 1);
    snprintf(g_active_ctc_path, sizeof(g_active_ctc_path), "built-in");
    if (NN_CTC_HAVE_WEIGHTS)
      nn_ggml_upload_weights(NN_CTC_BLOB, (size_t)CTC10_N_PARAMS);
  }
  pthread_mutex_unlock(&g_ctc_weights_lock);
}

int nn_morse_load_ctc_weights(const char *path) {
  if (!path || !path[0]) {
    nn_morse_reset_ctc_weights();
    return NN_CTC_HAVE_WEIGHTS;
  }
  FILE *fp = fopen(path, "rb");
  if (!fp)
    return 0;
  CtcFileHeader hdr;
  if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
      memcmp(hdr.magic, "CWSKCTC\0", 8) != 0 ||
      hdr.version != CTC_FILE_VERSION ||
      hdr.n_params != (uint32_t)CTC10_N_PARAMS) {
    fprintf(stderr, "[CTC] Invalid or incompatible weight file: %s\n", path);
    fclose(fp);
    return 0;
  }
  CtcNetV10 *tmp = calloc(1, sizeof(CtcNetV10));
  if (!tmp) {
    fclose(fp);
    return 0;
  }
  size_t got = fread(tmp, sizeof(float), (size_t)CTC10_N_PARAMS, fp);
  fclose(fp);
  if (got != (size_t)CTC10_N_PARAMS) {
    fprintf(stderr, "[CTC] Truncated weight file: %s\n", path);
    free(tmp);
    return 0;
  }
  pthread_mutex_lock(&g_ctc_weights_lock);
  memcpy(&g_ext_ctc_net, tmp, sizeof(CtcNetV10));
  free(tmp);
  atomic_store(&g_ext_ctc_active, 1);
  atomic_fetch_add(&g_ctc_weights_gen, 1);
  snprintf(g_active_ctc_path, sizeof(g_active_ctc_path), "%s", path);
  nn_ggml_upload_weights((const float *)&g_ext_ctc_net, (size_t)CTC10_N_PARAMS);
  pthread_mutex_unlock(&g_ctc_weights_lock);
  fprintf(stderr, "[CTC] Loaded %s (val_acc=%.2f%%, CER=%.2f%%)\n", path,
          hdr.val_acc, hdr.cer);
  return 1;
}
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
void nn_morse_set_beat_feats(NNMorseState *nn, double dphi_norm,
                             double subhop_par, const float sub_iq[8]) {
  if (!nn)
    return;
  nn->cur_dphi = clampf((float)dphi_norm, -1.0f, 1.0f);
  nn->cur_par = clampf((float)subhop_par, 0.0f, 2.0f);
  if (sub_iq) {
    for (int i = 0; i < 8; i++)
      nn->cur_sub_iq[i] =
          clampf(sub_iq[i], -NN_CFG_PROBE5_IQ_CLAMP, NN_CFG_PROBE5_IQ_CLAMP);
  } else {
    memset(nn->cur_sub_iq, 0, sizeof(nn->cur_sub_iq));
  }
}

void nn_morse_ctc_reset(NNMorseState *nn) {
  if (!nn)
    return;
  nn->ctc_len = 0;
  nn->ctc_tick = 0;
  nn->ctc_stride = 1;
}

void nn_morse_reset(NNMorseState *nn) {
  if (!nn)
    return;
  memset(nn, 0, sizeof(*nn));
  nn->enabled = (NN_HAS_WEIGHTS || nn_morse_ctc_weights_loaded()) ? 1 : 0;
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
  if (nh < nl * NN_CFG_ENV_HIGH_MIN_RATIO)
    nh = nl * NN_CFG_ENV_HIGH_MIN_RATIO;
  float pc = (nn->probe_c > 1e-5f) ? nn->probe_c : cur_m;
  float pl = (nn->probe_c > 1e-5f) ? nn->probe_l : (cur_m * 0.65f);
  float pr = (nn->probe_c > 1e-5f) ? nn->probe_r : (cur_m * 0.65f);
  float bleed =
      nn->qrm_collision ? (fminf(pl, pr) * NN_CFG_QRM_BLEED_FACTOR) : 0.0f;
  float clean_m = (cur_m - bleed > nl) ? (cur_m - bleed) : nl;
  float span = nh - nl, f0 = clampf((clean_m - nl) / span, 0.0f, 1.35f);
  float df0 = f0 - nn->prev_f0;
  float ddf0 = clampf(df0 - nn->prev_df0, -1.5f, 1.5f);
  if (nn->fast_env < nl)
    nn->fast_env = nl;
  if (clean_m > nn->fast_env)
    nn->fast_env = 0.55f * nn->fast_env + 0.45f * clean_m;
  else
    nn->fast_env = 0.92f * nn->fast_env + 0.08f * nl;
  float fe_span =
      (nn->fast_env - nl > nl * 0.8f) ? (nn->fast_env - nl) : (nl * 0.8f);
  float f_fast = clampf((clean_m - nl) / fe_span, 0.0f, 1.35f);
  float coh_pos = clampf(nn->cur_coh, 0.0f, 1.0f);
  float p_avg = 0.5f * (pl + pr);
  float tpd = (step_ms > 0.1 && est_dot_ms > 5.0)
                  ? (float)(est_dot_ms / step_ms)
                  : 8.0f;
  const float inv_ln = 1.0f / 1.6094379f;
  float feat[NN_FEAT_DIM] = {
      f0,
      df0,
      nn->cur_coh,
      tanhf(logf((nh / nl) + 1e-4f) * 0.50f),
      0,
      0,
      0,
      0,
      0,
      tanhf(((pc - pl) / (pc + pl + 1e-4f)) * 2.5f),
      tanhf(((pc - pr) / (pc + pr + 1e-4f)) * 2.5f),
      clampf((logf(tpd) - 2.1f) * 0.8f, -1.2f, 1.5f),
      ddf0,
      f0 * coh_pos,
      tanhf(((pc - p_avg) / (pc + p_avg + 1e-4f)) * 3.0f),
      f_fast};
  for (int b = 0; b < 5; b++) {
    float bm = bins5 ? (float)bins5[b] : nl,
          rel = (bm > nl) ? ((bm - nl) / span) : 0.0f;
    feat[4 + b] = clampf(log1pf(rel) * inv_ln, 0.0f, 1.35f);
  }
  memcpy(feat + 16, nn->cur_probe5_iq, sizeof(float) * 10);
  nn->prev_f0 = f0;
  nn->prev_df0 = df0;
  memcpy(nn->ring[nn->ring_head], feat, sizeof(float) * NN_FEAT_DIM);
  nn->ring_head = (nn->ring_head + 1) % NN_WIN_TICKS;
  if (nn->enabled == 2)
    return;
  if (nn_morse_ctc_weights_loaded()) {
    nn->ctc_stride = 1;
    if (nn->ctc_len >= NN_CTC_BUF_FRAMES) {
      int drop = 48;
      memmove(nn->ctc_frames[0], nn->ctc_frames[drop],
              (size_t)(NN_CTC_BUF_FRAMES - drop) * sizeof(float) *
                  NN_CTC_FEAT_DIM);
      nn->ctc_len = NN_CTC_BUF_FRAMES - drop;
    }
    float *dst = nn->ctc_frames[nn->ctc_len++];
    memcpy(dst, feat, sizeof(float) * NN_FEAT_DIM);
    dst[26] = nn->cur_dphi;
    dst[27] = nn->cur_par;
    memcpy(dst + 28, nn->cur_sub_iq, sizeof(float) * 8);
    memcpy(dst + 36, nn->cur_narrow5_iq, sizeof(float) * 10);
  }
  if (NN_HAS_WEIGHTS) {
    nn->p_key_down = eval_tone_slicer(nn);
    nn->has_key_prob = 1;
  } else {
    nn->p_key_down = f0;
    nn->has_key_prob = 0;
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
      viterbi_slot >= NN_MAX_SLOTS || !durs || !gaps)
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
      next_viterbi_slot >= NN_MAX_SLOTS)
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
static int is_itu_callsign_shape(const char *s, int len) {
  if (len < 3 || len > 12)
    return 0;
  char base[16];
  const char *slash = strchr(s, '/');
  int blen = slash ? (int)(slash - s) : len;
  if (blen < 3 || blen > 8)
    return 0;
  memcpy(base, s, (size_t)blen);
  base[blen] = '\0';
  if (slash) {
    int slen = len - blen - 1;
    if (slen < 1 || slen > 4)
      return 0;
    for (int i = blen + 1; i < len; i++) {
      char c = s[i];
      if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')))
        return 0;
    }
  }
  int d_start = -1;
  for (int i = 0; i < blen; i++) {
    char c = base[i];
    if (c >= '0' && c <= '9') {
      if (i == 0 && blen >= 2 && (base[1] >= '0' && base[1] <= '9'))
        return 0;
      if (i >= 1) {
        d_start = i;
        break;
      }
    } else if (c < 'A' || c > 'Z') {
      return 0;
    }
  }
  if (d_start < 1 || d_start > 3 || d_start >= blen - 1)
    return 0;
  int has_pfx_alpha = 0;
  for (int i = 0; i < d_start; i++)
    if (base[i] >= 'A' && base[i] <= 'Z')
      has_pfx_alpha = 1;
  if (!has_pfx_alpha)
    return 0;
  int d_end = d_start;
  while (d_end < blen && base[d_end] >= '0' && base[d_end] <= '9')
    d_end++;
  int num_len = d_end - d_start;
  int sfx_len = blen - d_end;
  if (num_len < 1 || num_len > 3 || sfx_len < 1 || sfx_len > 4)
    return 0;
  for (int i = d_end; i < blen; i++)
    if (base[i] < 'A' || base[i] > 'Z')
      return 0;
  return 1;
}

__attribute__((weak)) int calldb_has_prefix(const char *prefix);
__attribute__((weak)) int calldb_exists(const char *callsign);
__attribute__((weak)) int calldb_count(void);
__attribute__((weak)) int calldb_suggest_1char(const char *call, char *out_call,
                                               size_t cap);

static inline float log_add_f(float a, float b) {
  if (a <= -1e20f)
    return b;
  if (b <= -1e20f)
    return a;
  float m = (a > b) ? a : b;
  return m + logf(expf(a - m) + expf(b - m));
}
static _Atomic int g_ctc_beam_mode = NN_BEAM_MODE_CONTEST;
void nn_morse_set_beam_mode(int mode) {
  atomic_store(&g_ctc_beam_mode, (mode == NN_BEAM_MODE_GENERAL)
                                     ? NN_BEAM_MODE_GENERAL
                                     : NN_BEAM_MODE_CONTEST);
}
int nn_morse_get_beam_mode(void) { return atomic_load(&g_ctc_beam_mode); }

static int is_cw_lex_prefix_or_exact(const char *s, int exact) {
  static const char *CW_LEX[] = {
      "CQ",   "DE",   "TEST", "CONTEST", "QRZ", "QRZ?", "AGN", "PSE", "TU",
      "TNX",  "5NN",  "599",  "589",     "579", "569",  "559", "449", "57N",
      "55N",  "ENN",  "RST",  "UR",      "NR",  "73",   "88",  "BK",  "SK",
      "AR",   "KN",   "RR",   "CFM",     "RPT", "SRI",  "QSL", "QTH", "POTA",
      "SOTA", "IOTA", "BOTA", "WWFF",    "WW",  "DX"};
  static const char *GENERAL_LEX[] = {
      "NAME", "OP",   "RIG", "ANT", "PWR", "WX",   "TEMP", "CONDX", "BAND",
      "SIG",  "MY",   "IS",  "HR",  "FB",  "FINE", "COPY", "CPY",   "GLAD",
      "NICE", "MEET", "HNY", "MNI", "TKS", "FER",  "ABT",  "WID",   "VY",
      "GUD",  "GM",   "GA",  "GE",  "GN",  "OM",   "YL",   "XYL",   "HAM",
      "QRA",  "QRB",  "QRG", "QRH", "QRI", "QRK",  "QRL",  "QRL?",  "QRM",
      "QRN",  "QRO",  "QRP", "QRQ", "QRS", "QRT",  "QRU",  "QRV",   "QRW",
      "QRX",  "QSB",  "QSD", "QSO", "QSP", "QSY",  "QTC",  "QTR",   "ES",
      "HW",   "DR",   "NW"};
  size_t len = strlen(s);
  if (len == 0)
    return 0;
  for (size_t i = 0; i < sizeof(CW_LEX) / sizeof(CW_LEX[0]); i++) {
    if (exact) {
      if (strcmp(s, CW_LEX[i]) == 0)
        return 1;
    } else {
      if (strncmp(s, CW_LEX[i], len) == 0)
        return 1;
    }
  }
  if (atomic_load(&g_ctc_beam_mode) == NN_BEAM_MODE_GENERAL) {
    for (size_t i = 0; i < sizeof(GENERAL_LEX) / sizeof(GENERAL_LEX[0]); i++) {
      if (exact) {
        if (strcmp(s, GENERAL_LEX[i]) == 0)
          return 1;
      } else {
        if (strncmp(s, GENERAL_LEX[i], len) == 0)
          return 1;
      }
    }
  }
  return 0;
}
static int calldb_exists_or_base(const char *s, int len) {
  (void)len;
  if (!calldb_count || !calldb_exists || calldb_count() <= 0)
    return 0;
  if (calldb_exists(s))
    return 1;
  const char *slash = strchr(s, '/');
  if (!slash)
    return 0;
  int blen = (int)(slash - s);
  if (blen < 3 || blen >= 16)
    return 0;
  char base[16];
  memcpy(base, s, (size_t)blen);
  base[blen] = '\0';
  return calldb_exists(base);
}

typedef enum {
  CW_TOK_NONE = 0,
  CW_TOK_OTHER,
  CW_TOK_CQ_TEST,
  CW_TOK_DE,
  CW_TOK_CALL,
  CW_TOK_RST,
  CW_TOK_EXCH,
  CW_TOK_TU
} CwTokKind;

static CwTokKind classify_cw_tok(const char *w, int len) {
  if (len <= 0)
    return CW_TOK_NONE;
  if (strcmp(w, "DE") == 0)
    return CW_TOK_DE;
  if (strcmp(w, "CQ") == 0 || strcmp(w, "TEST") == 0 ||
      strcmp(w, "CONTEST") == 0 || strcmp(w, "QRZ") == 0 ||
      strcmp(w, "QRZ?") == 0)
    return CW_TOK_CQ_TEST;
  if (strcmp(w, "5NN") == 0 || strcmp(w, "599") == 0 || strcmp(w, "579") == 0 ||
      strcmp(w, "559") == 0 || strcmp(w, "ENN") == 0)
    return CW_TOK_RST;
  if (strcmp(w, "TU") == 0 || strcmp(w, "TNX") == 0 || strcmp(w, "73") == 0 ||
      strcmp(w, "R") == 0 || strcmp(w, "RR") == 0)
    return CW_TOK_TU;
  if (is_itu_callsign_shape(w, len))
    return CW_TOK_CALL;
  int all_digits = 1;
  for (int i = 0; i < len; i++) {
    if (w[i] < '0' || w[i] > '9') {
      all_digits = 0;
      break;
    }
  }
  return (all_digits && len <= 4) ? CW_TOK_EXCH : CW_TOK_OTHER;
}

static float contest_bigram_bonus(CwTokKind prev, CwTokKind cur) {
  int gen = (atomic_load(&g_ctc_beam_mode) == NN_BEAM_MODE_GENERAL);
  if (prev == CW_TOK_CQ_TEST && (cur == CW_TOK_CALL || cur == CW_TOK_DE))
    return gen ? 0.35f : 0.45f;
  if (prev == CW_TOK_DE && cur == CW_TOK_CALL)
    return 0.45f;
  if (prev == CW_TOK_CALL &&
      (cur == CW_TOK_CALL || cur == CW_TOK_RST || cur == CW_TOK_DE))
    return 0.40f;
  if (prev == CW_TOK_RST && (cur == CW_TOK_EXCH || cur == CW_TOK_OTHER))
    return gen ? 0.40f : 0.50f;
  if (prev == CW_TOK_TU &&
      (cur == CW_TOK_CALL || cur == CW_TOK_CQ_TEST || cur == CW_TOK_DE))
    return 0.35f;
  return 0.0f;
}

static int is_valid_portable_suffix(const char *suf, int slen, int partial) {
  if (slen <= 0)
    return partial ? 1 : 0;
  if (slen == 1) {
    char c = suf[0];
    if (c == 'P' || c == 'M' || (c >= '0' && c <= '9'))
      return 1;
    return partial && (c == 'Q' || c == 'A' || c == 'L');
  }
  if (partial) {
    return (strncmp("QRP", suf, (size_t)slen) == 0 ||
            strncmp("MM", suf, (size_t)slen) == 0 ||
            strncmp("AM", suf, (size_t)slen) == 0 ||
            strncmp("LH", suf, (size_t)slen) == 0 ||
            strncmp("KT", suf, (size_t)slen) == 0);
  }
  return (strcmp(suf, "QRP") == 0 || strcmp(suf, "MM") == 0 ||
          strcmp(suf, "AM") == 0 || strcmp(suf, "LH") == 0 ||
          strcmp(suf, "KT") == 0);
}

static int is_exchange_number(const char *w, int wlen) {
  if (wlen < 1 || wlen > 4)
    return 0;
  for (int i = 0; i < wlen; i++) {
    char c = w[i];
    if (!((c >= '0' && c <= '9') || c == 'N' || c == 'T' || c == 'O' ||
          c == 'A' || c == 'E'))
      return 0;
  }
  return 1;
}

static float ctc_prefix_lm_bonus(const char *s, int len) {
  if (len <= 0 || s[len - 1] == ' ')
    return 0.0f;
  int ws = len;
  while (ws > 0 && s[ws - 1] != ' ')
    ws--;
  const char *w = s + ws;
  int wlen = len - ws;
  if (wlen < 2)
    return 0.0f;
  if (is_cw_lex_prefix_or_exact(w, 0))
    return 0.35f;
  int use_scp = (atomic_load(&g_ctc_beam_mode) != NN_BEAM_MODE_GENERAL);
  const char *slash = memchr(w, '/', (size_t)wlen);
  if (slash) {
    int blen = (int)(slash - w);
    int slen = wlen - blen - 1;
    if (blen >= 3 && blen < 16 &&
        is_valid_portable_suffix(slash + 1, slen, 1)) {
      char base[16];
      memcpy(base, w, (size_t)blen);
      base[blen] = '\0';
      if (use_scp && calldb_count && calldb_exists && calldb_count() > 0 &&
          calldb_exists(base))
        return 0.45f;
      if (is_itu_callsign_shape(base, blen))
        return 0.25f;
    }
    return 0.0f;
  }
  if (use_scp && wlen >= 2 && calldb_count && calldb_has_prefix &&
      calldb_count() > 0 && calldb_has_prefix(w)) {
    int capped = (wlen > 6) ? 6 : wlen;
    return 0.15f + 0.06f * (float)capped;
  }
  if (wlen >= 3 && is_itu_callsign_shape(w, wlen))
    return 0.22f;
  return 0.0f;
}
static float ctc_word_bonus(const char *w, int wlen) {
  if (wlen < 2)
    return 0.0f;
  if (is_cw_lex_prefix_or_exact(w, 1))
    return 1.65f;
  int use_scp = (atomic_load(&g_ctc_beam_mode) != NN_BEAM_MODE_GENERAL);
  const char *slash = memchr(w, '/', (size_t)wlen);
  if (slash) {
    int blen = (int)(slash - w);
    int slen = wlen - blen - 1;
    if (blen >= 3 && blen < 16 &&
        is_valid_portable_suffix(slash + 1, slen, 0)) {
      char base[16];
      memcpy(base, w, (size_t)blen);
      base[blen] = '\0';
      if (use_scp && calldb_count && calldb_exists && calldb_count() > 0 &&
          calldb_exists(base))
        return 1.75f;
      if (is_itu_callsign_shape(base, blen))
        return 1.00f;
    }
    return 0.0f;
  }
  if (use_scp && wlen >= 4 && calldb_exists_or_base(w, wlen))
    return 1.70f;
  if (wlen >= 4 && is_itu_callsign_shape(w, wlen)) {
    char near_call[16];
    if (use_scp && calldb_count && calldb_suggest_1char && calldb_count() > 0 &&
        calldb_suggest_1char(w, near_call, sizeof(near_call)))
      return 0.75f;
    return 0.95f;
  }
  if (wlen <= 4 && is_exchange_number(w, wlen))
    return 0.55f;
  return 0.0f;
}

static float ctc_final_lm_bonus(const char *s, int len) {
  float total = 0.0f;
  CwTokKind prev_kind = CW_TOK_NONE;
  int i = 0;
  while (i < len) {
    while (i < len && s[i] == ' ')
      i++;
    int start = i;
    while (i < len && s[i] != ' ')
      i++;
    int wlen = i - start;
    if (wlen <= 0 || wlen >= 24)
      continue;
    char w[24];
    memcpy(w, s + start, (size_t)wlen);
    w[wlen] = '\0';
    total += ctc_word_bonus(w, wlen);
    CwTokKind cur_kind = classify_cw_tok(w, wlen);
    if (prev_kind != CW_TOK_NONE)
      total += contest_bigram_bonus(prev_kind, cur_kind);
    prev_kind = cur_kind;
  }
  return total;
}

#define CTC_BEAM_SEQ_CAP 64
#define CTC_BEAM_MAX_LEN 62u

typedef struct {
  char seq[CTC_BEAM_SEQ_CAP];
  int len;
  float pb;
  float pnb;
  float lm;
} CtcBeam;

static void ctc_beam_insert(CtcBeam *arr, int *cnt, int cap, const char *seq,
                            int len, float pb, float pnb, float lm) {
  for (int i = 0; i < *cnt; i++) {
    if (arr[i].len == len && memcmp(arr[i].seq, seq, (size_t)len) == 0) {
      arr[i].pb = log_add_f(arr[i].pb, pb);
      arr[i].pnb = log_add_f(arr[i].pnb, pnb);
      if (lm > arr[i].lm)
        arr[i].lm = lm;
      return;
    }
  }
  float tot = log_add_f(pb, pnb) + lm;
  if (*cnt < cap) {
    CtcBeam *b = &arr[(*cnt)++];
    memcpy(b->seq, seq, (size_t)len);
    b->seq[len] = '\0';
    b->len = len;
    b->pb = pb;
    b->pnb = pnb;
    b->lm = lm;
    return;
  }
  int worst = 0;
  float worst_tot = log_add_f(arr[0].pb, arr[0].pnb) + arr[0].lm;
  for (int i = 1; i < *cnt; i++) {
    float it = log_add_f(arr[i].pb, arr[i].pnb) + arr[i].lm;
    if (it < worst_tot) {
      worst_tot = it;
      worst = i;
    }
  }
  if (tot > worst_tot) {
    CtcBeam *b = &arr[worst];
    memcpy(b->seq, seq, (size_t)len);
    b->seq[len] = '\0';
    b->len = len;
    b->pb = pb;
    b->pnb = pnb;
    b->lm = lm;
  }
}

static float ctc_word_end_bonus(const char *seq, int len, int use_scp) {
  if (len < 2)
    return 0.0f;
  int ws = len;
  while (ws > 0 && seq[ws - 1] != ' ')
    ws--;
  int wlen = len - ws;
  if (wlen < 2 || wlen >= 16)
    return 0.0f;
  char wbuf[16];
  memcpy(wbuf, seq + ws, (size_t)wlen);
  wbuf[wlen] = '\0';
  if (is_cw_lex_prefix_or_exact(wbuf, 1) ||
      (use_scp && wlen >= 4 && calldb_exists_or_base(wbuf, wlen)))
    return 0.35f;
  if (wlen >= 3 && is_itu_callsign_shape(wbuf, wlen))
    return 0.25f;
  return 0.0f;
}
static void ctc10_ln_cpu(const float x[][CTC10_D], int T,
                         const float g[CTC10_D], const float b[CTC10_D],
                         float out[][CTC10_D]) {
  const float inv_d = 1.0f / (float)CTC10_D;
  for (int t = 0; t < T; t++) {
    float mu = 0.0f, var = 0.0f;
    for (int d = 0; d < CTC10_D; d++)
      mu += x[t][d];
    mu *= inv_d;
    for (int d = 0; d < CTC10_D; d++) {
      float df = x[t][d] - mu;
      var += df * df;
    }
    float iv = 1.0f / sqrtf(var * inv_d + 1e-5f);
    for (int d = 0; d < CTC10_D; d++)
      out[t][d] = (x[t][d] - mu) * iv * g[d] + b[d];
  }
}

static int ctc10_eval_cpu(const CtcNetV10 *m,
                          const float frames[CTC10_T_IN][CTC10_FEAT], int T_in,
                          float out_logp[CTC10_T][CTC10_CLASSES]) {
  static _Thread_local float s1[CTC10_T_IN][CTC10_C1], x[CTC10_T][CTC10_D],
      h[CTC10_T][CTC10_D], dw[CTC10_T][CTC10_D], q[CTC10_T][CTC10_D],
      k[CTC10_T][CTC10_D], v[CTC10_T][CTC10_D], av[CTC10_T][CTC10_D],
      att[CTC10_T];
  int T = (T_in > CTC10_T) ? CTC10_T : T_in;
  if (T < 1)
    T = 1;
  for (int t = 0; t < T_in; t++)
    for (int o = 0; o < CTC10_C1; o++) {
      float a = m->bs1[o];
      for (int kw = 0; kw < 5; kw++) {
        int si = t + kw - 2;
        if ((unsigned)si < (unsigned)T_in)
          for (int c = 0; c < CTC10_FEAT; c++)
            a += m->ws1[o][kw][c] * frames[si][c];
      }
      s1[t][o] = lrelu(a);
    }
  for (int t = 0; t < T; t++)
    for (int o = 0; o < CTC10_D; o++) {
      float a = m->bs2[o];
      for (int kw = 0; kw < 3; kw++) {
        int ti = t + kw - 1;
        if ((unsigned)ti < (unsigned)T_in)
          for (int c = 0; c < CTC10_C1; c++)
            a += m->ws2[o][kw][c] * s1[ti][c];
      }
      x[t][o] = lrelu(a);
    }
  const int dils[CTC10_BLOCKS] = CTC10_DILS_INIT;
  const float ascale = 1.0f / sqrtf((float)CTC10_DH);
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    const CtcBlockV10 *bk = &m->blk[b];
    int dil = dils[b];
    ctc10_ln_cpu(x, T, bk->ln1_g, bk->ln1_b, h);
    for (int t = 0; t < T; t++)
      for (int d = 0; d < CTC10_D; d++) {
        float a = bk->bdw[d];
        for (int kw = 0; kw < 5; kw++) {
          int ti = t + (kw - 2) * dil;
          if ((unsigned)ti < (unsigned)T)
            a += bk->wdw[d][kw] * h[ti][d];
        }
        dw[t][d] = lrelu(a);
      }
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float a = bk->bpw[o];
        for (int c = 0; c < CTC10_D; c++)
          a += bk->wpw[o][c] * dw[t][c];
        x[t][o] += lrelu(a);
      }
    ctc10_ln_cpu(x, T, bk->ln2_g, bk->ln2_b, h);
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float aq = bk->bq[o], ak = bk->bk[o], av0 = bk->bv[o];
        for (int c = 0; c < CTC10_D; c++) {
          aq += bk->wq[o][c] * h[t][c];
          ak += bk->wk[o][c] * h[t][c];
          av0 += bk->wv[o][c] * h[t][c];
        }
        q[t][o] = aq;
        k[t][o] = ak;
        v[t][o] = av0;
      }
    for (int hd = 0; hd < CTC10_HEADS; hd++) {
      int off = hd * CTC10_DH;
      for (int tq = 0; tq < T; tq++) {
        int tk0 = (tq - CTC10_REL_MAX > 0) ? (tq - CTC10_REL_MAX) : 0;
        int tk1 = (tq + CTC10_REL_MAX + 1 < T) ? (tq + CTC10_REL_MAX + 1) : T;
        float mx = -1e30f, se = 0.0f;
        for (int tk = tk0; tk < tk1; tk++) {
          float dp = 0.0f;
          for (int d = 0; d < CTC10_DH; d++)
            dp += q[tq][off + d] * k[tk][off + d];
          float sc = dp * ascale + bk->rel_bias[hd][tk - tq + CTC10_REL_MAX];
          att[tk] = sc;
          if (sc > mx)
            mx = sc;
        }
        for (int tk = tk0; tk < tk1; tk++) {
          att[tk] = expf(att[tk] - mx);
          se += att[tk];
        }
        float inv_se = 1.0f / (se + 1e-12f);
        for (int d = 0; d < CTC10_DH; d++) {
          float s = 0.0f;
          for (int tk = tk0; tk < tk1; tk++)
            s += (att[tk] * inv_se) * v[tk][off + d];
          av[tq][off + d] = s;
        }
      }
    }
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float ao = bk->bo[o];
        for (int c = 0; c < CTC10_D; c++)
          ao += bk->wo[o][c] * av[t][c];
        x[t][o] += ao;
      }
    ctc10_ln_cpu(x, T, bk->ln3_g, bk->ln3_b, h);
    for (int t = 0; t < T; t++) {
      float f1[CTC10_FFN];
      for (int f = 0; f < CTC10_FFN; f++) {
        float af = bk->bf1[f];
        for (int c = 0; c < CTC10_D; c++)
          af += bk->wf1[f][c] * h[t][c];
        f1[f] = lrelu(af);
      }
      for (int o = 0; o < CTC10_D; o++) {
        float af2 = bk->bf2[o];
        for (int f = 0; f < CTC10_FFN; f++)
          af2 += bk->wf2[o][f] * f1[f];
        x[t][o] += af2;
      }
    }
  }
  ctc10_ln_cpu(x, T, m->lnf_g, m->lnf_b, h);
  for (int t = 0; t < T; t++) {
    float logits[CTC10_CLASSES];
    for (int c = 0; c < CTC10_CLASSES; c++) {
      float a = m->bcls[c];
      for (int d = 0; d < CTC10_D; d++)
        a += m->wcls[c][d] * h[t][d];
      logits[c] = a;
    }
    softmax_logp(logits, CTC10_CLASSES, out_logp[t]);
  }
  return T;
}

static int ctc_prepare_frames(const NNMorseState *nn, double target_dot_ms,
                              float frames_out[CTC10_T_IN][CTC10_FEAT]) {
  int cap_stride = (nn->ctc_stride > 0) ? nn->ctc_stride : 1;
  int desired_stride =
      (target_dot_ms > 10.0)
          ? (int)llround(target_dot_ms / NN_CFG_CTC_STRIDE_DIVISOR)
          : cap_stride;
  if (desired_stride < 1)
    desired_stride = 1;
  if (desired_stride > NN_CFG_CTC_MAX_STRIDE)
    desired_stride = NN_CFG_CTC_MAX_STRIDE;
  int decimate = (desired_stride + cap_stride / 2) / cap_stride;
  int min_dec = (nn->ctc_len + CTC10_T_IN - 1) / CTC10_T_IN;
  if (decimate < min_dec)
    decimate = min_dec;
  if (decimate < 1)
    decimate = 1;
  int max_raw = CTC10_T_IN * decimate;
  int start_i = (nn->ctc_len > max_raw) ? (nn->ctc_len - max_raw) : 0;
  int T_in = 0;
  for (int i = start_i; i < nn->ctc_len && T_in < CTC10_T_IN; i += decimate) {
    int end_j = (i + decimate < nn->ctc_len) ? (i + decimate) : nn->ctc_len;
    int cnt = end_j - i;
    float inv_cnt = 1.0f / (float)cnt;
    float *dst = frames_out[T_in++];
    memset(dst, 0, sizeof(float) * CTC10_FEAT);
    for (int j = i; j < end_j; j++) {
      for (int c = 0; c < CTC10_FEAT; c++)
        dst[c] += nn->ctc_frames[j][c];
    }
    for (int c = 0; c < CTC10_FEAT; c++)
      dst[c] *= inv_cnt;
  }
  if (T_in > 0 && target_dot_ms > 10.0) {
    double hop_ms = ((double)HOP_SIZE * 1000.0) / (double)SAMPLE_RATE;
    float tpd = (float)(target_dot_ms / hop_ms);
    float f11 = clampf((logf(tpd) - 2.1f) * 0.8f, -1.2f, 1.5f);
    for (int t = 0; t < T_in; t++)
      frames_out[t][11] = f11;
  }
  if (T_in > 0 && T_in < CTC10_T_IN)
    memset(frames_out[T_in], 0,
           (size_t)(CTC10_T_IN - T_in) * sizeof(float) * CTC10_FEAT);
  return T_in;
}

static int ctc_beam_search_logp(const float all_logp[CTC10_T][CTC10_CLASSES],
                                int T, int use_scp, char *out_word,
                                size_t out_cap, float *out_conf) {
  const int blank = NN_CTC_BLANK_ID, BEAM_W = 16, TOP_K = 6;
  CtcBeam beams[16], next_beams[224];
  int n_beams = 1;
  memset(&beams[0], 0, sizeof(beams[0]));
  beams[0].pb = 0.0f;
  beams[0].pnb = -1e30f;
  for (int t = 0; t < T; t++) {
    const float *logp = all_logp[t];
    int top_c[6] = {-1, -1, -1, -1, -1, -1};
    for (int c = 0; c < blank; c++)
      for (int k = 0; k < TOP_K; k++)
        if (top_c[k] < 0 || logp[c] > logp[top_c[k]]) {
          for (int s = TOP_K - 1; s > k; s--)
            top_c[s] = top_c[s - 1];
          top_c[k] = c;
          break;
        }
    int n_next = 0;
    for (int bi = 0; bi < n_beams; bi++) {
      const CtcBeam *b = &beams[bi];
      float p_tot = log_add_f(b->pb, b->pnb);
      float prev_pfx_lm = ctc_prefix_lm_bonus(b->seq, b->len);
      ctc_beam_insert(next_beams, &n_next, 224, b->seq, b->len,
                      p_tot + logp[blank], -1e30f, b->lm);
      int space_handled = 0;
      for (int ki = 0; ki < TOP_K; ki++) {
        int c = top_c[ki];
        if (c < 0)
          continue;
        char ch = (logp[c] >= NN_CFG_CTC_MIN_CONF_LOGP) ? id_to_char(c) : '\0';
        if (ch == ' ')
          space_handled = 1;
        if (ch == ' ' && b->len > 0 && b->seq[b->len - 1] == ' ') {
          ctc_beam_insert(next_beams, &n_next, 224, b->seq, b->len, -1e30f,
                          p_tot + logp[c], b->lm);
          continue;
        }
        if (ch == '\0' || (ch == ' ' && b->len == 0))
          continue;
        if (b->len > 0 && b->seq[b->len - 1] == ch) {
          ctc_beam_insert(next_beams, &n_next, 224, b->seq, b->len, -1e30f,
                          b->pnb + logp[c], b->lm);
          if (b->pb > -1e20f && (unsigned)b->len < CTC_BEAM_MAX_LEN) {
            char nseq[CTC_BEAM_SEQ_CAP];
            size_t bl = (size_t)b->len;
            memcpy(nseq, b->seq, bl);
            nseq[bl] = ch;
            nseq[bl + 1] = '\0';
            float nlm =
                b->lm + (ctc_prefix_lm_bonus(nseq, (int)bl + 1) - prev_pfx_lm);
            ctc_beam_insert(next_beams, &n_next, 224, nseq, (int)bl + 1, -1e30f,
                            b->pb + logp[c], nlm);
          }
        } else if ((unsigned)b->len < CTC_BEAM_MAX_LEN) {
          float word_done_bonus =
              (ch == ' ') ? ctc_word_end_bonus(b->seq, b->len, use_scp) : 0.0f;
          char nseq[CTC_BEAM_SEQ_CAP];
          size_t bl = (size_t)b->len;
          memcpy(nseq, b->seq, bl);
          nseq[bl] = ch;
          nseq[bl + 1] = '\0';
          float nlm = b->lm +
                      (ctc_prefix_lm_bonus(nseq, (int)bl + 1) - prev_pfx_lm) +
                      word_done_bonus;
          ctc_beam_insert(next_beams, &n_next, 224, nseq, (int)bl + 1, -1e30f,
                          p_tot + logp[c], nlm);
        }
      }
      if (!space_handled && b->len > 0 && b->seq[b->len - 1] != ' ' &&
          logp[NN_CTC_SPACE_ID] >= -6.0f && (unsigned)b->len < CTC_BEAM_MAX_LEN) {
        char nseq[CTC_BEAM_SEQ_CAP];
        size_t bl = (size_t)b->len;
        memcpy(nseq, b->seq, bl);
        nseq[bl] = ' ';
        nseq[bl + 1] = '\0';
        float nlm =
            b->lm - prev_pfx_lm + ctc_word_end_bonus(b->seq, b->len, use_scp);
        ctc_beam_insert(next_beams, &n_next, 224, nseq, (int)bl + 1, -1e30f,
                        p_tot + logp[NN_CTC_SPACE_ID], nlm);
      }
    }
    for (int i = 0; i < n_next - 1; i++) {
      int best = i;
      float bs =
          log_add_f(next_beams[i].pb, next_beams[i].pnb) + next_beams[i].lm;
      for (int j = i + 1; j < n_next; j++) {
        float js =
            log_add_f(next_beams[j].pb, next_beams[j].pnb) + next_beams[j].lm;
        if (js > bs) {
          bs = js;
          best = j;
        }
      }
      if (best != i) {
        CtcBeam tmp = next_beams[i];

        next_beams[i] = next_beams[best];
        next_beams[best] = tmp;
      }
    }
    n_beams = (n_next < BEAM_W) ? n_next : BEAM_W;
    memcpy(beams, next_beams, (size_t)n_beams * sizeof(CtcBeam));
  }
  int best_i = -1;
  float best_score = -1e30f;
  for (int i = 0; i < n_beams; i++) {
    int tlen = beams[i].len;
    while (tlen > 0 && beams[i].seq[tlen - 1] == ' ')
      tlen--;
    if (tlen == 0)
      continue;
    char trimmed[CTC_BEAM_SEQ_CAP];
    memcpy(trimmed, beams[i].seq, (size_t)tlen);
    trimmed[tlen] = '\0';
    float sc = log_add_f(beams[i].pb, beams[i].pnb) +
               ctc_final_lm_bonus(trimmed, tlen);
    if (sc > best_score) {
      best_score = sc;
      best_i = i;
    }
  }
  if (best_i < 0)
    return 0;
  int flen = beams[best_i].len;
  while (flen > 0 && beams[best_i].seq[flen - 1] == ' ')
    flen--;
  beams[best_i].seq[flen] = '\0';
  snprintf(out_word, out_cap, "%s", beams[best_i].seq);
  int wlen = (int)strlen(out_word);
  if (out_conf && wlen > 0) {
    float c = expf(log_add_f(beams[best_i].pb, beams[best_i].pnb) /
                   (float)(wlen * 3));
    if (ctc_final_lm_bonus(out_word, wlen) <= 0.0f)
      c *= 0.82f;
    *out_conf = clampf(c, 0.0f, 1.0f);
  }
  return wlen;
}

static pthread_once_t g_ggml_once = PTHREAD_ONCE_INIT;
static void boot_ggml_once_fn(void) {
  nn_ggml_init();
  pthread_mutex_lock(&g_ctc_weights_lock);
  if (atomic_load(&g_ext_ctc_active))
    nn_ggml_upload_weights((const float *)&g_ext_ctc_net, (size_t)CTC10_N_PARAMS);
  else if (NN_CTC_HAVE_WEIGHTS)
    nn_ggml_upload_weights(NN_CTC_BLOB, (size_t)CTC10_N_PARAMS);
  pthread_mutex_unlock(&g_ctc_weights_lock);
}

int nn_morse_ctc_decode_scaled(const NNMorseState *nn, double target_dot_ms,
                               char *out_word, size_t out_cap,
                               float *out_conf) {
  if (out_word && out_cap > 0)
    out_word[0] = '\0';
  if (out_conf)
    *out_conf = 0.0f;
  if (!nn || !nn->enabled || !nn_morse_ctc_weights_loaded() || nn->ctc_len < 16 ||
      !out_word || out_cap < 2)
    return 0;
  static _Thread_local CtcNetV10 m_cache;
  static _Thread_local uint32_t m_gen = 0;
  uint32_t cur_gen = atomic_load(&g_ctc_weights_gen);
  if (m_gen != cur_gen) {
    copy_active_ctc_net(&m_cache);
    m_gen = cur_gen;
  }
  pthread_once(&g_ggml_once, boot_ggml_once_fn);
  static _Thread_local float frames_in[1][NN_GGML_T][NN_GGML_FEAT_DIM];
  static _Thread_local float all_logp[1][CTC10_T][NN_GGML_CLASSES];
  memset(frames_in, 0, sizeof(frames_in));
  int T_in = ctc_prepare_frames(nn, target_dot_ms, frames_in[0]);
  if (T_in < 16)
    return 0;
  int use_scp = (atomic_load(&g_ctc_beam_mode) != NN_BEAM_MODE_GENERAL);

  int T = T_in;
  if (!nn_ggml_available() ||
      !nn_ggml_ctc_eval_batch(1, &T_in, frames_in, all_logp)) {
    T = ctc10_eval_cpu(&m_cache, frames_in[0], T_in, all_logp[0]);
  }
  return ctc_beam_search_logp(all_logp[0], T, use_scp, out_word, out_cap,
                              out_conf);
}

int nn_morse_ctc_decode_dual(const NNMorseState *nn, double dot_a, double dot_b,
                             char *out_a, size_t cap_a, float *conf_a,
                             char *out_b, size_t cap_b, float *conf_b) {
  if (out_a && cap_a > 0)
    out_a[0] = '\0';
  if (out_b && cap_b > 0)
    out_b[0] = '\0';
  if (conf_a)
    *conf_a = 0.0f;
  if (conf_b)
    *conf_b = 0.0f;
  if (!nn || !nn->enabled || !nn_morse_ctc_weights_loaded() || nn->ctc_len < 16 ||
      !out_a || cap_a < 2)
    return 0;
  if (dot_b <= 20.0 || !out_b || cap_b < 2)
    return nn_morse_ctc_decode_scaled(nn, dot_a, out_a, cap_a, conf_a);

  static _Thread_local CtcNetV10 m_cache;
  static _Thread_local uint32_t m_gen = 0;
  uint32_t cur_gen = atomic_load(&g_ctc_weights_gen);
  if (m_gen != cur_gen) {
    copy_active_ctc_net(&m_cache);
    m_gen = cur_gen;
  }
  pthread_once(&g_ggml_once, boot_ggml_once_fn);
  static _Thread_local float f_batch[2][NN_GGML_T][NN_GGML_FEAT_DIM];
  static _Thread_local float lp_batch[2][CTC10_T][CTC10_CLASSES];
  memset(f_batch, 0, sizeof(f_batch));
  int Ta = ctc_prepare_frames(nn, dot_a, f_batch[0]);
  int Tb = ctc_prepare_frames(nn, dot_b, f_batch[1]);
  if (Ta < 16)
    return 0;
  int use_scp = (atomic_load(&g_ctc_beam_mode) != NN_BEAM_MODE_GENERAL);

  int ran_gpu = 0;
  if (nn_ggml_available())
    ran_gpu = nn_ggml_ctc_eval_batch(2, (int[2]){Ta, Tb}, f_batch, lp_batch);
  if (!ran_gpu) {
    ctc10_eval_cpu(&m_cache, f_batch[0], Ta, lp_batch[0]);
    if (Tb >= 16)
      ctc10_eval_cpu(&m_cache, f_batch[1], Tb, lp_batch[1]);
  }
  int la = ctc_beam_search_logp(lp_batch[0], Ta, use_scp, out_a, cap_a, conf_a);
  if (Tb >= 16)
    ctc_beam_search_logp(lp_batch[1], Tb, use_scp, out_b, cap_b, conf_b);
  return la;
}

int nn_morse_ctc_decode(const NNMorseState *nn, char *out_word, size_t out_cap,
                        float *out_conf) {
  return nn_morse_ctc_decode_scaled(nn, 0.0, out_word, out_cap, out_conf);
}

void nn_morse_bind_viterbi(const NNMorseState *nn) {
  g_bound_nn = (nn && nn->enabled && NN_HAS_WEIGHTS) ? nn : NULL;
}

int nn_morse_viterbi_active(void) { return g_bound_nn != NULL; }

double nn_morse_viterbi_mark_cost(int elem_idx, int is_dah) {
  if (!g_bound_nn || elem_idx < 0 || elem_idx >= NN_MAX_SLOTS ||
      !g_bound_nn->elem_valid[elem_idx])
    return 0.0;
  const float *lp = g_bound_nn->elem_mark_logp[elem_idx];
  float adv = lp[is_dah ? 1 : 0] - lp[is_dah ? 0 : 1];
  return (adv > 1.25f) ? (double)clampf(-0.16f * adv, -0.32f, 0.0f) : 0.0;
}

double nn_morse_viterbi_glitch_cost(int elem_idx) {
  if (!g_bound_nn || elem_idx < 0 || elem_idx >= NN_MAX_SLOTS ||
      !g_bound_nn->elem_valid[elem_idx])
    return 0.0;
  double pg = exp((double)g_bound_nn->elem_mark_logp[elem_idx][2]);
  return (pg > 0.55) ? (-0.95 * ((pg - 0.55) / 0.45)) : 0.0;
}

double nn_morse_viterbi_char_cost(int end_elem_idx, char ch) {
  if (!g_bound_nn || end_elem_idx < 0 || end_elem_idx >= NN_MAX_SLOTS)
    return 0.0;
  const char *pat = encode_symbol(ch);
  if (!pat || !pat[0])
    return 0.0;
  int len = (int)strlen(pat), start = end_elem_idx - len + 1;
  if (start < 0)
    return 0.0;
  float cost = 0.0f;
  for (int k = start + 1; k <= end_elem_idx; k++)
    if (g_bound_nn->gap_valid[k]) {
      const float *glp = g_bound_nn->elem_gap_logp[k];
      float non_intra = (glp[1] > glp[2]) ? glp[1] : glp[2];
      if (glp[0] > non_intra)
        cost += clampf(0.14f * (non_intra - glp[0]), -0.18f, 0.0f);
    }
  int cid = char_class_id(ch);
  if (cid >= 0 && g_bound_nn->char_valid[end_elem_idx]) {
    const float *clp = g_bound_nn->elem_logp[end_elem_idx];
    float p_char = expf(clp[cid]);
    if (p_char > 0.60f) {
      cost -= clampf(0.32f * ((p_char - 0.30f) / 0.70f), 0.0f, 0.32f);
    } else if (p_char < 0.04f) {
      float max_lp = clp[0];
      for (int c = 1; c < NN_CHAR_CLASSES; c++)
        if (clp[c] > max_lp)
          max_lp = clp[c];
      if (expf(max_lp) > 0.72f)
        cost += 0.12f;
    }
  }
  return (double)clampf(cost, -0.60f, 0.15f);
}

double nn_morse_viterbi_word_bonus(int elem_idx) {
  if (!g_bound_nn || elem_idx < 3 || elem_idx >= NN_MAX_SLOTS ||
      !g_bound_nn->gap_valid[elem_idx])
    return 0.0;
  const float *glp = g_bound_nn->elem_gap_logp[elem_idx];
  return (double)clampf(-0.28f * (glp[2] - glp[1]), -0.25f, 0.35f);
}
