#include "nn_acq.h"
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#if __has_include("nn_acq_weights.h")
#include "nn_acq_weights.h"
#if !defined(NN_ACQ_WEIGHTS_VERSION) || NN_ACQ_WEIGHTS_VERSION != NN_ACQ_VERSION
#warning                                                                       \
    "nn_acq_weights.h out of date — disabling Acq NN (run 'make train-acq')"
#define NN_ACQ_DISABLE_STALE 1
#endif
#else
#define NN_ACQ_DISABLE_STALE 1
#endif

#ifdef NN_ACQ_DISABLE_STALE
static const int NN_ACQ_HAS_WEIGHTS = 0;
static const float NN_ACQ_BLOB[1] = {0.0f};
#endif

typedef struct {
  float wc1[NN_ACQ_C1][3][3];
  float bc1[NN_ACQ_C1];
  float wc2[NN_ACQ_C2][NN_ACQ_C1][3][3];
  float bc2[NN_ACQ_C2];
  float wh[NN_ACQ_HID][NN_ACQ_C2 * 4];
  float bh[NN_ACQ_HID];
  float wo[NN_ACQ_HID];
  float bo;
} NNAcqView;

#ifndef NN_ACQ_DISABLE_STALE
_Static_assert(sizeof(NN_ACQ_BLOB) == sizeof(NNAcqView),
               "NN_ACQ_BLOB size mismatch with NNAcqView");
#endif

typedef struct {
  char magic[8];
  uint32_t version;
  uint32_t n_params;
  float val_acc;
  float f1_score;
  uint32_t reserved[2];
} AcqFileHeader;

static NNAcqView g_ext_acq;
static atomic_int g_has_ext_acq = 0;
static atomic_uint g_acq_gen = 1;
static char g_ext_acq_path[512] = "built-in";

static inline float lrelu(float x) { return (x > 0.0f) ? x : (0.05f * x); }

int nn_acq_weights_loaded(void) {
  return atomic_load_explicit(&g_has_ext_acq, memory_order_acquire) ||
         NN_ACQ_HAS_WEIGHTS;
}

const char *nn_acq_active_path(void) { return g_ext_acq_path; }

void nn_acq_reset_weights(void) {
  if (atomic_exchange_explicit(&g_has_ext_acq, 0, memory_order_acq_rel) != 0) {
    atomic_fetch_add_explicit(&g_acq_gen, 1, memory_order_acq_rel);
  }
  snprintf(g_ext_acq_path, sizeof(g_ext_acq_path), "built-in");
}

int nn_acq_load_weights(const char *path) {
  if (!path || !path[0])
    return 0;
  FILE *fp = fopen(path, "rb");
  if (!fp)
    return 0;
  AcqFileHeader hdr;
  const uint32_t expected_params = (uint32_t)(sizeof(NNAcqView) / sizeof(float));
  if (fread(&hdr, sizeof(hdr), 1, fp) != 1 ||
      memcmp(hdr.magic, "CWSKACQ\0", 8) != 0 || hdr.version != NN_ACQ_VERSION ||
      hdr.n_params != expected_params) {
    fclose(fp);
    return 0;
  }
  NNAcqView tmp;
  if (fread(&tmp, sizeof(tmp), 1, fp) != 1) {
    fclose(fp);
    return 0;
  }
  fclose(fp);
  atomic_store_explicit(&g_has_ext_acq, 0, memory_order_release);
  memcpy(&g_ext_acq, &tmp, sizeof(tmp));
  snprintf(g_ext_acq_path, sizeof(g_ext_acq_path), "%s", path);
  atomic_store_explicit(&g_has_ext_acq, 1, memory_order_release);
  atomic_fetch_add_explicit(&g_acq_gen, 1, memory_order_acq_rel);
  return 1;
}

float nn_acq_eval_patch(const float patch[NN_ACQ_FRAMES][NN_ACQ_BINS]) {
  if (!patch)
    return 0.0f;
  int has_ext = atomic_load_explicit(&g_has_ext_acq, memory_order_acquire);
  if (!has_ext && !NN_ACQ_HAS_WEIGHTS)
    return 0.0f;

  static _Thread_local NNAcqView m_cache;
  static _Thread_local unsigned int m_cached_gen = 0;
  unsigned int cur_gen = atomic_load_explicit(&g_acq_gen, memory_order_acquire);
  if (m_cached_gen != cur_gen) {
    if (has_ext)
      memcpy(&m_cache, &g_ext_acq, sizeof(m_cache));
    else if (NN_ACQ_HAS_WEIGHTS)
      memcpy(&m_cache, NN_ACQ_BLOB, sizeof(m_cache));
    m_cached_gen = cur_gen;
  }
  const NNAcqView *m = &m_cache;

  float c1[NN_ACQ_FRAMES][NN_ACQ_BINS][NN_ACQ_C1];
  for (int t = 0; t < NN_ACQ_FRAMES; t++) {
    for (int f = 0; f < NN_ACQ_BINS; f++) {
      for (int o = 0; o < NN_ACQ_C1; o++) {
        float a = m->bc1[o];
        for (int kt = 0; kt < 3; kt++) {
          int ti = t + kt - 1;
          if ((unsigned)ti >= NN_ACQ_FRAMES)
            continue;
          for (int kf = 0; kf < 3; kf++) {
            int fi = f + kf - 1;
            if ((unsigned)fi < NN_ACQ_BINS)
              a += m->wc1[o][kt][kf] * patch[ti][fi];
          }
        }
        c1[t][f][o] = lrelu(a);
      }
    }
  }

  float p1[NN_ACQ_FRAMES / 2][NN_ACQ_BINS][NN_ACQ_C1];
  for (int t = 0; t < NN_ACQ_FRAMES / 2; t++) {
    for (int f = 0; f < NN_ACQ_BINS; f++) {
      for (int o = 0; o < NN_ACQ_C1; o++) {
        float v0 = c1[2 * t][f][o], v1 = c1[2 * t + 1][f][o];
        p1[t][f][o] = (v0 > v1) ? v0 : v1;
      }
    }
  }

  float pool[NN_ACQ_C2 * 4];
  const int T2 = NN_ACQ_FRAMES / 2;
  const float inv_all = 1.0f / (float)(T2 * NN_ACQ_BINS);
  const float inv_t2 = 1.0f / (float)T2;

  for (int o = 0; o < NN_ACQ_C2; o++) {
    float g_avg = 0.0f, g_max = -1e9f;
    float c_avg = 0.0f, c_max = -1e9f;
    for (int t = 0; t < T2; t++) {
      for (int f = 0; f < NN_ACQ_BINS; f++) {
        float a = m->bc2[o];
        for (int kt = 0; kt < 3; kt++) {
          int ti = t + kt - 1;
          if ((unsigned)ti >= (unsigned)T2)
            continue;
          for (int kf = 0; kf < 3; kf++) {
            int fi = f + kf - 1;
            if ((unsigned)fi < NN_ACQ_BINS)
              for (int c = 0; c < NN_ACQ_C1; c++)
                a += m->wc2[o][c][kt][kf] * p1[ti][fi][c];
          }
        }
        float v = lrelu(a);
        g_avg += v;
        if (v > g_max)
          g_max = v;
        if (f == (NN_ACQ_BINS / 2)) {
          c_avg += v;
          if (v > c_max)
            c_max = v;
        }
      }
    }
    pool[o] = g_avg * inv_all;
    pool[NN_ACQ_C2 + o] = g_max;
    pool[NN_ACQ_C2 * 2 + o] = c_avg * inv_t2;
    pool[NN_ACQ_C2 * 3 + o] = c_max;
  }

  float z = m->bo;
  for (int h = 0; h < NN_ACQ_HID; h++) {
    float a = m->bh[h];
    for (int j = 0; j < NN_ACQ_C2 * 4; j++)
      a += m->wh[h][j] * pool[j];
    z += m->wo[h] * lrelu(a);
  }
  if (z < -16.0f)
    return 0.0f;
  if (z > 16.0f)
    return 1.0f;
  return 1.0f / (1.0f + expf(-z));
}
