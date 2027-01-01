#include "nn_wpm.h"
#include <math.h>
#include <string.h>

#if __has_include("nn_wpm_weights.h")
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-braces"
#include "nn_wpm_weights.h"
#pragma GCC diagnostic pop
#if !defined(NN_WPM_WEIGHTS_VERSION) || NN_WPM_WEIGHTS_VERSION != 1
#warning "nn_wpm_weights.h is out of date — disabling WPM NN (run 'make train-wpm')"
#define NN_WPM_DISABLE_STALE 1
#endif
#else
#define NN_WPM_DISABLE_STALE 1
#endif

#ifdef NN_WPM_DISABLE_STALE
#undef NN_WPM_HAS_WEIGHTS
static const int NN_WPM_HAS_WEIGHTS = 0;
static const float WPM_W1[NN_WPM_C1][3][NN_WPM_FEAT] = {{{0}}};
static const float WPM_B1[NN_WPM_C1] = {0};
static const float WPM_W2[NN_WPM_C2][3][NN_WPM_C1] = {{{0}}};
static const float WPM_B2[NN_WPM_C2] = {0};
static const float WPM_WH[NN_WPM_HID][NN_WPM_C2 * 2] = {{0}};
static const float WPM_BH[NN_WPM_HID] = {0};
static const float WPM_WO[2][NN_WPM_HID] = {{0}};
static const float WPM_BO[2] = {0};
#endif

static inline float clampf(float x, float lo, float hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}
static inline float lrelu(float x) { return (x > 0.0f) ? x : (0.05f * x); }

int nn_wpm_weights_loaded(void) { return NN_WPM_HAS_WEIGHTS; }

void nn_wpm_build_input(const double *durs, const double *gaps, int count,
                        float out_x[NN_WPM_WIN][NN_WPM_FEAT]) {
  memset(out_x, 0, sizeof(float) * NN_WPM_WIN * NN_WPM_FEAT);
  if (!durs || count <= 0)
    return;
  int start = (count > NN_WPM_WIN) ? (count - NN_WPM_WIN) : 0;
  int n = count - start;
  int pad = NN_WPM_WIN - n;
  for (int i = 0; i < n; i++) {
    int src = start + i, dst = pad + i;
    float d = clampf((float)durs[src], 15.0f, 450.0f);
    out_x[dst][0] = logf(d) - 4.1f;
    if (src > 0 && gaps) {
      float g = clampf((float)gaps[src], 15.0f, 600.0f);
      out_x[dst][1] = logf(g) - 4.1f;
    }
    out_x[dst][2] = 1.0f;
  }
}

int nn_wpm_estimate(const double *durs, const double *gaps, int count,
                    double *out_dot_ms, double *out_dah_ms) {
  if (!NN_WPM_HAS_WEIGHTS || !durs || count < 4)
    return 0;
  float x[NN_WPM_WIN][NN_WPM_FEAT], c1[NN_WPM_WIN][NN_WPM_C1],
      c2[NN_WPM_WIN][NN_WPM_C2], pool[NN_WPM_C2 * 2], hid[NN_WPM_HID];
  nn_wpm_build_input(durs, gaps, count, x);

  for (int t = 0; t < NN_WPM_WIN; t++)
    for (int o = 0; o < NN_WPM_C1; o++) {
      float a = WPM_B1[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WPM_WIN)
          for (int c = 0; c < NN_WPM_FEAT; c++)
            a += WPM_W1[o][k][c] * x[ti][c];
      }
      c1[t][o] = lrelu(a);
    }

  float vcnt = 0.0f;
  for (int t = 0; t < NN_WPM_WIN; t++) {
    vcnt += x[t][2];
    for (int o = 0; o < NN_WPM_C2; o++) {
      float a = WPM_B2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WPM_WIN)
          for (int c = 0; c < NN_WPM_C1; c++)
            a += WPM_W2[o][k][c] * c1[ti][c];
      }
      c2[t][o] = lrelu(a);
    }
  }
  float inv_v = (vcnt > 0.5f) ? (1.0f / vcnt) : (1.0f / NN_WPM_WIN);
  for (int o = 0; o < NN_WPM_C2; o++) {
    float avg = 0.0f, mx = -1e9f;
    for (int t = 0; t < NN_WPM_WIN; t++)
      if (x[t][2] > 0.5f) {
        avg += c2[t][o];
        if (c2[t][o] > mx)
          mx = c2[t][o];
      }
    pool[o] = avg * inv_v;
    pool[NN_WPM_C2 + o] = (mx > -1e8f) ? mx : 0.0f;
  }

  for (int h = 0; h < NN_WPM_HID; h++) {
    float a = WPM_BH[h];
    for (int j = 0; j < NN_WPM_C2 * 2; j++)
      a += WPM_WH[h][j] * pool[j];
    hid[h] = lrelu(a);
  }
  float out[2];
  for (int y = 0; y < 2; y++) {
    float a = WPM_BO[y];
    for (int h = 0; h < NN_WPM_HID; h++)
      a += WPM_WO[y][h] * hid[h];
    out[y] = a;
  }
  double dot = (double)clampf(expf(out[0]), 20.0f, 150.0f);
  double ratio = (double)clampf(out[1], 2.25f, 3.85f);
  if (out_dot_ms)
    *out_dot_ms = dot;
  if (out_dah_ms)
    *out_dah_ms = dot * ratio;
  return 1;
}
