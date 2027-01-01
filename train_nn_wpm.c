#define _DEFAULT_SOURCE
#include "nn_wpm.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D1 (NN_WPM_C1 * 3 * NN_WPM_FEAT)
#define D2 (NN_WPM_C2 * 3 * NN_WPM_C1)
#define DH (NN_WPM_HID * NN_WPM_C2 * 2)
#define DO (2 * NN_WPM_HID)
#define N_P (D1 + NN_WPM_C1 + D2 + NN_WPM_C2 + DH + NN_WPM_HID + DO + 2)

typedef struct {
  float log_dot, dah_ratio, x[NN_WPM_WIN][NN_WPM_FEAT];
} WpmRec;
typedef struct {
  float w1[NN_WPM_C1][3][NN_WPM_FEAT], b1[NN_WPM_C1],
      w2[NN_WPM_C2][3][NN_WPM_C1], b2[NN_WPM_C2], wh[NN_WPM_HID][NN_WPM_C2 * 2],
      bh[NN_WPM_HID], wo[2][NN_WPM_HID], bo[2];
} Net;
_Static_assert(sizeof(Net) == N_P * sizeof(float), "Net layout");

static inline uint32_t rng_next(uint32_t *s) {
  uint32_t x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return (*s = x);
}
static inline float rand_u(uint32_t *s) {
  return (float)(rng_next(s) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
static inline float lrelu(float x) { return x > 0.0f ? x : 0.05f * x; }
static inline float dlrelu(float y) { return y > 0.0f ? 1.0f : 0.05f; }
static inline float huber_g(float err, float d, float *loss) {
  float ae = fabsf(err);
  *loss += (ae <= d) ? (0.5f * err * err) : (d * (ae - 0.5f * d));
  return (ae <= d) ? err : ((err > 0.0f) ? d : -d);
}

static float fwd_bwd(const Net *m, Net *g, const WpmRec *r, float inv_bs,
                     float *err_wpm) {
  float c1[NN_WPM_WIN][NN_WPM_C1], c2[NN_WPM_WIN][NN_WPM_C2],
      pool[NN_WPM_C2 * 2] = {0}, hid[NN_WPM_HID], out[2], vcnt = 0.0f;
  int mx_t[NN_WPM_C2] = {0};
  for (int t = 0; t < NN_WPM_WIN; t++) {
    vcnt += r->x[t][2];
    for (int o = 0; o < NN_WPM_C1; o++) {
      float a = m->b1[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WPM_WIN)
          for (int c = 0; c < NN_WPM_FEAT; c++)
            a += m->w1[o][k][c] * r->x[ti][c];
      }
      c1[t][o] = lrelu(a);
    }
  }
  for (int o = 0; o < NN_WPM_C2; o++)
    pool[NN_WPM_C2 + o] = -1e9f;
  for (int t = 0; t < NN_WPM_WIN; t++)
    for (int o = 0; o < NN_WPM_C2; o++) {
      float a = m->b2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WPM_WIN)
          for (int c = 0; c < NN_WPM_C1; c++)
            a += m->w2[o][k][c] * c1[ti][c];
      }
      c2[t][o] = lrelu(a);
      if (r->x[t][2] > 0.5f) {
        pool[o] += c2[t][o];
        if (c2[t][o] > pool[NN_WPM_C2 + o]) {
          pool[NN_WPM_C2 + o] = c2[t][o];
          mx_t[o] = t;
        }
      }
    }
  float inv_v = (vcnt > 0.5f) ? (1.0f / vcnt) : (1.0f / NN_WPM_WIN);
  for (int o = 0; o < NN_WPM_C2; o++)
    pool[o] *= inv_v;
  for (int h = 0; h < NN_WPM_HID; h++) {
    float a = m->bh[h];
    for (int j = 0; j < NN_WPM_C2 * 2; j++)
      a += m->wh[h][j] * pool[j];
    hid[h] = lrelu(a);
  }
  for (int y = 0; y < 2; y++) {
    float a = m->bo[y];
    for (int h = 0; h < NN_WPM_HID; h++)
      a += m->wo[y][h] * hid[h];
    out[y] = a;
  }
  if (err_wpm)
    *err_wpm = fabsf(1200.0f / expf(out[0]) - 1200.0f / expf(r->log_dot));
  if (!g)
    return 0.0f;
  float loss = 0.0f, dhid[NN_WPM_HID] = {0}, dpool[NN_WPM_C2 * 2] = {0},
        dc2[NN_WPM_WIN][NN_WPM_C2] = {{0}}, dc1[NN_WPM_WIN][NN_WPM_C1] = {{0}};
  float dy[2] = {huber_g(out[0] - r->log_dot, 0.08f, &loss) * inv_bs,
                 0.25f * huber_g(out[1] - r->dah_ratio, 0.15f, &loss) * inv_bs};
  for (int y = 0; y < 2; y++) {
    g->bo[y] += dy[y];
    for (int h = 0; h < NN_WPM_HID; h++) {
      g->wo[y][h] += dy[y] * hid[h];
      dhid[h] += dy[y] * m->wo[y][h];
    }
  }
  for (int h = 0; h < NN_WPM_HID; h++) {
    float dh = dhid[h] * dlrelu(hid[h]);
    g->bh[h] += dh;
    for (int j = 0; j < NN_WPM_C2 * 2; j++) {
      g->wh[h][j] += dh * pool[j];
      dpool[j] += dh * m->wh[h][j];
    }
  }
  for (int o = 0; o < NN_WPM_C2; o++) {
    for (int t = 0; t < NN_WPM_WIN; t++)
      if (r->x[t][2] > 0.5f)
        dc2[t][o] += dpool[o] * inv_v;
    dc2[mx_t[o]][o] += dpool[NN_WPM_C2 + o];
  }
  for (int t = 0; t < NN_WPM_WIN; t++)
    for (int o = 0; o < NN_WPM_C2; o++) {
      float dh = dc2[t][o] * dlrelu(c2[t][o]);
      g->b2[o] += dh;
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WPM_WIN)
          for (int c = 0; c < NN_WPM_C1; c++) {
            g->w2[o][k][c] += dh * c1[ti][c];
            dc1[ti][c] += dh * m->w2[o][k][c];
          }
      }
    }
  for (int t = 0; t < NN_WPM_WIN; t++)
    for (int o = 0; o < NN_WPM_C1; o++) {
      float dh = dc1[t][o] * dlrelu(c1[t][o]);
      g->b1[o] += dh;
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WPM_WIN)
          for (int c = 0; c < NN_WPM_FEAT; c++)
            g->w1[o][k][c] += dh * r->x[ti][c];
      }
    }
  return loss;
}

static void export_arr(FILE *fp, const char *decl, const float *a, int n) {
  fprintf(fp, "%s = {", decl);
  for (int i = 0; i < n; i++)
    fprintf(fp, "%.8ef%s", a[i], i + 1 < n ? "," : "");
  fprintf(fp, "};\n");
}

int main(int argc, char **argv) {
  FILE *fp = fopen(argc > 1 ? argv[1] : "nn_wpm_data.bin", "rb");
  int epochs = (argc > 2) ? atoi(argv[2]) : 25, bs = 128;
  uint32_t hdr[3], rng = 0x42424242u;
  if (!fp || fread(hdr, sizeof(uint32_t), 3, fp) != 3 ||
      hdr[1] != NN_WPM_WIN || hdr[2] != NN_WPM_FEAT)
    return 1;
  int n_tot = (int)hdr[0], n_val = n_tot / 10, n_tr = n_tot - n_val;
  WpmRec *recs = malloc((size_t)n_tot * sizeof(WpmRec));
  int *perm = malloc((size_t)n_tot * sizeof(int));
  if (!recs || !perm ||
      fread(recs, sizeof(WpmRec), (size_t)n_tot, fp) != (size_t)n_tot)
    return 1;
  fclose(fp);
  for (int i = 0; i < n_tot; i++)
    perm[i] = i;
  for (int i = n_tot - 1; i > 0; i--) {
    int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
    int t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }
  Net net = {0}, best = {0}, grad;
  for (int i = 0; i < N_P; i++)
    ((float *)&net)[i] = (rand_u(&rng) - 0.5f) * 0.25f;
  net.bo[0] = 4.1f;
  net.bo[1] = 3.0f;
  float *w = (float *)&net, *g = (float *)&grad, *m1 = calloc(N_P, 4),
        *m2 = calloc(N_P, 4), best_mae = 1e9f;
  int steps = epochs * (n_tr / bs);
  for (int ep = 1, st = 0; ep <= epochs; ep++) {
    for (int i = n_tr - 1; i > 0; i--) {
      int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
      int t = perm[n_val + i];
      perm[n_val + i] = perm[n_val + j];
      perm[n_val + j] = t;
    }
    for (int s = 0; s + bs <= n_tr; s += bs, st++) {
      memset(&grad, 0, sizeof(grad));
#pragma omp parallel
      {
        Net lg = {0};
#pragma omp for schedule(static)
        for (int i = 0; i < bs; i++)
          fwd_bwd(&net, &lg, &recs[perm[n_val + s + i]], 1.0f / bs, NULL);
#pragma omp critical
        for (int p = 0; p < N_P; p++)
          g[p] += ((float *)&lg)[p];
      }
      float lr = 1e-4f + 0.5f * (3e-3f - 1e-4f) *
                             (1.0f + cosf((float)M_PI * (float)(st + 1) /
                                          (float)(steps > 1 ? steps : 1))),
            bc1 = 1.0f - powf(0.9f, st + 1.0f),
            bc2 = 1.0f - powf(0.999f, st + 1.0f);
      for (int p = 0; p < N_P; p++) {
        w[p] *= (1.0f - lr * 1e-4f);
        m1[p] = 0.9f * m1[p] + 0.1f * g[p];
        m2[p] = 0.999f * m2[p] + 0.001f * g[p] * g[p];
        w[p] -= lr * (m1[p] / bc1) / (sqrtf(m2[p] / bc2) + 1e-8f);
      }
    }
    double mae = 0.0, mae_short = 0.0, mae_long = 0.0;
    int n_short = 0, n_long = 0;
    for (int i = 0; i < n_val; i++) {
      float ew = 0.0f;
      fwd_bwd(&net, NULL, &recs[perm[i]], 1.0f, &ew);
      mae += ew;
      int vlen = 0;
      for (int t = 0; t < NN_WPM_WIN; t++)
        if (recs[perm[i]].x[t][2] > 0.5f)
          vlen++;
      if (vlen <= 5) {
        mae_short += ew;
        n_short++;
      } else {
        mae_long += ew;
        n_long++;
      }
    }
    mae /= n_val;
    if ((float)mae < best_mae) {
      best_mae = (float)mae;
      best = net;
    }
    printf("Epoch %2d/%d | val_wpm_mae = %.2f WPM (len4-5=%.2f, len6+=%.2f)\n",
           ep, epochs, mae, n_short ? (mae_short / n_short) : 0.0,
           n_long ? (mae_long / n_long) : 0.0);
  }
  fp = fopen("nn_wpm_weights.h", "w");
  if (!fp) {
    fprintf(stderr, "[TRAIN-WPM] Failed to open nn_wpm_weights.h for writing\n");
    return 1;
  }
  fprintf(fp,
          "// Trained on %d samples (%d epochs) | val_wpm_mae=%.2f WPM\n"
          "#ifndef NN_WPM_WEIGHTS_H\n#define NN_WPM_WEIGHTS_H\n"
          "#define NN_WPM_WEIGHTS_VERSION 1\nstatic "
          "const int NN_WPM_HAS_WEIGHTS = 1;\n",
          n_tot, epochs, best_mae);
  export_arr(fp, "static const float WPM_W1[NN_WPM_C1][3][NN_WPM_FEAT]",
             (float *)best.w1, D1);
  export_arr(fp, "static const float WPM_B1[NN_WPM_C1]", best.b1, NN_WPM_C1);
  export_arr(fp, "static const float WPM_W2[NN_WPM_C2][3][NN_WPM_C1]",
             (float *)best.w2, D2);
  export_arr(fp, "static const float WPM_B2[NN_WPM_C2]", best.b2, NN_WPM_C2);
  export_arr(fp, "static const float WPM_WH[NN_WPM_HID][NN_WPM_C2 * 2]",
             (float *)best.wh, DH);
  export_arr(fp, "static const float WPM_BH[NN_WPM_HID]", best.bh, NN_WPM_HID);
  export_arr(fp, "static const float WPM_WO[2][NN_WPM_HID]", (float *)best.wo,
             DO);
  export_arr(fp, "static const float WPM_BO[2]", best.bo, 2);
  fprintf(fp, "#endif\n");
  fclose(fp);
  free(m1);
  free(m2);
  free(perm);
  free(recs);
  return 0;
}
