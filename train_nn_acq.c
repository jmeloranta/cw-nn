#define _DEFAULT_SOURCE
#include "nn_acq.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  float label;
  float patch[NN_ACQ_FRAMES][NN_ACQ_BINS];
} AcqRec;

typedef struct {
  char magic[8];
  uint32_t version;
  uint32_t n_params;
  float val_acc;
  float f1_score;
  uint32_t reserved[2];
} AcqFileHeader;

typedef struct {
  float wc1[NN_ACQ_C1][3][3];
  float bc1[NN_ACQ_C1];
  float wc2[NN_ACQ_C2][NN_ACQ_C1][3][3];
  float bc2[NN_ACQ_C2];
  float wh[NN_ACQ_HID][NN_ACQ_C2 * 4];
  float bh[NN_ACQ_HID];
  float wo[NN_ACQ_HID];
  float bo;
} AcqNet;

#define ACQ_N_PARAMS ((int)(sizeof(AcqNet) / sizeof(float)))
#define T2 (NN_ACQ_FRAMES / 2)

typedef struct {
  float c1[NN_ACQ_FRAMES][NN_ACQ_BINS][NN_ACQ_C1];
  float p1[T2][NN_ACQ_BINS][NN_ACQ_C1];
  uint8_t p1_idx[T2][NN_ACQ_BINS][NN_ACQ_C1];
  float c2[T2][NN_ACQ_BINS][NN_ACQ_C2];
  int c2_max_pos[NN_ACQ_C2];
  int c2_cmax_t[NN_ACQ_C2];
  float pool[NN_ACQ_C2 * 4];
  float hid[NN_ACQ_HID];
  float prob;
} AcqCache;

static inline uint32_t rng_next(uint32_t *s) {
  uint32_t x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return (*s = x);
}
static inline float rand_n(uint32_t *s) {
  float u1 = (float)(rng_next(s) & 0xFFFFFFu) / 16777216.0f;
  float u2 = (float)(rng_next(s) & 0xFFFFFFu) / 16777216.0f;
  float u3 = (float)(rng_next(s) & 0xFFFFFFu) / 16777216.0f;
  return (u1 + u2 + u3 - 1.5f) * 2.0f;
}
static inline float lrelu(float x) { return (x > 0.0f) ? x : (0.05f * x); }
static inline float dlrelu(float y) { return (y > 0.0f) ? 1.0f : 0.05f; }

static void acq_fwd(const AcqNet *m,
                    const float patch[NN_ACQ_FRAMES][NN_ACQ_BINS],
                    AcqCache *ca) {
  for (int t = 0; t < NN_ACQ_FRAMES; t++)
    for (int f = 0; f < NN_ACQ_BINS; f++)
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
        ca->c1[t][f][o] = lrelu(a);
      }

  for (int t = 0; t < T2; t++)
    for (int f = 0; f < NN_ACQ_BINS; f++)
      for (int o = 0; o < NN_ACQ_C1; o++) {
        float v0 = ca->c1[2 * t][f][o], v1 = ca->c1[2 * t + 1][f][o];
        if (v1 > v0) {
          ca->p1[t][f][o] = v1;
          ca->p1_idx[t][f][o] = 1;
        } else {
          ca->p1[t][f][o] = v0;
          ca->p1_idx[t][f][o] = 0;
        }
      }

  const float inv_all = 1.0f / (float)(T2 * NN_ACQ_BINS);
  const float inv_t2 = 1.0f / (float)T2;
  for (int o = 0; o < NN_ACQ_C2; o++) {
    float g_avg = 0.0f, g_max = -1e9f, c_avg = 0.0f, c_max = -1e9f;
    int mpos = 0, cm_t = 0;
    for (int t = 0; t < T2; t++)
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
                a += m->wc2[o][c][kt][kf] * ca->p1[ti][fi][c];
          }
        }
        float v = lrelu(a);
        ca->c2[t][f][o] = v;
        g_avg += v;
        if (v > g_max) {
          g_max = v;
          mpos = t * NN_ACQ_BINS + f;
        }
        if (f == (NN_ACQ_BINS / 2)) {
          c_avg += v;
          if (v > c_max) {
            c_max = v;
            cm_t = t;
          }
        }
      }
    ca->c2_max_pos[o] = mpos;
    ca->c2_cmax_t[o] = cm_t;
    ca->pool[o] = g_avg * inv_all;
    ca->pool[NN_ACQ_C2 + o] = g_max;
    ca->pool[NN_ACQ_C2 * 2 + o] = c_avg * inv_t2;
    ca->pool[NN_ACQ_C2 * 3 + o] = c_max;
  }

  float z = m->bo;
  for (int h = 0; h < NN_ACQ_HID; h++) {
    float a = m->bh[h];
    for (int j = 0; j < NN_ACQ_C2 * 4; j++)
      a += m->wh[h][j] * ca->pool[j];
    ca->hid[h] = lrelu(a);
    z += m->wo[h] * ca->hid[h];
  }
  ca->prob =
      (z < -16.0f) ? 0.0f : ((z > 16.0f) ? 1.0f : (1.0f / (1.0f + expf(-z))));
}
static void acq_bwd(const AcqNet *m, AcqNet *g,
                    const float patch[NN_ACQ_FRAMES][NN_ACQ_BINS],
                    const AcqCache *ca, float dz) {
  float dpool[NN_ACQ_C2 * 4] = {0};
  g->bo += dz;
  for (int h = 0; h < NN_ACQ_HID; h++) {
    g->wo[h] += dz * ca->hid[h];
    float dh = dz * m->wo[h] * dlrelu(ca->hid[h]);
    g->bh[h] += dh;
    for (int j = 0; j < NN_ACQ_C2 * 4; j++) {
      g->wh[h][j] += dh * ca->pool[j];
      dpool[j] += dh * m->wh[h][j];
    }
  }

  float dc2[T2][NN_ACQ_BINS][NN_ACQ_C2] = {{{0}}};
  const float inv_all = 1.0f / (float)(T2 * NN_ACQ_BINS);
  const float inv_t2 = 1.0f / (float)T2;
  for (int o = 0; o < NN_ACQ_C2; o++) {
    for (int t = 0; t < T2; t++) {
      for (int f = 0; f < NN_ACQ_BINS; f++)
        dc2[t][f][o] += dpool[o] * inv_all;
      dc2[t][NN_ACQ_BINS / 2][o] += dpool[NN_ACQ_C2 * 2 + o] * inv_t2;
    }
    int mp = ca->c2_max_pos[o];
    dc2[mp / NN_ACQ_BINS][mp % NN_ACQ_BINS][o] += dpool[NN_ACQ_C2 + o];
    dc2[ca->c2_cmax_t[o]][NN_ACQ_BINS / 2][o] += dpool[NN_ACQ_C2 * 3 + o];
  }

  float dp1[T2][NN_ACQ_BINS][NN_ACQ_C1] = {{{0}}};
  for (int t = 0; t < T2; t++)
    for (int f = 0; f < NN_ACQ_BINS; f++)
      for (int o = 0; o < NN_ACQ_C2; o++) {
        float dh = dc2[t][f][o] * dlrelu(ca->c2[t][f][o]);
        g->bc2[o] += dh;
        for (int kt = 0; kt < 3; kt++) {
          int ti = t + kt - 1;
          if ((unsigned)ti >= (unsigned)T2)
            continue;
          for (int kf = 0; kf < 3; kf++) {
            int fi = f + kf - 1;
            if ((unsigned)fi < NN_ACQ_BINS)
              for (int c = 0; c < NN_ACQ_C1; c++) {
                g->wc2[o][c][kt][kf] += dh * ca->p1[ti][fi][c];
                dp1[ti][fi][c] += dh * m->wc2[o][c][kt][kf];
              }
          }
        }
      }

  for (int t = 0; t < T2; t++)
    for (int f = 0; f < NN_ACQ_BINS; f++)
      for (int o = 0; o < NN_ACQ_C1; o++) {
        int ti = 2 * t + ca->p1_idx[t][f][o];
        float dh = dp1[t][f][o] * dlrelu(ca->c1[ti][f][o]);
        g->bc1[o] += dh;
        for (int kt = 0; kt < 3; kt++) {
          int si = ti + kt - 1;
          if ((unsigned)si >= NN_ACQ_FRAMES)
            continue;
          for (int kf = 0; kf < 3; kf++) {
            int fi = f + kf - 1;
            if ((unsigned)fi < NN_ACQ_BINS)
              g->wc1[o][kt][kf] += dh * patch[si][fi];
          }
        }
      }
}

static void export_acq_header(const AcqNet *m, const char *path, int n_tot,
                              int epochs, double val_acc) {
  FILE *fp = fopen(path, "w");
  if (!fp)
    return;
  fprintf(fp,
          "// 2D TF Acquisition CNN trained on %d patches (%d epochs) | "
          "val_acc=%.2f%%\n"
          "#ifndef NN_ACQ_WEIGHTS_H\n#define NN_ACQ_WEIGHTS_H\n"
          "#define NN_ACQ_WEIGHTS_VERSION %d\n"
          "static const int NN_ACQ_HAS_WEIGHTS = 1;\n",
          n_tot, epochs, val_acc, NN_ACQ_VERSION);
  const float *p = (const float *)m;
  fprintf(fp, "static const float NN_ACQ_BLOB[%d] = {", ACQ_N_PARAMS);
  for (int i = 0; i < ACQ_N_PARAMS; i++)
    fprintf(fp, "%.8ef%s", p[i], (i + 1 < ACQ_N_PARAMS) ? "," : "");
  fprintf(fp, "};\n#endif\n");
  fclose(fp);
  printf("[TRAIN-ACQ] Exported %d params to %s\n", ACQ_N_PARAMS, path);
}

int main(int argc, char **argv) {
  const char *data_path = "nn_acq_data.bin";
  int epochs = 16, bs = 64, pos_arg = 0;
  const char *out_acq_path = "", *in_acq_path = "";
  float gate_thr = 0.90f;
  for (int a = 1; a < argc; a++) {
    if (strcmp(argv[a], "--out-acq") == 0 && a + 1 < argc)
      out_acq_path = argv[++a];
    else if (strcmp(argv[a], "--in-acq") == 0 && a + 1 < argc)
      in_acq_path = argv[++a];
    else if (strcmp(argv[a], "--dx") == 0)
      gate_thr = 0.74f;
    else if (argv[a][0] == '-') {
      fprintf(stderr, "Unknown option: %s\n", argv[a]);
      return 1;
    } else if (pos_arg == 0) {
      data_path = argv[a];
      pos_arg++;
    } else if (pos_arg == 1) {
      epochs = atoi(argv[a]);
      pos_arg++;
    }
  }
  if (epochs < 1) {
    fprintf(stderr, "[TRAIN-ACQ] Invalid epochs: %d\n", epochs);
    return 1;
  }
  FILE *fp = fopen(data_path, "rb");
  uint32_t hdr[3];
  if (!fp || fread(hdr, sizeof(uint32_t), 3, fp) != 3)
    return 1;
  if (hdr[1] != NN_ACQ_FRAMES || hdr[2] != NN_ACQ_BINS) {
    fclose(fp);
    return 1;
  }
  int n_tot = (int)hdr[0];
  AcqRec *recs = malloc((size_t)n_tot * sizeof(AcqRec));
  int *perm = malloc((size_t)n_tot * sizeof(int));
  if (!recs || !perm ||
      fread(recs, sizeof(AcqRec), (size_t)n_tot, fp) != (size_t)n_tot)
    return 1;
  fclose(fp);

  uint32_t rng = 0x13579BDFu;
  for (int i = 0; i < n_tot; i++)
    perm[i] = i;
  for (int i = n_tot - 1; i > 0; i--) {
    int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
    int t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }

  AcqNet net, best_net, grad;
  memset(&net, 0, sizeof(net));
  float *w = (float *)&net, *g = (float *)&grad;
  for (int i = 0; i < ACQ_N_PARAMS; i++)
    w[i] = rand_n(&rng) * 0.08f;
  memset(net.bc1, 0, sizeof(net.bc1));
  memset(net.bc2, 0, sizeof(net.bc2));
  memset(net.bh, 0, sizeof(net.bh));
  net.bo = 0.0f;
  if (in_acq_path[0]) {
    FILE *ifp = fopen(in_acq_path, "rb");
    AcqFileHeader ihdr;
    if (!ifp || fread(&ihdr, sizeof(ihdr), 1, ifp) != 1 ||
        memcmp(ihdr.magic, "CWSKACQ\0", 8) != 0 ||
        ihdr.version != NN_ACQ_VERSION ||
        ihdr.n_params != (uint32_t)ACQ_N_PARAMS ||
        fread(&net, sizeof(net), 1, ifp) != 1) {
      fprintf(stderr, "[TRAIN-ACQ] Failed to load valid checkpoint: %s\n", in_acq_path);
      if (ifp) fclose(ifp);
      return 1;
    }
    fclose(ifp);
    printf("[TRAIN-ACQ] Loaded checkpoint %s\n", in_acq_path);
  }
  best_net = net;

  float *m1 = calloc(ACQ_N_PARAMS, sizeof(float));
  float *m2 = calloc(ACQ_N_PARAMS, sizeof(float));
  int n_val = n_tot / 10, n_tr = n_tot - n_val, step = 0;
  double best_score = -1.0, best_acc = 0.0, best_vloss = 1e9;

  for (int ep = 1; ep <= epochs; ep++) {
    for (int i = n_tr - 1; i > 0; i--) {
      int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
      int t = perm[n_val + i];
      perm[n_val + i] = perm[n_val + j];
      perm[n_val + j] = t;
    }
    double tr_loss = 0.0;
    for (int s = 0; s + bs <= n_tr; s += bs) {
      memset(&grad, 0, sizeof(grad));
#pragma omp parallel reduction(+ : tr_loss)
      {
        AcqNet lg;
        AcqCache ca;
        memset(&lg, 0, sizeof(lg));
#pragma omp for schedule(static)
        for (int i = 0; i < bs; i++) {
          const AcqRec *r = &recs[perm[n_val + s + i]];
          acq_fwd(&net, r->patch, &ca);
          float y = r->label, p = ca.prob;
          tr_loss +=
              -(y * logf(p + 1e-7f) + (1.0f - y) * logf(1.0f - p + 1e-7f));
          acq_bwd(&net, &lg, r->patch, &ca, (p - y) / (float)bs);
        }
#pragma omp critical
        for (int p = 0; p < ACQ_N_PARAMS; p++)
          g[p] += ((float *)&lg)[p];
      }
      step++;
      float lr = 2.5e-3f * (1.0f - 0.85f * ((float)ep / (float)epochs));
      float bc1 = 1.0f - powf(0.9f, (float)step),
            bc2 = 1.0f - powf(0.999f, (float)step);
      for (int p = 0; p < ACQ_N_PARAMS; p++) {
        w[p] *= (1.0f - lr * 1e-4f);
        m1[p] = 0.9f * m1[p] + 0.1f * g[p];
        m2[p] = 0.999f * m2[p] + 0.001f * g[p] * g[p];
        w[p] -= lr * (m1[p] / bc1) / (sqrtf(m2[p] / bc2) + 1e-8f);
      }
    }
    int ok = 0, tp90 = 0, fp90 = 0, fn90 = 0;
    double vloss = 0.0;
    for (int i = 0; i < n_val; i++) {
      AcqCache ca;
      const AcqRec *r = &recs[perm[i]];
      acq_fwd(&net, r->patch, &ca);
      float y = r->label, p = ca.prob;
      vloss += -(y * logf(p + 1e-7f) + (1.0f - y) * logf(1.0f - p + 1e-7f));
      int is_p = (y >= 0.5f);
      if ((p >= 0.5f) == is_p) ok++;
      if (p >= gate_thr) {
        if (is_p) tp90++; else fp90++;
      } else if (is_p) fn90++;
    }
    vloss /= n_val;
    double vacc = 100.0 * ok / n_val;
    double prec90 = (tp90 + fp90 > 0) ? (100.0 * tp90 / (tp90 + fp90)) : 0.0;
    double rec90 = (tp90 + fn90 > 0) ? (100.0 * tp90 / (tp90 + fn90)) : 0.0;
    double f1_90 = (prec90 + rec90 > 0.0) ? (2.0 * prec90 * rec90 / (prec90 + rec90)) : 0.0;
    if (f1_90 > best_score + 1e-6 || (fabs(f1_90 - best_score) <= 1e-6 && vloss < best_vloss)) {
      best_score = f1_90;
      best_acc = vacc;
      best_vloss = vloss;
      best_net = net;
    }
    printf("Epoch %2d/%d | loss=%.4f | val_acc@0.5=%.2f%% | P@%.2f=%.2f%% R@%.2f=%.2f%% F1@%.2f=%.2f%%\n",
           ep, epochs, tr_loss / n_tr, vacc, gate_thr, prec90, gate_thr, rec90, gate_thr, f1_90);
  }
  if (out_acq_path[0]) {
    FILE *bfp = fopen(out_acq_path, "wb");
    if (bfp) {
      AcqFileHeader bhdr;
      memset(&bhdr, 0, sizeof(bhdr));
      memcpy(bhdr.magic, "CWSKACQ\0", 8);
      bhdr.version = NN_ACQ_VERSION;
      bhdr.n_params = (uint32_t)ACQ_N_PARAMS;
      bhdr.val_acc = (float)best_acc;
      bhdr.f1_score = (float)best_score;
      fwrite(&bhdr, sizeof(bhdr), 1, bfp);
      fwrite(&best_net, sizeof(best_net), 1, bfp);
      fclose(bfp);
      printf("[TRAIN-ACQ] Exported %d params to %s (val_acc=%.2f%% F1=%.2f%%)\n",
             ACQ_N_PARAMS, out_acq_path, best_acc, best_score);
    }
  } else {
    export_acq_header(&best_net, "nn_acq_weights.h", n_tot, epochs, best_acc);
  }
  free(m1);
  free(m2);
  free(perm);
  free(recs);
  return 0;
}
