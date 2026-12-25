#define _DEFAULT_SOURCE
#include "nn_morse.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CTC_MAX_FRAMES 256
#define CTC_T CTC_MAX_FRAMES
#define CTC_MAX_LABEL 24
#define CTC_C1 64
#define CTC_C2 96
#define CTC_GRU_H 128
#define CTC_CLASSES NN_CTC_CLASSES
#define CTC_BLANK NN_CTC_BLANK_ID

typedef struct {
  int32_t n_frames;
  int32_t label_len;
  int32_t labels[CTC_MAX_LABEL];
  float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM];
} CtcRec;

typedef struct {
  float wc1[CTC_C1][5][NN_CTC_FEAT_DIM], bc1[CTC_C1];
  float wc2[CTC_C2][3][CTC_C1], bc2[CTC_C2];
  float wfz[CTC_GRU_H][CTC_C2], ufz[CTC_GRU_H][CTC_GRU_H], bfz[CTC_GRU_H];
  float wfr[CTC_GRU_H][CTC_C2], ufr[CTC_GRU_H][CTC_GRU_H], bfr[CTC_GRU_H];
  float wfn[CTC_GRU_H][CTC_C2], ufn[CTC_GRU_H][CTC_GRU_H], bfn[CTC_GRU_H];
  float wbz[CTC_GRU_H][CTC_C2], ubz[CTC_GRU_H][CTC_GRU_H], bbz[CTC_GRU_H];
  float wbr[CTC_GRU_H][CTC_C2], ubr[CTC_GRU_H][CTC_GRU_H], bbr[CTC_GRU_H];
  float wbn[CTC_GRU_H][CTC_C2], ubn[CTC_GRU_H][CTC_GRU_H], bbn[CTC_GRU_H];
  float wo[CTC_CLASSES][CTC_GRU_H * 2], bo[CTC_CLASSES];
} CtcNet;

#define CTC_N_PARAMS ((int)(sizeof(CtcNet) / sizeof(float)))

#if __has_include("nn_ctc_weights.h")
#include "nn_ctc_weights.h"
#if defined(NN_CTC_WEIGHTS_VERSION) && NN_CTC_WEIGHTS_VERSION == 9
_Static_assert(sizeof(NN_CTC_BLOB) == sizeof(CtcNet),
               "NN_CTC_BLOB size mismatch with CtcNet");
#define TRAIN_HAS_EXISTING_CTC 1
#else
#define TRAIN_HAS_EXISTING_CTC 0
static const float NN_CTC_BLOB[1] = {0.0f};
#endif
#else
#define TRAIN_HAS_EXISTING_CTC 0
static const float NN_CTC_BLOB[1] = {0.0f};
#endif

typedef struct {
  float c1[CTC_T][CTC_C1];
  float c2[CTC_T][CTC_C2];
  float hf[CTC_T][CTC_GRU_H], zf[CTC_T][CTC_GRU_H], rf[CTC_T][CTC_GRU_H],
      nf[CTC_T][CTC_GRU_H], uhf[CTC_T][CTC_GRU_H];
  float hb[CTC_T][CTC_GRU_H], zb[CTC_T][CTC_GRU_H], rb[CTC_T][CTC_GRU_H],
      nb[CTC_T][CTC_GRU_H], uhb[CTC_T][CTC_GRU_H];
  float logp[CTC_T][CTC_CLASSES];
} CtcCache;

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

static inline float lrelu(float x) { return x > 0.0f ? x : 0.05f * x; }
static inline float dlrelu(float y) { return y > 0.0f ? 1.0f : 0.05f; }

static inline float sigf(float x) {
  if (x < -16.0f)
    return 0.0f;
  if (x > 16.0f)
    return 1.0f;
  return 1.0f / (1.0f + expf(-x));
}

static inline float logaddexpf(float a, float b) {
  if (a <= -1e20f)
    return b;
  if (b <= -1e20f)
    return a;
  return (a > b) ? (a + log1pf(expf(b - a))) : (b + log1pf(expf(a - b)));
}

static void init_ctc_net(CtcNet *m, uint32_t *rng) {
  memset(m, 0, sizeof(*m));
  float *p = (float *)m;
  for (int i = 0; i < CTC_N_PARAMS; i++)
    p[i] = rand_n(rng) * 0.055f;
  memset(m->bc1, 0, sizeof(m->bc1));
  memset(m->bc2, 0, sizeof(m->bc2));
  memset(m->bfr, 0, sizeof(m->bfr));
  memset(m->bfn, 0, sizeof(m->bfn));
  memset(m->bbr, 0, sizeof(m->bbr));
  memset(m->bbn, 0, sizeof(m->bbn));
  memset(m->bo, 0, sizeof(m->bo));
  for (int h = 0; h < CTC_GRU_H; h++) {
    m->bfz[h] = 1.5f;
    m->bbz[h] = 1.5f;
  }
}
static int ctc_fwd(const CtcNet *m,
                   const float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM],
                   int n_frames, CtcCache *ca) {
  int T = n_frames;
  if (T < 1)
    T = 1;
  if (T > CTC_T)
    T = CTC_T;
  for (int t = 0; t < T; t++) {
    for (int o = 0; o < CTC_C1; o++) {
      float a = m->bc1[o];
      for (int k = 0; k < 5; k++) {
        int si = t + k - 2;
        if ((unsigned)si < (unsigned)T)
          for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
            a += m->wc1[o][k][c] * frames[si][c];
      }
      ca->c1[t][o] = lrelu(a);
    }
  }
  for (int t = 0; t < T; t++) {
    for (int o = 0; o < CTC_C2; o++) {
      float a = m->bc2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 3;
        if ((unsigned)ti < (unsigned)T)
          for (int c = 0; c < CTC_C1; c++)
            a += m->wc2[o][k][c] * ca->c1[ti][c];
      }
      ca->c2[t][o] = lrelu(a);
    }
  }
  for (int t = 0; t < T; t++) {
    const float *hp = (t > 0) ? ca->hf[t - 1] : NULL;
    for (int h = 0; h < CTC_GRU_H; h++) {
      float az = m->bfz[h], ar = m->bfr[h], an = m->bfn[h], uh = 0.0f;
      for (int c = 0; c < CTC_C2; c++) {
        az += m->wfz[h][c] * ca->c2[t][c];
        ar += m->wfr[h][c] * ca->c2[t][c];
        an += m->wfn[h][c] * ca->c2[t][c];
      }
      if (hp) {
        for (int j = 0; j < CTC_GRU_H; j++) {
          az += m->ufz[h][j] * hp[j];
          ar += m->ufr[h][j] * hp[j];
          uh += m->ufn[h][j] * hp[j];
        }
      }
      float z = sigf(az), r = sigf(ar);
      float n = tanhf(an + r * uh);
      ca->zf[t][h] = z;
      ca->rf[t][h] = r;
      ca->nf[t][h] = n;
      ca->uhf[t][h] = uh;
      ca->hf[t][h] = (1.0f - z) * n + (hp ? z * hp[h] : 0.0f);
    }
  }
  for (int t = T - 1; t >= 0; t--) {
    const float *hp = (t + 1 < T) ? ca->hb[t + 1] : NULL;
    for (int h = 0; h < CTC_GRU_H; h++) {
      float az = m->bbz[h], ar = m->bbr[h], an = m->bbn[h], uh = 0.0f;
      for (int c = 0; c < CTC_C2; c++) {
        az += m->wbz[h][c] * ca->c2[t][c];
        ar += m->wbr[h][c] * ca->c2[t][c];
        an += m->wbn[h][c] * ca->c2[t][c];
      }
      if (hp) {
        for (int j = 0; j < CTC_GRU_H; j++) {
          az += m->ubz[h][j] * hp[j];
          ar += m->ubr[h][j] * hp[j];
          uh += m->ubn[h][j] * hp[j];
        }
      }
      float z = sigf(az), r = sigf(ar);
      float n = tanhf(an + r * uh);
      ca->zb[t][h] = z;
      ca->rb[t][h] = r;
      ca->nb[t][h] = n;
      ca->uhb[t][h] = uh;
      ca->hb[t][h] = (1.0f - z) * n + (hp ? z * hp[h] : 0.0f);
    }
  }
  for (int t = 0; t < T; t++) {
    float mx = -1e30f, se = 0.0f;
    for (int c = 0; c < CTC_CLASSES; c++) {
      float a = m->bo[c];
      for (int h = 0; h < CTC_GRU_H; h++)
        a +=
            m->wo[c][h] * ca->hf[t][h] + m->wo[c][CTC_GRU_H + h] * ca->hb[t][h];
      ca->logp[t][c] = a;
      if (a > mx)
        mx = a;
    }
    for (int c = 0; c < CTC_CLASSES; c++)
      se += expf(ca->logp[t][c] - mx);
    float lz = mx + logf(se + 1e-12f);
    for (int c = 0; c < CTC_CLASSES; c++)
      ca->logp[t][c] -= lz;
  }
  return T;
}
static float ctc_loss_and_grad(const CtcCache *ca, int T, const int *lbl, int L,
                               float dlogits[CTC_T][CTC_CLASSES]) {
  int S = 2 * L + 1;
  if (S > T)
    return 0.0f;
  int ext[2 * CTC_MAX_LABEL + 1];
  for (int i = 0; i < S; i++)
    ext[i] = (i % 2 == 0) ? CTC_BLANK : lbl[i / 2];
  float alpha[CTC_T][2 * CTC_MAX_LABEL + 1];
  float beta[CTC_T][2 * CTC_MAX_LABEL + 1];
  for (int t = 0; t < T; t++)
    for (int s = 0; s < S; s++)
      alpha[t][s] = beta[t][s] = -1e30f;
  alpha[0][0] = ca->logp[0][ext[0]];
  if (S > 1)
    alpha[0][1] = ca->logp[0][ext[1]];
  for (int t = 1; t < T; t++) {
    for (int s = 0; s < S; s++) {
      float v = alpha[t - 1][s];
      if (s > 0)
        v = logaddexpf(v, alpha[t - 1][s - 1]);
      if (s > 1 && ext[s] != CTC_BLANK && ext[s] != ext[s - 2])
        v = logaddexpf(v, alpha[t - 1][s - 2]);
      alpha[t][s] = v + ca->logp[t][ext[s]];
    }
  }
  float log_prob = alpha[T - 1][S - 1];
  if (S > 1)
    log_prob = logaddexpf(log_prob, alpha[T - 1][S - 2]);
  if (log_prob <= -1e20f)
    return 0.0f;
  beta[T - 1][S - 1] = 0.0f;
  if (S > 1)
    beta[T - 1][S - 2] = 0.0f;
  for (int t = T - 2; t >= 0; t--) {
    for (int s = 0; s < S; s++) {
      float v = beta[t + 1][s] + ca->logp[t + 1][ext[s]];
      if (s + 1 < S)
        v = logaddexpf(v, beta[t + 1][s + 1] + ca->logp[t + 1][ext[s + 1]]);
      if (s + 2 < S && ext[s + 2] != CTC_BLANK && ext[s + 2] != ext[s])
        v = logaddexpf(v, beta[t + 1][s + 2] + ca->logp[t + 1][ext[s + 2]]);
      beta[t][s] = v;
    }
  }
  for (int t = 0; t < T; t++) {
    float post_c[CTC_CLASSES] = {0};
    for (int s = 0; s < S; s++) {
      float lp = alpha[t][s] + beta[t][s] - log_prob;
      if (lp > -40.0f)
        post_c[ext[s]] += expf(lp);
    }
    for (int c = 0; c < CTC_CLASSES; c++)
      dlogits[t][c] = expf(ca->logp[t][c]) - post_c[c];
  }
  return -log_prob;
}

static void ctc_bwd(const CtcNet *m, CtcNet *g,
                    const float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM],
                    int n_frames, int T, const CtcCache *ca,
                    const float dlogits[CTC_T][CTC_CLASSES], float scale) {
  (void)n_frames;
  float dhf[CTC_T][CTC_GRU_H] = {{0}}, dhb[CTC_T][CTC_GRU_H] = {{0}};
  for (int t = 0; t < T; t++) {
    for (int c = 0; c < CTC_CLASSES; c++) {
      float dl = dlogits[t][c] * scale;
      g->bo[c] += dl;
      for (int h = 0; h < CTC_GRU_H; h++) {
        g->wo[c][h] += dl * ca->hf[t][h];
        g->wo[c][CTC_GRU_H + h] += dl * ca->hb[t][h];
        dhf[t][h] += dl * m->wo[c][h];
        dhb[t][h] += dl * m->wo[c][CTC_GRU_H + h];
      }
    }
  }
  float dc2[CTC_T][CTC_C2] = {{0}};
  float dh_next[CTC_GRU_H] = {0};
  for (int t = T - 1; t >= 0; t--) {
    const float *hp = (t > 0) ? ca->hf[t - 1] : NULL;
    float dh_prev[CTC_GRU_H] = {0};
    for (int h = 0; h < CTC_GRU_H; h++) {
      float dh = dhf[t][h] + dh_next[h];
      float z = ca->zf[t][h], r = ca->rf[t][h], n = ca->nf[t][h];
      float dn = dh * (1.0f - z) * (1.0f - n * n);
      float dz = dh * ((hp ? hp[h] : 0.0f) - n) * z * (1.0f - z);
      float dr = dn * ca->uhf[t][h] * r * (1.0f - r);
      g->bfz[h] += dz;
      g->bfr[h] += dr;
      g->bfn[h] += dn;
      for (int c = 0; c < CTC_C2; c++) {
        g->wfz[h][c] += dz * ca->c2[t][c];
        g->wfr[h][c] += dr * ca->c2[t][c];
        g->wfn[h][c] += dn * ca->c2[t][c];
        dc2[t][c] += dz * m->wfz[h][c] + dr * m->wfr[h][c] + dn * m->wfn[h][c];
      }
      if (hp) {
        dh_prev[h] += dh * z;
        for (int j = 0; j < CTC_GRU_H; j++) {
          g->ufz[h][j] += dz * hp[j];
          g->ufr[h][j] += dr * hp[j];
          g->ufn[h][j] += (dn * r) * hp[j];
          dh_prev[j] +=
              dz * m->ufz[h][j] + dr * m->ufr[h][j] + (dn * r) * m->ufn[h][j];
        }
      }
    }
    memcpy(dh_next, dh_prev, sizeof(dh_next));
  }
  memset(dh_next, 0, sizeof(dh_next));
  for (int t = 0; t < T; t++) {
    const float *hp = (t + 1 < T) ? ca->hb[t + 1] : NULL;
    float dh_prev[CTC_GRU_H] = {0};
    for (int h = 0; h < CTC_GRU_H; h++) {
      float dh = dhb[t][h] + dh_next[h];
      float z = ca->zb[t][h], r = ca->rb[t][h], n = ca->nb[t][h];
      float dn = dh * (1.0f - z) * (1.0f - n * n);
      float dz = dh * ((hp ? hp[h] : 0.0f) - n) * z * (1.0f - z);
      float dr = dn * ca->uhb[t][h] * r * (1.0f - r);
      g->bbz[h] += dz;
      g->bbr[h] += dr;
      g->bbn[h] += dn;
      for (int c = 0; c < CTC_C2; c++) {
        g->wbz[h][c] += dz * ca->c2[t][c];
        g->wbr[h][c] += dr * ca->c2[t][c];
        g->wbn[h][c] += dn * ca->c2[t][c];
        dc2[t][c] += dz * m->wbz[h][c] + dr * m->wbr[h][c] + dn * m->wbn[h][c];
      }
      if (hp) {
        dh_prev[h] += dh * z;
        for (int j = 0; j < CTC_GRU_H; j++) {
          g->ubz[h][j] += dz * hp[j];
          g->ubr[h][j] += dr * hp[j];
          g->ubn[h][j] += (dn * r) * hp[j];
          dh_prev[j] +=
              dz * m->ubz[h][j] + dr * m->ubr[h][j] + (dn * r) * m->ubn[h][j];
        }
      }
    }
    memcpy(dh_next, dh_prev, sizeof(dh_next));
  }
  float dc1[CTC_T][CTC_C1] = {{0}};
  for (int t = 0; t < T; t++) {
    for (int o = 0; o < CTC_C2; o++) {
      float dh = dc2[t][o] * dlrelu(ca->c2[t][o]);
      g->bc2[o] += dh;
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 3;
        if ((unsigned)ti < (unsigned)T)
          for (int c = 0; c < CTC_C1; c++) {
            g->wc2[o][k][c] += dh * ca->c1[ti][c];
            dc1[ti][c] += dh * m->wc2[o][k][c];
          }
      }
    }
  }
  for (int t = 0; t < T; t++) {
    for (int o = 0; o < CTC_C1; o++) {
      float dh = dc1[t][o] * dlrelu(ca->c1[t][o]);
      g->bc1[o] += dh;
      for (int k = 0; k < 5; k++) {
        int si = t + k - 2;
        if ((unsigned)si < (unsigned)T)
          for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
            g->wc1[o][k][c] += dh * frames[si][c];
      }
    }
  }
}

static int greedy_decode(const CtcCache *ca, int T, int out[CTC_MAX_LABEL]) {
  int len = 0, prev = CTC_BLANK;
  for (int t = 0; t < T; t++) {
    int bc = 0;
    for (int c = 1; c < CTC_CLASSES; c++)
      if (ca->logp[t][c] > ca->logp[t][bc])
        bc = c;
    if (bc != CTC_BLANK && bc != prev && len < CTC_MAX_LABEL)
      out[len++] = bc;
    prev = bc;
  }
  return len;
}

static void export_ctc_header(const CtcNet *m, const char *path, int n_tot,
                              int epochs, double phrase_acc) {
  FILE *fp = fopen(path, "w");
  if (!fp)
    return;
  fprintf(
      fp,
      "// CTC CRNN trained on %d phrases (%d epochs) | val phrase_acc=%.2f%%\n"
      "#ifndef NN_CTC_WEIGHTS_H\n#define NN_CTC_WEIGHTS_H\n"
      "#define NN_CTC_WEIGHTS_VERSION 9\n"
      "#define NN_CTC_MAX_FRAMES %d\n#define NN_CTC_T %d\n"
      "#define NN_CTC_C1 %d\n#define NN_CTC_C2 %d\n"
      "#define NN_CTC_GRU_H %d\n#define NN_CTC_CLASSES %d\n"
      "#pragma GCC diagnostic push\n"
      "#pragma GCC diagnostic ignored \"-Wmissing-braces\"\n\n"
      "static const int NN_CTC_HAS_WEIGHTS = 1;\n",
      n_tot, epochs, phrase_acc, CTC_MAX_FRAMES, CTC_T, CTC_C1, CTC_C2,
      CTC_GRU_H, CTC_CLASSES);
  const float *p = (const float *)m;
  fprintf(fp, "static const float NN_CTC_BLOB[%d] = {", CTC_N_PARAMS);
  for (int i = 0; i < CTC_N_PARAMS; i++)
    fprintf(fp, "%.6ff%s", p[i], (i + 1 < CTC_N_PARAMS) ? "," : "");
  fprintf(fp, "};\n\n#pragma GCC diagnostic pop\n#endif\n");
  fclose(fp);
  printf("[TRAIN-CTC] Exported %d params to %s\n", CTC_N_PARAMS, path);
}

static int edit_distance(const int *a, int la, const int *b, int lb) {
  int dp[CTC_MAX_LABEL + 1];
  for (int j = 0; j <= lb; j++)
    dp[j] = j;
  for (int i = 1; i <= la; i++) {
    int prev = dp[0];
    dp[0] = i;
    for (int j = 1; j <= lb; j++) {
      int tmp = dp[j];
      int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      int del = dp[j] + 1;
      int ins = dp[j - 1] + 1;
      int sub = prev + cost;
      int m = (del < ins) ? del : ins;
      dp[j] = (sub < m) ? sub : m;
      prev = tmp;
    }
  }
  return dp[lb];
}

static int is_pileup_rec(const CtcRec *r) {
  int nf = (r->n_frames > CTC_MAX_FRAMES) ? CTC_MAX_FRAMES : r->n_frames;
  int qrm_frames = 0;
  for (int t = 0; t < nf; t++) {
    if (r->frames[t][13] > 0.5f)
      qrm_frames++;
  }
  return (qrm_frames > nf / 4);
}

static int cmp_int_asc(const void *a, const void *b) {
  int ia = *(const int *)a;
  int ib = *(const int *)b;
  return (ia > ib) - (ia < ib);
}

#define CHUNK_RECS 32768

typedef struct {
  FILE *fp_a;
  int n_a;
  FILE *fp_b;
  int n_b;
  int n_b_virtual;
} CtcDataset;

static int open_ctc_bin(const char *path, FILE **out_fp) {
  FILE *fp = fopen(path, "rb");
  uint32_t hdr[3];
  if (!fp || fread(hdr, sizeof(uint32_t), 3, fp) != 3) {
    if (fp)
      fclose(fp);
    return -1;
  }
  if (hdr[1] != CTC_MAX_FRAMES || hdr[2] != NN_CTC_FEAT_DIM) {
    fprintf(stderr, "[TRAIN-CTC] Header mismatch in %s: (%u, %u)\n", path,
            hdr[1], hdr[2]);
    fclose(fp);
    return -1;
  }
  *out_fp = fp;
  return (int)hdr[0];
}

static void load_record_subset(const CtcDataset *ds, const int *indices,
                               int count, CtcRec *buf) {
  int *sorted = malloc((size_t)count * sizeof(int));
  if (sorted) {
    memcpy(sorted, indices, (size_t)count * sizeof(int));
    qsort(sorted, (size_t)count, sizeof(int), cmp_int_asc);
  }
  const int *src = sorted ? sorted : indices;
  for (int i = 0; i < count; i++) {
    int vidx = src[i];
    FILE *fp = ds->fp_a;
    int ridx = vidx;
    if (vidx >= ds->n_a && ds->fp_b && ds->n_b > 0) {
      fp = ds->fp_b;
      ridx = (vidx - ds->n_a) % ds->n_b;
    }
    int64_t off = (int64_t)sizeof(uint32_t) * 3 +
                  (int64_t)ridx * (int64_t)sizeof(CtcRec);
    if (fseek(fp, (long)off, SEEK_SET) != 0 ||
        fread(&buf[i], sizeof(CtcRec), 1, fp) != 1) {
      memset(&buf[i], 0, sizeof(CtcRec));
    }
  }
  free(sorted);
}

int main(int argc, char **argv) {
  const char *data_path = "nn_ctc_data.bin", *mix_path = NULL;
  int epochs = 28, bs = NN_CFG_CTC_BATCH_SIZE, max_recs = 0, finetune = 0;
  int mix_pct = 15, pos_arg = 0;
  for (int a = 1; a < argc; a++) {
    if (strcmp(argv[a], "--finetune") == 0) {
      finetune = 1;
    } else if (strcmp(argv[a], "--mix") == 0 && a + 1 < argc) {
      mix_path = argv[++a];
    } else if (strcmp(argv[a], "--mix-pct") == 0 && a + 1 < argc) {
      mix_pct = atoi(argv[++a]);
      if (mix_pct < 1)
        mix_pct = 1;
      if (mix_pct > 50)
        mix_pct = 50;
    } else if (pos_arg == 0) {
      data_path = argv[a];
      pos_arg++;
    } else if (pos_arg == 1) {
      epochs = atoi(argv[a]);
      pos_arg++;
    } else if (pos_arg == 2) {
      max_recs = atoi(argv[a]);
      pos_arg++;
    }
  }
  CtcDataset ds = {0};
  ds.n_a = open_ctc_bin(data_path, &ds.fp_a);
  if (ds.n_a <= 0)
    return 1;
  if (max_recs > 0 && max_recs < ds.n_a)
    ds.n_a = max_recs;
  if (mix_path) {
    ds.n_b = open_ctc_bin(mix_path, &ds.fp_b);
    if (ds.n_b <= 0) {
      fclose(ds.fp_a);
      return 1;
    }
    ds.n_b_virtual = (int)((int64_t)ds.n_a * mix_pct / (100 - mix_pct));
    if (ds.n_b_virtual < ds.n_b)
      ds.n_b_virtual = ds.n_b;
  }

  int n_val = ds.n_a / 10;
  if (n_val > CHUNK_RECS)
    n_val = CHUNK_RECS;
  int n_tr_a = ds.n_a - n_val;
  int n_tot = ds.n_a + ds.n_b_virtual;
  int n_tr = n_tr_a + ds.n_b_virtual;
  int *perm = malloc((size_t)n_tot * sizeof(int));
  CtcRec *chunk_buf = malloc((size_t)CHUNK_RECS * sizeof(CtcRec));
  if (!perm || !chunk_buf)
    return 1;

  uint32_t rng = 0x20261212u;
  for (int i = 0; i < ds.n_a; i++)
    perm[i] = i;
  for (int i = ds.n_a - 1; i > 0; i--) {
    int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
    int t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }
  for (int i = 0; i < ds.n_b_virtual; i++)
    perm[ds.n_a + i] = ds.n_a + i;

  int use_ft = (finetune && TRAIN_HAS_EXISTING_CTC);
  if (finetune && !TRAIN_HAS_EXISTING_CTC)
    printf("[TRAIN-CTC] Warning: --finetune requested but no v9 weights "
           "found; training from scratch\n");
  printf("[TRAIN-CTC] %s on %d sequences (%d base + %d mix from %d real | max "
         "%d epochs, patience=%d)\n",
         use_ft ? "Fine-tuning" : "Training", n_tot, ds.n_a, ds.n_b_virtual,
         ds.n_b, epochs, NN_CFG_CTC_STOP_PATIENCE);

  int steps = epochs * (n_tr / bs);
  int warmup_steps = (n_tr / bs > 1)
                         ? (use_ft ? ((n_tr / bs) / 2) : ((n_tr / bs) * 3 / 2))
                         : 1;
  if (warmup_steps < 1)
    warmup_steps = 1;
  int step = 0;
  CtcNet *net = calloc(1, sizeof(CtcNet));
  CtcNet *best_net = calloc(1, sizeof(CtcNet));
  CtcNet *grad = calloc(1, sizeof(CtcNet));
  float *m1 = calloc(CTC_N_PARAMS, sizeof(float));
  float *m2 = calloc(CTC_N_PARAMS, sizeof(float));
  if (!net || !best_net || !grad || !m1 || !m2)
    return 1;
  if (use_ft)
    memcpy(net, NN_CTC_BLOB, sizeof(CtcNet));
  else
    init_ctc_net(net, &rng);
  *best_net = *net;
  float *w = (float *)net, *g = (float *)grad;
  double best_wacc = -1.0, best_cer = 100.0;
  float lr_mult = use_ft ? 0.25f : 1.0f;
  int no_improve_lr = 0, no_improve_stop = 0, epochs_ran = 0;

  if (use_ft) {
    int w_ok = 0, n_valid = 0, clean_ok = 0, clean_tot = 0, pileup_ok = 0,
        pileup_tot = 0, char_edits = 0, char_tot = 0;
    load_record_subset(&ds, perm, n_val, chunk_buf);
#pragma omp parallel reduction(+ : w_ok, n_valid, clean_ok, clean_tot,         \
                                   pileup_ok, pileup_tot, char_edits,          \
                                   char_tot)
    {
      CtcCache *ca = calloc(1, sizeof(CtcCache));
#pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < n_val; i++) {
        if (!ca)
          continue;
        const CtcRec *r = &chunk_buf[i];
        if (r->label_len <= 0 || r->label_len > CTC_MAX_LABEL ||
            r->n_frames < 2 * r->label_len + 1)
          continue;
        n_valid++;
        int is_pu = is_pileup_rec(r);
        if (is_pu)
          pileup_tot++;
        else
          clean_tot++;
        int pred[CTC_MAX_LABEL];
        int T = ctc_fwd(net, r->frames, r->n_frames, ca);
        int plen = greedy_decode(ca, T, pred);
        if (plen == r->label_len &&
            memcmp(pred, r->labels, (size_t)plen * sizeof(int)) == 0) {
          w_ok++;
          if (is_pu)
            pileup_ok++;
          else
            clean_ok++;
        }
        char_edits += edit_distance(pred, plen, r->labels, r->label_len);
        char_tot += r->label_len;
      }
      free(ca);
    }
    best_wacc = (n_valid > 0) ? (100.0 * w_ok / n_valid) : 0.0;
    best_cer = (char_tot > 0) ? (100.0 * char_edits / char_tot) : 100.0;
    double cacc = (clean_tot > 0) ? (100.0 * clean_ok / clean_tot) : 0.0;
    double pacc = (pileup_tot > 0) ? (100.0 * pileup_ok / pileup_tot) : 0.0;
    printf("Epoch  0/%d | baseline  | val_acc=%.2f%% (clean=%.2f%% "
           "pileup=%.2f%%) | CER=%.2f%%\n",
           epochs, best_wacc, cacc, pacc, best_cer);
    fflush(stdout);
  }
  for (int ep = 1; ep <= epochs; ep++) {
    epochs_ran = ep;
    for (int i = n_tr - 1; i > 0; i--) {
      int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
      int t = perm[n_val + i];
      perm[n_val + i] = perm[n_val + j];
      perm[n_val + j] = t;
    }
    double tr_loss = 0.0;
    int tr_valid = 0;
    int w_ok = 0, n_valid = 0;
    int clean_ok = 0, clean_tot = 0;
    int pileup_ok = 0, pileup_tot = 0;
    int char_edits = 0, char_tot = 0;

    for (int c_start = 0; c_start < n_tr; c_start += CHUNK_RECS) {
      int c_len = n_tr - c_start;
      if (c_len > CHUNK_RECS)
        c_len = CHUNK_RECS;
      load_record_subset(&ds, perm + n_val + c_start, c_len, chunk_buf);

      for (int i = c_len - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
        CtcRec tmp = chunk_buf[i];
        chunk_buf[i] = chunk_buf[j];
        chunk_buf[j] = tmp;
      }

#pragma omp parallel reduction(+ : tr_loss, tr_valid)
      {
        CtcNet *lg = calloc(1, sizeof(CtcNet));
        CtcCache *ca = calloc(1, sizeof(CtcCache));
        float dlogits[CTC_T][CTC_CLASSES];
        float jframes[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM];

        for (int s = 0; s + bs <= c_len; s += bs) {
#pragma omp single
          {
            memset(grad, 0, sizeof(CtcNet));
          }
          if (lg)
            memset(lg, 0, sizeof(CtcNet));
          uint32_t lrng = 0x9E3779B9u ^ (uint32_t)((step + 1) * 747796405u + s);
#pragma omp for schedule(dynamic, 4)
          for (int i = 0; i < bs; i++) {
            if (!lg || !ca)
              continue;
            const CtcRec *r = &chunk_buf[s + i];
            if (r->label_len <= 0 || r->label_len > CTC_MAX_LABEL ||
                r->n_frames < 2 * r->label_len + 1)
              continue;
            int nf = r->n_frames;
            if (nf > CTC_MAX_FRAMES)
              nf = CTC_MAX_FRAMES;
            for (int t = 0; t < nf; t++)
              for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
                jframes[t][c] = r->frames[t][c] + rand_n(&lrng) * 0.015f;
            float phi_c = ((float)(rng_next(&lrng) & 0xFFFFFFu) / 16777216.0f) *
                          6.2831853f;
            float cc = cosf(phi_c), sc_p = sinf(phi_c);
            for (int t = 0; t < nf; t++) {
              for (int k = 0; k < 5; k++) {
                float iv = jframes[t][16 + 2 * k];
                float qv = jframes[t][16 + 2 * k + 1];
                jframes[t][16 + 2 * k] = iv * cc - qv * sc_p;
                jframes[t][16 + 2 * k + 1] = iv * sc_p + qv * cc;
              }
            }
            if (nf > 24 && (rng_next(&lrng) % 10u) < 6u) {
              int n_masks = 1 + (int)(rng_next(&lrng) & 1u);
              for (int mk = 0; mk < n_masks; mk++) {
                int mw = 1 + (int)(rng_next(&lrng) % 3u);
                int mt = 2 + (int)(rng_next(&lrng) % (uint32_t)(nf - mw - 4));
                float att =
                    0.15f + 0.25f * ((float)(rng_next(&lrng) & 0xFFu) / 255.0f);
                for (int dt = 0; dt < mw; dt++) {
                  jframes[mt + dt][0] *= att;
                  for (int b = 4; b < 9; b++)
                    jframes[mt + dt][b] *= att;
                  jframes[mt + dt][15] *= att;
                }
              }
            }
            if ((rng_next(&lrng) % 10u) < 5u) {
              int side = (rng_next(&lrng) & 1u) ? 4 : 8;
              float boost =
                  0.70f + 0.65f * ((float)(rng_next(&lrng) & 0xFFu) / 255.0f);
              float p_shift = rand_n(&lrng) * 0.08f;
              for (int t = 0; t < nf; t++) {
                jframes[t][side] *= boost;
                jframes[t][9] += p_shift;
                jframes[t][10] -= p_shift;
              }
            }
            int T = ctc_fwd(net, jframes, nf, ca);
            float l =
                ctc_loss_and_grad(ca, T, r->labels, r->label_len, dlogits);
            if (l > 0.0f) {
              tr_loss += l;
              tr_valid++;
              ctc_bwd(net, lg, jframes, nf, T, ca, dlogits, 1.0f / (float)bs);
            }
          }
#pragma omp critical
          if (lg) {
            for (int p = 0; p < CTC_N_PARAMS; p++)
              g[p] += ((float *)lg)[p];
          }
#pragma omp barrier
#pragma omp single
          {
            step++;
            if ((step % 128) == 0) {
              printf("  [ep %d/%d | step %d/%d | loss=%.3f]\r", ep, epochs,
                     step, steps, (tr_valid > 0) ? (tr_loss / tr_valid) : 0.0);
              fflush(stdout);
            }
            float peak_lr = NN_CFG_CTC_PEAK_LR * lr_mult;
            float min_lr = NN_CFG_CTC_MIN_LR;
            if (peak_lr < min_lr)
              peak_lr = min_lr;
            float lr;
            if (step <= warmup_steps) {
              lr = min_lr +
                   (peak_lr - min_lr) * ((float)step / (float)warmup_steps);
            } else {
              int decay_steps =
                  (steps - warmup_steps > 1) ? (steps - warmup_steps) : 1;
              float prog = (float)(step - warmup_steps) / (float)decay_steps;
              if (prog > 1.0f)
                prog = 1.0f;
              lr = min_lr + 0.5f * (peak_lr - min_lr) *
                                (1.0f + cosf((float)M_PI * prog));
            }
            float bc1 = 1.0f - powf(0.9f, (float)step),
                  bc2 = 1.0f - powf(0.999f, (float)step);
            float gnorm = 0.0f;
            for (int p = 0; p < CTC_N_PARAMS; p++)
              gnorm += g[p] * g[p];
            gnorm = sqrtf(gnorm);
            if (isfinite(gnorm) && gnorm > 0.0f) {
              float gscale = (gnorm > NN_CFG_CTC_GRAD_CLIP)
                                 ? (NN_CFG_CTC_GRAD_CLIP / gnorm)
                                 : 1.0f;
              for (int p = 0; p < CTC_N_PARAMS; p++) {
                float gp = g[p] * gscale;
                w[p] *= (1.0f - lr * NN_CFG_CTC_WEIGHT_DECAY);
                m1[p] = 0.9f * m1[p] + 0.1f * gp;
                m2[p] = 0.999f * m2[p] + 0.001f * gp * gp;
                w[p] -= lr * (m1[p] / bc1) / (sqrtf(m2[p] / bc2) + 1e-8f);
              }
            }
          }
        }
        free(ca);
        free(lg);
      }
    }
    load_record_subset(&ds, perm, n_val, chunk_buf);
#pragma omp parallel reduction(+ : w_ok, n_valid, clean_ok, clean_tot,         \
                                   pileup_ok, pileup_tot, char_edits,          \
                                   char_tot)
    {
      CtcCache *ca = calloc(1, sizeof(CtcCache));
#pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < n_val; i++) {
        if (!ca)
          continue;
        const CtcRec *r = &chunk_buf[i];
        if (r->label_len <= 0 || r->label_len > CTC_MAX_LABEL ||
            r->n_frames < 2 * r->label_len + 1)
          continue;
        n_valid++;
        int is_pu = is_pileup_rec(r);
        if (is_pu)
          pileup_tot++;
        else
          clean_tot++;
        int pred[CTC_MAX_LABEL];
        int T = ctc_fwd(net, r->frames, r->n_frames, ca);
        int plen = greedy_decode(ca, T, pred);
        int exact = (plen == r->label_len &&
                     memcmp(pred, r->labels, (size_t)plen * sizeof(int)) == 0);
        if (exact) {
          w_ok++;
          if (is_pu)
            pileup_ok++;
          else
            clean_ok++;
        }
        char_edits += edit_distance(pred, plen, r->labels, r->label_len);
        char_tot += r->label_len;
      }
      free(ca);
    }
    double wacc = (n_valid > 0) ? (100.0 * w_ok / n_valid) : 0.0;
    double cacc = (clean_tot > 0) ? (100.0 * clean_ok / clean_tot) : 0.0;
    double pacc = (pileup_tot > 0) ? (100.0 * pileup_ok / pileup_tot) : 0.0;
    double cer = (char_tot > 0) ? (100.0 * char_edits / char_tot) : 0.0;

    int improved_wacc = (wacc > best_wacc + 0.12);
    int improved_cer = (cer + 0.08 < best_cer);
    if (wacc > best_wacc || (wacc >= best_wacc - 0.05 && cer < best_cer)) {
      best_wacc = wacc;
      *best_net = *net;
    }
    if (cer < best_cer)
      best_cer = cer;

    if (improved_cer) {
      no_improve_lr = 0;
    } else if (ep > 2) {
      no_improve_lr++;
      if (no_improve_lr >= NN_CFG_CTC_LR_PATIENCE && lr_mult > 0.0625f) {
        lr_mult *= 0.5f;
        no_improve_lr = 0;
        *net = *best_net;
        printf("  [TRAIN-CTC] CER plateau -> halving LR mult to %.3f and "
               "restoring best checkpoint (val_acc=%.2f%%, best_cer=%.2f%%)\n",
               lr_mult, best_wacc, best_cer);
      }
    }

    if (improved_wacc || improved_cer) {
      no_improve_stop = 0;
    } else if (use_ft || ep >= NN_CFG_CTC_MIN_EPOCHS) {
      no_improve_stop++;
    }

    printf("Epoch %2d/%d | loss=%.3f | val_acc=%.2f%% (clean=%.2f%% "
           "pileup=%.2f%%) | CER=%.2f%% (best_cer=%.2f%%)          \n",
           ep, epochs, (tr_valid > 0) ? (tr_loss / tr_valid) : 0.0, wacc, cacc,
           pacc, cer, best_cer);
    fflush(stdout);

    if (no_improve_stop >= NN_CFG_CTC_STOP_PATIENCE) {
      printf("[TRAIN-CTC] Early stopping at epoch %d/%d (no improvement for "
             "%d epochs | best val_acc=%.2f%%, best CER=%.2f%%)\n",
             ep, epochs, NN_CFG_CTC_STOP_PATIENCE, best_wacc, best_cer);
      break;
    }
  }
  export_ctc_header(best_net, "nn_ctc_weights.h", n_tot, epochs_ran,
                    best_wacc);
  if (ds.fp_a)
    fclose(ds.fp_a);
  if (ds.fp_b)
    fclose(ds.fp_b);
  free(m1);
  free(m2);
  free(grad);
  free(best_net);
  free(net);
  free(perm);
  free(chunk_buf);
  return 0;
}
