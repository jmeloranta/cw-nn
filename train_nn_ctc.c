#define _DEFAULT_SOURCE
#include "nn_ctc_v10.h"
#include "nn_morse.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CTC_MAX_FRAMES CTC10_T
#define CTC_T CTC10_T
#define CTC_MAX_LABEL 24
#define CTC_CLASSES NN_CTC_CLASSES
#define CTC_BLANK NN_CTC_BLANK_ID

typedef struct {
  int32_t n_frames;
  int32_t label_len;
  int32_t labels[CTC_MAX_LABEL];
  float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM];
} CtcRec;

#if __has_include("nn_ctc_weights.h")
#include "nn_ctc_weights.h"
#if defined(NN_CTC_WEIGHTS_VERSION) && NN_CTC_WEIGHTS_VERSION == 10
_Static_assert(sizeof(NN_CTC_BLOB) == sizeof(CtcNetV10),
               "NN_CTC_BLOB size mismatch with CtcNetV10");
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
  float ln1_in[CTC_T][CTC10_D], ln1_n[CTC_T][CTC10_D], ln1_inv[CTC_T];
  float c_pre[CTC_T][CTC10_D], c_act[CTC_T][CTC10_D];
  float ln2_in[CTC_T][CTC10_D], ln2_n[CTC_T][CTC10_D], ln2_inv[CTC_T];
  float q[CTC_T][CTC10_D], k[CTC_T][CTC10_D], v[CTC_T][CTC10_D];
  float att[CTC10_HEADS][CTC_T][CTC_T], av[CTC_T][CTC10_D];
  float ln3_in[CTC_T][CTC10_D], ln3_n[CTC_T][CTC10_D], ln3_inv[CTC_T];
  float f1[CTC_T][CTC10_FFN];
} CtcBlkCache;

typedef struct {
  float s1[CTC_T][CTC10_C1];
  float s2[CTC_T][CTC10_D];
  CtcBlkCache blk[CTC10_BLOCKS];
  float lnf_in[CTC_T][CTC10_D], lnf_n[CTC_T][CTC10_D], lnf_inv[CTC_T];
  float lnf_out[CTC_T][CTC10_D];
  float logp[CTC_T][CTC_CLASSES];
} CtcCacheV10;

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

static inline float logaddexpf(float a, float b) {
  if (a <= -1e20f)
    return b;
  if (b <= -1e20f)
    return a;
  return (a > b) ? (a + log1pf(expf(b - a))) : (b + log1pf(expf(a - b)));
}

static void init_ctc_net(CtcNetV10 *m, uint32_t *rng) {
  memset(m, 0, sizeof(*m));
  float *p = (float *)m;
  for (int i = 0; i < CTC10_N_PARAMS; i++)
    p[i] = rand_n(rng) * 0.045f;
  memset(m->bs1, 0, sizeof(m->bs1));
  memset(m->bs2, 0, sizeof(m->bs2));
  memset(m->bcls, 0, sizeof(m->bcls));
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    CtcBlockV10 *bk = &m->blk[b];
    memset(bk->bc, 0, sizeof(bk->bc));
    memset(bk->bq, 0, sizeof(bk->bq));
    memset(bk->bk, 0, sizeof(bk->bk));
    memset(bk->bv, 0, sizeof(bk->bv));
    memset(bk->bo, 0, sizeof(bk->bo));
    memset(bk->bf1, 0, sizeof(bk->bf1));
    memset(bk->bf2, 0, sizeof(bk->bf2));
    memset(bk->rel_bias, 0, sizeof(bk->rel_bias));
    memset(bk->ln1_b, 0, sizeof(bk->ln1_b));
    memset(bk->ln2_b, 0, sizeof(bk->ln2_b));
    memset(bk->ln3_b, 0, sizeof(bk->ln3_b));
    for (int d = 0; d < CTC10_D; d++)
      bk->ln1_g[d] = bk->ln2_g[d] = bk->ln3_g[d] = 1.0f;
  }
  memset(m->lnf_b, 0, sizeof(m->lnf_b));
  for (int d = 0; d < CTC10_D; d++)
    m->lnf_g[d] = 1.0f;
}
static void ln_fwd(const float x[][CTC10_D], int T, const float g[CTC10_D],
                   const float b[CTC10_D], float xn[][CTC10_D],
                   float inv[CTC_T], float out[][CTC10_D]) {
  const float inv_d = 1.0f / (float)CTC10_D;
  for (int t = 0; t < T; t++) {
    float mu = 0.0f;
    for (int d = 0; d < CTC10_D; d++)
      mu += x[t][d];
    mu *= inv_d;
    float var = 0.0f;
    for (int d = 0; d < CTC10_D; d++) {
      float df = x[t][d] - mu;
      var += df * df;
    }
    float iv = 1.0f / sqrtf(var * inv_d + 1e-5f);
    inv[t] = iv;
    for (int d = 0; d < CTC10_D; d++) {
      float n = (x[t][d] - mu) * iv;
      xn[t][d] = n;
      out[t][d] = n * g[d] + b[d];
    }
  }
}

static int ctc_fwd(const CtcNetV10 *m,
                   const float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM],
                   int n_frames, CtcCacheV10 *ca) {
  int T = (n_frames < 1) ? 1 : ((n_frames > CTC_T) ? CTC_T : n_frames);
  for (int t = 0; t < T; t++)
    for (int o = 0; o < CTC10_C1; o++) {
      float a = m->bs1[o];
      for (int k = 0; k < 5; k++) {
        int si = t + k - 2;
        if ((unsigned)si < (unsigned)T)
          for (int c = 0; c < CTC10_FEAT; c++)
            a += m->ws1[o][k][c] * frames[si][c];
      }
      ca->s1[t][o] = lrelu(a);
    }
  for (int t = 0; t < T; t++)
    for (int o = 0; o < CTC10_D; o++) {
      float a = m->bs2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 3;
        if ((unsigned)ti < (unsigned)T)
          for (int c = 0; c < CTC10_C1; c++)
            a += m->ws2[o][k][c] * ca->s1[ti][c];
      }
      ca->s2[t][o] = lrelu(a);
    }
  float x[CTC_T][CTC10_D], h[CTC_T][CTC10_D];
  memcpy(x, ca->s2, (size_t)T * sizeof(x[0]));
  const int dils[CTC10_BLOCKS] = {1, 4};
  const float scale = 1.0f / sqrtf((float)CTC10_DH);
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    const CtcBlockV10 *bk = &m->blk[b];
    CtcBlkCache *bc = &ca->blk[b];
    int dil = dils[b];
    memcpy(bc->ln1_in, x, (size_t)T * sizeof(x[0]));
    ln_fwd(bc->ln1_in, T, bk->ln1_g, bk->ln1_b, bc->ln1_n, bc->ln1_inv, h);
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float a = bk->bc[o];
        for (int k = 0; k < 5; k++) {
          int ti = t + (k - 2) * dil;
          if ((unsigned)ti < (unsigned)T)
            for (int c = 0; c < CTC10_D; c++)
              a += bk->wc[o][k][c] * h[ti][c];
        }
        bc->c_pre[t][o] = a;
        float act = lrelu(a);
        bc->c_act[t][o] = act;
        x[t][o] += act;
      }
    memcpy(bc->ln2_in, x, (size_t)T * sizeof(x[0]));
    ln_fwd(bc->ln2_in, T, bk->ln2_g, bk->ln2_b, bc->ln2_n, bc->ln2_inv, h);
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float aq = bk->bq[o], ak = bk->bk[o], av = bk->bv[o];
        for (int c = 0; c < CTC10_D; c++) {
          aq += bk->wq[o][c] * h[t][c];
          ak += bk->wk[o][c] * h[t][c];
          av += bk->wv[o][c] * h[t][c];
        }
        bc->q[t][o] = aq;
        bc->k[t][o] = ak;
        bc->v[t][o] = av;
      }
    for (int hd = 0; hd < CTC10_HEADS; hd++) {
      int off = hd * CTC10_DH;
      for (int tq = 0; tq < T; tq++) {
        float mx = -1e30f, se = 0.0f;
        for (int tk = 0; tk < T; tk++) {
          float dp = 0.0f;
          for (int d = 0; d < CTC10_DH; d++)
            dp += bc->q[tq][off + d] * bc->k[tk][off + d];
          int rel = tk - tq;
          if (rel < -CTC10_REL_MAX) rel = -CTC10_REL_MAX;
          if (rel > CTC10_REL_MAX) rel = CTC10_REL_MAX;
          float sc = dp * scale + bk->rel_bias[hd][rel + CTC10_REL_MAX];
          bc->att[hd][tq][tk] = sc;
          if (sc > mx) mx = sc;
        }
        for (int tk = 0; tk < T; tk++) {
          float e = expf(bc->att[hd][tq][tk] - mx);
          bc->att[hd][tq][tk] = e;
          se += e;
        }
        float inv_se = 1.0f / (se + 1e-12f);
        for (int tk = 0; tk < T; tk++)
          bc->att[hd][tq][tk] *= inv_se;
        for (int d = 0; d < CTC10_DH; d++) {
          float s = 0.0f;
          for (int tk = 0; tk < T; tk++)
            s += bc->att[hd][tq][tk] * bc->v[tk][off + d];
          bc->av[tq][off + d] = s;
        }
      }
    }
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float ao = bk->bo[o];
        for (int c = 0; c < CTC10_D; c++)
          ao += bk->wo[o][c] * bc->av[t][c];
        x[t][o] += ao;
      }
    memcpy(bc->ln3_in, x, (size_t)T * sizeof(x[0]));
    ln_fwd(bc->ln3_in, T, bk->ln3_g, bk->ln3_b, bc->ln3_n, bc->ln3_inv, h);
    for (int t = 0; t < T; t++) {
      for (int f = 0; f < CTC10_FFN; f++) {
        float af = bk->bf1[f];
        for (int c = 0; c < CTC10_D; c++)
          af += bk->wf1[f][c] * h[t][c];
        bc->f1[t][f] = lrelu(af);
      }
      for (int o = 0; o < CTC10_D; o++) {
        float af2 = bk->bf2[o];
        for (int f = 0; f < CTC10_FFN; f++)
          af2 += bk->wf2[o][f] * bc->f1[t][f];
        x[t][o] += af2;
      }
    }
  }
  memcpy(ca->lnf_in, x, (size_t)T * sizeof(x[0]));
  ln_fwd(ca->lnf_in, T, m->lnf_g, m->lnf_b, ca->lnf_n, ca->lnf_inv, ca->lnf_out);
  for (int t = 0; t < T; t++) {
    float mx = -1e30f, se = 0.0f;
    for (int c = 0; c < CTC_CLASSES; c++) {
      float a = m->bcls[c];
      for (int d = 0; d < CTC10_D; d++)
        a += m->wcls[c][d] * ca->lnf_out[t][d];
      ca->logp[t][c] = a;
      if (a > mx) mx = a;
    }
    for (int c = 0; c < CTC_CLASSES; c++)
      se += expf(ca->logp[t][c] - mx);
    float lz = mx + logf(se + 1e-12f);
    for (int c = 0; c < CTC_CLASSES; c++)
      ca->logp[t][c] -= lz;
  }
  return T;
}
static void ln_bwd(const float dy[][CTC10_D], const float xn[][CTC10_D],
                   const float inv[CTC_T], int T, const float g[CTC10_D],
                   float gg[CTC10_D], float gb[CTC10_D], float dx[][CTC10_D]) {
  const float inv_d = 1.0f / (float)CTC10_D;
  for (int t = 0; t < T; t++) {
    float sum_dxn = 0.0f, sum_dxn_xn = 0.0f;
    for (int d = 0; d < CTC10_D; d++) {
      gg[d] += dy[t][d] * xn[t][d];
      gb[d] += dy[t][d];
      float dxn = dy[t][d] * g[d];
      sum_dxn += dxn;
      sum_dxn_xn += dxn * xn[t][d];
    }
    float iv = inv[t];
    for (int d = 0; d < CTC10_D; d++) {
      float dxn = dy[t][d] * g[d];
      dx[t][d] = iv * (dxn - (sum_dxn + xn[t][d] * sum_dxn_xn) * inv_d);
    }
  }
}

static void ctc_bwd(const CtcNetV10 *m, CtcNetV10 *g,
                    const float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM],
                    int n_frames, int T, const CtcCacheV10 *ca,
                    const float dlogits[CTC_T][CTC_CLASSES], float scale) {
  (void)n_frames;
  float dx_lnf[CTC_T][CTC10_D] = {{0}}, dx[CTC_T][CTC10_D] = {{0}};
  for (int t = 0; t < T; t++)
    for (int c = 0; c < CTC_CLASSES; c++) {
      float dl = dlogits[t][c] * scale;
      g->bcls[c] += dl;
      for (int d = 0; d < CTC10_D; d++) {
        g->wcls[c][d] += dl * ca->lnf_out[t][d];
        dx_lnf[t][d] += dl * m->wcls[c][d];
      }
    }
  ln_bwd(dx_lnf, ca->lnf_n, ca->lnf_inv, T, m->lnf_g, g->lnf_g, g->lnf_b, dx);

  const int dils[CTC10_BLOCKS] = {1, 4};
  const float ascale = 1.0f / sqrtf((float)CTC10_DH);
  for (int b = CTC10_BLOCKS - 1; b >= 0; b--) {
    const CtcBlockV10 *bk = &m->blk[b];
    CtcBlockV10 *gb = &g->blk[b];
    const CtcBlkCache *bc = &ca->blk[b];
    int dil = dils[b];

    /* 3. FFN Backward */
    float dh[CTC_T][CTC10_D] = {{0}}, dln[CTC_T][CTC10_D] = {{0}};
    for (int t = 0; t < T; t++) {
      float df1[CTC10_FFN] = {0};
      for (int o = 0; o < CTC10_D; o++) {
        float d2 = dx[t][o];
        gb->bf2[o] += d2;
        for (int f = 0; f < CTC10_FFN; f++) {
          gb->wf2[o][f] += d2 * bc->f1[t][f];
          df1[f] += d2 * bk->wf2[o][f];
        }
      }
      float h3[CTC10_D];
      for (int d = 0; d < CTC10_D; d++)
        h3[d] = bc->ln3_n[t][d] * bk->ln3_g[d] + bk->ln3_b[d];
      for (int f = 0; f < CTC10_FFN; f++) {
        float d1 = df1[f] * dlrelu(bc->f1[t][f]);
        gb->bf1[f] += d1;
        for (int c = 0; c < CTC10_D; c++) {
          gb->wf1[f][c] += d1 * h3[c];
          dh[t][c] += d1 * bk->wf1[f][c];
        }
      }
    }
    ln_bwd(dh, bc->ln3_n, bc->ln3_inv, T, bk->ln3_g, gb->ln3_g, gb->ln3_b, dln);
    for (int t = 0; t < T; t++)
      for (int d = 0; d < CTC10_D; d++)
        dx[t][d] += dln[t][d];

    /* 2. 4-Head Self-Attention Backward */
    float dav[CTC_T][CTC10_D] = {{0}}, dq[CTC_T][CTC10_D] = {{0}},
          dk[CTC_T][CTC10_D] = {{0}}, dv[CTC_T][CTC10_D] = {{0}};
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float do_t = dx[t][o];
        gb->bo[o] += do_t;
        for (int c = 0; c < CTC10_D; c++) {
          gb->wo[o][c] += do_t * bc->av[t][c];
          dav[t][c] += do_t * bk->wo[o][c];
        }
      }
    for (int hd = 0; hd < CTC10_HEADS; hd++) {
      int off = hd * CTC10_DH;
      for (int tq = 0; tq < T; tq++) {
        float datt[CTC_T] = {0}, dot_a = 0.0f;
        for (int tk = 0; tk < T; tk++) {
          float da = 0.0f;
          for (int d = 0; d < CTC10_DH; d++) {
            da += dav[tq][off + d] * bc->v[tk][off + d];
            dv[tk][off + d] += bc->att[hd][tq][tk] * dav[tq][off + d];
          }
          datt[tk] = da;
          dot_a += bc->att[hd][tq][tk] * da;
        }
        for (int tk = 0; tk < T; tk++) {
          float dsc = bc->att[hd][tq][tk] * (datt[tk] - dot_a);
          int rel = tk - tq;
          if (rel < -CTC10_REL_MAX) rel = -CTC10_REL_MAX;
          if (rel > CTC10_REL_MAX) rel = CTC10_REL_MAX;
          gb->rel_bias[hd][rel + CTC10_REL_MAX] += dsc;
          float ddp = dsc * ascale;
          for (int d = 0; d < CTC10_DH; d++) {
            dq[tq][off + d] += ddp * bc->k[tk][off + d];
            dk[tk][off + d] += ddp * bc->q[tq][off + d];
          }
        }
      }
    }
    memset(dh, 0, sizeof(dh));
    for (int t = 0; t < T; t++) {
      float h2[CTC10_D];
      for (int d = 0; d < CTC10_D; d++)
        h2[d] = bc->ln2_n[t][d] * bk->ln2_g[d] + bk->ln2_b[d];
      for (int o = 0; o < CTC10_D; o++) {
        gb->bq[o] += dq[t][o];
        gb->bk[o] += dk[t][o];
        gb->bv[o] += dv[t][o];
        for (int c = 0; c < CTC10_D; c++) {
          gb->wq[o][c] += dq[t][o] * h2[c];
          gb->wk[o][c] += dk[t][o] * h2[c];
          gb->wv[o][c] += dv[t][o] * h2[c];
          dh[t][c] += dq[t][o] * bk->wq[o][c] + dk[t][o] * bk->wk[o][c] +
                      dv[t][o] * bk->wv[o][c];
        }
      }
    }
    ln_bwd(dh, bc->ln2_n, bc->ln2_inv, T, bk->ln2_g, gb->ln2_g, gb->ln2_b, dln);
    for (int t = 0; t < T; t++)
      for (int d = 0; d < CTC10_D; d++)
        dx[t][d] += dln[t][d];

    /* 1. Dilated Conv1D Backward */
    memset(dh, 0, sizeof(dh));
    for (int t = 0; t < T; t++) {
      float h1[CTC10_D];
      for (int d = 0; d < CTC10_D; d++)
        h1[d] = bc->ln1_n[t][d] * bk->ln1_g[d] + bk->ln1_b[d];
      for (int o = 0; o < CTC10_D; o++) {
        float dc = dx[t][o] * dlrelu(bc->c_act[t][o]);
        gb->bc[o] += dc;
        for (int k = 0; k < 5; k++) {
          int ti = t + (k - 2) * dil;
          if ((unsigned)ti < (unsigned)T)
            for (int c = 0; c < CTC10_D; c++) {
              gb->wc[o][k][c] += dc * (bc->ln1_n[ti][c] * bk->ln1_g[c] + bk->ln1_b[c]);
              dh[ti][c] += dc * bk->wc[o][k][c];
            }
        }
      }
      (void)h1;
    }
    ln_bwd(dh, bc->ln1_n, bc->ln1_inv, T, bk->ln1_g, gb->ln1_g, gb->ln1_b, dln);
    for (int t = 0; t < T; t++)
      for (int d = 0; d < CTC10_D; d++)
        dx[t][d] += dln[t][d];
  }

  /* Stem Conv1D Backward */
  float ds1[CTC_T][CTC10_C1] = {{0}};
  for (int t = 0; t < T; t++)
    for (int o = 0; o < CTC10_D; o++) {
      float d2 = dx[t][o] * dlrelu(ca->s2[t][o]);
      g->bs2[o] += d2;
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 3;
        if ((unsigned)ti < (unsigned)T)
          for (int c = 0; c < CTC10_C1; c++) {
            g->ws2[o][k][c] += d2 * ca->s1[ti][c];
            ds1[ti][c] += d2 * m->ws2[o][k][c];
          }
      }
    }
  for (int t = 0; t < T; t++)
    for (int o = 0; o < CTC10_C1; o++) {
      float d1 = ds1[t][o] * dlrelu(ca->s1[t][o]);
      g->bs1[o] += d1;
      for (int k = 0; k < 5; k++) {
        int si = t + k - 2;
        if ((unsigned)si < (unsigned)T)
          for (int c = 0; c < CTC10_FEAT; c++)
            g->ws1[o][k][c] += d1 * frames[si][c];
      }
    }
}
static void export_ctc_header(const CtcNetV10 *m, const char *path, int n_tot,
                              int epochs, double phrase_acc) {
  FILE *fp = fopen(path, "w");
  if (!fp)
    return;
  fprintf(
      fp,
      "// CTC v10 Dilated-Conv1D+MHSA trained on %d phrases (%d epochs) | val phrase_acc=%.2f%%\n"
      "#ifndef NN_CTC_WEIGHTS_H\n#define NN_CTC_WEIGHTS_H\n"
      "#define NN_CTC_WEIGHTS_VERSION 10\n"
      "#define NN_CTC_MAX_FRAMES %d\n#define NN_CTC_T %d\n"
      "#define NN_CTC_CLASSES %d\n"
      "#pragma GCC diagnostic push\n"
      "#pragma GCC diagnostic ignored \"-Wmissing-braces\"\n\n"
      "static const int NN_CTC_HAS_WEIGHTS = 1;\n",
      n_tot, epochs, phrase_acc, CTC_MAX_FRAMES, CTC_T, CTC_CLASSES);
  const float *p = (const float *)m;
  fprintf(fp, "static const float NN_CTC_BLOB[%d] = {", CTC10_N_PARAMS);
  for (int i = 0; i < CTC10_N_PARAMS; i++)
    fprintf(fp, "%.6ff%s", p[i], (i + 1 < CTC10_N_PARAMS) ? "," : "");
  fprintf(fp, "};\n\n#pragma GCC diagnostic pop\n#endif\n");
  fclose(fp);
  printf("[TRAIN-CTC] Exported %d params (v10) to %s\n", CTC10_N_PARAMS, path);
}
