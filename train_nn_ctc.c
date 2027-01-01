#define _DEFAULT_SOURCE
#include "nn_ctc_v10.h"
#include "nn_ggml.h"
#include "nn_morse.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CTC_MAX_FRAMES CTC10_T_IN
#define CTC_T CTC10_T
#define CTC_MAX_LABEL 24
#define CTC_CLASSES NN_CTC_CLASSES
#define CTC_BLANK NN_CTC_BLANK_ID

typedef struct {
  int32_t n_frames;
  int32_t label_len;
  int32_t is_qrm;
  int32_t is_hard;
  float snr_db;
  int32_t labels[CTC_MAX_LABEL];
  float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM];
} CtcRec;

#if __has_include("nn_ctc_weights.h")
#include "nn_ctc_weights.h"
#if defined(NN_CTC_WEIGHTS_VERSION) && NN_CTC_WEIGHTS_VERSION == 11
#define TRAIN_HAS_EXISTING_CTC 1
#else
#define TRAIN_HAS_EXISTING_CTC 0
#endif
#else
#define TRAIN_HAS_EXISTING_CTC 0
static const float NN_CTC_BLOB[1] = {0.0f};
#endif

typedef struct {
  float ln1_in[CTC_T][CTC10_D], ln1_n[CTC_T][CTC10_D], ln1_inv[CTC_T];
  float dw_act[CTC_T][CTC10_D], pw_act[CTC_T][CTC10_D];
  float ln2_in[CTC_T][CTC10_D], ln2_n[CTC_T][CTC10_D], ln2_inv[CTC_T];
  float q[CTC_T][CTC10_D], k[CTC_T][CTC10_D], v[CTC_T][CTC10_D];
  float att[CTC10_HEADS][CTC_T][CTC_T], av[CTC_T][CTC10_D];
  float av_mask[CTC_T][CTC10_D];
  float ln3_in[CTC_T][CTC10_D], ln3_n[CTC_T][CTC10_D], ln3_inv[CTC_T];
  float f1[CTC_T][CTC10_FFN];
  float f1_mask[CTC_T][CTC10_FFN];
} CtcBlkCache;

typedef struct {
  int T_in;
  float s1[CTC_MAX_FRAMES][CTC10_C1];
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

static void fill_rand(float *dst, int n, float std, uint32_t *rng) {
  for (int i = 0; i < n; i++)
    dst[i] = rand_n(rng) * std;
}

static void init_ctc_net(CtcNetV10 *m, uint32_t *rng) {
  memset(m, 0, sizeof(*m));
  const float res_scale = 1.0f / sqrtf(2.0f * (float)CTC10_BLOCKS);
  fill_rand(&m->ws1[0][0][0], CTC10_C1 * 5 * CTC10_FEAT,
            1.0f / sqrtf(5.0f * CTC10_FEAT), rng);
  fill_rand(&m->ws2[0][0][0], CTC10_D * 3 * CTC10_C1,
            1.0f / sqrtf(3.0f * CTC10_C1), rng);
  const float inv_d = 1.0f / sqrtf((float)CTC10_D);
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    CtcBlockV10 *bk = &m->blk[b];
    fill_rand(&bk->wdw[0][0], CTC10_D * 5, 1.0f / sqrtf(5.0f), rng);
    fill_rand(&bk->wpw[0][0], CTC10_D * CTC10_D, inv_d * res_scale, rng);
    fill_rand(&bk->wq[0][0], CTC10_D * CTC10_D, inv_d, rng);
    fill_rand(&bk->wk[0][0], CTC10_D * CTC10_D, inv_d, rng);
    fill_rand(&bk->wv[0][0], CTC10_D * CTC10_D, inv_d, rng);
    fill_rand(&bk->wo[0][0], CTC10_D * CTC10_D, inv_d * res_scale, rng);
    fill_rand(&bk->wf1[0][0], CTC10_FFN * CTC10_D, inv_d, rng);
    fill_rand(&bk->wf2[0][0], CTC10_D * CTC10_FFN,
              (1.0f / sqrtf((float)CTC10_FFN)) * res_scale, rng);
    for (int d = 0; d < CTC10_D; d++)
      bk->ln1_g[d] = bk->ln2_g[d] = bk->ln3_g[d] = 1.0f;
  }
  for (int d = 0; d < CTC10_D; d++)
    m->lnf_g[d] = 1.0f;
  fill_rand(&m->wcls[0][0], CTC10_CLASSES * CTC10_D, inv_d * 0.5f, rng);
}

static void ln_fwd(const float x[][CTC10_D], int T, const float g[CTC10_D],
                   const float b[CTC10_D], float xn[][CTC10_D],
                   float inv[CTC_T], float out[][CTC10_D]) {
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
                   int n_frames, CtcCacheV10 *ca, uint32_t *drop_rng) {
  int T_in = (n_frames < 1)
                 ? 1
                 : ((n_frames > CTC_MAX_FRAMES) ? CTC_MAX_FRAMES : n_frames);
  int T = (T_in > CTC_T) ? CTC_T : T_in;
  ca->T_in = T_in;
  const uint32_t drop_thresh = (uint32_t)(0.12f * 16777216.0f);
  const float keep_scale = 1.0f / (1.0f - 0.12f);

  for (int t = 0; t < T_in; t++)
    for (int o = 0; o < CTC10_C1; o++) {
      float a = m->bs1[o];
      for (int k = 0; k < 5; k++) {
        int si = t + k - 2;
        if ((unsigned)si < (unsigned)T_in)
          for (int c = 0; c < CTC10_FEAT; c++)
            a += m->ws1[o][k][c] * frames[si][c];
      }
      ca->s1[t][o] = lrelu(a);
    }
  for (int t = 0; t < T; t++)
    for (int o = 0; o < CTC10_D; o++) {
      float a = m->bs2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < (unsigned)T_in)
          for (int c = 0; c < CTC10_C1; c++)
            a += m->ws2[o][k][c] * ca->s1[ti][c];
      }
      ca->s2[t][o] = lrelu(a);
    }
  float x[CTC_T][CTC10_D], h[CTC_T][CTC10_D];
  memcpy(x, ca->s2, (size_t)T * sizeof(x[0]));
  const int dils[CTC10_BLOCKS] = CTC10_DILS_INIT;
  const float scale = 1.0f / sqrtf((float)CTC10_DH);
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    const CtcBlockV10 *bk = &m->blk[b];
    CtcBlkCache *bc = &ca->blk[b];
    int dil = dils[b];
    memcpy(bc->ln1_in, x, (size_t)T * sizeof(x[0]));
    ln_fwd(bc->ln1_in, T, bk->ln1_g, bk->ln1_b, bc->ln1_n, bc->ln1_inv, h);
    for (int t = 0; t < T; t++)
      for (int d = 0; d < CTC10_D; d++) {
        float a = bk->bdw[d];
        for (int k = 0; k < 5; k++) {
          int ti = t + (k - 2) * dil;
          if ((unsigned)ti < (unsigned)T)
            a += bk->wdw[d][k] * h[ti][d];
        }
        bc->dw_act[t][d] = lrelu(a);
      }
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float a = bk->bpw[o];
        for (int c = 0; c < CTC10_D; c++)
          a += bk->wpw[o][c] * bc->dw_act[t][c];
        float act = lrelu(a);
        bc->pw_act[t][o] = act;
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
        int tk0 = (tq - CTC10_REL_MAX > 0) ? (tq - CTC10_REL_MAX) : 0;
        int tk1 = (tq + CTC10_REL_MAX + 1 < T) ? (tq + CTC10_REL_MAX + 1) : T;
        float mx = -1e30f, se = 0.0f;
        for (int tk = tk0; tk < tk1; tk++) {
          float dp = 0.0f;
          for (int d = 0; d < CTC10_DH; d++)
            dp += bc->q[tq][off + d] * bc->k[tk][off + d];
          float sc = dp * scale + bk->rel_bias[hd][tk - tq + CTC10_REL_MAX];
          bc->att[hd][tq][tk] = sc;
          if (sc > mx)
            mx = sc;
        }
        for (int tk = tk0; tk < tk1; tk++) {
          float e = expf(bc->att[hd][tq][tk] - mx);
          bc->att[hd][tq][tk] = e;
          se += e;
        }
        float inv_se = 1.0f / (se + 1e-12f);
        for (int tk = tk0; tk < tk1; tk++)
          bc->att[hd][tq][tk] *= inv_se;
        for (int d = 0; d < CTC10_DH; d++) {
          float s = 0.0f;
          for (int tk = tk0; tk < tk1; tk++)
            s += bc->att[hd][tq][tk] * bc->v[tk][off + d];
          float mk = drop_rng
                         ? (((rng_next(drop_rng) & 0xFFFFFFu) < drop_thresh)
                                ? 0.0f
                                : keep_scale)
                         : 1.0f;
          bc->av_mask[tq][off + d] = mk;
          bc->av[tq][off + d] = s * mk;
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
        float mk = drop_rng ? (((rng_next(drop_rng) & 0xFFFFFFu) < drop_thresh)
                                   ? 0.0f
                                   : keep_scale)
                            : 1.0f;
        bc->f1_mask[t][f] = mk;
        bc->f1[t][f] = lrelu(af) * mk;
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
  ln_fwd(ca->lnf_in, T, m->lnf_g, m->lnf_b, ca->lnf_n, ca->lnf_inv,
         ca->lnf_out);
  for (int t = 0; t < T; t++) {
    float mx = -1e30f, se = 0.0f;
    for (int c = 0; c < CTC_CLASSES; c++) {
      float a = m->bcls[c];
      for (int d = 0; d < CTC10_D; d++)
        a += m->wcls[c][d] * ca->lnf_out[t][d];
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
    for (int d = 0; d < CTC10_D; d++)
      dx[t][d] =
          iv * (dy[t][d] * g[d] - (sum_dxn + xn[t][d] * sum_dxn_xn) * inv_d);
  }
}

static void ctc_bwd(const CtcNetV10 *m, CtcNetV10 *g,
                    const float frames[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM],
                    int n_frames, int T, const CtcCacheV10 *ca,
                    const float dlogits[CTC_T][CTC_CLASSES], float scale) {
  (void)n_frames;
  int T_in = ca->T_in;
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
  const int dils[CTC10_BLOCKS] = CTC10_DILS_INIT;
  const float ascale = 1.0f / sqrtf((float)CTC10_DH);
  for (int b = CTC10_BLOCKS - 1; b >= 0; b--) {
    const CtcBlockV10 *bk = &m->blk[b];
    CtcBlockV10 *gb = &g->blk[b];
    const CtcBlkCache *bc = &ca->blk[b];
    int dil = dils[b];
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
        float d1 = df1[f] * bc->f1_mask[t][f] * dlrelu(bc->f1[t][f]);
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
    float dav[CTC_T][CTC10_D] = {{0}}, dq[CTC_T][CTC10_D] = {{0}},
          dk[CTC_T][CTC10_D] = {{0}}, dv[CTC_T][CTC10_D] = {{0}};
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float do_t = dx[t][o];
        gb->bo[o] += do_t;
        for (int c = 0; c < CTC10_D; c++) {
          gb->wo[o][c] += do_t * bc->av[t][c];
          dav[t][c] += do_t * bk->wo[o][c] * bc->av_mask[t][c];
        }
      }
    for (int hd = 0; hd < CTC10_HEADS; hd++) {
      int off = hd * CTC10_DH;
      for (int tq = 0; tq < T; tq++) {
        int tk0 = (tq - CTC10_REL_MAX > 0) ? (tq - CTC10_REL_MAX) : 0;
        int tk1 = (tq + CTC10_REL_MAX + 1 < T) ? (tq + CTC10_REL_MAX + 1) : T;
        float datt[CTC_T] = {0}, dot_a = 0.0f;
        for (int tk = tk0; tk < tk1; tk++) {
          float da = 0.0f;
          for (int d = 0; d < CTC10_DH; d++) {
            da += dav[tq][off + d] * bc->v[tk][off + d];
            dv[tk][off + d] += bc->att[hd][tq][tk] * dav[tq][off + d];
          }
          datt[tk] = da;
          dot_a += bc->att[hd][tq][tk] * da;
        }
        for (int tk = tk0; tk < tk1; tk++) {
          float dsc = bc->att[hd][tq][tk] * (datt[tk] - dot_a);
          gb->rel_bias[hd][tk - tq + CTC10_REL_MAX] += dsc;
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
    float ddw[CTC_T][CTC10_D] = {{0}};
    memset(dh, 0, sizeof(dh));
    for (int t = 0; t < T; t++)
      for (int o = 0; o < CTC10_D; o++) {
        float dp = dx[t][o] * dlrelu(bc->pw_act[t][o]);
        gb->bpw[o] += dp;
        for (int c = 0; c < CTC10_D; c++) {
          gb->wpw[o][c] += dp * bc->dw_act[t][c];
          ddw[t][c] += dp * bk->wpw[o][c];
        }
      }
    for (int t = 0; t < T; t++)
      for (int d = 0; d < CTC10_D; d++) {
        float dw = ddw[t][d] * dlrelu(bc->dw_act[t][d]);
        gb->bdw[d] += dw;
        for (int k = 0; k < 5; k++) {
          int ti = t + (k - 2) * dil;
          if ((unsigned)ti < (unsigned)T) {
            gb->wdw[d][k] +=
                dw * (bc->ln1_n[ti][d] * bk->ln1_g[d] + bk->ln1_b[d]);
            dh[ti][d] += dw * bk->wdw[d][k];
          }
        }
      }
    ln_bwd(dh, bc->ln1_n, bc->ln1_inv, T, bk->ln1_g, gb->ln1_g, gb->ln1_b, dln);
    for (int t = 0; t < T; t++)
      for (int d = 0; d < CTC10_D; d++)
        dx[t][d] += dln[t][d];
  }
  float ds1[CTC_MAX_FRAMES][CTC10_C1] = {{0}};
  for (int t = 0; t < T; t++)
    for (int o = 0; o < CTC10_D; o++) {
      float d2 = dx[t][o] * dlrelu(ca->s2[t][o]);
      g->bs2[o] += d2;
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < (unsigned)T_in)
          for (int c = 0; c < CTC10_C1; c++) {
            g->ws2[o][k][c] += d2 * ca->s1[ti][c];
            ds1[ti][c] += d2 * m->ws2[o][k][c];
          }
      }
    }
  for (int t = 0; t < T_in; t++)
    for (int o = 0; o < CTC10_C1; o++) {
      float d1 = ds1[t][o] * dlrelu(ca->s1[t][o]);
      g->bs1[o] += d1;
      for (int k = 0; k < 5; k++) {
        int si = t + k - 2;
        if ((unsigned)si < (unsigned)T_in)
          for (int c = 0; c < CTC10_FEAT; c++)
            g->ws1[o][k][c] += d1 * frames[si][c];
      }
    }
}

static float ctc_loss_and_grad(const CtcCacheV10 *ca, int T, const int *lbl,
                               int L, float dlogits[CTC_T][CTC_CLASSES]) {
  if (L <= 0 || L > CTC_MAX_LABEL)
    return 0.0f;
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
static int greedy_decode(const CtcCacheV10 *ca, int T, int out[CTC_MAX_LABEL]) {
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

static int export_ctc_header(const CtcNetV10 *m, const char *path, int n_tot,
                             int epochs, double phrase_acc) {
  char tmp_path[512];
  snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
  FILE *fp = fopen(tmp_path, "w");
  if (!fp) {
    perror("[TRAIN-CTC] fopen export failed");
    return 0;
  }
  fprintf(fp,
          "// CTC v10 Dilated-Conv1D+MHSA trained on %d phrases (%d epochs) | "
          "val phrase_acc=%.2f%%\n"
          "#ifndef NN_CTC_WEIGHTS_H\n#define NN_CTC_WEIGHTS_H\n"
          "#define NN_CTC_WEIGHTS_VERSION 11\n"
          "#define NN_CTC_MAX_FRAMES %d\n#define NN_CTC_T %d\n"
          "#define NN_CTC_CLASSES %d\n"
          "#pragma GCC diagnostic push\n"
          "#pragma GCC diagnostic ignored \x22-Wmissing-braces\x22\n\n"
          "static const int NN_CTC_HAS_WEIGHTS = 1;\n",
          n_tot, epochs, phrase_acc, CTC_MAX_FRAMES, CTC_T, CTC_CLASSES);
  const float *p = (const float *)m;
  fprintf(fp, "static const float NN_CTC_BLOB[%d] = {", CTC10_N_PARAMS);
  for (int i = 0; i < CTC10_N_PARAMS; i++)
    fprintf(fp, "%.8ef%s", p[i], (i + 1 < CTC10_N_PARAMS) ? "," : "");
  fprintf(fp, "};\n\n#pragma GCC diagnostic pop\n#endif\n");
  if (ferror(fp) != 0 || fclose(fp) != 0) {
    fprintf(stderr, "[TRAIN-CTC] Failed writing %s\n", tmp_path);
    remove(tmp_path);
    return 0;
  }
  if (rename(tmp_path, path) != 0) {
    perror("[TRAIN-CTC] rename export failed");
    remove(tmp_path);
    return 0;
  }
  printf("[TRAIN-CTC] Exported %d params (v11) to %s\n", CTC10_N_PARAMS, path);
  return 1;
}

typedef struct {
  char magic[8];
  uint32_t version;
  uint32_t n_params;
  float val_acc;
  float cer;
  uint64_t reserved;
} CtcBinHeader;

static int export_ctc_binary(const CtcNetV10 *m, const char *path,
                             double phrase_acc, double cer) {
  char tmp_path[512];
  snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
  FILE *fp = fopen(tmp_path, "wb");
  if (!fp) {
    perror("[TRAIN-CTC] fopen binary export failed");
    return 0;
  }
  CtcBinHeader hdr = {0};
  memcpy(hdr.magic, "CWSKCTC\0", 8);
  hdr.version = 11;
  hdr.n_params = (uint32_t)CTC10_N_PARAMS;
  hdr.val_acc = (float)phrase_acc;
  hdr.cer = (float)cer;
  int ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1 &&
            fwrite(m, sizeof(float), (size_t)CTC10_N_PARAMS, fp) ==
                (size_t)CTC10_N_PARAMS);
  if (!ok || ferror(fp) != 0 || fclose(fp) != 0) {
    fprintf(stderr, "[TRAIN-CTC] Failed writing %s\n", tmp_path);
    remove(tmp_path);
    return 0;
  }
  if (rename(tmp_path, path) != 0) {
    perror("[TRAIN-CTC] rename binary export failed");
    remove(tmp_path);
    return 0;
  }
  printf("[TRAIN-CTC] Exported %d params (v11 binary) to %s\n", CTC10_N_PARAMS,
         path);
  return 1;
}

static int load_ctc_binary(CtcNetV10 *m, const char *path) {
  FILE *fp = fopen(path, "rb");
  if (!fp)
    return 0;
  CtcBinHeader hdr;
  int ok = (fread(&hdr, sizeof(hdr), 1, fp) == 1 &&
            memcmp(hdr.magic, "CWSKCTC\0", 8) == 0 && hdr.version == 11 &&
            hdr.n_params == (uint32_t)CTC10_N_PARAMS &&
            fread(m, sizeof(float), (size_t)CTC10_N_PARAMS, fp) ==
                (size_t)CTC10_N_PARAMS);
  fclose(fp);
  if (ok)
    printf("[TRAIN-CTC] Loaded initial weights from %s (val_acc=%.2f%%, CER=%.2f%%)\n",
           path, hdr.val_acc, hdr.cer);
  return ok;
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
      int del = dp[j] + 1, ins = dp[j - 1] + 1, sub = prev + cost;
      int m = (del < ins) ? del : ins;
      dp[j] = (sub < m) ? sub : m;
      prev = tmp;
    }
  }
  return dp[lb];
}
static int is_pileup_rec(const CtcRec *r) {
  return (r->is_qrm != 0);
}
static int cmp_int_asc(const void *a, const void *b) {
  int ia = *(const int *)a, ib = *(const int *)b;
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
static int seek_64(FILE *fp, int64_t off) {
#ifdef _WIN32
  return _fseeki64(fp, off, SEEK_SET);
#else
  return fseeko(fp, (off_t)off, SEEK_SET);
#endif
}

static int load_record_subset(const CtcDataset *ds, const int *indices,
                              int count, CtcRec *buf) {
  int *sorted = malloc((size_t)count * sizeof(int));
  if (sorted) {
    memcpy(sorted, indices, (size_t)count * sizeof(int));
    qsort(sorted, (size_t)count, sizeof(int), cmp_int_asc);
  }
  const int *src = sorted ? sorted : indices;
  int ok = 1;
  for (int i = 0; i < count; i++) {
    int vidx = src[i];
    FILE *fp = ds->fp_a;
    int ridx = vidx;
    if (vidx >= ds->n_a && ds->fp_b && ds->n_b > 0) {
      fp = ds->fp_b;
      ridx = (vidx - ds->n_a) % ds->n_b;
    }
    int64_t off =
        (int64_t)sizeof(uint32_t) * 3 + (int64_t)ridx * (int64_t)sizeof(CtcRec);
    if (seek_64(fp, off) != 0 ||
        fread(&buf[i], sizeof(CtcRec), 1, fp) != 1) {
      fprintf(stderr, "[TRAIN-CTC] Failed reading record %d (offset %lld)\n",
              ridx, (long long)off);
      ok = 0;
      break;
    }
  }
  free(sorted);
  return ok;
}
static void eval_val_set(const CtcNetV10 *net, const CtcRec *buf, int n_val,
                         double *out_wacc, double *out_cacc, double *out_pacc,
                         double *out_cer) {
  int w_ok = 0, n_valid = 0, clean_ok = 0, clean_tot = 0, pileup_ok = 0,
      pileup_tot = 0, char_edits = 0, char_tot = 0;
#ifdef USE_GGML
  int checked_parity = 0, gpu_bad = 0;
#endif
  for (int base = 0; base < n_val; base += NN_GGML_MAX_BATCH) {
    int bsz =
        (n_val - base > NN_GGML_MAX_BATCH) ? NN_GGML_MAX_BATCH : (n_val - base);
    static float b_frames[NN_GGML_MAX_BATCH][CTC_MAX_FRAMES][NN_CTC_FEAT_DIM];
    static float b_logp[NN_GGML_MAX_BATCH][CTC_T][CTC_CLASSES];
    int b_nf[NN_GGML_MAX_BATCH] = {0};
    memset(b_frames, 0, (size_t)bsz * sizeof(b_frames[0]));
    for (int i = 0; i < bsz; i++) {
      const CtcRec *r = &buf[base + i];
      if (r->label_len > 0 && r->label_len <= CTC_MAX_LABEL &&
          r->n_frames >= 4 * r->label_len + 2) {
        int nf = (r->n_frames > CTC_MAX_FRAMES) ? CTC_MAX_FRAMES : r->n_frames;
        b_nf[i] = nf;
        memcpy(b_frames[i], r->frames,
               (size_t)nf * sizeof(float) * NN_CTC_FEAT_DIM);
      }
    }
    int gpu_ok = 0;
#ifdef USE_GGML
    if (!gpu_bad && nn_ggml_available())
      gpu_ok = nn_ggml_ctc_eval_batch(bsz, b_nf, b_frames, b_logp);
    if (gpu_ok && !checked_parity) {
      CtcCacheV10 *ref = calloc(1, sizeof(CtcCacheV10));
      float max_diff = 0.0f;
      int any_checked = 0;
      for (int i = 0; i < bsz && ref; i++) {
        if (b_nf[i] > 0) {
          any_checked = 1;
          int Tref = ctc_fwd(net, b_frames[i], b_nf[i], ref, NULL);
          for (int t = 0; t < Tref; t++)
            for (int c = 0; c < CTC_CLASSES; c++)
              if (ref->logp[t][c] > -15.0f) {
                float d = fabsf(ref->logp[t][c] - b_logp[i][t][c]);
                if (d > max_diff)
                  max_diff = d;
              }
        }
      }
      free(ref);
      if (any_checked) {
        if (max_diff > 0.15f) {
          printf("  [GGML-WARN] GPU vs CPU max logp diff = %.4f (falling "
                 "back to CPU)\n",
                 max_diff);
          gpu_ok = 0;
          gpu_bad = 1;
        }
        checked_parity = 1;
      }
    }
#endif
#pragma omp parallel reduction(+ : w_ok, n_valid, clean_ok, clean_tot,         \
                                   pileup_ok, pileup_tot, char_edits,          \
                                   char_tot)
    {
      CtcCacheV10 *ca = calloc(1, sizeof(CtcCacheV10));
#pragma omp for schedule(static)
      for (int i = 0; i < bsz; i++) {
        if (!ca || b_nf[i] <= 0)
          continue;
        const CtcRec *r = &buf[base + i];
        n_valid++;
        int is_pu = is_pileup_rec(r);
        if (is_pu)
          pileup_tot++;
        else
          clean_tot++;
        int T = (b_nf[i] > CTC_T) ? CTC_T : b_nf[i];
        if (gpu_ok)
          memcpy(ca->logp, b_logp[i], (size_t)T * sizeof(float) * CTC_CLASSES);
        else
          T = ctc_fwd(net, r->frames, r->n_frames, ca, NULL);
        int pred[CTC_MAX_LABEL];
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
  }
  *out_wacc = (n_valid > 0) ? (100.0 * w_ok / n_valid) : 0.0;
  *out_cacc = (clean_tot > 0) ? (100.0 * clean_ok / clean_tot) : 0.0;
  *out_pacc = (pileup_tot > 0) ? (100.0 * pileup_ok / pileup_tot) : 0.0;
  *out_cer = (char_tot > 0) ? (100.0 * char_edits / char_tot) : 100.0;
}

static int rec_koch_stage(const CtcRec *r) {
  static const char KOCH[38] = {
      'K', 'M', 'R', 'S', 'U', 'A', 'P', 'T', 'L', 'O', 'W', 'I', 'N',
      'J', 'E', 'F', '0', 'Y', 'V', 'G', '5', 'Q', '9', 'Z', 'H', '3',
      '8', 'B', '?', '4', '2', '7', 'C', '1', 'D', '6', 'X', '/'};
  static int rank_tbl[CTC_CLASSES];
  static int init_done = 0;
  if (!init_done) {
    for (int c = 0; c < CTC_CLASSES; c++)
      rank_tbl[c] = 13;
    for (int i = 0; i < 38; i++) {
      char ch = KOCH[i];
      int id = (ch >= 'A' && ch <= 'Z')
                   ? (ch - 'A')
                   : ((ch >= '0' && ch <= '9')
                          ? (26 + ch - '0')
                          : ((ch == '/') ? 36 : ((ch == '?') ? 37 : -1)));
      if (id >= 0 && id < CTC_CLASSES)
        rank_tbl[id] = i / 3;
    }
    init_done = 1;
  }
  int max_r = 0;
  for (int i = 0; i < r->label_len; i++) {
    int id = r->labels[i];
    if (id == NN_CTC_SPACE_ID && r->label_len > 13)
      return 13;
    if (id >= 0 && id < CTC_CLASSES && id != NN_CTC_SPACE_ID &&
        rank_tbl[id] > max_r)
      max_r = rank_tbl[id];
  }
  return max_r;
}

static int rec_is_hard_or_noisy(const CtcRec *r) {
  return (r->is_qrm || r->is_hard || r->snr_db < (float)NN_CFG_CURRIC_MIN_SNR);
}

static int should_train_rec(const CtcRec *r, int use_ft, int ep, int hard_focus,
                            int idx) {
  if (r->label_len <= 0 || r->label_len > CTC_MAX_LABEL ||
      r->n_frames < 4 * r->label_len + 2)
    return 0;
  if (!use_ft && ep <= 7 && rec_koch_stage(r) > (ep * 2))
    return 0;
  if (!use_ft && ep <= NN_CFG_CURRIC_CLEAN_EPOCHS && rec_is_hard_or_noisy(r))
    return 0;
  if (hard_focus && !rec_is_hard_or_noisy(r) && ((idx & 3) != 0))
    return 0;
  return 1;
}

int main(int argc, char **argv) {
  const char *data_path = "nn_ctc_data.bin", *mix_path = NULL,
             *export_ctc_path = NULL, *in_ctc_path = NULL, *out_ctc_path = NULL;
  int epochs = 28, bs = NN_CFG_CTC_BATCH_SIZE, max_recs = 0, finetune = 0;
  int hard_focus = 0, mix_pct = 15, pos_arg = 0;
  for (int a = 1; a < argc; a++) {
    if (strcmp(argv[a], "--export-ctc") == 0 && a + 1 < argc) {
      export_ctc_path = argv[++a];
    } else if (strcmp(argv[a], "--in-ctc") == 0 && a + 1 < argc) {
      in_ctc_path = argv[++a];
      finetune = 1;
    } else if (strcmp(argv[a], "--out-ctc") == 0 && a + 1 < argc) {
      out_ctc_path = argv[++a];
    } else if (strcmp(argv[a], "--finetune") == 0) {
      finetune = 1;
    } else if (strcmp(argv[a], "--hard-focus") == 0) {
      hard_focus = 1;
    } else if (strcmp(argv[a], "--mix") == 0 && a + 1 < argc) {
      mix_path = argv[++a];
    } else if (strcmp(argv[a], "--mix-pct") == 0 && a + 1 < argc) {
      mix_pct = atoi(argv[++a]);
      if (mix_pct < 1)
        mix_pct = 1;
      if (mix_pct > 50)
        mix_pct = 50;
    } else if (argv[a][0] == '-') {
      fprintf(stderr, "[TRAIN-CTC] Unknown or incomplete option: %s\n", argv[a]);
      return 1;
    } else if (pos_arg == 0) {
      data_path = argv[a];
      pos_arg++;
    } else if (pos_arg == 1) {
      epochs = atoi(argv[a]);
      if (epochs <= 0) {
        fprintf(stderr, "[TRAIN-CTC] Invalid epoch count: %s\n", argv[a]);
        return 1;
      }
      pos_arg++;
    } else if (pos_arg == 2) {
      max_recs = atoi(argv[a]);
      pos_arg++;
    } else {
      fprintf(stderr, "[TRAIN-CTC] Unexpected extra argument: %s\n", argv[a]);
      return 1;
    }
  }
  if (export_ctc_path) {
    if (!TRAIN_HAS_EXISTING_CTC || sizeof(NN_CTC_BLOB) != sizeof(CtcNetV10)) {
      fprintf(stderr, "[TRAIN-CTC] No compiled-in v10 nn_ctc_weights.h to export\n");
      return 1;
    }
    return export_ctc_binary((const CtcNetV10 *)NN_CTC_BLOB, export_ctc_path,
                             0.0, 0.0)
               ? 0
               : 1;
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
  int use_ft = (finetune &&
                ((in_ctc_path != NULL) ||
                 (TRAIN_HAS_EXISTING_CTC &&
                  sizeof(NN_CTC_BLOB) == sizeof(CtcNetV10))));
  if (finetune && !use_ft)
    printf("[TRAIN-CTC] Warning: --finetune requested but matching v10 weights "
           "not found; training from scratch\n");
  printf("[TRAIN-CTC] %s v11 on %d sequences (%d base + %d mix from %d real | "
         "max %d epochs, patience=%d)\n",
         use_ft ? "Fine-tuning" : "Training", n_tot, ds.n_a, ds.n_b_virtual,
         ds.n_b, epochs, NN_CFG_CTC_STOP_PATIENCE);
  int steps = epochs * (n_tr / bs);
  int warmup_steps = (n_tr / bs > 1)
                         ? (use_ft ? ((n_tr / bs) / 2) : ((n_tr / bs) * 3 / 2))
                         : 1;
  if (warmup_steps < 1)
    warmup_steps = 1;
  int step = 0, adam_step = 0;
  CtcNetV10 *net = calloc(1, sizeof(CtcNetV10));
  CtcNetV10 *best_net = calloc(1, sizeof(CtcNetV10));
  CtcNetV10 *grad = calloc(1, sizeof(CtcNetV10));
  CtcNetV10 *wd_net = calloc(1, sizeof(CtcNetV10));
  float *m1 = calloc(CTC10_N_PARAMS, sizeof(float));
  float *m2 = calloc(CTC10_N_PARAMS, sizeof(float));
  if (!net || !best_net || !grad || !wd_net || !m1 || !m2)
    return 1;
  for (int p = 0; p < CTC10_N_PARAMS; p++)
    ((float *)wd_net)[p] = 1.0f;
  memset(wd_net->bs1, 0, sizeof(wd_net->bs1));
  memset(wd_net->bs2, 0, sizeof(wd_net->bs2));
  memset(wd_net->lnf_g, 0, sizeof(wd_net->lnf_g));
  memset(wd_net->lnf_b, 0, sizeof(wd_net->lnf_b));
  memset(wd_net->bcls, 0, sizeof(wd_net->bcls));
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    CtcBlockV10 *bk = &wd_net->blk[b];
    memset(bk->ln1_g, 0, sizeof(bk->ln1_g));
    memset(bk->ln1_b, 0, sizeof(bk->ln1_b));
    memset(bk->bdw, 0, sizeof(bk->bdw));
    memset(bk->bpw, 0, sizeof(bk->bpw));
    memset(bk->ln2_g, 0, sizeof(bk->ln2_g));
    memset(bk->ln2_b, 0, sizeof(bk->ln2_b));
    memset(bk->bq, 0, sizeof(bk->bq));
    memset(bk->bk, 0, sizeof(bk->bk));
    memset(bk->bv, 0, sizeof(bk->bv));
    memset(bk->bo, 0, sizeof(bk->bo));
    memset(bk->rel_bias, 0, sizeof(bk->rel_bias));
    memset(bk->ln3_g, 0, sizeof(bk->ln3_g));
    memset(bk->ln3_b, 0, sizeof(bk->ln3_b));
    memset(bk->bf1, 0, sizeof(bk->bf1));
    memset(bk->bf2, 0, sizeof(bk->bf2));
  }
  const float *wd_mask = (const float *)wd_net;
  if (use_ft && in_ctc_path) {
    if (!load_ctc_binary(net, in_ctc_path)) {
      fprintf(stderr, "[TRAIN-CTC] Failed loading --in-ctc %s\n", in_ctc_path);
      return 1;
    }
  } else if (use_ft)
    memcpy(net, NN_CTC_BLOB, sizeof(CtcNetV10));
  else
    init_ctc_net(net, &rng);
  *best_net = *net;
#ifdef USE_GGML
  nn_ggml_init();
  nn_ggml_upload_weights((const float *)net, (size_t)CTC10_N_PARAMS);
#endif
  float *w = (float *)net, *g = (float *)grad;
  double best_wacc = -1.0, best_cer = 100.0, plateau_cer = 100.0;
  float lr_mult = use_ft ? NN_CFG_CTC_FINETUNE_LR_MULT : 1.0f;
  int no_improve_lr = 0, no_improve_stop = 0, epochs_ran = 0;
  if (use_ft) {
    double cacc = 0.0, pacc = 0.0;
    if (!load_record_subset(&ds, perm, n_val, chunk_buf))
      return 1;
    eval_val_set(net, chunk_buf, n_val, &best_wacc, &cacc, &pacc, &best_cer);
    plateau_cer = best_cer;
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
    double tr_loss = 0.0, live_loss_sum = 0.0;
    int tr_valid = 0, live_loss_cnt = 0, active_in_batch = 0;
    for (int c_start = 0; c_start < n_tr; c_start += CHUNK_RECS) {
      int c_len = n_tr - c_start;
      if (c_len > CHUNK_RECS)
        c_len = CHUNK_RECS;
      if (!load_record_subset(&ds, perm + n_val + c_start, c_len, chunk_buf))
        return 1;
      for (int i = c_len - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
        CtcRec tmp = chunk_buf[i];
        chunk_buf[i] = chunk_buf[j];
        chunk_buf[j] = tmp;
      }
#pragma omp parallel reduction(+ : tr_loss, tr_valid)
      {
        CtcNetV10 *lg = calloc(1, sizeof(CtcNetV10));
        CtcCacheV10 *ca = calloc(1, sizeof(CtcCacheV10));
        float dlogits[CTC_T][CTC_CLASSES];
        float jframes[CTC_MAX_FRAMES][NN_CTC_FEAT_DIM];
        for (int s = 0; s + bs <= c_len; s += bs) {
          float th_loss = 0.0f;
          int th_valid = 0;
#pragma omp single
          {
            memset(grad, 0, sizeof(CtcNetV10));
            active_in_batch = 0;
            for (int k = 0; k < bs; k++) {
              if (should_train_rec(&chunk_buf[s + k], use_ft, ep, hard_focus,
                                   s + k))
                active_in_batch++;
            }
            if (active_in_batch < 1)
              active_in_batch = 1;
          }
          if (lg)
            memset(lg, 0, sizeof(CtcNetV10));
#pragma omp for schedule(dynamic, 4)
          for (int i = 0; i < bs; i++) {
            if (!lg || !ca)
              continue;
            uint32_t lrng =
                0x9E3779B9u ^ (uint32_t)((step + 1) * 747796405u + s + i);
            const CtcRec *r = &chunk_buf[s + i];
            if (!should_train_rec(r, use_ft, ep, hard_focus, s + i))
              continue;
            int nf =
                (r->n_frames > CTC_MAX_FRAMES) ? CTC_MAX_FRAMES : r->n_frames;
            int shift = (nf + 4 <= CTC_MAX_FRAMES)
                            ? (int)(rng_next(&lrng) % 5u)
                            : 0;
            if (shift > 0)
              memset(jframes, 0, (size_t)shift * sizeof(jframes[0]));
            for (int t = 0; t < nf; t++)
              for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
                jframes[t + shift][c] = r->frames[t][c] + rand_n(&lrng) * 0.008f;
            nf += shift;
            float phi_c = ((float)(rng_next(&lrng) & 0xFFFFFFu) / 16777216.0f) *
                          6.2831853f;
            float cc = cosf(phi_c), sc_p = sinf(phi_c);
            for (int t = 0; t < nf; t++) {
              for (int k = 0; k < 5; k++) {
                float iv = jframes[t][16 + 2 * k],
                      qv = jframes[t][16 + 2 * k + 1];
                jframes[t][16 + 2 * k] = iv * cc - qv * sc_p;
                jframes[t][16 + 2 * k + 1] = iv * sc_p + qv * cc;
              }
              for (int k = 0; k < 4; k++) {
                float iv = jframes[t][28 + 2 * k],
                      qv = jframes[t][28 + 2 * k + 1];
                jframes[t][28 + 2 * k] = iv * cc - qv * sc_p;
                jframes[t][28 + 2 * k + 1] = iv * sc_p + qv * cc;
              }
              for (int k = 0; k < 5; k++) {
                float iv = jframes[t][36 + 2 * k],
                      qv = jframes[t][36 + 2 * k + 1];
                jframes[t][36 + 2 * k] = iv * cc - qv * sc_p;
                jframes[t][36 + 2 * k + 1] = iv * sc_p + qv * cc;
              }
            }
            int T = ctc_fwd(net, jframes, nf, ca, &lrng);
            float l =
                ctc_loss_and_grad(ca, T, r->labels, r->label_len, dlogits);
            if (l > 0.0f) {
              tr_loss += l;
              tr_valid++;
              th_loss += l;
              th_valid++;
              ctc_bwd(net, lg, jframes, nf, T, ca, dlogits,
                      1.0f / (float)active_in_batch);
            }
          }
#pragma omp critical
          {
            if (lg)
              for (int p = 0; p < CTC10_N_PARAMS; p++)
                g[p] += ((float *)lg)[p];
            live_loss_sum += (double)th_loss;
            live_loss_cnt += th_valid;
          }
#pragma omp barrier
#pragma omp single
          {
            step++;
            adam_step++;
            if ((step % 16) == 0) {
              printf("  [ep %d/%d | step %d/%d | loss=%.3f]\r", ep, epochs,
                     step, steps,
                     (live_loss_cnt > 0) ? (live_loss_sum / live_loss_cnt)
                                         : 0.0);
              fflush(stdout);
            }
            float peak_lr = NN_CFG_CTC_PEAK_LR * lr_mult,
                  min_lr = NN_CFG_CTC_MIN_LR;
            if (peak_lr < min_lr)
              peak_lr = min_lr;
            float lr =
                (step <= warmup_steps)
                    ? (min_lr +
                       (peak_lr - min_lr) * ((float)step / (float)warmup_steps))
                    : (min_lr +
                       0.5f * (peak_lr - min_lr) *
                           (1.0f +
                            cosf((float)M_PI *
                                 fminf(1.0f,
                                       (float)(step - warmup_steps) /
                                           (float)((steps - warmup_steps > 1)
                                                       ? (steps - warmup_steps)
                                                       : 1)))));
            float bc1 = 1.0f - powf(0.9f, (float)adam_step),
                  bc2 = 1.0f - powf(0.999f, (float)adam_step);
            float gnorm = 0.0f;
            for (int p = 0; p < CTC10_N_PARAMS; p++)
              gnorm += g[p] * g[p];
            gnorm = sqrtf(gnorm);
            if (isfinite(gnorm) && gnorm > 0.0f) {
              float gscale = (gnorm > NN_CFG_CTC_GRAD_CLIP)
                                 ? (NN_CFG_CTC_GRAD_CLIP / gnorm)
                                 : 1.0f;
              for (int p = 0; p < CTC10_N_PARAMS; p++) {
                float gp = g[p] * gscale;
                w[p] *= (1.0f - lr * NN_CFG_CTC_WEIGHT_DECAY * wd_mask[p]);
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
#ifdef USE_GGML
    nn_ggml_upload_weights((const float *)net, (size_t)CTC10_N_PARAMS);
#endif
    double wacc = 0.0, cacc = 0.0, pacc = 0.0, cer = 0.0;
    if (!load_record_subset(&ds, perm, n_val, chunk_buf))
      return 1;
    eval_val_set(net, chunk_buf, n_val, &wacc, &cacc, &pacc, &cer);
    int full_alpha = (use_ft || ep >= 8);
    int improved_wacc = (wacc > best_wacc + 0.12),
        improved_cer = (cer + 0.08 < plateau_cer);
    if (cer < best_cer || (cer <= best_cer + 0.05 && wacc > best_wacc)) {
      best_cer = cer;
      best_wacc = wacc;
      *best_net = *net;
      if (out_ctc_path)
        export_ctc_binary(best_net, out_ctc_path, best_wacc, best_cer);
      else
        export_ctc_binary(best_net, "nn_ctc_weights.ctc", best_wacc, best_cer);
    }
    if (!full_alpha || improved_cer) {
      plateau_cer = cer;
      no_improve_lr = 0;
    } else if (++no_improve_lr >= NN_CFG_CTC_LR_PATIENCE &&
               lr_mult > 0.0625f) {
      lr_mult *= 0.5f;
      no_improve_lr = 0;
      *net = *best_net;
      memset(m1, 0, CTC10_N_PARAMS * sizeof(float));
      memset(m2, 0, CTC10_N_PARAMS * sizeof(float));
      adam_step = 0;
      printf("  [TRAIN-CTC] CER plateau -> halving LR mult to %.3f "
             "(val_acc=%.2f%%, best_cer=%.2f%%)\n",
             lr_mult, best_wacc, best_cer);
    }
    if (!full_alpha || improved_wacc || improved_cer)
      no_improve_stop = 0;
    else if (use_ft || ep >= NN_CFG_CTC_MIN_EPOCHS)
      no_improve_stop++;
    printf("Epoch %2d/%d | n=%d | loss=%.3f | val_acc=%.2f%% (clean=%.2f%% "
           "pileup=%.2f%%) | CER=%.2f%% (best_cer=%.2f%%)          \n",
           ep, epochs, tr_valid, (tr_valid > 0) ? (tr_loss / tr_valid) : 0.0, wacc, cacc,
           pacc, cer, best_cer);
    fflush(stdout);
    if (no_improve_stop >= NN_CFG_CTC_STOP_PATIENCE) {
      printf("[TRAIN-CTC] Early stopping at epoch %d/%d (best val_acc=%.2f%%, "
             "best CER=%.2f%%)\n",
             ep, epochs, best_wacc, best_cer);
      break;
    }
  }
  int exp_ok = out_ctc_path
                   ? export_ctc_binary(best_net, out_ctc_path, best_wacc, best_cer)
                   : (export_ctc_header(best_net, "nn_ctc_weights.h", n_tot,
                                        epochs_ran, best_wacc) &&
                      export_ctc_binary(best_net, "nn_ctc_weights.ctc",
                                        best_wacc, best_cer));
#ifdef USE_GGML
  nn_ggml_shutdown();
#endif
  if (ds.fp_a)
    fclose(ds.fp_a);
  if (ds.fp_b)
    fclose(ds.fp_b);
  free(wd_net);
  free(m1);
  free(m2);
  free(grad);
  free(best_net);
  free(net);
  free(perm);
  free(chunk_buf);
  return exp_ok ? 0 : 1;
}
