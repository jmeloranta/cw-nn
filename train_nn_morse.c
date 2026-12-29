#define _DEFAULT_SOURCE
#include "nn_morse.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *encode_symbol(char c) {
  static const struct {
    char ch;
    const char *m;
  } tbl[] = {{'A', ".-"},    {'B', "-..."},  {'C', "-.-."},  {'D', "-.."},
             {'E', "."},     {'F', "..-."},  {'G', "--."},   {'H', "...."},
             {'I', ".."},    {'J', ".---"},  {'K', "-.-"},   {'L', ".-.."},
             {'M', "--"},    {'N', "-."},    {'O', "---"},   {'P', ".--."},
             {'Q', "--.-"},  {'R', ".-."},   {'S', "..."},   {'T', "-"},
             {'U', "..-"},   {'V', "...-"},  {'W', ".--"},   {'X', "-..-"},
             {'Y', "-.--"},  {'Z', "--.."},  {'0', "-----"}, {'1', ".----"},
             {'2', "..---"}, {'3', "...--"}, {'4', "....-"}, {'5', "....."},
             {'6', "-...."}, {'7', "--..."}, {'8', "---.."}, {'9', "----."},
             {'/', "-..-."}, {'?', "..--.."}};
  for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++)
    if (tbl[i].ch == c)
      return tbl[i].m;
  return NULL;
}

#define D_W1 (NN_C1_CH * 3 * NN_FEAT_DIM)
#define D_W2 (NN_C2_CH * 3 * NN_C1_CH)
#define D_W3 (NN_C3_CH * 3 * NN_C2_CH)
#define D_WH (NN_HID_DIM * NN_POOL_DIM)
#define D_WM (NN_MARK_CLASSES * NN_HID_DIM)
#define D_WG (NN_GAP_CLASSES * NN_HID_DIM)
#define D_WC (NN_CHAR_CLASSES * NN_HID_DIM)
#define D_WTC1 (NN_TONE_CH * 3 * NN_FEAT_DIM)
#define D_WTC2 (NN_TONE_CH * 3 * NN_TONE_CH)
#define D_WTO (NN_TONE_CH * 2)
#define N_PARAMS                                                               \
  (D_W1 + NN_C1_CH + D_W2 + NN_C2_CH + D_W3 + NN_C3_CH + D_WH + NN_HID_DIM +   \
   D_WM + NN_MARK_CLASSES + D_WG + NN_GAP_CLASSES + D_WC + NN_CHAR_CLASSES +   \
   D_WTC1 + NN_TONE_CH + D_WTC2 + NN_TONE_CH + D_WTO + 1)

typedef struct {
  int32_t mark_y, gap_y, tone_y, char_y;
  float tf_mark[NN_TIMING_DIM], tf_gap[NN_TIMING_DIM];
  float x_mark[NN_WIN_TICKS][NN_FEAT_DIM], x_gap[NN_WIN_TICKS][NN_FEAT_DIM];
  float x_tone[NN_TONE_WIN][NN_FEAT_DIM];
} ElemRec;

typedef struct {
  float w1[NN_C1_CH][3][NN_FEAT_DIM], b1[NN_C1_CH], w2[NN_C2_CH][3][NN_C1_CH],
      b2[NN_C2_CH], w3[NN_C3_CH][3][NN_C2_CH], b3[NN_C3_CH],
      wh[NN_HID_DIM][NN_POOL_DIM], bh[NN_HID_DIM],
      wm[NN_MARK_CLASSES][NN_HID_DIM], bm[NN_MARK_CLASSES],
      wg[NN_GAP_CLASSES][NN_HID_DIM], bg[NN_GAP_CLASSES],
      wc[NN_CHAR_CLASSES][NN_HID_DIM], bc[NN_CHAR_CLASSES],
      wtc1[NN_TONE_CH][3][NN_FEAT_DIM], btc1[NN_TONE_CH],
      wtc2[NN_TONE_CH][3][NN_TONE_CH], btc2[NN_TONE_CH], wto[NN_TONE_CH * 2],
      bto;
} Net;
_Static_assert(sizeof(Net) == N_PARAMS * sizeof(float), "Net padding");

typedef struct {
  float c1[NN_WIN_TICKS][NN_C1_CH], c2[NN_WIN_TICKS][NN_C2_CH],
      c3[NN_WIN_TICKS][NN_C3_CH], pool[NN_POOL_DIM], hid[NN_HID_DIM];
  int mx_t[NN_C3_CH];
} Cache;

static const char CHAR_ALPHA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/?";
static char g_char_pats[NN_CHAR_CLASSES][8];

static void init_char_pats(void) {
  for (int c = 0; c < NN_CHAR_CLASSES; c++) {
    const char *p = encode_symbol(CHAR_ALPHA[c]);
    snprintf(g_char_pats[c], sizeof(g_char_pats[c]), "%s", p ? p : "");
  }
}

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
static inline float rand_n(uint32_t *s) {
  return (rand_u(s) + rand_u(s) + rand_u(s) - 1.5f) * 2.0f;
}
static inline float lrelu(float x) { return x > 0.0f ? x : 0.05f * x; }
static inline float dlrelu(float y) { return y > 0.0f ? 1.0f : 0.05f; }

static void init_net(Net *m, uint32_t *rng) {
  memset(m, 0, sizeof(*m));
  for (int i = 0; i < D_W1; i++)
    ((float *)m->w1)[i] = rand_n(rng) * sqrtf(2.0f / (3 * NN_FEAT_DIM));
  for (int i = 0; i < D_W2; i++)
    ((float *)m->w2)[i] = rand_n(rng) * sqrtf(2.0f / (3 * NN_C1_CH));
  for (int i = 0; i < D_W3; i++)
    ((float *)m->w3)[i] = rand_n(rng) * sqrtf(2.0f / (3 * NN_C2_CH));
  for (int i = 0; i < D_WH; i++)
    ((float *)m->wh)[i] = rand_n(rng) * sqrtf(2.0f / NN_POOL_DIM);
  for (int i = 0; i < D_WM; i++)
    ((float *)m->wm)[i] = rand_n(rng) * sqrtf(1.0f / NN_HID_DIM);
  for (int i = 0; i < D_WG; i++)
    ((float *)m->wg)[i] = rand_n(rng) * sqrtf(1.0f / NN_HID_DIM);
  for (int i = 0; i < D_WC; i++)
    ((float *)m->wc)[i] = rand_n(rng) * sqrtf(1.0f / NN_HID_DIM);
  for (int i = 0; i < D_WTC1; i++)
    ((float *)m->wtc1)[i] = rand_n(rng) * sqrtf(2.0f / (3 * NN_FEAT_DIM));
  for (int i = 0; i < D_WTC2; i++)
    ((float *)m->wtc2)[i] = rand_n(rng) * sqrtf(2.0f / (3 * NN_TONE_CH));
  for (int i = 0; i < D_WTO; i++)
    m->wto[i] = rand_n(rng) * sqrtf(1.0f / D_WTO);
}
static void softmax_lp(float *lp, int n) {
  float mx = lp[0], se = 0.0f;
  for (int i = 1; i < n; i++)
    if (lp[i] > mx)
      mx = lp[i];
  for (int i = 0; i < n; i++)
    se += expf(lp[i] - mx);
  float lz = mx + logf(se + 1e-12f);
  for (int i = 0; i < n; i++)
    lp[i] -= lz;
}

static int resolve_char_target(const ElemRec *r) {
  if (r->mark_y == 2)
    return -1;
  if (r->char_y >= 0 && r->char_y < NN_CHAR_CLASSES)
    return r->char_y;
  if (r->char_y == -1)
    return -1;
  float dah_th = 0.66f;
  char pat[8] = {0};
  int elems = 0;
  for (int k = 5; k >= 0; k--) {
    float d = r->tf_mark[2 + 2 * k];
    if (d <= 0.05f)
      continue;
    if (elems > 0) {
      float g = r->tf_mark[2 + 2 * k + 1];
      if (g > 0.42f) {
        elems = 0;
        memset(pat, 0, sizeof(pat));
      }
    }
    if (elems < 6)
      pat[elems++] = (d >= dah_th) ? '-' : '.';
  }
  if (elems < 1 || elems > 6)
    return -1;
  for (int c = 0; c < NN_CHAR_CLASSES; c++) {
    if (strcmp(g_char_pats[c], pat) == 0)
      return c;
  }
  return -1;
}

static void fwd_head(const Net *m, const float x[NN_WIN_TICKS][NN_FEAT_DIM],
                     const float tf[NN_TIMING_DIM], const float *wh_cls,
                     const float *bh_cls, int n_cls, Cache *ca, float *out_lp) {
  for (int t = 0; t < NN_WIN_TICKS; t++)
    for (int o = 0; o < NN_C1_CH; o++) {
      float a = m->b1[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_FEAT_DIM; c++)
            a += m->w1[o][k][c] * x[ti][c];
      }
      ca->c1[t][o] = lrelu(a);
    }
  for (int t = 0; t < NN_WIN_TICKS; t++)
    for (int o = 0; o < NN_C2_CH; o++) {
      float a = m->b2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 2;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_C1_CH; c++)
            a += m->w2[o][k][c] * ca->c1[ti][c];
      }
      ca->c2[t][o] = lrelu(a);
    }
  for (int o = 0; o < NN_C3_CH; o++) {
    float avg_rec = 0.0f, avg_ctx = 0.0f, mx = -1e9f;
    ca->mx_t[o] = 16;
    for (int t = 0; t < NN_WIN_TICKS; t++) {
      float a = m->b3[o];
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 4;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_C2_CH; c++)
            a += m->w3[o][k][c] * ca->c2[ti][c];
      }
      ca->c3[t][o] = lrelu(a);
      if (t >= 24)
        avg_rec += ca->c3[t][o] * 0.125f;
      else if (t >= 12)
        avg_ctx += ca->c3[t][o] * (1.0f / 12.0f);
      if (t >= 16 && ca->c3[t][o] > mx) {
        mx = ca->c3[t][o];
        ca->mx_t[o] = t;
      }
    }
    ca->pool[o] = avg_rec;
    ca->pool[NN_C3_CH + o] = avg_ctx;
    ca->pool[NN_C3_CH * 2 + o] = mx;
  }
  memcpy(ca->pool + NN_C3_CH * 3, tf, sizeof(float) * NN_TIMING_DIM);
  for (int h = 0; h < NN_HID_DIM; h++) {
    float a = m->bh[h];
    for (int j = 0; j < NN_POOL_DIM; j++)
      a += m->wh[h][j] * ca->pool[j];
    ca->hid[h] = lrelu(a);
  }
  for (int c = 0; c < n_cls; c++) {
    float a = bh_cls[c];
    for (int h = 0; h < NN_HID_DIM; h++)
      a += wh_cls[c * NN_HID_DIM + h] * ca->hid[h];
    out_lp[c] = a;
  }
  softmax_lp(out_lp, n_cls);
}

static void fwd_cls_from_hid(const float hid[NN_HID_DIM], const float *wh_cls,
                             const float *bh_cls, int n_cls, float *out_lp) {
  for (int c = 0; c < n_cls; c++) {
    float a = bh_cls[c];
    for (int h = 0; h < NN_HID_DIM; h++)
      a += wh_cls[c * NN_HID_DIM + h] * hid[h];
    out_lp[c] = a;
  }
  softmax_lp(out_lp, n_cls);
}

static float fwd_tone(const Net *m, const float x[NN_TONE_WIN][NN_FEAT_DIM],
                      float h1[NN_TONE_WIN][NN_TONE_CH],
                      float h2[NN_TONE_WIN][NN_TONE_CH]) {
  for (int t = 0; t < NN_TONE_WIN; t++)
    for (int o = 0; o < NN_TONE_CH; o++) {
      float a = m->btc1[o];
      for (int k = 0; k < 3; k++) {
        int ti = t - k;
        if ((unsigned)ti < NN_TONE_WIN)
          for (int c = 0; c < NN_FEAT_DIM; c++)
            a += m->wtc1[o][k][c] * x[ti][c];
      }
      h1[t][o] = lrelu(a);
    }
  for (int t = 0; t < NN_TONE_WIN; t++)
    for (int o = 0; o < NN_TONE_CH; o++) {
      float a = m->btc2[o];
      for (int k = 0; k < 3; k++) {
        int ti = t - k * 2;
        if ((unsigned)ti < NN_TONE_WIN)
          for (int c = 0; c < NN_TONE_CH; c++)
            a += m->wtc2[o][k][c] * h1[ti][c];
      }
      h2[t][o] = lrelu(a);
    }
  float z = m->bto;
  for (int o = 0; o < NN_TONE_CH; o++)
    z += m->wto[o] * h2[NN_TONE_WIN - 1][o] +
         m->wto[NN_TONE_CH + o] * h2[NN_TONE_WIN - 3][o];
  if (z < -16.0f)
    z = -16.0f;
  if (z > 16.0f)
    z = 16.0f;
  return 1.0f / (1.0f + expf(-z));
}

static void bwd_head_joint(const Net *m, Net *g,
                           const float x[NN_WIN_TICKS][NN_FEAT_DIM],
                           const Cache *ca, const float *lp1, int tgt1,
                           const float *m_w1, float *g_w1, float *g_b1,
                           int n_cls1, float scale1, const float *lp2, int tgt2,
                           const float *m_w2, float *g_w2, float *g_b2,
                           int n_cls2, float scale2) {
  float dhid[NN_HID_DIM] = {0}, dpool[NN_POOL_DIM] = {0};
  for (int c = 0; c < n_cls1; c++) {
    float dl = (expf(lp1[c]) - (c == tgt1 ? 1.0f : 0.0f)) * scale1;
    g_b1[c] += dl;
    for (int h = 0; h < NN_HID_DIM; h++) {
      g_w1[c * NN_HID_DIM + h] += dl * ca->hid[h];
      dhid[h] += dl * m_w1[c * NN_HID_DIM + h];
    }
  }
  if (lp2 && tgt2 >= 0 && tgt2 < n_cls2) {
    for (int c = 0; c < n_cls2; c++) {
      float dl = (expf(lp2[c]) - (c == tgt2 ? 1.0f : 0.0f)) * scale2;
      g_b2[c] += dl;
      for (int h = 0; h < NN_HID_DIM; h++) {
        g_w2[c * NN_HID_DIM + h] += dl * ca->hid[h];
        dhid[h] += dl * m_w2[c * NN_HID_DIM + h];
      }
    }
  }
  for (int h = 0; h < NN_HID_DIM; h++) {
    float dh = dhid[h] * dlrelu(ca->hid[h]);
    g->bh[h] += dh;
    for (int j = 0; j < NN_POOL_DIM; j++) {
      g->wh[h][j] += dh * ca->pool[j];
      dpool[j] += dh * m->wh[h][j];
    }
  }
  float dc3[NN_WIN_TICKS][NN_C3_CH] = {{0}},
        dc2[NN_WIN_TICKS][NN_C2_CH] = {{0}},
        dc1[NN_WIN_TICKS][NN_C1_CH] = {{0}};
  for (int o = 0; o < NN_C3_CH; o++) {
    for (int t = 24; t < NN_WIN_TICKS; t++)
      dc3[t][o] += dpool[o] * 0.125f;
    for (int t = 12; t < 24; t++)
      dc3[t][o] += dpool[NN_C3_CH + o] * (1.0f / 12.0f);
    dc3[ca->mx_t[o]][o] += dpool[NN_C3_CH * 2 + o];
  }
  for (int t = 0; t < NN_WIN_TICKS; t++)
    for (int o = 0; o < NN_C3_CH; o++) {
      float dh = dc3[t][o] * dlrelu(ca->c3[t][o]);
      g->b3[o] += dh;
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 4;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_C2_CH; c++) {
            g->w3[o][k][c] += dh * ca->c2[ti][c];
            dc2[ti][c] += dh * m->w3[o][k][c];
          }
      }
    }
  for (int t = 0; t < NN_WIN_TICKS; t++)
    for (int o = 0; o < NN_C2_CH; o++) {
      float dh = dc2[t][o] * dlrelu(ca->c2[t][o]);
      g->b2[o] += dh;
      for (int k = 0; k < 3; k++) {
        int ti = t + (k - 1) * 2;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_C1_CH; c++) {
            g->w2[o][k][c] += dh * ca->c1[ti][c];
            dc1[ti][c] += dh * m->w2[o][k][c];
          }
      }
    }
  for (int t = 0; t < NN_WIN_TICKS; t++)
    for (int o = 0; o < NN_C1_CH; o++) {
      float dh = dc1[t][o] * dlrelu(ca->c1[t][o]);
      g->b1[o] += dh;
      for (int k = 0; k < 3; k++) {
        int ti = t + k - 1;
        if ((unsigned)ti < NN_WIN_TICKS)
          for (int c = 0; c < NN_FEAT_DIM; c++)
            g->w1[o][k][c] += dh * x[ti][c];
      }
    }
}

static void rotate_probe5_iq(float *feat, float cos_p, float sin_p) {
  for (int k = 0; k < 5; k++) {
    float i_val = feat[16 + 2 * k];
    float q_val = feat[16 + 2 * k + 1];
    feat[16 + 2 * k] = i_val * cos_p - q_val * sin_p;
    feat[16 + 2 * k + 1] = i_val * sin_p + q_val * cos_p;
  }
}

static void step_sample(const Net *m, Net *g, const ElemRec *r, uint32_t *rng,
                        float inv_bs) {
  float xm[NN_WIN_TICKS][NN_FEAT_DIM], xg[NN_WIN_TICKS][NN_FEAT_DIM],
      xt[NN_TONE_WIN][NN_FEAT_DIM], tfm[NN_TIMING_DIM], tfg[NN_TIMING_DIM];
  for (int t = 0; t < NN_WIN_TICKS; t++)
    for (int c = 0; c < NN_FEAT_DIM; c++) {
      xm[t][c] = r->x_mark[t][c] + rand_n(rng) * 0.015f;
      xg[t][c] = r->x_gap[t][c] + rand_n(rng) * 0.015f;
    }
  float phi_m = rand_u(rng) * 6.2831853f;
  float cm = cosf(phi_m), sm = sinf(phi_m);
  for (int t = 0; t < NN_WIN_TICKS; t++)
    rotate_probe5_iq(xm[t], cm, sm);
  float phi_g = rand_u(rng) * 6.2831853f;
  float cg = cosf(phi_g), sg = sinf(phi_g);
  for (int t = 0; t < NN_WIN_TICKS; t++)
    rotate_probe5_iq(xg[t], cg, sg);

  /* QSB trough / noise-blanker hit masking on 1-2 ticks */
  if (rand_u(rng) < 0.45f) {
    int mw = 1 + (int)(rng_next(rng) & 1u);
    int mt = 4 + (int)(rng_next(rng) % (uint32_t)(NN_WIN_TICKS - mw - 6));
    float att = 0.20f + 0.25f * rand_u(rng);
    for (int dt = 0; dt < mw; dt++) {
      xm[mt + dt][0] *= att;
      for (int b = 4; b < 9; b++)
        xm[mt + dt][b] *= att;
      xm[mt + dt][15] *= att;
    }
  }
  for (int t = 0; t < NN_TONE_WIN; t++)
    for (int c = 0; c < NN_FEAT_DIM; c++)
      xt[t][c] = r->x_tone[t][c] + rand_n(rng) * 0.015f;
  float phi_t = rand_u(rng) * 6.2831853f;
  float ct = cosf(phi_t), st_p = sinf(phi_t);
  for (int t = 0; t < NN_TONE_WIN; t++)
    rotate_probe5_iq(xt[t], ct, st_p);

  int char_y = resolve_char_target(r);
  for (int i = 0; i < NN_TIMING_DIM; i++) {
    tfm[i] = r->tf_mark[i] + ((i >= 2) ? rand_n(rng) * 0.012f : 0.0f);
    tfg[i] = r->tf_gap[i] +
             ((i >= 2 && r->tf_gap[i] > 0.0f) ? rand_n(rng) * 0.012f : 0.0f);
  }
  if (rand_u(rng) < 0.08f)
    memset(tfm + 2, 0, sizeof(float) * (NN_TIMING_DIM - 2));
  if (rand_u(rng) < 0.20f) {
    float g0 = tfg[3];
    memset(tfg + 2, 0, sizeof(float) * (NN_TIMING_DIM - 2));
    tfg[3] = g0;
  }
  Cache ca;
  float mlp[NN_MARK_CLASSES], glp[NN_GAP_CLASSES], clp[NN_CHAR_CLASSES],
      h1[NN_TONE_WIN][NN_TONE_CH], h2[NN_TONE_WIN][NN_TONE_CH];
  float mw = (r->mark_y == 2) ? 1.25f : 1.0f;
  float gw = (r->gap_y == 2) ? 1.20f : 1.0f;
  fwd_head(m, xm, tfm, (const float *)m->wm, m->bm, NN_MARK_CLASSES, &ca, mlp);
  if (char_y >= 0)
    fwd_cls_from_hid(ca.hid, (const float *)m->wc, m->bc, NN_CHAR_CLASSES, clp);
  bwd_head_joint(m, g, xm, &ca, mlp, r->mark_y, (const float *)m->wm,
                 (float *)g->wm, g->bm, NN_MARK_CLASSES, inv_bs * mw,
                 (char_y >= 0) ? clp : NULL, char_y, (const float *)m->wc,
                 (float *)g->wc, g->bc, NN_CHAR_CLASSES, inv_bs * 0.85f);
  fwd_head(m, xg, tfg, (const float *)m->wg, m->bg, NN_GAP_CLASSES, &ca, glp);
  bwd_head_joint(m, g, xg, &ca, glp, r->gap_y, (const float *)m->wg,
                 (float *)g->wg, g->bg, NN_GAP_CLASSES, inv_bs * gw, NULL, -1,
                 NULL, NULL, NULL, 0, 0.0f);
  float pt = fwd_tone(m, xt, h1, h2), dz = (pt - (float)r->tone_y) * inv_bs;
  g->bto += dz;
  float dh2[NN_TONE_WIN][NN_TONE_CH] = {{0}},
        dh1[NN_TONE_WIN][NN_TONE_CH] = {{0}};
  for (int o = 0; o < NN_TONE_CH; o++) {
    g->wto[o] += dz * h2[NN_TONE_WIN - 1][o];
    g->wto[NN_TONE_CH + o] += dz * h2[NN_TONE_WIN - 3][o];
    dh2[NN_TONE_WIN - 1][o] += dz * m->wto[o];
    dh2[NN_TONE_WIN - 3][o] += dz * m->wto[NN_TONE_CH + o];
  }
  for (int t = 0; t < NN_TONE_WIN; t++)
    for (int o = 0; o < NN_TONE_CH; o++) {
      float dh = dh2[t][o] * dlrelu(h2[t][o]);
      g->btc2[o] += dh;
      for (int k = 0; k < 3; k++) {
        int ti = t - k * 2;
        if ((unsigned)ti < NN_TONE_WIN)
          for (int c = 0; c < NN_TONE_CH; c++) {
            g->wtc2[o][k][c] += dh * h1[ti][c];
            dh1[ti][c] += dh * m->wtc2[o][k][c];
          }
      }
    }
  for (int t = 0; t < NN_TONE_WIN; t++)
    for (int o = 0; o < NN_TONE_CH; o++) {
      float dh = dh1[t][o] * dlrelu(h1[t][o]);
      g->btc1[o] += dh;
      for (int k = 0; k < 3; k++) {
        int ti = t - k;
        if ((unsigned)ti < NN_TONE_WIN)
          for (int c = 0; c < NN_FEAT_DIM; c++)
            g->wtc1[o][k][c] += dh * xt[ti][c];
      }
    }
}

static void export_arr(FILE *fp, const char *decl, const float *a, int n) {
  fprintf(fp, "%s = {", decl);
  for (int i = 0; i < n; i++)
    fprintf(fp, "%.8ef%s", a[i], i + 1 < n ? "," : "");
  fprintf(fp, "};\n");
}

static void export_header(const Net *m, const char *path, int n_tot, int epochs,
                          double tone_acc, double mark_acc, double gap_acc,
                          double char_acc) {
  FILE *fp = fopen(path, "w");
  if (!fp)
    return;
  char d[128];
  fprintf(fp,
          "// Trained on %d samples (%d epochs) | val: tone=%.2f%% "
          "mark=%.2f%% gap=%.2f%% char=%.2f%%\n"
          "#ifndef NN_WEIGHTS_H\n#define NN_WEIGHTS_H\n#define "
          "NN_WEIGHTS_VERSION 12\n#pragma GCC diagnostic push\n#pragma GCC "
          "diagnostic ignored %c-Wmissing-braces%c\n\nstatic const int "
          "NN_HAS_WEIGHTS = 1;\n",
          n_tot, epochs, tone_acc, mark_acc, gap_acc, char_acc, '"', '"');
  snprintf(d, sizeof(d), "static const float W_C1[%d][3][%d]", NN_C1_CH,
           NN_FEAT_DIM);
  export_arr(fp, d, (const float *)m->w1, D_W1);
  snprintf(d, sizeof(d), "static const float B_C1[%d]", NN_C1_CH);
  export_arr(fp, d, m->b1, NN_C1_CH);
  snprintf(d, sizeof(d), "static const float W_C2[%d][3][%d]", NN_C2_CH,
           NN_C1_CH);
  export_arr(fp, d, (const float *)m->w2, D_W2);
  snprintf(d, sizeof(d), "static const float B_C2[%d]", NN_C2_CH);
  export_arr(fp, d, m->b2, NN_C2_CH);
  snprintf(d, sizeof(d), "static const float W_C3[%d][3][%d]", NN_C3_CH,
           NN_C2_CH);
  export_arr(fp, d, (const float *)m->w3, D_W3);
  snprintf(d, sizeof(d), "static const float B_C3[%d]", NN_C3_CH);
  export_arr(fp, d, m->b3, NN_C3_CH);
  snprintf(d, sizeof(d), "static const float W_H[%d][%d]", NN_HID_DIM,
           NN_POOL_DIM);
  export_arr(fp, d, (const float *)m->wh, D_WH);
  snprintf(d, sizeof(d), "static const float B_H[%d]", NN_HID_DIM);
  export_arr(fp, d, m->bh, NN_HID_DIM);
  snprintf(d, sizeof(d), "static const float W_M[%d][%d]", NN_MARK_CLASSES,
           NN_HID_DIM);
  export_arr(fp, d, (const float *)m->wm, D_WM);
  snprintf(d, sizeof(d), "static const float B_M[%d]", NN_MARK_CLASSES);
  export_arr(fp, d, m->bm, NN_MARK_CLASSES);
  snprintf(d, sizeof(d), "static const float W_G[%d][%d]", NN_GAP_CLASSES,
           NN_HID_DIM);
  export_arr(fp, d, (const float *)m->wg, D_WG);
  snprintf(d, sizeof(d), "static const float B_G[%d]", NN_GAP_CLASSES);
  export_arr(fp, d, m->bg, NN_GAP_CLASSES);
  snprintf(d, sizeof(d), "static const float W_C[%d][%d]", NN_CHAR_CLASSES,
           NN_HID_DIM);
  export_arr(fp, d, (const float *)m->wc, D_WC);
  snprintf(d, sizeof(d), "static const float B_C[%d]", NN_CHAR_CLASSES);
  export_arr(fp, d, m->bc, NN_CHAR_CLASSES);
  snprintf(d, sizeof(d), "static const float W_TC1[%d][3][%d]", NN_TONE_CH,
           NN_FEAT_DIM);
  export_arr(fp, d, (const float *)m->wtc1, D_WTC1);
  snprintf(d, sizeof(d), "static const float B_TC1[%d]", NN_TONE_CH);
  export_arr(fp, d, m->btc1, NN_TONE_CH);
  snprintf(d, sizeof(d), "static const float W_TC2[%d][3][%d]", NN_TONE_CH,
           NN_TONE_CH);
  export_arr(fp, d, (const float *)m->wtc2, D_WTC2);
  snprintf(d, sizeof(d), "static const float B_TC2[%d]", NN_TONE_CH);
  export_arr(fp, d, m->btc2, NN_TONE_CH);
  snprintf(d, sizeof(d), "static const float W_TO[%d]", D_WTO);
  export_arr(fp, d, m->wto, D_WTO);
  fprintf(fp, "static const float B_TO = %.8ef;\n", m->bto);
  fprintf(fp, "\n#pragma GCC diagnostic pop\n#endif\n");
  fclose(fp);
  printf("[TRAIN] Exported v11 3-layer + char-head weights to %s\n", path);
}

int main(int argc, char **argv) {
  init_char_pats();
  const char *data_path = (argc > 1) ? argv[1] : "nn_train_data.bin";
  int epochs = (argc > 2) ? atoi(argv[2]) : 28, bs = 128;
  FILE *fp = fopen(data_path, "rb");
  uint32_t hdr[3];
  if (!fp || fread(hdr, sizeof(uint32_t), 3, fp) != 3 ||
      hdr[1] != NN_WIN_TICKS || hdr[2] != NN_FEAT_DIM)
    return 1;
  int n_tot = (int)hdr[0];
  ElemRec *recs = malloc((size_t)n_tot * sizeof(ElemRec));
  int *perm = malloc((size_t)n_tot * sizeof(int));
  if (!recs || !perm ||
      fread(recs, sizeof(ElemRec), (size_t)n_tot, fp) != (size_t)n_tot)
    return 1;
  fclose(fp);
  uint32_t rng = 0x12345678u;
  for (int i = 0; i < n_tot; i++)
    perm[i] = i;
  for (int i = n_tot - 1; i > 0; i--) {
    int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
    int t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }
  int n_val = n_tot / 10, n_tr = n_tot - n_val, steps = epochs * (n_tr / bs),
      warmup_steps = (n_tr / bs > 1) ? (n_tr / bs) : 1, step = 0;
  Net net, best_net, grad;
  init_net(&net, &rng);
  best_net = net;
  float *w = (float *)&net, *g = (float *)&grad,
        *m1 = calloc(N_PARAMS, sizeof(float)),
        *m2 = calloc(N_PARAMS, sizeof(float)), best_acc = -1.0f;
  double best_t = 0.0, best_m = 0.0, best_g = 0.0, best_c = 0.0;
  for (int ep = 1; ep <= epochs; ep++) {
    for (int i = n_tr - 1; i > 0; i--) {
      int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
      int t = perm[n_val + i];
      perm[n_val + i] = perm[n_val + j];
      perm[n_val + j] = t;
    }
    for (int s = 0; s + bs <= n_tr; s += bs) {
      memset(&grad, 0, sizeof(grad));
#pragma omp parallel
      {
        Net lg;
        memset(&lg, 0, sizeof(lg));
#pragma omp for schedule(static)
        for (int i = 0; i < bs; i++) {
          uint32_t lrng = 0x9E3779B9u ^ (uint32_t)(step * 747796405u + s + i);
          step_sample(&net, &lg, &recs[perm[n_val + s + i]], &lrng, 1.0f / bs);
        }
#pragma omp critical
        for (int p = 0; p < N_PARAMS; p++)
          g[p] += ((float *)&lg)[p];
      }
      step++;
      float lr;
      if (step <= warmup_steps) {
        lr = 1e-4f + (2.5e-3f - 1e-4f) * ((float)step / (float)warmup_steps);
      } else {
        int decay_steps =
            (steps - warmup_steps > 1) ? (steps - warmup_steps) : 1;
        float prog = (float)(step - warmup_steps) / (float)decay_steps;
        if (prog > 1.0f)
          prog = 1.0f;
        lr = 1e-4f +
             0.5f * (2.5e-3f - 1e-4f) * (1.0f + cosf((float)M_PI * prog));
      }
      float bc1 = 1.0f - powf(0.9f, (float)step),
            bc2 = 1.0f - powf(0.999f, (float)step);
      for (int p = 0; p < N_PARAMS; p++) {
        w[p] *= (1.0f - lr * 1e-4f);
        m1[p] = 0.9f * m1[p] + 0.1f * g[p];
        m2[p] = 0.999f * m2[p] + 0.001f * g[p] * g[p];
        w[p] -= lr * (m1[p] / bc1) / (sqrtf(m2[p] / bc2) + 1e-8f);
      }
    }
    int m_ok = 0, g_ok = 0, t_ok = 0, c_ok = 0, c_tot = 0;
#pragma omp parallel for reduction(+ : m_ok, g_ok, t_ok, c_ok, c_tot)
    for (int i = 0; i < n_val; i++) {
      Cache ca;
      float mlp[NN_MARK_CLASSES], glp[NN_GAP_CLASSES], clp[NN_CHAR_CLASSES],
          h1[NN_TONE_WIN][NN_TONE_CH], h2[NN_TONE_WIN][NN_TONE_CH];
      fwd_head(&net, recs[perm[i]].x_mark, recs[perm[i]].tf_mark,
               (const float *)net.wm, net.bm, NN_MARK_CLASSES, &ca, mlp);
      int cy = resolve_char_target(&recs[perm[i]]);
      if (cy >= 0) {
        fwd_cls_from_hid(ca.hid, (const float *)net.wc, net.bc, NN_CHAR_CLASSES,
                         clp);
        int bc = 0;
        for (int c = 1; c < NN_CHAR_CLASSES; c++)
          if (clp[c] > clp[bc])
            bc = c;
        if (bc == cy)
          c_ok++;
        c_tot++;
      }
      fwd_head(&net, recs[perm[i]].x_gap, recs[perm[i]].tf_gap,
               (const float *)net.wg, net.bg, NN_GAP_CLASSES, &ca, glp);
      float pt = fwd_tone(&net, recs[perm[i]].x_tone, h1, h2);
      int bm = (mlp[1] > mlp[0]) ? 1 : 0;
      if (mlp[2] > mlp[bm])
        bm = 2;
      int bg = (glp[1] > glp[0]) ? 1 : 0;
      if (glp[2] > glp[bg])
        bg = 2;
      if (bm == recs[perm[i]].mark_y)
        m_ok++;
      if (bg == recs[perm[i]].gap_y)
        g_ok++;
      if ((pt >= 0.5f ? 1 : 0) == recs[perm[i]].tone_y)
        t_ok++;
    }
    double c_pct = (c_tot > 0) ? (100.0 * c_ok / c_tot) : 0.0;
    float acc = (float)(m_ok + g_ok + t_ok) + 0.5f * (float)c_ok;
    if (acc > best_acc) {
      best_acc = acc;
      best_net = net;
      best_t = 100.0 * t_ok / n_val;
      best_m = 100.0 * m_ok / n_val;
      best_g = 100.0 * g_ok / n_val;
      best_c = c_pct;
    }
    printf("Epoch %2d/%d | tone=%.2f%% | mark=%.2f%% | gap=%.2f%% | "
           "char=%.2f%%\n",
           ep, epochs, 100.0 * t_ok / n_val, 100.0 * m_ok / n_val,
           100.0 * g_ok / n_val, c_pct);
  }
  export_header(&best_net, "nn_weights.h", n_tot, epochs, best_t, best_m,
                best_g, best_c);
  free(m1);
  free(m2);
  free(perm);
  free(recs);
  return 0;
}
