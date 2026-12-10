#define _DEFAULT_SOURCE
#include "nn_morse.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D_W1 (NN_C1_CH * 5 * NN_FEAT_DIM)
#define D_W2 (NN_C2_CH * 5 * NN_C1_CH)
#define D_W3 (NN_C3_CH * 5 * NN_C2_CH)
#define D_SE1 (NN_SE_CH * NN_C3_CH)
#define D_SE2 (NN_C3_CH * NN_SE_CH)
#define D_WO (NN_NUM_CLASSES * NN_POOL_DIM)
#define D_WK (NN_KEY_CLASSES * NN_KEY_IN)
#define D_WC (NN_CTC_CLASSES * NN_C3_CH)
#define N_PARAMS                                                                                                       \
    (D_W1 + NN_C1_CH + D_W2 + NN_C2_CH + D_W3 + NN_C3_CH + D_SE1 + NN_SE_CH + D_SE2 + NN_C3_CH + D_WO +                \
     NN_NUM_CLASSES + D_WK + NN_KEY_CLASSES + D_WC + NN_CTC_CLASSES)

typedef struct {
    int32_t y, key_state, ctc_len, y_ctc[NN_CTC_MAX_LEN];
    float tfeat[NN_TIMING_DIM], x[NN_WIN_TICKS][NN_FEAT_DIM], x_key[NN_WIN_TICKS][NN_FEAT_DIM];
} TrainRec;
typedef struct {
    float w1[NN_C1_CH][5][NN_FEAT_DIM], b1[NN_C1_CH], w2[NN_C2_CH][5][NN_C1_CH], b2[NN_C2_CH],
        w3[NN_C3_CH][5][NN_C2_CH], b3[NN_C3_CH];
    float wse1[NN_SE_CH][NN_C3_CH], bse1[NN_SE_CH], wse2[NN_C3_CH][NN_SE_CH], bse2[NN_C3_CH];
    float wo[NN_NUM_CLASSES][NN_POOL_DIM], bo[NN_NUM_CLASSES], wk[NN_KEY_CLASSES][NN_KEY_IN], bk[NN_KEY_CLASSES],
        wc[NN_CTC_CLASSES][NN_C3_CH], bc[NN_CTC_CLASSES];
} Net;
_Static_assert(sizeof(Net) == N_PARAMS * sizeof(float), "Net padding");
typedef struct {
    float c1[48][NN_C1_CH], c2[24][NN_C2_CH], c3[24][NN_C3_CH], avg[NN_C3_CH], mx3[NN_C3_CH], seh[NN_SE_CH],
        seg[NN_C3_CH], pool[NN_POOL_DIM];
    int mx_t[NN_C3_CH];
} Cache;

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

static inline float lrelu(float x) {
    return x > 0.0f ? x : 0.05f * x;
}

static inline float dlrelu(float y) {
    return y > 0.0f ? 1.0f : 0.05f;
}

static inline float logadd(float a, float b) {
    if (a < -1e20f) return b;
    if (b < -1e20f) return a;
    return (a > b) ? (a + log1pf(expf(b - a))) : (b + log1pf(expf(a - b)));
}

static void init_net(Net *m, uint32_t *rng) {
    memset(m, 0, sizeof(*m));
    for (int i = 0; i < D_W1; i++)
        ((float *)m->w1)[i] = rand_n(rng) * sqrtf(2.0f / (5 * NN_FEAT_DIM));
    for (int i = 0; i < D_W2; i++)
        ((float *)m->w2)[i] = rand_n(rng) * sqrtf(2.0f / (5 * NN_C1_CH));
    for (int i = 0; i < D_W3; i++)
        ((float *)m->w3)[i] = rand_n(rng) * sqrtf(2.0f / (5 * NN_C2_CH));
    for (int i = 0; i < D_SE1; i++)
        ((float *)m->wse1)[i] = rand_n(rng) * sqrtf(2.0f / NN_C3_CH);
    for (int i = 0; i < D_SE2; i++)
        ((float *)m->wse2)[i] = rand_n(rng) * sqrtf(1.0f / NN_SE_CH);
    for (int i = 0; i < D_WO; i++)
        ((float *)m->wo)[i] = rand_n(rng) * sqrtf(1.0f / NN_POOL_DIM);
    for (int i = 0; i < D_WK; i++)
        ((float *)m->wk)[i] = rand_n(rng) * sqrtf(1.0f / NN_KEY_IN);
    for (int i = 0; i < D_WC; i++)
        ((float *)m->wc)[i] = rand_n(rng) * sqrtf(1.0f / NN_C3_CH);
    m->bc[NN_CTC_CLASSES - 1] = 0.6f;
}

static void fwd_backbone(const Net *m, const float x[NN_WIN_TICKS][NN_FEAT_DIM], float c1[48][NN_C1_CH],
                         float c2[24][NN_C2_CH], float c3[24][NN_C3_CH]) {
    for (int t = 0; t < 48; t++)
        for (int o = 0; o < NN_C1_CH; o++) {
            float a = m->b1[o];
            for (int k = 0; k < 5; k++) {
                int ti = t * 2 + k - 2;
                if ((unsigned)ti < NN_WIN_TICKS)
                    for (int c = 0; c < NN_FEAT_DIM; c++)
                        a += m->w1[o][k][c] * x[ti][c];
            }
            c1[t][o] = lrelu(a);
        }
    for (int t = 0; t < 24; t++)
        for (int o = 0; o < NN_C2_CH; o++) {
            float a = m->b2[o];
            for (int k = 0; k < 5; k++) {
                int ti = t * 2 + (k - 2) * 2;
                if ((unsigned)ti < 48)
                    for (int c = 0; c < NN_C1_CH; c++)
                        a += m->w2[o][k][c] * c1[ti][c];
            }
            c2[t][o] = lrelu(a);
        }
    for (int t = 0; t < 24; t++)
        for (int o = 0; o < NN_C3_CH; o++) {
            float a = m->b3[o];
            for (int k = 0; k < 5; k++) {
                int ti = t + (k - 2) * 4;
                if ((unsigned)ti < 24)
                    for (int c = 0; c < NN_C2_CH; c++)
                        a += m->w3[o][k][c] * c2[ti][c];
            }
            if (o < NN_C2_CH) a += c2[t][o];
            c3[t][o] = lrelu(a);
        }
}

static void softmax_lp(float *lp, int n) {
    float mx = -1e9f, se = 0.0f;
    for (int c = 0; c < n; c++)
        if (lp[c] > mx) mx = lp[c];
    for (int c = 0; c < n; c++)
        se += expf(lp[c] - mx);
    float lz = mx + logf(se + 1e-12f);
    for (int c = 0; c < n; c++)
        lp[c] -= lz;
}

static void fwd_char(const Net *m, const float x[NN_WIN_TICKS][NN_FEAT_DIM], const float tf[NN_TIMING_DIM], Cache *ca,
                     float lp[NN_NUM_CLASSES]) {
    fwd_backbone(m, x, ca->c1, ca->c2, ca->c3);
    memset(ca->avg, 0, sizeof(ca->avg));
    memset(ca->mx3, 0, sizeof(ca->mx3));
    for (int o = 0; o < NN_C3_CH; o++)
        ca->mx_t[o] = 10;
    for (int t = 0; t < 24; t++)
        for (int o = 0; o < NN_C3_CH; o++) {
            ca->avg[o] += ca->c3[t][o] * (1.0f / 24.0f);
            if (t >= 10 && ca->c3[t][o] > ca->mx3[o]) {
                ca->mx3[o] = ca->c3[t][o];
                ca->mx_t[o] = t;
            }
        }
    for (int r = 0; r < NN_SE_CH; r++) {
        float a = m->bse1[r];
        for (int o = 0; o < NN_C3_CH; o++)
            a += m->wse1[r][o] * ca->avg[o];
        ca->seh[r] = lrelu(a);
    }
    for (int o = 0; o < NN_C3_CH; o++) {
        float a = m->bse2[o];
        for (int r = 0; r < NN_SE_CH; r++)
            a += m->wse2[o][r] * ca->seh[r];
        ca->seg[o] = 1.0f / (1.0f + expf(-a));
    }
    int st = 24 - NN_POOL_SLOTS;
    for (int s = 0; s < NN_POOL_SLOTS; s++)
        for (int o = 0; o < NN_C3_CH; o++)
            ca->pool[s * NN_C3_CH + o] = ca->c3[st + s][o] * ca->seg[o];
    for (int o = 0; o < NN_C3_CH; o++)
        ca->pool[NN_POOL_SLOTS * NN_C3_CH + o] = ca->mx3[o] * ca->seg[o];
    memcpy(ca->pool + NN_C3_CH * (NN_POOL_SLOTS + 1), tf, sizeof(float) * NN_TIMING_DIM);
    for (int c = 0; c < NN_NUM_CLASSES; c++) {
        float a = m->bo[c];
        for (int j = 0; j < NN_POOL_DIM; j++)
            a += m->wo[c][j] * ca->pool[j];
        lp[c] = a;
    }
    softmax_lp(lp, NN_NUM_CLASSES);
}

static void fwd_key(const Net *m, const float xk[NN_WIN_TICKS][NN_FEAT_DIM], float c1[48][NN_C1_CH],
                    float c2[24][NN_C2_CH], float c3[24][NN_C3_CH], float kf[NN_KEY_IN], float lp[NN_KEY_CLASSES]) {
    fwd_backbone(m, xk, c1, c2, c3);
    static const int t1[3] = {42, 45, 47}, t2[3] = {20, 22, 23};
    int p = 0;
    for (int s = 0; s < 3; s++) {
        memcpy(kf + p, c1[t1[s]], sizeof(float) * NN_C1_CH);
        p += NN_C1_CH;
        memcpy(kf + p, c2[t2[s]], sizeof(float) * NN_C2_CH);
        p += NN_C2_CH;
        memcpy(kf + p, c3[t2[s]], sizeof(float) * NN_C3_CH);
        p += NN_C3_CH;
    }
    for (int c = 0; c < NN_KEY_CLASSES; c++) {
        float a = m->bk[c];
        for (int i = 0; i < NN_KEY_IN; i++)
            a += m->wk[c][i] * kf[i];
        lp[c] = a;
    }
    softmax_lp(lp, NN_KEY_CLASSES);
}

static float ctc_step(const Net *m, Net *g, const float c3[24][NN_C3_CH], const int32_t *y, int len,
                      float dc3[24][NN_C3_CH], float wt) {
    if (len <= 0 || len > NN_CTC_MAX_LEN) return 0.0f;
    int S = 2 * len + 1, blk = NN_CTC_CLASSES - 1, ext[2 * NN_CTC_MAX_LEN + 1];
    for (int s = 0; s < S; s++)
        ext[s] = (s & 1) ? y[s >> 1] : blk;
    float lp[24][NN_CTC_CLASSES], al[24][2 * NN_CTC_MAX_LEN + 1], be[24][2 * NN_CTC_MAX_LEN + 1];
    for (int t = 0; t < 24; t++) {
        for (int c = 0; c < NN_CTC_CLASSES; c++) {
            float a = m->bc[c];
            for (int o = 0; o < NN_C3_CH; o++)
                a += m->wc[c][o] * c3[t][o];
            lp[t][c] = a;
        }
        softmax_lp(lp[t], NN_CTC_CLASSES);
        for (int s = 0; s < S; s++)
            al[t][s] = be[t][s] = -1e30f;
    }
    al[0][0] = lp[0][ext[0]];
    al[0][1] = lp[0][ext[1]];
    for (int t = 1; t < 24; t++)
        for (int s = 0; s < S; s++) {
            float v = logadd(al[t - 1][s], (s > 0) ? al[t - 1][s - 1] : -1e30f);
            if (s > 1 && ext[s] != blk && ext[s] != ext[s - 2]) v = logadd(v, al[t - 1][s - 2]);
            al[t][s] = v + lp[t][ext[s]];
        }
    float log_p = logadd(al[23][S - 1], al[23][S - 2]);
    if (log_p < -1e20f) return 0.0f;
    be[23][S - 1] = be[23][S - 2] = 0.0f;
    for (int t = 22; t >= 0; t--)
        for (int s = 0; s < S; s++) {
            float v = logadd(be[t + 1][s] + lp[t + 1][ext[s]],
                             (s + 1 < S) ? (be[t + 1][s + 1] + lp[t + 1][ext[s + 1]]) : -1e30f);
            if (s + 2 < S && ext[s] != blk && ext[s] != ext[s + 2])
                v = logadd(v, be[t + 1][s + 2] + lp[t + 1][ext[s + 2]]);
            be[t][s] = v;
        }
    for (int t = 0; t < 24; t++) {
        float post[NN_CTC_CLASSES] = {0};
        for (int s = 0; s < S; s++)
            post[ext[s]] += expf(al[t][s] + be[t][s] - log_p);
        for (int c = 0; c < NN_CTC_CLASSES; c++) {
            float dl = (expf(lp[t][c]) - post[c]) * wt;
            g->bc[c] += dl;
            for (int o = 0; o < NN_C3_CH; o++) {
                g->wc[c][o] += dl * c3[t][o];
                dc3[t][o] += dl * m->wc[c][o];
            }
        }
    }
    return -log_p;
}

static void bwd_backbone(const Net *m, Net *g, const float x[NN_WIN_TICKS][NN_FEAT_DIM], const float c1[48][NN_C1_CH],
                         const float c2[24][NN_C2_CH], const float c3[24][NN_C3_CH], float dc3[24][NN_C3_CH],
                         float dc2[24][NN_C2_CH], float dc1[48][NN_C1_CH]) {
    for (int t = 0; t < 24; t++)
        for (int o = 0; o < NN_C3_CH; o++) {
            float dh = dc3[t][o] * dlrelu(c3[t][o]);
            g->b3[o] += dh;
            if (o < NN_C2_CH) dc2[t][o] += dh;
            for (int k = 0; k < 5; k++) {
                int ti = t + (k - 2) * 4;
                if ((unsigned)ti < 24)
                    for (int c = 0; c < NN_C2_CH; c++) {
                        g->w3[o][k][c] += dh * c2[ti][c];
                        dc2[ti][c] += dh * m->w3[o][k][c];
                    }
            }
        }
    for (int t = 0; t < 24; t++)
        for (int o = 0; o < NN_C2_CH; o++) {
            float dh = dc2[t][o] * dlrelu(c2[t][o]);
            g->b2[o] += dh;
            for (int k = 0; k < 5; k++) {
                int ti = t * 2 + (k - 2) * 2;
                if ((unsigned)ti < 48)
                    for (int c = 0; c < NN_C1_CH; c++) {
                        g->w2[o][k][c] += dh * c1[ti][c];
                        dc1[ti][c] += dh * m->w2[o][k][c];
                    }
            }
        }
    for (int t = 0; t < 48; t++)
        for (int o = 0; o < NN_C1_CH; o++) {
            float dh = dc1[t][o] * dlrelu(c1[t][o]);
            g->b1[o] += dh;
            for (int k = 0; k < 5; k++) {
                int ti = t * 2 + k - 2;
                if ((unsigned)ti < NN_WIN_TICKS)
                    for (int c = 0; c < NN_FEAT_DIM; c++)
                        g->w1[o][k][c] += dh * x[ti][c];
            }
        }
}

static float step_sample(const Net *m, Net *g, const TrainRec *r, uint32_t *rng, float inv_bs) {
    float xj[NN_WIN_TICKS][NN_FEAT_DIM], xkj[NN_WIN_TICKS][NN_FEAT_DIM], tfj[NN_TIMING_DIM];
    int sh = (rand_u(rng) < 0.45f) ? ((int)(rand_u(rng) * 5.0f) - 2) : 0;
    for (int t = 0; t < NN_WIN_TICKS; t++) {
        int st = (t + sh < 0) ? 0 : ((t + sh >= NN_WIN_TICKS) ? NN_WIN_TICKS - 1 : t + sh);
        for (int c = 0; c < NN_FEAT_DIM; c++) {
            xj[t][c] = r->x[st][c] + rand_n(rng) * 0.015f;
            xkj[t][c] = r->x_key[t][c] + rand_n(rng) * 0.015f;
        }
    }
    for (int i = 0; i < NN_TIMING_DIM; i++)
        tfj[i] = (r->tfeat[i] > 0.0f) ? (r->tfeat[i] + rand_n(rng) * 0.012f) : 0.0f;
    Cache ca;
    float lp[NN_NUM_CLASSES], dpool[NN_POOL_DIM] = {0}, dseg[NN_C3_CH] = {0}, dseh[NN_SE_CH] = {0},
                              davg[NN_C3_CH] = {0}, dc3[24][NN_C3_CH] = {{0}}, dc2[24][NN_C2_CH] = {{0}},
                              dc1[48][NN_C1_CH] = {{0}};
    fwd_char(m, xj, tfj, &ca, lp);
    float loss = 0.35f * ctc_step(m, g, ca.c3, r->y_ctc, r->ctc_len, dc3, 0.35f * inv_bs);
    for (int c = 0; c < NN_NUM_CLASSES; c++) {
        float tgt = (c == r->y) ? (1.0f - 0.05f + 0.05f / NN_NUM_CLASSES) : (0.05f / NN_NUM_CLASSES);
        loss -= tgt * lp[c];
        float dl = (expf(lp[c]) - tgt) * inv_bs;
        g->bo[c] += dl;
        for (int j = 0; j < NN_POOL_DIM; j++) {
            g->wo[c][j] += dl * ca.pool[j];
            dpool[j] += dl * m->wo[c][j];
        }
    }
    int st = 24 - NN_POOL_SLOTS;
    for (int s = 0; s < NN_POOL_SLOTS; s++)
        for (int o = 0; o < NN_C3_CH; o++) {
            float dp = dpool[s * NN_C3_CH + o];
            dseg[o] += dp * ca.c3[st + s][o];
            dc3[st + s][o] += dp * ca.seg[o];
        }
    for (int o = 0; o < NN_C3_CH; o++) {
        float dp = dpool[NN_POOL_SLOTS * NN_C3_CH + o];
        dseg[o] += dp * ca.mx3[o];
        dc3[ca.mx_t[o]][o] += dp * ca.seg[o];
    }
    for (int o = 0; o < NN_C3_CH; o++) {
        float da = dseg[o] * ca.seg[o] * (1.0f - ca.seg[o]);
        g->bse2[o] += da;
        for (int ri = 0; ri < NN_SE_CH; ri++) {
            g->wse2[o][ri] += da * ca.seh[ri];
            dseh[ri] += da * m->wse2[o][ri];
        }
    }
    for (int ri = 0; ri < NN_SE_CH; ri++) {
        float dh = dseh[ri] * dlrelu(ca.seh[ri]);
        g->bse1[ri] += dh;
        for (int o = 0; o < NN_C3_CH; o++) {
            g->wse1[ri][o] += dh * ca.avg[o];
            davg[o] += dh * m->wse1[ri][o];
        }
    }
    for (int t = 0; t < 24; t++)
        for (int o = 0; o < NN_C3_CH; o++)
            dc3[t][o] += davg[o] * (1.0f / 24.0f);
    bwd_backbone(m, g, xj, ca.c1, ca.c2, ca.c3, dc3, dc2, dc1);
    float kc1[48][NN_C1_CH], kc2[24][NN_C2_CH], kc3[24][NN_C3_CH], kf[NN_KEY_IN], klp[NN_KEY_CLASSES],
        dkf[NN_KEY_IN] = {0}, kdc3[24][NN_C3_CH] = {{0}}, kdc2[24][NN_C2_CH] = {{0}}, kdc1[48][NN_C1_CH] = {{0}};
    fwd_key(m, xkj, kc1, kc2, kc3, kf, klp);
    for (int c = 0; c < NN_KEY_CLASSES; c++) {
        float tgt = (c == r->key_state) ? (1.0f - 0.03f + 0.03f / NN_KEY_CLASSES) : (0.03f / NN_KEY_CLASSES);
        loss -= 0.65f * tgt * klp[c];
        float dl = 0.65f * (expf(klp[c]) - tgt) * inv_bs;
        g->bk[c] += dl;
        for (int i = 0; i < NN_KEY_IN; i++) {
            g->wk[c][i] += dl * kf[i];
            dkf[i] += dl * m->wk[c][i];
        }
    }
    static const int t1[3] = {42, 45, 47}, t2[3] = {20, 22, 23};
    int p = 0;
    for (int s = 0; s < 3; s++) {
        for (int o = 0; o < NN_C1_CH; o++)
            kdc1[t1[s]][o] += dkf[p++];
        for (int o = 0; o < NN_C2_CH; o++)
            kdc2[t2[s]][o] += dkf[p++];
        for (int o = 0; o < NN_C3_CH; o++)
            kdc3[t2[s]][o] += dkf[p++];
    }
    bwd_backbone(m, g, xkj, kc1, kc2, kc3, kdc3, kdc2, kdc1);
    return loss;
}

static void export_arr(FILE *fp, const char *decl, const float *a, int n) {
    fprintf(fp, "%s = {", decl);
    for (int i = 0; i < n; i++)
        fprintf(fp, "%.6ff%s", a[i], i + 1 < n ? "," : "");
    fprintf(fp, "};\n");
}

static void export_header(const Net *m, const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    char d[128];
    fprintf(fp, "#ifndef NN_WEIGHTS_H\n#define NN_WEIGHTS_H\n\nstatic const int NN_HAS_WEIGHTS = 1;\n");
    snprintf(d, sizeof(d), "static const float W_C1[%d][5][%d]", NN_C1_CH, NN_FEAT_DIM);
    export_arr(fp, d, (const float *)m->w1, D_W1);
    snprintf(d, sizeof(d), "static const float B_C1[%d]", NN_C1_CH);
    export_arr(fp, d, m->b1, NN_C1_CH);
    snprintf(d, sizeof(d), "static const float W_C2[%d][5][%d]", NN_C2_CH, NN_C1_CH);
    export_arr(fp, d, (const float *)m->w2, D_W2);
    snprintf(d, sizeof(d), "static const float B_C2[%d]", NN_C2_CH);
    export_arr(fp, d, m->b2, NN_C2_CH);
    snprintf(d, sizeof(d), "static const float W_C3[%d][5][%d]", NN_C3_CH, NN_C2_CH);
    export_arr(fp, d, (const float *)m->w3, D_W3);
    snprintf(d, sizeof(d), "static const float B_C3[%d]", NN_C3_CH);
    export_arr(fp, d, m->b3, NN_C3_CH);
    snprintf(d, sizeof(d), "static const float W_SE1[%d][%d]", NN_SE_CH, NN_C3_CH);
    export_arr(fp, d, (const float *)m->wse1, D_SE1);
    snprintf(d, sizeof(d), "static const float B_SE1[%d]", NN_SE_CH);
    export_arr(fp, d, m->bse1, NN_SE_CH);
    snprintf(d, sizeof(d), "static const float W_SE2[%d][%d]", NN_C3_CH, NN_SE_CH);
    export_arr(fp, d, (const float *)m->wse2, D_SE2);
    snprintf(d, sizeof(d), "static const float B_SE2[%d]", NN_C3_CH);
    export_arr(fp, d, m->bse2, NN_C3_CH);
    snprintf(d, sizeof(d), "static const float W_OUT[%d][%d]", NN_NUM_CLASSES, NN_POOL_DIM);
    export_arr(fp, d, (const float *)m->wo, D_WO);
    snprintf(d, sizeof(d), "static const float B_OUT[%d]", NN_NUM_CLASSES);
    export_arr(fp, d, m->bo, NN_NUM_CLASSES);
    snprintf(d, sizeof(d), "static const float W_KEY[%d][%d]", NN_KEY_CLASSES, NN_KEY_IN);
    export_arr(fp, d, (const float *)m->wk, D_WK);
    snprintf(d, sizeof(d), "static const float B_KEY[%d]", NN_KEY_CLASSES);
    export_arr(fp, d, m->bk, NN_KEY_CLASSES);
    snprintf(d, sizeof(d), "static const float W_CTC[%d][%d]", NN_CTC_CLASSES, NN_C3_CH);
    export_arr(fp, d, (const float *)m->wc, D_WC);
    snprintf(d, sizeof(d), "static const float B_CTC[%d]", NN_CTC_CLASSES);
    export_arr(fp, d, m->bc, NN_CTC_CLASSES);
    fprintf(fp, "\n#endif\n");
    fclose(fp);
    printf("[TRAIN] Exported CTC + Multi-Scale SE-Dilated weights to %s\n", path);
}

int main(int argc, char **argv) {
    const char *data_path = (argc > 1) ? argv[1] : "nn_train_data.bin";
    int epochs = (argc > 2) ? atoi(argv[2]) : 24, bs = 128;
    FILE *fp = fopen(data_path, "rb");
    uint32_t hdr[3];
    if (!fp || fread(hdr, sizeof(uint32_t), 3, fp) != 3) return 1;
    int n_tot = (int)hdr[0];
    TrainRec *recs = malloc((size_t)n_tot * sizeof(TrainRec));
    int *perm = malloc((size_t)n_tot * sizeof(int));
    if (!recs || !perm || fread(recs, sizeof(TrainRec), (size_t)n_tot, fp) != (size_t)n_tot) return 1;
    fclose(fp);
    printf("[TRAIN] Loaded %d CTC+dual windows (%ux%u+t12) from %s\n", n_tot, hdr[1], hdr[2], data_path);
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < n_tot; i++)
        perm[i] = i;
    for (int i = n_tot - 1; i > 0; i--) {
        int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
        int t = perm[i];
        perm[i] = perm[j];
        perm[j] = t;
    }
    int n_val = n_tot / 10, n_tr = n_tot - n_val, steps = epochs * (n_tr / bs), step = 0;
    Net net, best_net, grad;
    init_net(&net, &rng);
    best_net = net;
    float *w = (float *)&net, *g = (float *)&grad, *m1 = calloc(N_PARAMS, sizeof(float)),
          *m2 = calloc(N_PARAMS, sizeof(float)), best_score = -1.0f;
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int ep = 1; ep <= epochs; ep++) {
        for (int i = n_tr - 1; i > 0; i--) {
            int j = (int)(rng_next(&rng) % (uint32_t)(i + 1));
            int t = perm[n_val + i];
            perm[n_val + i] = perm[n_val + j];
            perm[n_val + j] = t;
        }
        double ep_loss = 0.0;
        int n_b = 0;
        for (int s = 0; s + bs <= n_tr; s += bs) {
            memset(&grad, 0, sizeof(grad));
            double b_loss = 0.0;
#pragma omp parallel reduction(+ : b_loss)
            {
                Net lg;
                memset(&lg, 0, sizeof(lg));
                uint32_t lrng = 0x9E3779B9u ^ (uint32_t)(step * 747796405u + s);
#pragma omp for schedule(static)
                for (int i = 0; i < bs; i++)
                    b_loss += step_sample(&net, &lg, &recs[perm[n_val + s + i]], &lrng, 1.0f / bs);
#pragma omp critical
                for (int p = 0; p < N_PARAMS; p++)
                    g[p] += ((float *)&lg)[p];
            }
            step++;
            ep_loss += b_loss;
            n_b++;
            float lr = 1e-4f + 0.5f * (3.0e-3f - 1e-4f) *
                                   (1.0f + cosf((float)M_PI * (float)step / (float)(steps > 1 ? steps : 1)));
            float bc1 = 1.0f - powf(0.9f, (float)step), bc2 = 1.0f - powf(0.999f, (float)step);
            for (int p = 0; p < N_PARAMS; p++) {
                w[p] *= (1.0f - lr * 1e-4f);
                m1[p] = 0.9f * m1[p] + 0.1f * g[p];
                m2[p] = 0.999f * m2[p] + 0.001f * g[p] * g[p];
                w[p] -= lr * (m1[p] / bc1) / (sqrtf(m2[p] / bc2) + 1e-8f);
            }
        }
        int c_ok = 0, k_ok = 0;
#pragma omp parallel for reduction(+ : c_ok, k_ok)
        for (int i = 0; i < n_val; i++) {
            Cache ca;
            float lp[NN_NUM_CLASSES], klp[NN_KEY_CLASSES], kf[NN_KEY_IN];
            fwd_char(&net, recs[perm[i]].x, recs[perm[i]].tfeat, &ca, lp);
            fwd_key(&net, recs[perm[i]].x_key, ca.c1, ca.c2, ca.c3, kf, klp);
            int bc = 0, bk = 0;
            for (int c = 1; c < NN_NUM_CLASSES; c++)
                if (lp[c] > lp[bc]) bc = c;
            for (int c = 1; c < NN_KEY_CLASSES; c++)
                if (klp[c] > klp[bk]) bk = c;
            if (bc == recs[perm[i]].y) c_ok++;
            if (bk == recs[perm[i]].key_state) k_ok++;
        }
        float score = (float)c_ok + 0.65f * (float)k_ok;
        if (score > best_score) {
            best_score = score;
            best_net = net;
        }
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        printf("Epoch %2d/%d | loss = %.4f | char_acc = %.2f%% | key_acc = %.2f%% | elapsed = %.1fs\n", ep, epochs,
               ep_loss / n_b, 100.0 * c_ok / n_val, 100.0 * k_ok / n_val,
               (now.tv_sec - t0.tv_sec) + (now.tv_nsec - t0.tv_nsec) * 1e-9);
    }
    export_header(&best_net, "nn_weights.h");
    free(m1);
    free(m2);
    free(perm);
    free(recs);
    return 0;
}
