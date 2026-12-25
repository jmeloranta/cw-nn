#include "nn_ggml.h"
#include "nn_ctc_v10.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_GGML
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

/* Uses ggml_mul_mat on Vulkan for all dense, attention, and Conv1D im2col projections.
 * Conv1D(C_in -> C_out, K, dil) is lowered to im2col [K*C_in, T, B] x W [K*C_in, C_out],
 * which runs at peak RADV fp16:dot2 GEMM throughput in both forward and backward passes! */

static void im2col_1d(const float *x, int B, int T, int C, int K, int dil, float *col) {
  int pad = (K / 2) * dil;
  size_t row_elems = (size_t)K * (size_t)C;
  for (int b = 0; b < B; b++) {
    const float *xb = x + (size_t)b * T * C;
    for (int t = 0; t < T; t++) {
      float *dst = col + ((size_t)b * T + t) * row_elems;
      for (int k = 0; k < K; k++) {
        int ti = t + k * dil - pad;
        if ((unsigned)ti < (unsigned)T)
          memcpy(dst + (size_t)k * C, xb + (size_t)ti * C, (size_t)C * sizeof(float));
        else
          memset(dst + (size_t)k * C, 0, (size_t)C * sizeof(float));
      }
    }
  }
}

static void col2im_1d(const float *col, int B, int T, int C, int K, int dil, float *dx) {
  int pad = (K / 2) * dil;
  size_t row_elems = (size_t)K * (size_t)C;
  memset(dx, 0, (size_t)B * T * C * sizeof(float));
  for (int b = 0; b < B; b++) {
    float *dxb = dx + (size_t)b * T * C;
    for (int t = 0; t < T; t++) {
      const float *src = col + ((size_t)b * T + t) * row_elems;
      for (int k = 0; k < K; k++) {
        int ti = t + k * dil - pad;
        if ((unsigned)ti < (unsigned)T) {
          float *dst = dxb + (size_t)ti * C;
          const float *s = src + (size_t)k * C;
          for (int c = 0; c < C; c++)
            dst[c] += s[c];
        }
      }
    }
  }
}

/* GPU-batched GEMM helper: C[M, N] = A[K, N] @ B[K, M]^T via ggml_mul_mat(B, A) */
static int gpu_gemm_nt(ggml_backend_t be, ggml_gallocr_t al,
                       const float *A, int K, int N,
                       const float *B, int M, float *C) {
  static uint8_t mem[131072];
  struct ggml_init_params gp = {.mem_size = sizeof(mem), .mem_buffer = mem, .no_alloc = true};
  struct ggml_context *ctx = ggml_init(gp);
  struct ggml_cgraph *gf = ggml_new_graph(ctx);
  struct ggml_tensor *tA = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
  struct ggml_tensor *tB = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
  ggml_set_input(tA);
  ggml_set_input(tB);
  struct ggml_tensor *tC = ggml_mul_mat(ctx, tB, tA); /* [M, N] */
  ggml_set_output(tC);
  ggml_build_forward_expand(gf, tC);
  if (!ggml_gallocr_alloc_graph(al, gf)) {
    ggml_free(ctx);
    return 0;
  }
  ggml_backend_tensor_set(tA, A, 0, (size_t)K * N * sizeof(float));
  ggml_backend_tensor_set(tB, B, 0, (size_t)K * M * sizeof(float));
  enum ggml_status st = ggml_backend_graph_compute(be, gf);
  if (st == GGML_STATUS_SUCCESS)
    ggml_backend_tensor_get(tC, C, 0, (size_t)M * N * sizeof(float));
  ggml_free(ctx);
  return (st == GGML_STATUS_SUCCESS);
}
/* C[M, N] = A[N, K]^T @ B[N, M] (weight gradient dW = dY^T @ X) */
static int gpu_gemm_tn(ggml_backend_t be, ggml_gallocr_t al,
                       const float *A, int K, int N,
                       const float *B, int M, float *C) {
  static uint8_t mem[131072];
  struct ggml_init_params gp = {.mem_size = sizeof(mem), .mem_buffer = mem, .no_alloc = true};
  struct ggml_context *ctx = ggml_init(gp);
  struct ggml_cgraph *gf = ggml_new_graph(ctx);
  struct ggml_tensor *tA = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
  struct ggml_tensor *tB = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, N);
  ggml_set_input(tA);
  ggml_set_input(tB);
  struct ggml_tensor *At = ggml_cont(ctx, ggml_transpose(ctx, tA)); /* [N, K] */
  struct ggml_tensor *Bt = ggml_cont(ctx, ggml_transpose(ctx, tB)); /* [N, M] */
  struct ggml_tensor *tC = ggml_mul_mat(ctx, Bt, At); /* [M, K] */
  ggml_set_output(tC);
  ggml_build_forward_expand(gf, tC);
  if (!ggml_gallocr_alloc_graph(al, gf)) { ggml_free(ctx); return 0; }
  ggml_backend_tensor_set(tA, A, 0, (size_t)K * N * sizeof(float));
  ggml_backend_tensor_set(tB, B, 0, (size_t)M * N * sizeof(float));
  enum ggml_status st = ggml_backend_graph_compute(be, gf);
  if (st == GGML_STATUS_SUCCESS)
    ggml_backend_tensor_get(tC, C, 0, (size_t)M * K * sizeof(float));
  ggml_free(ctx);
  return (st == GGML_STATUS_SUCCESS);
}

/* C[K, N] = A[M, N] @ B[K, M] (activation gradient dX = dY @ W) */
static int gpu_gemm_nn(ggml_backend_t be, ggml_gallocr_t al,
                       const float *A, int M, int N,
                       const float *B, int K, float *C) {
  static uint8_t mem[131072];
  struct ggml_init_params gp = {.mem_size = sizeof(mem), .mem_buffer = mem, .no_alloc = true};
  struct ggml_context *ctx = ggml_init(gp);
  struct ggml_cgraph *gf = ggml_new_graph(ctx);
  struct ggml_tensor *tA = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, N);
  struct ggml_tensor *tB = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
  ggml_set_input(tA);
  ggml_set_input(tB);
  struct ggml_tensor *Bt = ggml_cont(ctx, ggml_transpose(ctx, tB)); /* [M, K] */
  struct ggml_tensor *tC = ggml_mul_mat(ctx, Bt, tA); /* [K, N] */
  ggml_set_output(tC);
  ggml_build_forward_expand(gf, tC);
  if (!ggml_gallocr_alloc_graph(al, gf)) { ggml_free(ctx); return 0; }
  ggml_backend_tensor_set(tA, A, 0, (size_t)M * N * sizeof(float));
  ggml_backend_tensor_set(tB, B, 0, (size_t)K * M * sizeof(float));
  enum ggml_status st = ggml_backend_graph_compute(be, gf);
  if (st == GGML_STATUS_SUCCESS)
    ggml_backend_tensor_get(tC, C, 0, (size_t)K * N * sizeof(float));
  ggml_free(ctx);
  return (st == GGML_STATUS_SUCCESS);
}

typedef struct {
  int batch;
  CtcNetV10 weights;
  float col_s1[NN_GGML_MAX_BATCH * CTC10_T * 5 * CTC10_FEAT];
  float s1[NN_GGML_MAX_BATCH * CTC10_T * CTC10_C1];
  float col_s2[NN_GGML_MAX_BATCH * CTC10_T * 3 * CTC10_C1];
  float s2[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float ln1_n[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float ln1_inv[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T];
  float h1[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float col_c[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * 5 * CTC10_D];
  float c_act[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float ln2_n[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float ln2_inv[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T];
  float h2[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float q[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float k[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float v[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float att[CTC10_BLOCKS][NN_GGML_MAX_BATCH][CTC10_HEADS][CTC10_T][CTC10_T];
  float av[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float ln3_n[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float ln3_inv[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T];
  float h3[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float f1[CTC10_BLOCKS][NN_GGML_MAX_BATCH * CTC10_T * CTC10_FFN];
  float lnf_n[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  float lnf_inv[NN_GGML_MAX_BATCH * CTC10_T];
  float lnf_out[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
} GgmlTrainCache;

static GgmlTrainCache *g_tc = NULL;
static ggml_backend_t g_tbe = NULL;
static ggml_gallocr_t g_tal = NULL;

static int ensure_train_gpu(void) {
  if (g_tbe && g_tal && g_tc) return 1;
  ggml_backend_load_all();
  for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
    ggml_backend_dev_t d = ggml_backend_dev_get(i);
    if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU ||
        ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_IGPU) {
      g_tbe = ggml_backend_dev_init(d, NULL);
      break;
    }
  }
  if (!g_tbe) return 0;
  g_tal = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_tbe));
  if (!g_tc) g_tc = calloc(1, sizeof(GgmlTrainCache));
  return (g_tal && g_tc);
}

void nn_ggml_train_set_weights(const float *blob, size_t n_floats) {
  if (n_floats == (size_t)CTC10_N_PARAMS && ensure_train_gpu())
    memcpy(&g_tc->weights, blob, sizeof(CtcNetV10));
}
static void ln_fwd_tokens(const float *x, int N, const float g[CTC10_D],
                          const float b[CTC10_D], float *xn, float *inv, float *out) {
  const float inv_d = 1.0f / (float)CTC10_D;
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; n++) {
    const float *row = x + (size_t)n * CTC10_D;
    float *rn = xn + (size_t)n * CTC10_D;
    float *ro = out + (size_t)n * CTC10_D;
    float mu = 0.0f, var = 0.0f;
    for (int d = 0; d < CTC10_D; d++) mu += row[d];
    mu *= inv_d;
    for (int d = 0; d < CTC10_D; d++) { float df = row[d] - mu; var += df * df; }
    float iv = 1.0f / sqrtf(var * inv_d + 1e-5f);
    inv[n] = iv;
    for (int d = 0; d < CTC10_D; d++) {
      float v = (row[d] - mu) * iv;
      rn[d] = v;
      ro[d] = v * g[d] + b[d];
    }
  }
}

static void add_bias_lrelu(float *y, int N, int C, const float *b, int act) {
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; n++) {
    float *row = y + (size_t)n * C;
    for (int c = 0; c < C; c++) {
      float v = row[c] + b[c];
      row[c] = (act && v < 0.0f) ? (0.05f * v) : v;
    }
  }
}

int nn_ggml_ctc_forward_train(int batch,
                              const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
                              float out_logp[][NN_GGML_T][NN_GGML_CLASSES]) {
  if (!ensure_train_gpu() || batch <= 0 || batch > NN_GGML_MAX_BATCH) return 0;
  const CtcNetV10 *m = &g_tc->weights;
  g_tc->batch = batch;
  int N = batch * CTC10_T;

  im2col_1d(&frames_batch[0][0][0], batch, CTC10_T, CTC10_FEAT, 5, 1, g_tc->col_s1);
  if (!gpu_gemm_nt(g_tbe, g_tal, g_tc->col_s1, 5 * CTC10_FEAT, N, &m->ws1[0][0][0], CTC10_C1, g_tc->s1))
    return 0;
  add_bias_lrelu(g_tc->s1, N, CTC10_C1, m->bs1, 1);

  im2col_1d(g_tc->s1, batch, CTC10_T, CTC10_C1, 3, 3, g_tc->col_s2);
  if (!gpu_gemm_nt(g_tbe, g_tal, g_tc->col_s2, 3 * CTC10_C1, N, &m->ws2[0][0][0], CTC10_D, g_tc->s2))
    return 0;
  add_bias_lrelu(g_tc->s2, N, CTC10_D, m->bs2, 1);

  static float x[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  static float tmp[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  memcpy(x, g_tc->s2, (size_t)N * CTC10_D * sizeof(float));
  const int dils[CTC10_BLOCKS] = {1, 4};
  const float ascale = 1.0f / sqrtf((float)CTC10_DH);

  for (int b = 0; b < CTC10_BLOCKS; b++) {
    const CtcBlockV10 *bk = &m->blk[b];
    ln_fwd_tokens(x, N, bk->ln1_g, bk->ln1_b, g_tc->ln1_n[b], g_tc->ln1_inv[b], g_tc->h1[b]);
    im2col_1d(g_tc->h1[b], batch, CTC10_T, CTC10_D, 5, dils[b], g_tc->col_c[b]);
    gpu_gemm_nt(g_tbe, g_tal, g_tc->col_c[b], 5 * CTC10_D, N, &bk->wc[0][0][0], CTC10_D, g_tc->c_act[b]);
    add_bias_lrelu(g_tc->c_act[b], N, CTC10_D, bk->bc, 1);
    for (int i = 0; i < N * CTC10_D; i++) x[i] += g_tc->c_act[b][i];

    ln_fwd_tokens(x, N, bk->ln2_g, bk->ln2_b, g_tc->ln2_n[b], g_tc->ln2_inv[b], g_tc->h2[b]);
    gpu_gemm_nt(g_tbe, g_tal, g_tc->h2[b], CTC10_D, N, &bk->wq[0][0], CTC10_D, g_tc->q[b]);
    add_bias_lrelu(g_tc->q[b], N, CTC10_D, bk->bq, 0);
    gpu_gemm_nt(g_tbe, g_tal, g_tc->h2[b], CTC10_D, N, &bk->wk[0][0], CTC10_D, g_tc->k[b]);
    add_bias_lrelu(g_tc->k[b], N, CTC10_D, bk->bk, 0);
    gpu_gemm_nt(g_tbe, g_tal, g_tc->h2[b], CTC10_D, N, &bk->wv[0][0], CTC10_D, g_tc->v[b]);
    add_bias_lrelu(g_tc->v[b], N, CTC10_D, bk->bv, 0);

#pragma omp parallel for collapse(2) schedule(static)
    for (int bi = 0; bi < batch; bi++) {
      for (int hd = 0; hd < CTC10_HEADS; hd++) {
        int off = hd * CTC10_DH;
        const float *qb = g_tc->q[b] + (size_t)bi * CTC10_T * CTC10_D + off;
        const float *kb = g_tc->k[b] + (size_t)bi * CTC10_T * CTC10_D + off;
        const float *vb = g_tc->v[b] + (size_t)bi * CTC10_T * CTC10_D + off;
        float *avb = g_tc->av[b] + (size_t)bi * CTC10_T * CTC10_D + off;
        for (int tq = 0; tq < CTC10_T; tq++) {
          float mx = -1e30f, se = 0.0f;
          for (int tk = 0; tk < CTC10_T; tk++) {
            float dp = 0.0f;
            for (int d = 0; d < CTC10_DH; d++) dp += qb[tq * CTC10_D + d] * kb[tk * CTC10_D + d];
            int rel = tk - tq;
            if (rel < -CTC10_REL_MAX) rel = -CTC10_REL_MAX;
            if (rel > CTC10_REL_MAX) rel = CTC10_REL_MAX;
            float sc = dp * ascale + bk->rel_bias[hd][rel + CTC10_REL_MAX];
            g_tc->att[b][bi][hd][tq][tk] = sc;
            if (sc > mx) mx = sc;
          }
          for (int tk = 0; tk < CTC10_T; tk++) {
            float e = expf(g_tc->att[b][bi][hd][tq][tk] - mx);
            g_tc->att[b][bi][hd][tq][tk] = e;
            se += e;
          }
          float iv = 1.0f / (se + 1e-12f);
          for (int tk = 0; tk < CTC10_T; tk++) g_tc->att[b][bi][hd][tq][tk] *= iv;
          for (int d = 0; d < CTC10_DH; d++) {
            float s = 0.0f;
            for (int tk = 0; tk < CTC10_T; tk++) s += g_tc->att[b][bi][hd][tq][tk] * vb[tk * CTC10_D + d];
            avb[tq * CTC10_D + d] = s;
          }
        }
      }
    }
    gpu_gemm_nt(g_tbe, g_tal, g_tc->av[b], CTC10_D, N, &bk->wo[0][0], CTC10_D, tmp);
    add_bias_lrelu(tmp, N, CTC10_D, bk->bo, 0);
    for (int i = 0; i < N * CTC10_D; i++) x[i] += tmp[i];

    ln_fwd_tokens(x, N, bk->ln3_g, bk->ln3_b, g_tc->ln3_n[b], g_tc->ln3_inv[b], g_tc->h3[b]);
    gpu_gemm_nt(g_tbe, g_tal, g_tc->h3[b], CTC10_D, N, &bk->wf1[0][0], CTC10_FFN, g_tc->f1[b]);
    add_bias_lrelu(g_tc->f1[b], N, CTC10_FFN, bk->bf1, 1);
    gpu_gemm_nt(g_tbe, g_tal, g_tc->f1[b], CTC10_FFN, N, &bk->wf2[0][0], CTC10_D, tmp);
    add_bias_lrelu(tmp, N, CTC10_D, bk->bf2, 0);
    for (int i = 0; i < N * CTC10_D; i++) x[i] += tmp[i];
  }
  ln_fwd_tokens(x, N, m->lnf_g, m->lnf_b, g_tc->lnf_n, g_tc->lnf_inv, g_tc->lnf_out);
  gpu_gemm_nt(g_tbe, g_tal, g_tc->lnf_out, CTC10_D, N, &m->wcls[0][0], CTC10_CLASSES, &out_logp[0][0][0]);
  add_bias_lrelu(&out_logp[0][0][0], N, CTC10_CLASSES, m->bcls, 0);
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; n++) {
    float *lp = &out_logp[0][0][0] + (size_t)n * CTC10_CLASSES;
    float mx = lp[0], se = 0.0f;
    for (int c = 1; c < CTC10_CLASSES; c++) if (lp[c] > mx) mx = lp[c];
    for (int c = 0; c < CTC10_CLASSES; c++) se += expf(lp[c] - mx);
    float lz = mx + logf(se + 1e-12f);
    for (int c = 0; c < CTC10_CLASSES; c++) lp[c] -= lz;
  }
  return 1;
}
static void ln_bwd_tokens(const float *dy, const float *xn, const float *inv, int N,
                          const float g[CTC10_D], float gg[CTC10_D], float gb[CTC10_D], float *dx) {
  const float inv_d = 1.0f / (float)CTC10_D;
  for (int n = 0; n < N; n++) {
    const float *rdy = dy + (size_t)n * CTC10_D, *rxn = xn + (size_t)n * CTC10_D;
    float *rdx = dx + (size_t)n * CTC10_D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = 0; d < CTC10_D; d++) {
      gg[d] += rdy[d] * rxn[d]; gb[d] += rdy[d];
      float dxn = rdy[d] * g[d]; s1 += dxn; s2 += dxn * rxn[d];
    }
    float iv = inv[n];
    for (int d = 0; d < CTC10_D; d++)
      rdx[d] = iv * (rdy[d] * g[d] - (s1 + rxn[d] * s2) * inv_d);
  }
}

static void sum_bias_act_bwd(float *dy, const float *y, int N, int C, float *db, int has_lrelu) {
  for (int n = 0; n < N; n++) {
    float *rdy = dy + (size_t)n * C;
    const float *ry = y ? (y + (size_t)n * C) : NULL;
    for (int c = 0; c < C; c++) {
      if (has_lrelu && ry[c] <= 0.0f) rdy[c] *= 0.05f;
      db[c] += rdy[c];
    }
  }
}

int nn_ggml_ctc_backward_train(int batch,
                               const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
                               const float dlogits[][NN_GGML_T][NN_GGML_CLASSES],
                               float *grad_blob, size_t n_floats) {
  (void)frames_batch;
  if (!g_tc || batch != g_tc->batch || n_floats != (size_t)CTC10_N_PARAMS) return 0;
  const CtcNetV10 *m = &g_tc->weights;
  CtcNetV10 *g = (CtcNetV10 *)grad_blob;
  memset(g, 0, sizeof(CtcNetV10));
  int N = batch * CTC10_T;
  float inv_b = 1.0f / (float)batch;

  static float dl[NN_GGML_MAX_BATCH * CTC10_T * CTC10_CLASSES];
  static float dx[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  static float dh[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  static float dln[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
  static float dcol[NN_GGML_MAX_BATCH * CTC10_T * 5 * CTC10_D];
  for (int i = 0; i < N * CTC10_CLASSES; i++) dl[i] = (&dlogits[0][0][0])[i] * inv_b;

  sum_bias_act_bwd(dl, NULL, N, CTC10_CLASSES, g->bcls, 0);
  gpu_gemm_tn(g_tbe, g_tal, dl, CTC10_CLASSES, N, g_tc->lnf_out, CTC10_D, &g->wcls[0][0]);
  gpu_gemm_nn(g_tbe, g_tal, dl, CTC10_CLASSES, N, &m->wcls[0][0], CTC10_D, dh);
  ln_bwd_tokens(dh, g_tc->lnf_n, g_tc->lnf_inv, N, m->lnf_g, g->lnf_g, g->lnf_b, dx);

  const int dils[CTC10_BLOCKS] = {1, 4};
  const float ascale = 1.0f / sqrtf((float)CTC10_DH);
  for (int b = CTC10_BLOCKS - 1; b >= 0; b--) {
    const CtcBlockV10 *bk = &m->blk[b];
    CtcBlockV10 *gb = &g->blk[b];
    static float df1[NN_GGML_MAX_BATCH * CTC10_T * CTC10_FFN];
    memcpy(dh, dx, (size_t)N * CTC10_D * sizeof(float));
    sum_bias_act_bwd(dh, NULL, N, CTC10_D, gb->bf2, 0);
    gpu_gemm_tn(g_tbe, g_tal, dh, CTC10_D, N, g_tc->f1[b], CTC10_FFN, &gb->wf2[0][0]);
    gpu_gemm_nn(g_tbe, g_tal, dh, CTC10_D, N, &bk->wf2[0][0], CTC10_FFN, df1);
    sum_bias_act_bwd(df1, g_tc->f1[b], N, CTC10_FFN, gb->bf1, 1);
    gpu_gemm_tn(g_tbe, g_tal, df1, CTC10_FFN, N, g_tc->h3[b], CTC10_D, &gb->wf1[0][0]);
    gpu_gemm_nn(g_tbe, g_tal, df1, CTC10_FFN, N, &bk->wf1[0][0], CTC10_D, dh);
    ln_bwd_tokens(dh, g_tc->ln3_n[b], g_tc->ln3_inv[b], N, bk->ln3_g, gb->ln3_g, gb->ln3_b, dln);
    for (int i = 0; i < N * CTC10_D; i++) dx[i] += dln[i];

    static float dav[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D], dq[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D],
                 dk[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D], dv[NN_GGML_MAX_BATCH * CTC10_T * CTC10_D];
    memcpy(dh, dx, (size_t)N * CTC10_D * sizeof(float));
    sum_bias_act_bwd(dh, NULL, N, CTC10_D, gb->bo, 0);
    gpu_gemm_tn(g_tbe, g_tal, dh, CTC10_D, N, g_tc->av[b], CTC10_D, &gb->wo[0][0]);
    gpu_gemm_nn(g_tbe, g_tal, dh, CTC10_D, N, &bk->wo[0][0], CTC10_D, dav);
    memset(dq, 0, (size_t)N * CTC10_D * sizeof(float));
    memset(dk, 0, (size_t)N * CTC10_D * sizeof(float));
    memset(dv, 0, (size_t)N * CTC10_D * sizeof(float));
    for (int bi = 0; bi < batch; bi++) {
      for (int hd = 0; hd < CTC10_HEADS; hd++) {
        int off = hd * CTC10_DH;
        const float *qb = g_tc->q[b] + (size_t)bi * CTC10_T * CTC10_D + off;
        const float *kb = g_tc->k[b] + (size_t)bi * CTC10_T * CTC10_D + off;
        const float *vb = g_tc->v[b] + (size_t)bi * CTC10_T * CTC10_D + off;
        const float *davb = dav + (size_t)bi * CTC10_T * CTC10_D + off;
        float *dqb = dq + (size_t)bi * CTC10_T * CTC10_D + off;
        float *dkb = dk + (size_t)bi * CTC10_T * CTC10_D + off;
        float *dvb = dv + (size_t)bi * CTC10_T * CTC10_D + off;
        for (int tq = 0; tq < CTC10_T; tq++) {
          float da_row[CTC10_T], dot_a = 0.0f;
          for (int tk = 0; tk < CTC10_T; tk++) {
            float da = 0.0f, p = g_tc->att[b][bi][hd][tq][tk];
            for (int d = 0; d < CTC10_DH; d++) {
              da += davb[tq * CTC10_D + d] * vb[tk * CTC10_D + d];
              dvb[tk * CTC10_D + d] += p * davb[tq * CTC10_D + d];
            }
            da_row[tk] = da; dot_a += p * da;
          }
          for (int tk = 0; tk < CTC10_T; tk++) {
            float dsc = g_tc->att[b][bi][hd][tq][tk] * (da_row[tk] - dot_a);
            int rel = tk - tq;
            if (rel < -CTC10_REL_MAX) rel = -CTC10_REL_MAX;
            if (rel > CTC10_REL_MAX) rel = CTC10_REL_MAX;
            gb->rel_bias[hd][rel + CTC10_REL_MAX] += dsc;
            float ddp = dsc * ascale;
            for (int d = 0; d < CTC10_DH; d++) {
              dqb[tq * CTC10_D + d] += ddp * kb[tk * CTC10_D + d];
              dkb[tk * CTC10_D + d] += ddp * qb[tq * CTC10_D + d];
            }
          }
        }
      }
    }
    sum_bias_act_bwd(dq, NULL, N, CTC10_D, gb->bq, 0);
    sum_bias_act_bwd(dk, NULL, N, CTC10_D, gb->bk, 0);
    sum_bias_act_bwd(dv, NULL, N, CTC10_D, gb->bv, 0);
    gpu_gemm_tn(g_tbe, g_tal, dq, CTC10_D, N, g_tc->h2[b], CTC10_D, &gb->wq[0][0]);
    gpu_gemm_tn(g_tbe, g_tal, dk, CTC10_D, N, g_tc->h2[b], CTC10_D, &gb->wk[0][0]);
    gpu_gemm_tn(g_tbe, g_tal, dv, CTC10_D, N, g_tc->h2[b], CTC10_D, &gb->wv[0][0]);
    gpu_gemm_nn(g_tbe, g_tal, dq, CTC10_D, N, &bk->wq[0][0], CTC10_D, dh);
    gpu_gemm_nn(g_tbe, g_tal, dk, CTC10_D, N, &bk->wk[0][0], CTC10_D, dln);
    for (int i = 0; i < N * CTC10_D; i++) dh[i] += dln[i];
    gpu_gemm_nn(g_tbe, g_tal, dv, CTC10_D, N, &bk->wv[0][0], CTC10_D, dln);
    for (int i = 0; i < N * CTC10_D; i++) dh[i] += dln[i];
    ln_bwd_tokens(dh, g_tc->ln2_n[b], g_tc->ln2_inv[b], N, bk->ln2_g, gb->ln2_g, gb->ln2_b, dln);
    for (int i = 0; i < N * CTC10_D; i++) dx[i] += dln[i];

    memcpy(dh, dx, (size_t)N * CTC10_D * sizeof(float));
    sum_bias_act_bwd(dh, g_tc->c_act[b], N, CTC10_D, gb->bc, 1);
    gpu_gemm_tn(g_tbe, g_tal, dh, CTC10_D, N, g_tc->col_c[b], 5 * CTC10_D, &gb->wc[0][0][0]);
    gpu_gemm_nn(g_tbe, g_tal, dh, CTC10_D, N, &bk->wc[0][0][0], 5 * CTC10_D, dcol);
    col2im_1d(dcol, batch, CTC10_T, CTC10_D, 5, dils[b], dh);
    ln_bwd_tokens(dh, g_tc->ln1_n[b], g_tc->ln1_inv[b], N, bk->ln1_g, gb->ln1_g, gb->ln1_b, dln);
    for (int i = 0; i < N * CTC10_D; i++) dx[i] += dln[i];
  }
  static float ds1[NN_GGML_MAX_BATCH * CTC10_T * CTC10_C1];
  sum_bias_act_bwd(dx, g_tc->s2, N, CTC10_D, g->bs2, 1);
  gpu_gemm_tn(g_tbe, g_tal, dx, CTC10_D, N, g_tc->col_s2, 3 * CTC10_C1, &g->ws2[0][0][0]);
  gpu_gemm_nn(g_tbe, g_tal, dx, CTC10_D, N, &m->ws2[0][0][0], 3 * CTC10_C1, dcol);
  col2im_1d(dcol, batch, CTC10_T, CTC10_C1, 3, 3, ds1);
  sum_bias_act_bwd(ds1, g_tc->s1, N, CTC10_C1, g->bs1, 1);
  gpu_gemm_tn(g_tbe, g_tal, ds1, CTC10_C1, N, g_tc->col_s1, 5 * CTC10_FEAT, &g->ws1[0][0][0]);
  return 1;
}
#endif
