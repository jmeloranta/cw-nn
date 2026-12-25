#include "nn_ggml.h"
#include "nn_ctc_v10.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_GGML
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

typedef struct {
  struct ggml_tensor *ln1_g, *ln1_b, *wdw, *bdw, *wpw, *bpw;
  struct ggml_tensor *ln2_g, *ln2_b, *wq, *bq, *wk, *bk, *wv, *bv, *wo, *bo;
  struct ggml_tensor *rel_mat;
  struct ggml_tensor *ln3_g, *ln3_b, *wf1, *bf1, *wf2, *bf2;
} GgmlBlockV10;

static pthread_mutex_t g_ggml_lock = PTHREAD_MUTEX_INITIALIZER;
static ggml_backend_t g_backend = NULL;
static ggml_backend_buffer_t g_weight_buf = NULL;
static struct ggml_context *g_weight_ctx = NULL;
static ggml_gallocr_t g_allocr = NULL;
static char g_dev_name[128] = "disabled";
static int g_initialized = 0, g_is_gpu = 0, g_weights_ready = 0;

static struct ggml_tensor *w_ws1, *w_bs1, *w_ws2, *w_bs2;
static GgmlBlockV10 w_blk[CTC10_BLOCKS];
static struct ggml_tensor *w_lnf_g, *w_lnf_b, *w_wcls, *w_bcls;

int nn_ggml_init(void) {
  pthread_mutex_lock(&g_ggml_lock);
  if (g_initialized) {
    int gpu = g_is_gpu;
    pthread_mutex_unlock(&g_ggml_lock);
    return gpu;
  }
  ggml_backend_load_all();
  size_t n_dev = ggml_backend_dev_count();
  ggml_backend_dev_t chosen = NULL;
  for (size_t i = 0; i < n_dev; i++) {
    ggml_backend_dev_t dev = ggml_backend_dev_get(i);
    enum ggml_backend_dev_type dt = ggml_backend_dev_type(dev);
    if (dt == GGML_BACKEND_DEVICE_TYPE_GPU ||
        dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
      chosen = dev;
      g_is_gpu = 1;
      break;
    }
  }
  if (!chosen && n_dev > 0) {
    chosen = ggml_backend_dev_get(0);
    g_is_gpu = 0;
  }
  if (chosen && (g_backend = ggml_backend_dev_init(chosen, NULL))) {
    snprintf(g_dev_name, sizeof(g_dev_name), "%s (%s)",
             ggml_backend_name(g_backend),
             ggml_backend_dev_description(chosen));
    g_allocr =
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_backend));
    g_initialized = (g_allocr != NULL);
    fprintf(stderr, "[GGML] Initialized backend: %s\n", g_dev_name);
  }
  int gpu = g_is_gpu;
  pthread_mutex_unlock(&g_ggml_lock);
  return gpu;
}

void nn_ggml_shutdown(void) {
  pthread_mutex_lock(&g_ggml_lock);
  if (g_allocr) {
    ggml_gallocr_free(g_allocr);
    g_allocr = NULL;
  }
  if (g_weight_buf) {
    ggml_backend_buffer_free(g_weight_buf);
    g_weight_buf = NULL;
  }
  if (g_weight_ctx) {
    ggml_free(g_weight_ctx);
    g_weight_ctx = NULL;
  }
  if (g_backend) {
    ggml_backend_free(g_backend);
    g_backend = NULL;
  }
  g_initialized = g_is_gpu = g_weights_ready = 0;
  pthread_mutex_unlock(&g_ggml_lock);
}

int nn_ggml_available(void) { return g_initialized && g_weights_ready; }
const char *nn_ggml_device_name(void) { return g_dev_name; }

static void
upload_rel_bias(struct ggml_tensor *dst,
                const float rb[CTC10_HEADS][2 * CTC10_REL_MAX + 1]) {
  static float mat[CTC10_HEADS][CTC10_T][CTC10_T];
  for (int h = 0; h < CTC10_HEADS; h++)
    for (int q = 0; q < CTC10_T; q++)
      for (int k = 0; k < CTC10_T; k++) {
        int d = k - q;
        mat[h][q][k] = (d < -CTC10_REL_MAX || d > CTC10_REL_MAX)
                           ? -1e9f
                           : rb[h][d + CTC10_REL_MAX];
      }
  ggml_backend_tensor_set(dst, mat, 0, sizeof(mat));
}
#define SET_T(t, arr) ggml_backend_tensor_set((t), (arr), 0, sizeof(arr))

static void upload_dw_kernel(struct ggml_tensor *dst,
                             const float wdw[CTC10_D][5]) {
  static float diag[CTC10_D][CTC10_D][5];
  memset(diag, 0, sizeof(diag));
  for (int d = 0; d < CTC10_D; d++)
    for (int k = 0; k < 5; k++)
      diag[d][d][k] = wdw[d][k];
  ggml_backend_tensor_set(dst, diag, 0, sizeof(diag));
}

#define SET_T(t, arr) ggml_backend_tensor_set((t), (arr), 0, sizeof(arr))

static void upload_conv_kernel_5(struct ggml_tensor *dst,
                                 const float w[CTC10_C1][5][CTC10_FEAT]) {
  static float tr[CTC10_C1][CTC10_FEAT][5];
  for (int o = 0; o < CTC10_C1; o++)
    for (int c = 0; c < CTC10_FEAT; c++)
      for (int k = 0; k < 5; k++)
        tr[o][c][k] = w[o][k][c];
  ggml_backend_tensor_set(dst, tr, 0, sizeof(tr));
}

static void upload_conv_kernel_3(struct ggml_tensor *dst,
                                 const float w[CTC10_D][3][CTC10_C1]) {
  static float tr[CTC10_D][CTC10_C1][3];
  for (int o = 0; o < CTC10_D; o++)
    for (int c = 0; c < CTC10_C1; c++)
      for (int k = 0; k < 3; k++)
        tr[o][c][k] = w[o][k][c];
  ggml_backend_tensor_set(dst, tr, 0, sizeof(tr));
}

static void upload_dw_kernel(struct ggml_tensor *dst,
                             const float wdw[CTC10_D][5]) {
  static float diag[CTC10_D][CTC10_D][5];
  memset(diag, 0, sizeof(diag));
  for (int d = 0; d < CTC10_D; d++)
    for (int k = 0; k < 5; k++)
      diag[d][d][k] = wdw[d][k];
  ggml_backend_tensor_set(dst, diag, 0, sizeof(diag));
}

int nn_ggml_upload_weights(const float *blob, size_t n_floats) {
  if (!g_initialized || !blob || n_floats != (size_t)CTC10_N_PARAMS)
    return 0;
  const CtcNetV10 *net = (const CtcNetV10 *)blob;
  pthread_mutex_lock(&g_ggml_lock);
  g_weights_ready = 0;
  if (g_weight_buf) {
    ggml_backend_buffer_free(g_weight_buf);
    g_weight_buf = NULL;
  }
  if (g_weight_ctx) {
    ggml_free(g_weight_ctx);
    g_weight_ctx = NULL;
  }

  struct ggml_init_params p = {.mem_size = ggml_tensor_overhead() * 72,
                               .mem_buffer = NULL,
                               .no_alloc = true};
  g_weight_ctx = ggml_init(p);
  if (!g_weight_ctx) {
    pthread_mutex_unlock(&g_ggml_lock);
    return 0;
  }

  w_ws1 =
      ggml_new_tensor_3d(g_weight_ctx, GGML_TYPE_F32, 5, CTC10_FEAT, CTC10_C1);
  w_bs1 = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_C1);
  w_ws2 = ggml_new_tensor_3d(g_weight_ctx, GGML_TYPE_F32, 3, CTC10_C1, CTC10_D);
  w_bs2 = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    GgmlBlockV10 *gb = &w_blk[b];
    gb->ln1_g = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->ln1_b = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->wdw =
        ggml_new_tensor_3d(g_weight_ctx, GGML_TYPE_F32, 5, CTC10_D, CTC10_D);
    gb->bdw = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->wpw = ggml_new_tensor_2d(g_weight_ctx, GGML_TYPE_F32, CTC10_D, CTC10_D);
    gb->bpw = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->ln2_g = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->ln2_b = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->wq = ggml_new_tensor_2d(g_weight_ctx, GGML_TYPE_F32, CTC10_D, CTC10_D);
    gb->bq = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->wk = ggml_new_tensor_2d(g_weight_ctx, GGML_TYPE_F32, CTC10_D, CTC10_D);
    gb->bk = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->wv = ggml_new_tensor_2d(g_weight_ctx, GGML_TYPE_F32, CTC10_D, CTC10_D);
    gb->bv = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->wo = ggml_new_tensor_2d(g_weight_ctx, GGML_TYPE_F32, CTC10_D, CTC10_D);
    gb->bo = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->rel_mat = ggml_new_tensor_3d(g_weight_ctx, GGML_TYPE_F32, CTC10_T,
                                     CTC10_T, CTC10_HEADS);
    gb->ln3_g = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->ln3_b = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
    gb->wf1 =
        ggml_new_tensor_2d(g_weight_ctx, GGML_TYPE_F32, CTC10_D, CTC10_FFN);
    gb->bf1 = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_FFN);
    gb->wf2 =
        ggml_new_tensor_2d(g_weight_ctx, GGML_TYPE_F32, CTC10_FFN, CTC10_D);
    gb->bf2 = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
  }
  w_lnf_g = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
  w_lnf_b = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_D);
  w_wcls =
      ggml_new_tensor_2d(g_weight_ctx, GGML_TYPE_F32, CTC10_D, CTC10_CLASSES);
  w_bcls = ggml_new_tensor_1d(g_weight_ctx, GGML_TYPE_F32, CTC10_CLASSES);

  g_weight_buf = ggml_backend_alloc_ctx_tensors(g_weight_ctx, g_backend);
  if (!g_weight_buf) {
    pthread_mutex_unlock(&g_ggml_lock);
    return 0;
  }

  upload_conv_kernel_5(w_ws1, net->ws1);
  SET_T(w_bs1, net->bs1);
  upload_conv_kernel_3(w_ws2, net->ws2);
  SET_T(w_bs2, net->bs2);
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    const CtcBlockV10 *sb = &net->blk[b];
    GgmlBlockV10 *db = &w_blk[b];
    SET_T(db->ln1_g, sb->ln1_g);
    SET_T(db->ln1_b, sb->ln1_b);
    upload_dw_kernel(db->wdw, sb->wdw);
    SET_T(db->bdw, sb->bdw);
    SET_T(db->wpw, sb->wpw);
    SET_T(db->bpw, sb->bpw);
    SET_T(db->ln2_g, sb->ln2_g);
    SET_T(db->ln2_b, sb->ln2_b);
    SET_T(db->wq, sb->wq);
    SET_T(db->bq, sb->bq);
    SET_T(db->wk, sb->wk);
    SET_T(db->bk, sb->bk);
    SET_T(db->wv, sb->wv);
    SET_T(db->bv, sb->bv);
    SET_T(db->wo, sb->wo);
    SET_T(db->bo, sb->bo);
    upload_rel_bias(db->rel_mat, sb->rel_bias);
    SET_T(db->ln3_g, sb->ln3_g);
    SET_T(db->ln3_b, sb->ln3_b);
    SET_T(db->wf1, sb->wf1);
    SET_T(db->bf1, sb->bf1);
    SET_T(db->wf2, sb->wf2);
    SET_T(db->bf2, sb->bf2);
  }
  SET_T(w_lnf_g, net->lnf_g);
  SET_T(w_lnf_b, net->lnf_b);
  SET_T(w_wcls, net->wcls);
  SET_T(w_bcls, net->bcls);
  g_weights_ready = 1;
  pthread_mutex_unlock(&g_ggml_lock);
  return 1;
}
#undef SET_T

static struct ggml_tensor *apply_ln(struct ggml_context *ctx,
                                    struct ggml_tensor *x,
                                    struct ggml_tensor *g,
                                    struct ggml_tensor *b) {
  x = ggml_norm(ctx, x, 1e-5f);
  x = ggml_mul(ctx, x, ggml_reshape_3d(ctx, g, CTC10_D, 1, 1));
  return ggml_add(ctx, x, ggml_reshape_3d(ctx, b, CTC10_D, 1, 1));
}

static struct ggml_tensor *lin_3d(struct ggml_context *ctx,
                                  struct ggml_tensor *x, struct ggml_tensor *w,
                                  struct ggml_tensor *b, int d_out) {
  struct ggml_tensor *y = ggml_mul_mat(ctx, w, x);
  return ggml_add(ctx, y, ggml_reshape_3d(ctx, b, d_out, 1, 1));
}

static struct ggml_tensor *conv1d_3d(struct ggml_context *ctx,
                                     struct ggml_tensor *x,
                                     struct ggml_tensor *w,
                                     struct ggml_tensor *b, int stride, int pad,
                                     int dil, int c_out) {
  struct ggml_tensor *xt = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
  struct ggml_tensor *yt = ggml_conv_1d(ctx, w, xt, stride, pad, dil);
  yt = ggml_add(ctx, yt, ggml_reshape_3d(ctx, b, 1, c_out, 1));
  return ggml_cont(ctx, ggml_permute(ctx, yt, 1, 0, 2, 3));
}

int nn_ggml_ctc_eval_batch(
    int batch, const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
    float out_logp[][CTC10_T][NN_GGML_CLASSES]) {
  if (!nn_ggml_available() || batch <= 0 || batch > NN_GGML_MAX_BATCH ||
      !frames_batch || !out_logp)
    return 0;
  pthread_mutex_lock(&g_ggml_lock);
  static uint8_t graph_mem[262144];
  struct ggml_init_params gp = {
      .mem_size = sizeof(graph_mem), .mem_buffer = graph_mem, .no_alloc = true};
  struct ggml_context *ctx = ggml_init(gp);
  struct ggml_cgraph *gf = ggml_new_graph_custom(ctx, 512, false);

  struct ggml_tensor *inp =
      ggml_new_tensor_3d(ctx, GGML_TYPE_F32, CTC10_FEAT, CTC10_T_IN, batch);
  ggml_set_input(inp);

  struct ggml_tensor *x = ggml_leaky_relu(
      ctx, conv1d_3d(ctx, inp, w_ws1, w_bs1, 1, 2, 1, CTC10_C1), 0.05f, true);
  x = ggml_leaky_relu(ctx, conv1d_3d(ctx, x, w_ws2, w_bs2, 2, 1, 1, CTC10_D),
                      0.05f, true);
  struct ggml_tensor *dbg_s2 = x, *dbg_b0 = NULL, *dbg_b1 = NULL;
  ggml_set_output(dbg_s2);

  const int dils[CTC10_BLOCKS] = {1, 4};
  for (int b = 0; b < CTC10_BLOCKS; b++) {
    GgmlBlockV10 *gb = &w_blk[b];
    struct ggml_tensor *h = apply_ln(ctx, x, gb->ln1_g, gb->ln1_b);
    h = ggml_leaky_relu(
        ctx, conv1d_3d(ctx, h, gb->wdw, gb->bdw, 1, 2 * dils[b], dils[b], CTC10_D),
        0.05f, true);
    h = ggml_leaky_relu(ctx, lin_3d(ctx, h, gb->wpw, gb->bpw, CTC10_D), 0.05f,
                        true);
    x = ggml_add(ctx, x, h);

    h = apply_ln(ctx, x, gb->ln2_g, gb->ln2_b);
    struct ggml_tensor *q = ggml_permute(
        ctx,
        ggml_reshape_4d(ctx, lin_3d(ctx, h, gb->wq, gb->bq, CTC10_D), CTC10_DH,
                        CTC10_HEADS, CTC10_T, batch),
        0, 2, 1, 3);
    struct ggml_tensor *k = ggml_permute(
        ctx,
        ggml_reshape_4d(ctx, lin_3d(ctx, h, gb->wk, gb->bk, CTC10_D), CTC10_DH,
                        CTC10_HEADS, CTC10_T, batch),
        0, 2, 1, 3);
    struct ggml_tensor *v = ggml_cont(
        ctx, ggml_permute(
                 ctx,
                 ggml_reshape_4d(ctx, lin_3d(ctx, h, gb->wv, gb->bv, CTC10_D),
                                 CTC10_DH, CTC10_HEADS, CTC10_T, batch),
                 1, 2, 0, 3));
    struct ggml_tensor *att =
        ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.0f / sqrtf((float)CTC10_DH));
    att = ggml_add(
        ctx, att,
        ggml_reshape_4d(ctx, gb->rel_mat, CTC10_T, CTC10_T, CTC10_HEADS, 1));
    att = ggml_soft_max(ctx, att);
    struct ggml_tensor *av = ggml_mul_mat(ctx, v, att);
    av = ggml_cont(ctx, ggml_permute(ctx, av, 0, 2, 1, 3));
    av = ggml_reshape_3d(ctx, av, CTC10_D, CTC10_T, batch);
    x = ggml_add(ctx, x, lin_3d(ctx, av, gb->wo, gb->bo, CTC10_D));

    h = apply_ln(ctx, x, gb->ln3_g, gb->ln3_b);
    h = ggml_leaky_relu(ctx, lin_3d(ctx, h, gb->wf1, gb->bf1, CTC10_FFN), 0.05f,
                        true);
    x = ggml_add(ctx, x, lin_3d(ctx, h, gb->wf2, gb->bf2, CTC10_D));
    if (b == 0) { dbg_b0 = x; ggml_set_output(dbg_b0); }
    else        { dbg_b1 = x; ggml_set_output(dbg_b1); }
  }
  x = apply_ln(ctx, x, w_lnf_g, w_lnf_b);
  struct ggml_tensor *probs =
      ggml_soft_max(ctx, lin_3d(ctx, x, w_wcls, w_bcls, CTC10_CLASSES));
  ggml_set_output(probs);

  ggml_build_forward_expand(gf, probs);
  if (!ggml_gallocr_alloc_graph(g_allocr, gf)) {
    ggml_free(ctx); pthread_mutex_unlock(&g_ggml_lock); return 0;
  }
  ggml_backend_tensor_set(inp, frames_batch, 0,
                          (size_t)batch * CTC10_T_IN * CTC10_FEAT * sizeof(float));
  enum ggml_status st = ggml_backend_graph_compute(g_backend, gf);
  static int probed = 0;
  if (st == GGML_STATUS_SUCCESS && !probed) {
    probed = 1;
    static float s2_g[CTC10_T][CTC10_D], b0_g[CTC10_T][CTC10_D], b1_g[CTC10_T][CTC10_D];
    ggml_backend_tensor_get(dbg_s2, s2_g, 0, sizeof(s2_g));
    ggml_backend_tensor_get(dbg_b0, b0_g, 0, sizeof(b0_g));
    ggml_backend_tensor_get(dbg_b1, b1_g, 0, sizeof(b1_g));
    fprintf(stderr, "[GGML-PROBE] s2[0][0]=%.4f b0[0][0]=%.4f b1[0][0]=%.4f\n",
            s2_g[0][0], b0_g[0][0], b1_g[0][0]);
  }
  if (st == GGML_STATUS_SUCCESS) {
    ggml_backend_tensor_get(probs, out_logp, 0,
                            (size_t)batch * CTC10_T * CTC10_CLASSES * sizeof(float));
    float *fp = &out_logp[0][0][0];
    size_t tot = (size_t)batch * CTC10_T * CTC10_CLASSES;
    for (size_t i = 0; i < tot; i++)
      fp[i] = logf(fp[i] > 1e-30f ? fp[i] : 1e-30f);
  }
  ggml_free(ctx);
  pthread_mutex_unlock(&g_ggml_lock);
  return (st == GGML_STATUS_SUCCESS) ? 1 : 0;
}

#else /* !USE_GGML */
int nn_ggml_init(void) { return 0; }
void nn_ggml_shutdown(void) {}
int nn_ggml_available(void) { return 0; }
const char *nn_ggml_device_name(void) { return "disabled (USE_GGML=0)"; }
int nn_ggml_upload_weights(const float *blob, size_t n_floats) { (void)blob; (void)n_floats; return 0; }
int nn_ggml_ctc_eval_batch(int batch, const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
                           float out_logp[][CTC10_T][NN_GGML_CLASSES]) {
  (void)batch; (void)frames_batch; (void)out_logp; return 0;
}
#endif
