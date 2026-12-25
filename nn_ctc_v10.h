#ifndef NN_CTC_V10_H
#define NN_CTC_V10_H

#include "nn_morse.h"

#define CTC10_VERSION 10
#define CTC10_T 256
#define CTC10_FEAT NN_CTC_FEAT_DIM /* 36 */
#define CTC10_C1 64
#define CTC10_D 128
#define CTC10_HEADS 4
#define CTC10_DH (CTC10_D / CTC10_HEADS) /* 32 */
#define CTC10_FFN 256
#define CTC10_BLOCKS 2
#define CTC10_CLASSES NN_CTC_CLASSES /* 40 */
#define CTC10_REL_MAX 64

typedef struct {
  /* Pre-norm + Dilated Depthwise/Grouped-style Conv1D (k=5, full 128x128) */
  float ln1_g[CTC10_D], ln1_b[CTC10_D];
  float wc[CTC10_D][5][CTC10_D], bc[CTC10_D];
  /* Pre-norm + 4-Head Self-Attention + Relative Distance Bias */
  float ln2_g[CTC10_D], ln2_b[CTC10_D];
  float wq[CTC10_D][CTC10_D], bq[CTC10_D];
  float wk[CTC10_D][CTC10_D], bk[CTC10_D];
  float wv[CTC10_D][CTC10_D], bv[CTC10_D];
  float wo[CTC10_D][CTC10_D], bo[CTC10_D];
  float rel_bias[CTC10_HEADS][2 * CTC10_REL_MAX + 1];
  /* Pre-norm + Pointwise FFN (128 -> 256 -> 128) */
  float ln3_g[CTC10_D], ln3_b[CTC10_D];
  float wf1[CTC10_FFN][CTC10_D], bf1[CTC10_FFN];
  float wf2[CTC10_D][CTC10_FFN], bf2[CTC10_D];
} CtcBlockV10;

typedef struct {
  /* Stem: Conv1D(36->64, k=5) -> Conv1D(64->128, k=3, d=3) */
  float ws1[CTC10_C1][5][CTC10_FEAT], bs1[CTC10_C1];
  float ws2[CTC10_D][3][CTC10_C1], bs2[CTC10_D];
  /* 2x Parallel Temporal Blocks (d=1, d=4) */
  CtcBlockV10 blk[CTC10_BLOCKS];
  /* Final Norm + Classifier Head (128 -> 40) */
  float lnf_g[CTC10_D], lnf_b[CTC10_D];
  float wcls[CTC10_CLASSES][CTC10_D], bcls[CTC10_CLASSES];
} CtcNetV10;

#define CTC10_N_PARAMS ((int)(sizeof(CtcNetV10) / sizeof(float)))

#endif /* NN_CTC_V10_H */
