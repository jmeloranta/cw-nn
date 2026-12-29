#ifndef NN_GGML_H
#define NN_GGML_H

#include "nn_ctc_v10.h"
#include <stddef.h>

#define NN_GGML_MAX_BATCH 64
#define NN_GGML_T CTC10_T
#define NN_GGML_FEAT_DIM CTC10_FEAT
#define NN_GGML_CLASSES CTC10_CLASSES

int nn_ggml_init(void);
void nn_ggml_shutdown(void);
int nn_ggml_available(void);
const char *nn_ggml_device_name(void);
int nn_ggml_upload_weights(const float *blob, size_t n_floats);
int nn_ggml_ctc_eval_batch(
    int batch, const int *lens,
    const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
    float out_logp[][CTC10_T][NN_GGML_CLASSES]);

#endif
