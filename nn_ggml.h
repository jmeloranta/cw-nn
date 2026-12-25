#ifndef NN_GGML_H
#define NN_GGML_H

#include "nn_morse.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NN_GGML_MAX_BATCH 64
#define NN_GGML_T 256
#define NN_GGML_FEAT_DIM NN_CTC_FEAT_DIM
#define NN_GGML_CLASSES NN_CTC_CLASSES

int nn_ggml_init(void);
void nn_ggml_shutdown(void);
int nn_ggml_available(void);
const char *nn_ggml_device_name(void);
int nn_ggml_upload_weights(const float *blob, size_t n_floats);

int nn_ggml_ctc_eval_batch(int batch,
                           const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
                           float out_logp[][NN_GGML_T][NN_GGML_CLASSES]);

/* Batched GPU forward + backward pass for training (requires batch <= NN_GGML_MAX_BATCH).
 * 1. Evaluates forward pass on GPU -> writes logp_out[batch][T][CLASSES].
 * 2. Caller computes CTC dlogits[batch][T][CLASSES] on CPU.
 * 3. nn_ggml_ctc_backward_batch() computes exact parameter gradients into grad_blob. */
int nn_ggml_ctc_forward_train(int batch,
                              const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
                              float out_logp[][NN_GGML_T][NN_GGML_CLASSES]);

int nn_ggml_ctc_backward_train(int batch,
                               const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
                               const float dlogits[][NN_GGML_T][NN_GGML_CLASSES],
                               float *grad_blob, size_t n_floats);

void nn_ggml_train_set_weights(const float *blob, size_t n_floats);

#ifdef __cplusplus
}
#endif

#endif /* NN_GGML_H */
