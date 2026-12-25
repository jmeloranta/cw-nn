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

/* Initialize ggml backend (prefers Vulkan/CUDA/Metal GPU, falls back to CPU).
 * Returns 1 if a hardware GPU backend is active, 0 if CPU/disabled. */
int nn_ggml_init(void);

/* Shut down backend and free GPU/host buffers. */
void nn_ggml_shutdown(void);

/* Returns 1 if ggml runtime is initialized and ready, 0 otherwise. */
int nn_ggml_available(void);

/* Returns active backend device name (e.g., "Vulkan0 (AMD Radeon...)"). */
const char *nn_ggml_device_name(void);

/* Upload model weights blob (flat float array) to device memory.
 * Returns 1 on success, 0 on failure. */
int nn_ggml_upload_weights(const float *blob, size_t n_floats);

/* Batched CTC encoder forward pass:
 *   frames_batch: [batch][NN_GGML_T][NN_GGML_FEAT_DIM]
 *   out_logp:     [batch][NN_GGML_T][NN_GGML_CLASSES] (log-softmax per frame)
 * Returns 1 on success, 0 if caller should fall back to CPU C path. */
int nn_ggml_ctc_eval_batch(int batch,
                           const float frames_batch[][NN_GGML_T][NN_GGML_FEAT_DIM],
                           float out_logp[][NN_GGML_T][NN_GGML_CLASSES]);

#ifdef __cplusplus
}
#endif

#endif /* NN_GGML_H */
