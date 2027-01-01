#ifndef NN_ACQ_H
#define NN_ACQ_H

#include <stdint.h>

#define NN_ACQ_VERSION 2
#define NN_ACQ_FRAMES 64
#define NN_ACQ_ROW_HOPS 3
#define NN_ACQ_BINS 9
#define NN_ACQ_C1 12
#define NN_ACQ_C2 16
#define NN_ACQ_HID 24

#define NN_ACQ_MIN_P_RULES 0.20f
#define NN_ACQ_MIN_P_NN 0.90f
#define NN_ACQ_MIN_P_NN_DX 0.74f

int nn_acq_weights_loaded(void);
int nn_acq_load_weights(const char *path);
void nn_acq_reset_weights(void);
const char *nn_acq_active_path(void);
float nn_acq_eval_patch(const float patch[NN_ACQ_FRAMES][NN_ACQ_BINS]);

#endif
