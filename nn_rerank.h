#ifndef NN_RERANK_H
#define NN_RERANK_H

#include <stddef.h>

#define NNR_VOCAB 41
#define NNR_EMB 16
#define NNR_HID 32

int nn_rerank_weights_loaded(void);
double nn_rerank_score_seq(const char *seq);
int nn_rerank_pick_best(const char cands[4][72], const double *costs,
                        int n_cands);

#endif
