#ifndef NN_RERANK_H
#define NN_RERANK_H

#include <stddef.h>

#define NNR_VOCAB 41
#define NNR_EMB 16
#define NNR_HID 32
#define NNR_MAX_NBEST 10

int nn_rerank_weights_loaded(void);
double nn_rerank_score_seq(const char *seq);
int nn_rerank_pick_best(const char cands[4][72], const double *costs,
                        int n_cands);
int nn_rerank_final_pick(const char cands[][64], const double *vit_costs,
                         int n_cands, const char *vit_top1,
                         const char *lua_pick, const char *ctc_word,
                         float ctc_conf, int ctc_ok, int n_elems,
                         const char *runner_call, const char *last_call,
                         const char *recent_log, float env_snr, float wpm);

#endif
