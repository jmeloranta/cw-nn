#ifndef NN_MORSE_H
#define NN_MORSE_H

#include <stddef.h>

#define NN_WIN_TICKS   96
#define NN_FEAT_DIM     4
#define NN_C1_CH       24
#define NN_C2_CH       32
#define NN_NUM_CLASSES 38 /* 0..25=A-Z, 26..35=0-9, 36='/', 37='?' */

typedef struct {
    int enabled;
    float phase_accum;
    float win_sum[3];
    float win_weight;
    float ring[NN_WIN_TICKS][NN_FEAT_DIM];
    int ring_head;
    float prev_f0;
    float elem_logp[32][NN_NUM_CLASSES];
    int elem_valid[32];
} NNMorseState;

void   nn_morse_init(NNMorseState *nn);
void   nn_morse_reset(NNMorseState *nn);
int    nn_morse_weights_loaded(void);
void   nn_morse_push_frame(NNMorseState *nn, double mag, double env_low, double env_high,
                           double mag_c, double mag_neighbor_max,
                           double step_ms, double est_dot_ms);
void   nn_morse_export_window(const NNMorseState *nn, float out_seq[NN_WIN_TICKS][NN_FEAT_DIM]);
void   nn_morse_on_element_end(NNMorseState *nn, int viterbi_slot);
void   nn_morse_bind_viterbi(const NNMorseState *nn);
double nn_morse_viterbi_char_cost(int end_elem_idx, char ch);

#endif
