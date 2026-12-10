#ifndef NN_MORSE_H
#define NN_MORSE_H

#include <stddef.h>

#define NN_WIN_TICKS 96 // 24 dits of context at 4 ticks per dit
#define NN_FEAT_DIM                                                            \
  10 // [env, d_env, snr_norm, coh, span, b-2, b-1, b0, b+1, b+2]
#define NN_NUM_CLASSES 38 // A-Z (0..25), 0-9 (26..35), '/' (36), '?' (37)
#define NN_CTC_CLASSES 39 // 0..37 = symbols, 38 = CTC <BLANK>
#define NN_CTC_MAX_LEN 8
#define NN_KEY_CLASSES                                                         \
  4 // 0 = KEY_DOWN, 1 = INTRA_GAP, 2 = CHAR_GAP, 3 = WORD_GAP
#define NN_C1_CH 32
#define NN_C2_CH 48
#define NN_C3_CH 64
#define NN_SE_CH 16
#define NN_POOL_SLOTS 12
#define NN_TIMING_DIM 12
#define NN_POOL_DIM (NN_C3_CH * (NN_POOL_SLOTS + 1) + NN_TIMING_DIM)
#define NN_KEY_IN ((NN_C1_CH + NN_C2_CH + NN_C3_CH) * 3)

typedef struct {
  int enabled;
  float phase_accum;
  float win_sum[9];
  float win_weight;
  float ring[NN_WIN_TICKS][NN_FEAT_DIM];
  int ring_head;
  float prev_f0;
  float cur_coh;
  float p_key_down;
  float p_char_gap;
  float p_word_gap;
  int has_key_prob;
  int qrm_collision;
  int c3_valid;
  float c3_cache[24][NN_C3_CH];
  float elem_logp[32][NN_NUM_CLASSES];
  float elem_wgap_prob[32];
  int elem_valid[32];
} NNMorseState;

int nn_morse_weights_loaded(void);
void nn_morse_init(NNMorseState *nn);
void nn_morse_reset(NNMorseState *nn);
void nn_morse_set_phase_coh(NNMorseState *nn, double coh);
void nn_morse_set_qrm(NNMorseState *nn, int qrm);
void nn_morse_push_frame(NNMorseState *nn, double mag, double env_low,
                         double env_high, const double bins5[5], double step_ms,
                         double est_dot_ms);
void nn_morse_on_element_end(NNMorseState *nn, int viterbi_slot,
                             const double *durs, const double *gaps,
                             double est_dot_ms);
void nn_morse_on_tone_onset(NNMorseState *nn, int prev_viterbi_slot);
void nn_morse_export_window(const NNMorseState *nn,
                            float out_seq[NN_WIN_TICKS][NN_FEAT_DIM]);
void nn_morse_bind_viterbi(const NNMorseState *nn);
double nn_morse_viterbi_char_cost(int end_elem_idx, char ch);
double nn_morse_viterbi_word_bonus(int elem_idx);
int nn_morse_ctc_decode(const NNMorseState *nn, char *out_word, size_t out_cap);

#endif // NN_MORSE_H
