#ifndef NN_MORSE_H
#define NN_MORSE_H
#include "nn_config.h"
#include <stddef.h>
#include <stdint.h>

#define NN_WIN_TICKS 32
#define NN_FEAT_DIM 26
#define NN_CTC_FEAT_DIM 46
#define NN_C1_CH 32
#define NN_C2_CH 48
#define NN_C3_CH 64
#define NN_TIMING_DIM 14
#define NN_POOL_DIM (NN_C3_CH * 3 + NN_TIMING_DIM)
#define NN_HID_DIM 96
#define NN_MARK_CLASSES 3
#define NN_GAP_CLASSES 3
#define NN_CHAR_CLASSES 38
#define NN_CTC_SPACE_ID 38
#define NN_CTC_BLANK_ID 39
#define NN_CTC_CLASSES 40
#define NN_TONE_WIN 16
#define NN_TONE_CH 16
#define NN_CTC_BUF_FRAMES 1280
#define NN_MAX_SLOTS 64

typedef struct {
  int enabled;
  int qrm_collision;
  float cur_coh;
  float cur_dphi;
  float cur_par;
  float cur_sub_iq[8];
  float cur_probe5_iq[10];
  float cur_narrow5_iq[10];
  float probe_l;
  float probe_c;
  float probe_r;
  float prev_f0;
  float prev_df0;
  float fast_env;
  float ring[NN_WIN_TICKS][NN_FEAT_DIM];
  int ring_head;
  float elem_mark_logp[NN_MAX_SLOTS][NN_MARK_CLASSES];
  float elem_gap_logp[NN_MAX_SLOTS][NN_GAP_CLASSES];
  float elem_wgap_prob[NN_MAX_SLOTS];
  float elem_logp[NN_MAX_SLOTS][NN_CHAR_CLASSES];
  int elem_valid[NN_MAX_SLOTS];
  int gap_valid[NN_MAX_SLOTS];
  int char_valid[NN_MAX_SLOTS];
  float p_key_down;
  float p_char_gap;
  float p_word_gap;
  int has_key_prob;
  float ctc_frames[NN_CTC_BUF_FRAMES][NN_CTC_FEAT_DIM];
  int ctc_len;
  int ctc_tick;
  int ctc_stride;
} NNMorseState;

#define NN_BEAM_MODE_CONTEST 0
#define NN_BEAM_MODE_GENERAL 1

void nn_morse_set_beam_mode(int mode);
int nn_morse_get_beam_mode(void);

void nn_morse_init(NNMorseState *nn);
void nn_morse_reset(NNMorseState *nn);
void nn_morse_ctc_reset(NNMorseState *nn);
int nn_morse_weights_loaded(void);
int nn_morse_ctc_weights_loaded(void);
int nn_morse_load_ctc_weights(const char *path);
void nn_morse_reset_ctc_weights(void);
const char *nn_morse_active_ctc_path(void);
void nn_morse_set_phase_coh(NNMorseState *nn, double coh);
void nn_morse_set_qrm(NNMorseState *nn, int qrm);
void nn_morse_set_probes(NNMorseState *nn, double mag_l, double mag_c,
                         double mag_r);
void nn_morse_set_beat_feats(NNMorseState *nn, double dphi_norm,
                             double subhop_par, const float sub_iq[8]);
void nn_morse_set_probe5_iq(NNMorseState *nn, const float probe5_iq[10]);
void nn_morse_set_narrow5_iq(NNMorseState *nn, const float narrow5_iq[10]);

void nn_morse_push_frame(NNMorseState *nn, double mag, double env_low,
                         double env_high, const double bins5[5], double step_ms,
                         double est_dot_ms);
void nn_morse_on_element_end(NNMorseState *nn, int viterbi_slot,
                             const double *durs, const double *gaps,
                             double est_dot_ms);
void nn_morse_on_tone_onset(NNMorseState *nn, int next_viterbi_slot,
                            const double *durs, const double *gaps,
                            double gap_ms, double est_dot_ms);
void nn_morse_export_window(const NNMorseState *nn,
                            float out_seq[NN_WIN_TICKS][NN_FEAT_DIM]);
void nn_morse_export_tone_win(const NNMorseState *nn,
                              float out_seq[NN_TONE_WIN][NN_FEAT_DIM]);

void nn_morse_bind_viterbi(const NNMorseState *nn);
double nn_morse_viterbi_mark_cost(int elem_idx, int is_dah);
double nn_morse_viterbi_glitch_cost(int elem_idx);
double nn_morse_viterbi_char_cost(int end_elem_idx, char ch);
double nn_morse_viterbi_word_bonus(int elem_idx);
int nn_morse_ctc_decode(const NNMorseState *nn, char *out_word, size_t out_cap,
                        float *out_conf);
int nn_morse_ctc_decode_scaled(const NNMorseState *nn, double target_dot_ms,
                               char *out_word, size_t out_cap, float *out_conf);
int nn_morse_ctc_decode_dual(const NNMorseState *nn, double dot_a, double dot_b,
                             char *out_a, size_t cap_a, float *conf_a,
                             char *out_b, size_t cap_b, float *conf_b);
int nn_morse_viterbi_active(void);

#endif
