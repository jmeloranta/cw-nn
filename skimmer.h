#ifndef SKIMMER_H
#define SKIMMER_H

#include "lua_post.h"
#include "miniaudio.h"
#include "nn_acq.h"
#include "nn_morse.h"
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

#define SAMPLE_RATE 192000 // 192 kHz IF pipeline
#define WIN_SIZE 3840      // 3840-sample Hann window (20 ms, ~100 Hz main lobe)
#define CORR_WIN_SIZE                                                          \
  7680 // 7680-sample Hann window (40 ms, ~50 Hz narrowband matched filter)
#define DX_NARROW_WIN_SIZE                                                     \
  17280 // 17280-sample Hann window (90 ms, ~22 Hz ultra-narrow DX filter)
#define PRETRIG_RING_SIZE                                                      \
  524288               // 2.73 s circular audio history for pre-trigger replay
#define FFT_SIZE 16384 // Zero-padded to 16384 points (11.71875 Hz/bin)
#define HOP_SIZE 960   // 960 samples = 5.0 ms step (200 Hz frame rate)
#define BIN_HZ ((double)SAMPLE_RATE / FFT_SIZE) // 11.71875 Hz

#define MIN_BIN 15   // ~175.8 Hz (b=5 starts at 234.4 Hz, capturing 240+ Hz CW)
#define MAX_BIN 7254 // ~85.0 kHz ceiling (clean SDR anti-aliasing passband)
#define NUM_BINS (MAX_BIN - MIN_BIN + 1) // 7240 max bins

#define IF_CENTER_HZ 1500.0 // Audio IF that the dial frequency maps to
#define IF_CENTER_KHZ (IF_CENTER_HZ / 1000.0)
#define INPUT_SCALE 1.0f // Scale factor for live mic/radio input
#define MIN_ABS_MAG                                                            \
  0.25 // Minimum raw FFT magnitude floor to reject dead-air silence
#define MAX_STATIONS                                                           \
  128 // Internal tracker pool (prevents slot starvation on wide sweeps)
#define MAX_UI_ROWS 12 // Visible channel rows in the UI
#define MAX_SPOTS 256  // Local ring buffer of deduplicated DX spots
#define GUARD_BINS                                                             \
  11 // +/- 11 bins (+/- 128.9 Hz) Hann main-lobe + first-sidelobe exclusion
#define TRACKER_TIMEOUT_MS                                                     \
  4800.0 // Hold track across QSB fades (4.8s) without blocking adjacent
         // channels
#define CANDIDATE_TIMEOUT_MS                                                   \
  1150.0 // Allow slow/weak CQ + word gap (1.15s) before expiring candidate

#define SPEC_COLS 64
#define TEXT_VIEW_LEN 52
#define ELEM_HIST_LEN 8

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
  char callsign[16];
  char mode_tag[16];
  char time_str[16];
  double freq_hz;
  int wpm;
  int snr_db;
  int in_db;
} DxSpot;

typedef struct {
  int active;
  int verified;
  int valid_elements;
  int track_id;

  int anchor_bin;
  int tracked_bin;

  double kf_freq_hz;
  double kf_drift_hz_s;
  double kf_p00, kf_p01, kf_p10, kf_p11;

  double iq_phase;
  double last_coh;
  double prev_iq_i;
  double prev_iq_q;
  int has_prev_iq;
  int prev_long_win;
  double last_corr_mag;
  double last_neighbor_mag;
  double sub_edge_frac;

  double env_high;
  double env_low;
  int env_hold_frames;
  int tone_hist[5];
  int qrm_collision;

  double p_tone;
  double prev_p_tone;
  int is_tone_active;

  double est_dot_ms;
  double est_dah_ms;
  double locked_dot_ms;
  double est_char_gap_ms;
  double dot_hist[ELEM_HIST_LEN];
  int dot_hist_count;
  int dot_hist_idx;
  double gap_hist[ELEM_HIST_LEN];
  int gap_hist_count;
  int gap_hist_idx;

  double active_ms;
  double silence_ms;
  double time_since_last_tone;
  char current_symbol[16];
  int sym_idx;

  char rolling_text[TEXT_VIEW_LEN + 1];
  int text_len;
  char log_buf[128];
  int log_idx;
  char vit_log_buf[TEXT_VIEW_LEN + 1];
  int vit_log_len;
  char last_callsign[16];
  char runner_callsign[16];

  double viterbi_durs[NN_MAX_SLOTS];
  double viterbi_gaps[NN_MAX_SLOTS];
  int viterbi_len;
  double viterbi_lead_gap_ms;
  double pending_gap_ms;

  double early_elem_durs[32];
  double early_elem_gaps[32];
  int early_buf_len;
  int early_redecoded;
  int consec_et;

  double last_frame_snr;
  double peak_mag;
  NNMorseState nn;
  lua_State *lua_vm;
} StationTracker;

typedef struct {
  ma_mutex state_mutex;
  StationTracker stations[MAX_STATIONS];
  int next_track_id;
  int active_bins;
  double avg_noise_floor;
  double local_noise_floor[NUM_BINS];
  double display_spectrum[NUM_BINS];

  double squelch_snr;
  double dyn_squelch_offset;
  int auto_squelch;
  int noise_blanker;
  _Atomic double nb_thresh;
  double dial_khz;
  int quiet_mode;
  atomic_int monitor_audio;
  _Atomic double monitor_hz;
  _Atomic double monitor_bw_hz;
  int debug_elements;
  int strict_db;
  int telnet_port;
  int use_nn_decoder;
  int use_nn_wpm;
  int hybrid_spots;
  atomic_int iq_mode;
  double iq_offset_khz;
  int iq_offset_explicit;
  atomic_int rtlsdr_mode;
  atomic_int rtltcp_mode;
  char rtltcp_host[128];
  atomic_int kiwisdr_mode;
  char kiwisdr_host[128];
  char my_call[24];
  char kiwisdr_pwd[64];
  int rtlsdr_dev_index;
  int rtlsdr_gain_tenths;
  int rtlsdr_direct;
  int rtlsdr_ppm;
  int rtlsdr_bw_khz;
  double upconverter_khz;
  char db_path[256];
  char log_path[256];
  char csv_path[256];
  char mode_name[32];
  char lua_path[256];
  char ctc_weights_path[512];
  char config_path[512];
  char wav_path[512];
  int audio_dev_index;

  double running_rms;
  double peak_dbfs;
  int clip_hold_frames;
  atomic_int nn_throttle_hold;
  unsigned long nb_blanked_frames;
  int consecutive_blanked;
  int qrn_hold_frames;

  float sample_ring[WIN_SIZE];
  int ring_fill;
  double hann_window[WIN_SIZE];

  float corr_ring[PRETRIG_RING_SIZE];
  int corr_head;
  double corr_hann_window[CORR_WIN_SIZE];
  double dx_narrow_hann_window[DX_NARROW_WIN_SIZE];

  char source_name[128];
  atomic_int is_wav_mode;
  int is_recording;
  char record_path[512];
  atomic_int playback_finished;
  FILE *log_file;
  FILE *spot_file;
  ma_mutex ctc_dump_mutex;
  FILE *ctc_dump_file;
  uint32_t ctc_dump_count;
  char ctc_dump_path[512];
  int extract_ann_mode;
  char extract_ann_out_path[512];
  DxSpot spots[MAX_SPOTS];
  int spot_count;
  char last_spot_banner[96];
  double acq_accum[NUM_BINS];
  float acq_tf_ring[NN_ACQ_FRAMES][NUM_BINS];
  int acq_tf_head;
  int acq_tf_rows;
  unsigned long acq_tf_due;
  unsigned long frame_count;
  int bin_cooldown[NUM_BINS];
  uint8_t fail_count[NUM_BINS];
  atomic_int spyserver_mode;
  int spyserver_gain;
  int spyserver_int16;
  char spyserver_host[256];
} DecoderState;

int compare_doubles(const void *a, const void *b);

#endif // SKIMMER_H
