#ifndef SKIMMER_H
#define SKIMMER_H

#include <stdio.h>
#include <stdatomic.h>
#include "miniaudio.h"
#include "nn_morse.h"

#define SAMPLE_RATE          192000    // 192 kHz IF pipeline
#define WIN_SIZE             3840      // 3840-sample Hann window (20 ms, ~100 Hz main lobe)
#define CORR_WIN_SIZE        7680      // 7680-sample Hann window (40 ms, ~50 Hz narrowband matched filter)
#define PRETRIG_RING_SIZE    262144    // 1.36 s circular audio history for pre-trigger replay
#define FFT_SIZE             16384     // Zero-padded to 16384 points (11.71875 Hz/bin)
#define HOP_SIZE             960       // 960 samples = 5.0 ms step (200 Hz frame rate)
#define BIN_HZ               ((double)SAMPLE_RATE / FFT_SIZE) // 11.71875 Hz

#define MIN_BIN              15        // ~175.8 Hz (b=5 starts at 234.4 Hz, capturing 240+ Hz CW)
#define MAX_BIN              7254      // ~85.0 kHz ceiling (clean SDR anti-aliasing passband)
#define NUM_BINS             (MAX_BIN - MIN_BIN + 1) // 7240 max bins

#define INPUT_SCALE          1.0f      // Scale factor for live mic/radio input
#define MIN_ABS_MAG          0.25      // Minimum raw FFT magnitude floor to reject dead-air silence
#define MAX_STATIONS         128       // Internal tracker pool (prevents slot starvation on wide sweeps)
#define MAX_UI_ROWS          12        // Visible channel rows in the UI
#define MAX_SPOTS            64        // Local ring buffer of deduplicated DX spots
#define GUARD_BINS           11        // +/- 11 bins (+/- 128.9 Hz) Hann main-lobe + first-sidelobe exclusion
#define TRACKER_TIMEOUT_MS   4500.0    // Hold track across QSB fades (4.5s) without lingering on dead channels
#define CANDIDATE_TIMEOUT_MS 1150.0    // Allow slow/weak CQ + word gap (1.15s) before expiring candidate

#define SPEC_COLS            64
#define TEXT_VIEW_LEN        52
#define ELEM_HIST_LEN        8

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    char callsign[16];
    char mode_tag[12];
    char time_str[16];
    double freq_hz;
    int wpm;
    int snr_db;
    int in_db;                    // 1 if matched in MASTER.SCP
} DxSpot;

typedef struct {
    int active;
    int verified;                 // 1 once >= 3 valid elements confirmed
    int valid_elements;
    int track_id;                 // Persistent track ID for logging

    int anchor_bin;               // Initial bin center (+/- 4 bin lock window)
    int tracked_bin;              // Current MAP bin
    double freq_belief[NUM_BINS]; // 1D Bayesian grid within channel window

    // 2-State Kalman Filter (Frequency + Drift Velocity)
    double kf_freq_hz;
    double kf_drift_hz_s;
    double kf_p00, kf_p01, kf_p10, kf_p11;

    // Coherent Complex Correlator Phase & AFC History
    double iq_phase;
    double prev_iq_i;
    double prev_iq_q;
    int    has_prev_iq;
    int    prev_long_win;
    double last_corr_mag;
    double last_neighbor_mag;
    double sub_edge_frac;

    // Dual-Envelope QSB Slicer + QRM Collision Guard
    double env_high;              // Key-down peak envelope (rides down QSB fades)
    double env_low;               // Key-up local noise floor inside channel
    int    env_hold_frames;       // Key-down hang timer to prevent collapse across char gaps
    int    tone_hist[5];          // Adaptive 3/5-frame median debouncer against QSB dips & clicks
    int    qrm_collision;         // 1 when adjacent verified QRM detected within +/- 200 Hz

    // Recursive Bayesian Tone Detector
    double p_tone;
    double prev_p_tone;
    int is_tone_active;

    // Adaptive WPM & Farnsworth Timing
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
    char last_callsign[16];

    // Viterbi Sequence Segmenter & Bimodal Speed-Lock Buffer
    double viterbi_durs[32];
    double viterbi_gaps[32];
    int    viterbi_len;
    double viterbi_lead_gap_ms;
    double pending_gap_ms;

    double early_elem_durs[32];
    double early_elem_gaps[32];
    int    early_buf_len;
    int    early_redecoded;
    int    consec_et;

    double last_frame_snr;
    NNMorseState nn;
} StationTracker;

typedef struct {
    ma_mutex state_mutex;
    StationTracker stations[MAX_STATIONS];
    int next_track_id;
    int active_bins;              // Active passband bins (default 413 = 5.0 kHz, up to NUM_BINS = 85.0 kHz)
    double avg_noise_floor;
    double local_noise_floor[NUM_BINS];
    double display_spectrum[NUM_BINS];

    double squelch_snr;
    double dyn_squelch_offset;    // Dynamic offset added when auto_squelch is enabled
    int auto_squelch;             // 1 = automatically raise squelch during high band QRN
    double dial_khz;              // Optional USB VFO dial frequency in kHz (0.0 = audio Hz mode)
    int quiet_mode;               // 1 = headless mode (no ANSI TUI output)
    int monitor_audio;            // 1 = play demodulated IF passband to default speakers
    double monitor_hz;            // IF monitor frequency in Hz (click waterfall to tune)    
    int debug_elements;           // 1 = print early element timings on speed lock
    int strict_db;                // 1 = only emit DX spots present in MASTER.SCP
    int use_nn_decoder;           // 1 = run hybrid pure-C neural CTC sequence decoder
    int iq_mode;                  // 1 = treat stereo WAV input as quadrature I/Q (+1500 Hz IF shift)
    double iq_offset_khz;         // Optional baseband offset in kHz for --iq mode (-40.0..+40.0)
    int rtlsdr_mode;              // 1 = capture quadrature I/Q from RTL-SDR dongle
    int rtltcp_mode;              // 1 = capture quadrature I/Q from remote rtl_tcp server
    char rtltcp_host[128];        // Remote rtl_tcp host[:port] (default port 1234)
    int kiwisdr_mode;             // 1 = capture quadrature I/Q from public KiwiSDR server
    char kiwisdr_host[128];       // Remote KiwiSDR host[:port] (default port 8073)
    char kiwisdr_pwd[64];         // Optional KiwiSDR channel password
    int rtlsdr_dev_index;         // RTL-SDR device index (default: 0)
    int rtlsdr_gain_tenths;       // Tuner gain in 0.1 dB steps (-1 = auto gain)
    int rtlsdr_direct;            // 0 = quadrature, 1 = I-ADC, 2 = Q-ADC (V3/V4 HF)
    int rtlsdr_ppm;               // Crystal frequency correction in PPM
    int rtlsdr_bw_khz;            // Analog tuner IF bandwidth in kHz (0 = auto)
    double upconverter_khz;       // Optional HF upconverter LO offset in kHz (e.g., 125000.0)
    char db_path[256];
    char log_path[256];
    char csv_path[256];

    double running_rms;
    double peak_dbfs;             // Smoothed peak audio input level in dBFS
    int clip_hold_frames;         // Hold timer for CLIP indicator when |sample| >= 0.985
    unsigned long nb_blanked_frames;
    int consecutive_blanked;
    int qrn_hold_frames;          // Hold timer for QRN status indicator after static bursts

    float sample_ring[WIN_SIZE];
    int ring_fill;
    double hann_window[WIN_SIZE];

    float corr_ring[PRETRIG_RING_SIZE];
    int corr_head;                // Circular write index into corr_ring
    double corr_hann_window[CORR_WIN_SIZE];

    char source_name[128];
    int is_wav_mode;
    atomic_int playback_finished;
    FILE *log_file;
    FILE *spot_file;
    DxSpot spots[MAX_SPOTS];
    int spot_count;
    char last_spot_banner[96];
    double acq_accum[NUM_BINS];      // Temporal SNR integrator for weak DX stations
} DecoderState;

int compare_doubles(const void *a, const void *b);

#endif // SKIMMER_H
