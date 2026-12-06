#define _DEFAULT_SOURCE
#include "skimmer.h"
#include "audio.h"
#include "ui.h"
#include "morse.h"
#include "morse_internal.h"
#include "calldb.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <signal.h>
#include <time.h>

int run_gtk_ui(DecoderState *state, AudioSession *session);

static volatile sig_atomic_t keep_running = 1;

static void handle_sigint(int sig) {
    (void)sig;
    keep_running = 0;
}

int compare_doubles(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void print_usage(const char *prog) {
    printf("Usage: %s [options] [input.wav]\n", prog);
    printf("Options:\n");
    printf("  -s, --squelch <snr>   Set base detection SNR threshold (default: 3.8)\n");
    printf("      --no-auto         Disable dynamic auto-squelch on startup\n");
    printf("  -f, --freq <khz>      Set USB VFO / I/Q center frequency in kHz (e.g., 7020.0)\n");
    printf("  -w, --width <khz>     Set decoder passband width in kHz (2.0..20.0, default: 5.0)\n");
    printf("  -d, --db <file>       Set callsign database path (default: MASTER.SCP)\n");
    printf("      --strict-db       Only emit DX spots found in callsign database\n");
    printf("      --nn              Use hybrid neural + Viterbi sequence decoder\n");
    printf("      --iq              Decode stereo I/Q WAV recording (+1500 Hz IF shift + AGC)\n");
    printf("      --iq-offset <khz> Pan I/Q baseband offset in kHz (e.g., -5.0 or +5.0)\n");
    printf("  -l, --log <file>      Set decoded text log file (default: cw_skimmer_log.txt)\n");
    printf("  -c, --csv <file>      Set DX spot CSV log file (default: cw_spots.csv)\n");
    printf("  -q, --quiet           Headless mode (no GUI, print spots/decodes to stdout)\n");
    printf("      --debug-elements  Print element timings on speed lock to log & stderr\n");
    printf("  -h, --help            Show this help message\n");
}

int main(int argc, char **argv) {
    signal(SIGINT, handle_sigint);
    signal(SIGTERM, handle_sigint);

    DecoderState *state = calloc(1, sizeof(DecoderState));
    if (!state) {
        fprintf(stderr, "Fatal: Out of memory\n");
        return 1;
    }

    state->next_track_id = 1;
    state->active_bins = 413; /* 5.0 kHz default passband */
    state->squelch_snr = 3.8;
    state->dyn_squelch_offset = 0.0;
    state->auto_squelch = 1;
    state->peak_dbfs = -60.0;
    state->dial_khz = 0.0;
    state->quiet_mode = 0;
    state->debug_elements = 0;
    state->strict_db = 0;
    state->use_nn_decoder = 0;
    state->iq_mode = 0;
    state->iq_offset_khz = 0.0;
    snprintf(state->db_path, sizeof(state->db_path), "MASTER.SCP");
    snprintf(state->log_path, sizeof(state->log_path), "cw_skimmer_log.txt");
    snprintf(state->csv_path, sizeof(state->csv_path), "cw_spots.csv");
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner), "Listening for CQ / QRZ / Callsigns...");

    const char *wav_path = NULL;
    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--squelch") == 0) && i + 1 < argc) {
            state->squelch_snr = atof(argv[++i]);
            if (state->squelch_snr < 2.0) state->squelch_snr = 2.0;
        } else if (strcmp(argv[i], "--no-auto") == 0) {
            state->auto_squelch = 0;
        } else if ((strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "--freq") == 0) && i + 1 < argc) {
            state->dial_khz = atof(argv[++i]);
        } else if ((strcmp(argv[i], "-w") == 0 || strcmp(argv[i], "--width") == 0) && i + 1 < argc) {
            double w_khz = atof(argv[++i]);
            if (w_khz < 2.0) w_khz = 2.0;
            if (w_khz > 20.0) w_khz = 20.0;
            int bins = (int)llround((w_khz * 1000.0) / BIN_HZ) - MIN_BIN + 1;
            if (bins < 160) bins = 160;
            if (bins > NUM_BINS) bins = NUM_BINS;
            state->active_bins = bins;
        } else if ((strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--db") == 0) && i + 1 < argc) {
            snprintf(state->db_path, sizeof(state->db_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--strict-db") == 0) {
            state->strict_db = 1;
        } else if (strcmp(argv[i], "--nn") == 0) {
            state->use_nn_decoder = 1;
        } else if (strcmp(argv[i], "--iq") == 0) {
            state->iq_mode = 1;
        } else if (strcmp(argv[i], "--iq-offset") == 0 && i + 1 < argc) {
            state->iq_offset_khz = atof(argv[++i]);
        } else if ((strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--log") == 0) && i + 1 < argc) {
            snprintf(state->log_path, sizeof(state->log_path), "%s", argv[++i]);
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--csv") == 0) && i + 1 < argc) {
            snprintf(state->csv_path, sizeof(state->csv_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "-q") == 0 || strcmp(argv[i], "--quiet") == 0) {
            state->quiet_mode = 1;
        } else if (strcmp(argv[i], "--debug-elements") == 0) {
            state->debug_elements = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            free(state);
            return 0;
        } else if (argv[i][0] != '-') {
            wav_path = argv[i];
        }
    }

    if (state->iq_mode && state->dial_khz > 1.5) {
        state->dial_khz += state->iq_offset_khz - 1.5;
    }

    if (state->use_nn_decoder && !nn_morse_weights_loaded()) {
        fprintf(stderr, "[NN] Warning: nn_weights.h not compiled in; run make train.\n");
    }

    int loaded_calls = calldb_load(state->db_path);
    if (loaded_calls > 0 && state->quiet_mode) {
        fprintf(stderr, "[CALLDB] Loaded %d callsigns from %s\n", loaded_calls, state->db_path);
    }

    if (ma_mutex_init(&state->state_mutex) != MA_SUCCESS) {
        fprintf(stderr, "Failed to initialize state mutex\n");
        calldb_free();
        free(state);
        return 1;
    }

    for (int i = 0; i < WIN_SIZE; i++) {
        state->hann_window[i] = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (WIN_SIZE - 1)));
    }
    for (int i = 0; i < CORR_WIN_SIZE; i++) {
        state->corr_hann_window[i] = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (CORR_WIN_SIZE - 1)));
    }
    state->ring_fill = WIN_SIZE / 2;

    state->log_file = fopen(state->log_path, "a");
    if (state->log_file) {
        time_t now = time(NULL);
        struct tm *t = localtime(&now);
        char ts[32];
        strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", t);
        if (state->quiet_mode) {
            printf("\n--- Session started: %s%s ---\n", ts, state->debug_elements ? " [DEBUG-ELEMENTS]" : "");
        }
        fprintf(state->log_file, "\n--- Session started: %s%s ---\n",
                ts, state->debug_elements ? " [DEBUG-ELEMENTS]" : "");
        fflush(state->log_file);
    }

    int ok = 0;
    if (state->quiet_mode) {
        ok = (wav_path != NULL)
            ? run_wav_playback_quiet(state, wav_path, &keep_running)
            : run_live_capture_quiet(state, &keep_running);
    } else {
        AudioSession *sess = audio_session_create(state, wav_path);
        if (sess) {
            ok = run_gtk_ui(state, sess);
            audio_session_destroy(sess);
        }
    }

    ma_mutex_lock(&state->state_mutex);
    for (int i = 0; i < MAX_STATIONS; i++) {
        StationTracker *st = &state->stations[i];
        if (st->active) {
            for (int f = 0; f < 160 && st->active; f++) {
                st->prev_p_tone = st->p_tone;
                st->p_tone = 0.01;
                process_station_morse(state, st, 0, 5.0);
            }
            if (st->active) flush_station_log(state, st);
        }
    }
    ma_mutex_unlock(&state->state_mutex);

    if (state->log_file) fclose(state->log_file);
    if (state->spot_file) fclose(state->spot_file);
    ma_mutex_uninit(&state->state_mutex);
    calldb_free();
    free(state);
    return ok ? 0 : 1;
}
