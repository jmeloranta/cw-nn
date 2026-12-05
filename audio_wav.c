#define _DEFAULT_SOURCE
#include "audio_internal.h"
#include <stdio.h>
#include <unistd.h>

static void feed_wav_decoder(DecoderState *state, ma_decoder *decoder,
                             int throttle, int (*should_continue)(void *), void *ctx) {
    float chunk[1024];
    double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;
    int frame_counter = 0;

    while (should_continue(ctx)) {
        ma_uint64 frames_read = 0;
        ma_result res = ma_decoder_read_pcm_frames(decoder, chunk, 1024, &frames_read);
        if (frames_read > 0) {
            audio_process_chunk(state, chunk, (ma_uint32)frames_read, step_ms);
            if (throttle && (++frame_counter % 3 == 0)) usleep(12000);
        }
        if (res != MA_SUCCESS || frames_read == 0) break;
    }

    float tail_silence[4096] = {0};
    for (int t = 0; t < 30 && should_continue(ctx); t++) {
        audio_process_chunk(state, tail_silence, 4096, step_ms);
    }
    atomic_store(&state->playback_finished, 1);
}

static int session_active(void *ctx) {
    return !atomic_load(&((AudioSession *)ctx)->stop_flag);
}

static int flag_active(void *ctx) {
    return *(volatile sig_atomic_t *)ctx != 0;
}

void wav_worker_run(AudioSession *sess) {
    ma_decoder_config dec_cfg = ma_decoder_config_init(ma_format_f32, 1, SAMPLE_RATE);
    ma_decoder decoder;
    if (ma_decoder_init_file(sess->wav_path, &dec_cfg, &decoder) != MA_SUCCESS) {
        fprintf(stderr, "Failed to open WAV file: %s\n", sess->wav_path);
        atomic_store(&sess->state->playback_finished, 1);
        return;
    }
    feed_wav_decoder(sess->state, &decoder, 1, session_active, sess);
    ma_decoder_uninit(&decoder);
}

int run_wav_playback_quiet(DecoderState *state, const char *wav_path, volatile sig_atomic_t *keep_running) {
    state->is_wav_mode = 1;
    snprintf(state->source_name, sizeof(state->source_name), "WAV: %s", wav_path);

    ma_decoder_config dec_cfg = ma_decoder_config_init(ma_format_f32, 1, SAMPLE_RATE);
    ma_decoder decoder;
    if (ma_decoder_init_file(wav_path, &dec_cfg, &decoder) != MA_SUCCESS) {
        fprintf(stderr, "Failed to open WAV file: %s\n", wav_path);
        return 0;
    }
    feed_wav_decoder(state, &decoder, 0, flag_active, (void *)keep_running);
    ma_decoder_uninit(&decoder);
    return 1;
}

int run_live_capture_quiet(DecoderState *state, volatile sig_atomic_t *keep_running) {
    AudioSession *sess = audio_session_create(state, NULL);
    if (!sess || !audio_session_start(sess, -1)) {
        fprintf(stderr, "Failed to start audio capture device.\n");
        audio_session_destroy(sess);
        return 0;
    }
    while (*keep_running) usleep(65000);
    audio_session_destroy(sess);
    return 1;
}
