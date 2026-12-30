#ifndef AUDIO_H
#define AUDIO_H

#include "skimmer.h"
#include <signal.h>
#include <stddef.h>

typedef struct AudioSession AudioSession;

int run_wav_playback_quiet(DecoderState *state, const char *wav_path,
                           volatile sig_atomic_t *keep_running);
int run_live_capture_quiet(DecoderState *state,
                           volatile sig_atomic_t *keep_running);

AudioSession *audio_session_create(DecoderState *state, const char *wav_path);
int audio_session_get_device_count(AudioSession *sess);
const char *audio_session_get_device_name(AudioSession *sess, int index,
                                          int *is_default);
int audio_session_start(AudioSession *sess, int device_index);
int audio_session_switch_source(AudioSession *sess, const char *wav_path,
                                int device_index);
void audio_session_set_freq_khz(AudioSession *sess, double user_khz);
int audio_session_get_gain_count(AudioSession *sess);
const char *audio_session_get_gain_label(AudioSession *sess, int index,
                                         char *buf, size_t sz,
                                         int *is_selected);
void audio_session_set_gain_index(AudioSession *sess, int index);
void audio_session_stop(AudioSession *sess);
void drain_and_flush_all_stations(DecoderState *state);
void audio_session_destroy(AudioSession *sess);

#endif // AUDIO_H
