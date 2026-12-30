#ifndef WAV_REC_H
#define WAV_REC_H

#include "skimmer.h"
#include <stddef.h>
#include <stdint.h>

/* Starts recording 16-bit PCM WAV (1 ch for audio, 2 ch for I/Q) at
 * SAMPLE_RATE. If custom_path is NULL or empty, auto-generates a timestamped
 * filename. Returns 1 on success, 0 on failure. */
int wav_rec_start(DecoderState *state, const char *custom_path, char *out_path,
                  size_t out_path_sz);

/* Stops active recording, flushes ring buffer, and patches WAV header sizes. */
void wav_rec_stop(DecoderState *state);

/* Non-blocking push from real-time capture threads (mono or interleaved I/Q).
 */
void wav_rec_push_f32(DecoderState *state, const float *samples,
                      size_t frame_count, int channels);

/* Returns 1 if currently recording, 0 otherwise. */
int wav_rec_is_active(DecoderState *state);

void wav_rec_set_center_khz(DecoderState *state, double center_khz);

/* Logs a manual ground-truth callsign/text annotation at the current RX
 * frequency and WAV frame offset into <recording_path>.ann. Returns 1 on success. */
int wav_rec_log_annotation(DecoderState *state, const char *text);

#endif // WAV_REC_H
