#ifndef AUDIO_INTERNAL_H
#define AUDIO_INTERNAL_H

#include "audio.h"
#include "rtlsdr_in.h"
#include "rtltcp_in.h"
#include "kiwisdr_in.h"

struct AudioSession {
    DecoderState *state;
    const char *wav_path;
    RtlSdrSession *rtl_sess;
    RtlTcpSession *tcp_sess;
    KiwiSdrSession *kiwi_sess;
    ma_context context;
    int has_context;
    ma_device_info *capture_infos;
    ma_uint32 capture_count;
    ma_device device;
    int device_open;
    ma_thread wav_thread;
    int wav_thread_running;
    atomic_int stop_flag;
};

void audio_process_chunk(DecoderState *state, const float *samples,
                         ma_uint32 frame_count, double step_ms);
void mix_iq_to_if(const float *iq_in, float *mono_out, ma_uint32 frames,
                  double offset_khz, double *phase, double *agc_peak);
void wav_worker_run(AudioSession *sess);

#endif
