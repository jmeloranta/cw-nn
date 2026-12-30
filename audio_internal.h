#ifndef AUDIO_INTERNAL_H
#define AUDIO_INTERNAL_H

#include "audio.h"
#include "kiwisdr_in.h"
#include "rtlsdr_in.h"
#include "rtltcp_in.h"
#include "spyserver_in.h"

struct AudioSession {
  DecoderState *state;
  const char *wav_path;
  RtlSdrSession *rtl_sess;
  RtlTcpSession *tcp_sess;
  KiwiSdrSession *kiwi_sess;
  SpyServerSession *spy_sess;
  ma_context context;
  int has_context;
  ma_device_info *capture_infos;
  ma_uint32 capture_count;
  ma_device device;
  int device_open;
  ma_pcm_rb cap_rb;
  int cap_rb_init;
  ma_semaphore cap_sem;
  int cap_sem_init;
  ma_thread cap_thread;
  int cap_thread_running;
  ma_thread wav_thread;
  int wav_thread_running;
  char switched_wav[4096];
  atomic_int stop_flag;
};

void audio_process_chunk(DecoderState *state, const float *samples,
                         ma_uint32 frame_count, double step_ms);
void wav_worker_run(AudioSession *sess);

#endif
