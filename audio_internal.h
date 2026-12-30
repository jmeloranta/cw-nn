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
  ma_decoder wav_dec;
  int wav_dec_open;
  ma_thread wav_thread;
  int wav_thread_running;
  atomic_int stop_flag;
  ma_pcm_rb cap_rb;
  ma_thread cap_thread;
  int cap_running;
  atomic_int cap_stop;
  atomic_uint cap_dropped;
  char switched_wav[4096];
};

void mix_iq_to_if(const float *iq, float *out_if, ma_uint32 frame_count,
                  double offset_khz, double *iq_phase, double *agc_peak);
void audio_process_chunk(DecoderState *state, const float *samples,
                         ma_uint32 frame_count, double step_ms);
int wav_worker_prepare(AudioSession *sess);
void wav_worker_run(AudioSession *sess);
int wav_name_is_iq(const char *wav_path);
void detect_iq_wav_width(DecoderState *state, const char *wav_path);
void autodetect_iq_wav_filename(DecoderState *state, const char *wav_path,
                                int freq_explicit, int offset_explicit);

#endif
