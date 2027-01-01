#define _DEFAULT_SOURCE
#include "wav_rec.h"
#include "dsp.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define REC_RING_BYTES (1024u * 1024u * 4u) /* 4 MB (~5.4 s stereo 192 kHz) */

typedef struct {
  FILE *fp;
  FILE *ann_fp;
  ma_rb rb;
  pthread_t writer_thread;
  atomic_int active;
  atomic_int stop_req;
  atomic_int writers_in_flight;
  atomic_ullong dropped_bytes;
  atomic_ullong frames_pushed;
  int thread_started;
  int auto_named;
  unsigned int part_idx;
  uint32_t sample_rate;
  uint16_t channels;
  uint64_t data_bytes;
  char base_path[512];
  char path[512];
  char ann_path[520];
  char ts_tag[32];
  char src_tag[24];
} WavRecorder;

static WavRecorder g_rec;
static pthread_mutex_t g_rec_lock = PTHREAD_MUTEX_INITIALIZER;

static void write_u16_le(FILE *fp, uint16_t v) {
  uint8_t b[2] = {(uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu)};
  fwrite(b, 1, 2, fp);
}

static void write_u32_le(FILE *fp, uint32_t v) {
  uint8_t b[4] = {(uint8_t)(v & 0xFFu), (uint8_t)((v >> 8) & 0xFFu),
                  (uint8_t)((v >> 16) & 0xFFu), (uint8_t)((v >> 24) & 0xFFu)};
  fwrite(b, 1, 4, fp);
}

static void write_wav_header(FILE *fp, uint32_t sample_rate, uint16_t channels,
                             uint32_t data_bytes) {
  uint16_t block_align = (uint16_t)(channels * sizeof(int16_t));
  uint32_t byte_rate = sample_rate * block_align;
  fseek(fp, 0, SEEK_SET);
  fwrite("RIFF", 1, 4, fp);
  write_u32_le(fp, 36u + data_bytes);
  fwrite("WAVEfmt ", 1, 8, fp);
  write_u32_le(fp, 16u);
  write_u16_le(fp, 1u); /* PCM */
  write_u16_le(fp, channels);
  write_u32_le(fp, sample_rate);
  write_u32_le(fp, byte_rate);
  write_u16_le(fp, block_align);
  write_u16_le(fp, 16u);
  fwrite("data", 1, 4, fp);
  write_u32_le(fp, data_bytes);
}

static void format_rec_filename(const char *src, int is_iq, double center_khz,
                                const char *ts, char *buf, size_t sz) {
  if (center_khz > 10.0) {
    snprintf(buf, sz, "cwcap_%s_%s_%.1fkHz_%s.wav", src, is_iq ? "iq" : "mono",
             center_khz, ts);
  } else {
    snprintf(buf, sz, "cwcap_%s_%s_%s.wav", src, is_iq ? "iq" : "mono", ts);
  }
}

static void build_auto_filename(DecoderState *state, int is_iq,
                                WavRecorder *r) {
  time_t now = time(NULL);
  struct tm utc;
  gmtime_r(&now, &utc);
  strftime(r->ts_tag, sizeof(r->ts_tag), "%Y%m%d_%H%M%SZ", &utc);

  const char *src = "audio";
  double center_khz = 0.0;
  ma_mutex_lock(&state->state_mutex);
  if (state->spyserver_mode)
    src = "spyserver";
  else if (state->kiwisdr_mode)
    src = "kiwisdr";
  else if (state->rtltcp_mode)
    src = "rtltcp";
  else if (state->rtlsdr_mode)
    src = "rtlsdr";
  if (state->dial_khz > 0.0) {
    double vis_center_khz = IF_CENTER_KHZ;
    if (state->iq_mode && state->active_bins >= 160 &&
        state->active_bins <= NUM_BINS) {
      vis_center_khz =
          0.5 * (bin_to_hz(0) + bin_to_hz(state->active_bins - 1)) / 1000.0;
    }
    center_khz = state->dial_khz - state->iq_offset_khz + vis_center_khz;
  }
  ma_mutex_unlock(&state->state_mutex);

  snprintf(r->src_tag, sizeof(r->src_tag), "%s", src);
  r->auto_named = 1;
  format_rec_filename(r->src_tag, is_iq, center_khz, r->ts_tag, r->path,
                      sizeof(r->path));
}

void wav_rec_set_center_khz(DecoderState *state, double center_khz) {
  if (!state || center_khz <= 10.0)
    return;
  pthread_mutex_lock(&g_rec_lock);
  if (!atomic_load(&g_rec.active) || !g_rec.auto_named) {
    pthread_mutex_unlock(&g_rec_lock);
    return;
  }
  char new_path[512];
  format_rec_filename(g_rec.src_tag, g_rec.channels == 2, center_khz,
                      g_rec.ts_tag, new_path, sizeof(new_path));
  if (strcmp(new_path, g_rec.path) != 0 && rename(g_rec.path, new_path) == 0) {
    char new_ann[520];
    snprintf(new_ann, sizeof(new_ann), "%s.ann", new_path);
    if (g_rec.ann_path[0] && rename(g_rec.ann_path, new_ann) == 0)
      snprintf(g_rec.ann_path, sizeof(g_rec.ann_path), "%s", new_ann);
    snprintf(g_rec.path, sizeof(g_rec.path), "%s", new_path);
    ma_mutex_lock(&state->state_mutex);
    snprintf(state->record_path, sizeof(state->record_path), "%s", g_rec.path);
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
             "REC: %.88s", g_rec.path);
    ma_mutex_unlock(&state->state_mutex);
    fprintf(stderr, "[REC] Updated center freq -> %s\n", g_rec.path);
  }
  pthread_mutex_unlock(&g_rec_lock);
}

static int rotate_wav_part(WavRecorder *r) {
  const uint64_t max_riff_data = 0xFF000000ULL;
  if (r->data_bytes < max_riff_data)
    return 1;
  uint32_t clamped = (r->data_bytes > 0xFFFFFFFFULL - 36ULL)
                         ? (0xFFFFFFFFU - 36U)
                         : (uint32_t)r->data_bytes;
  write_wav_header(r->fp, r->sample_rate, r->channels, clamped);
  fclose(r->fp);
  r->fp = NULL;

  r->part_idx++;
  const char *ext = strrchr(r->base_path, '.');
  if (ext && strcmp(ext, ".wav") == 0) {
    int stem_len = (int)(ext - r->base_path);
    if (stem_len > 495)
      stem_len = 495;
    snprintf(r->path, sizeof(r->path), "%.*s_part%03u.wav", stem_len,
             r->base_path, r->part_idx);
  } else {
    snprintf(r->path, sizeof(r->path), "%.495s_part%03u.wav", r->base_path,
             r->part_idx);
  }
  r->fp = fopen(r->path, "wb");
  if (!r->fp) {
    fprintf(stderr, "[REC] Failed to open rollover file %s\n", r->path);
    atomic_store(&r->stop_req, 1);
    return 0;
  }
  r->data_bytes = 0;
  write_wav_header(r->fp, r->sample_rate, r->channels, 0);
  fprintf(stderr, "[REC] Split at 4 GB limit -> %s\n", r->path);
  return 1;
}

static void drain_ring_to_file(WavRecorder *r) {
  for (;;) {
    size_t avail = ma_rb_available_read(&r->rb);
    if (avail == 0)
      break;
    size_t to_read = avail;
    void *ptr = NULL;
    if (ma_rb_acquire_read(&r->rb, &to_read, &ptr) != MA_SUCCESS ||
        to_read == 0)
      break;
    size_t written = fwrite(ptr, 1, to_read, r->fp);
    ma_rb_commit_read(&r->rb, to_read);
    r->data_bytes += written;
    if (written < to_read) {
      fprintf(stderr, "[REC] Disk write error on %s\n", r->path);
      atomic_store(&r->stop_req, 1);
      break;
    }
    if (!rotate_wav_part(r))
      break;
  }
}

static void *rec_writer_main(void *ctx) {
  WavRecorder *r = (WavRecorder *)ctx;
  uint64_t since_patch = 0;
  while (!atomic_load(&r->stop_req)) {
    uint64_t prev = r->data_bytes;
    drain_ring_to_file(r);
    since_patch += (r->data_bytes - prev);
    /* Periodically patch header every ~2 MB so crashes still yield valid WAV */
    if (since_patch >= 2u * 1024u * 1024u) {
      uint32_t clamped = (r->data_bytes > 0xFFFFFFFFULL - 36ULL)
                             ? (0xFFFFFFFFU - 36U)
                             : (uint32_t)r->data_bytes;
      write_wav_header(r->fp, r->sample_rate, r->channels, clamped);
      fseek(r->fp, 0, SEEK_END);
      fflush(r->fp);
      since_patch = 0;
    }
    usleep(10000);
  }
  drain_ring_to_file(r);
  return NULL;
}

int wav_rec_start(DecoderState *state, const char *custom_path, char *out_path,
                  size_t out_path_sz) {
  if (!state)
    return 0;
  pthread_mutex_lock(&g_rec_lock);
  if (atomic_load(&g_rec.active) || state->is_wav_mode) {
    pthread_mutex_unlock(&g_rec_lock);
    return 0;
  }

  memset(&g_rec, 0, sizeof(g_rec));
  int is_iq = (state->rtlsdr_mode || state->rtltcp_mode ||
               state->kiwisdr_mode || state->spyserver_mode)
                  ? 1
                  : 0;
  g_rec.sample_rate = SAMPLE_RATE;
  g_rec.channels = is_iq ? 2 : 1;

  if (custom_path && custom_path[0])
    snprintf(g_rec.path, sizeof(g_rec.path), "%s", custom_path);
  else
    build_auto_filename(state, is_iq, &g_rec);
  g_rec.part_idx = 1;
  snprintf(g_rec.base_path, sizeof(g_rec.base_path), "%s", g_rec.path);

  g_rec.fp = fopen(g_rec.path, "wb");
  if (!g_rec.fp) {
    fprintf(stderr, "[REC] Failed to open %s for writing\n", g_rec.path);
    pthread_mutex_unlock(&g_rec_lock);
    return 0;
  }

  if (ma_rb_init(REC_RING_BYTES, NULL, NULL, &g_rec.rb) != MA_SUCCESS) {
    fclose(g_rec.fp);
    g_rec.fp = NULL;
    pthread_mutex_unlock(&g_rec_lock);
    return 0;
  }

  snprintf(g_rec.ann_path, sizeof(g_rec.ann_path), "%s.ann", g_rec.path);
  g_rec.ann_fp = fopen(g_rec.ann_path, "a");

  write_wav_header(g_rec.fp, g_rec.sample_rate, g_rec.channels, 0);
  atomic_init(&g_rec.stop_req, 0);
  atomic_init(&g_rec.writers_in_flight, 0);
  atomic_init(&g_rec.dropped_bytes, 0);
  atomic_init(&g_rec.frames_pushed, 0);
  atomic_init(&g_rec.active, 1);

  if (pthread_create(&g_rec.writer_thread, NULL, rec_writer_main, &g_rec) !=
      0) {
    atomic_store(&g_rec.active, 0);
    ma_rb_uninit(&g_rec.rb);
    fclose(g_rec.fp);
    g_rec.fp = NULL;
    pthread_mutex_unlock(&g_rec_lock);
    return 0;
  }
  g_rec.thread_started = 1;

  ma_mutex_lock(&state->state_mutex);
  state->is_recording = 1;
  snprintf(state->record_path, sizeof(state->record_path), "%s", g_rec.path);
  snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
           "REC: %.88s", g_rec.path);
  ma_mutex_unlock(&state->state_mutex);

  if (out_path && out_path_sz > 0)
    snprintf(out_path, out_path_sz, "%s", g_rec.path);
  fprintf(stderr, "[REC] Recording %s (%u Hz, %u ch) -> %s\n",
          is_iq ? "I/Q" : "audio", g_rec.sample_rate, g_rec.channels,
          g_rec.path);
  pthread_mutex_unlock(&g_rec_lock);
  return 1;
}

void wav_rec_stop(DecoderState *state) {
  pthread_mutex_lock(&g_rec_lock);
  if (!atomic_exchange(&g_rec.active, 0)) {
    pthread_mutex_unlock(&g_rec_lock);
    return;
  }
  while (atomic_load_explicit(&g_rec.writers_in_flight, memory_order_acquire) > 0)
    usleep(500);
  atomic_store(&g_rec.stop_req, 1);
  if (g_rec.thread_started) {
    pthread_join(g_rec.writer_thread, NULL);
    g_rec.thread_started = 0;
  }
  if (g_rec.ann_fp) {
    fclose(g_rec.ann_fp);
    g_rec.ann_fp = NULL;
  }
  if (g_rec.fp) {
    uint32_t clamped = (g_rec.data_bytes > 0xFFFFFFFFULL - 36ULL)
                           ? (0xFFFFFFFFU - 36U)
                           : (uint32_t)g_rec.data_bytes;
    write_wav_header(g_rec.fp, g_rec.sample_rate, g_rec.channels, clamped);
    fclose(g_rec.fp);
    g_rec.fp = NULL;
  }
  ma_rb_uninit(&g_rec.rb);

  unsigned long long dropped = atomic_load(&g_rec.dropped_bytes);
  double sec = (double)g_rec.data_bytes /
               (double)(g_rec.sample_rate * g_rec.channels * sizeof(int16_t));
  if (dropped > 0)
    fprintf(stderr, "[REC] Warning: dropped %llu bytes due to ring overflow\n", dropped);
  fprintf(stderr, "[REC] Saved %.1f s -> %s\n", sec, g_rec.path);

  if (state) {
    ma_mutex_lock(&state->state_mutex);
    state->is_recording = 0;
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
             "Saved %.1fs -> %.72s", sec, g_rec.path);
    ma_mutex_unlock(&state->state_mutex);
  }
  pthread_mutex_unlock(&g_rec_lock);
}

void wav_rec_push_f32(DecoderState *state, const float *samples,
                      size_t frame_count, int channels) {
  if (!state || !samples || frame_count == 0)
    return;
  atomic_fetch_add_explicit(&g_rec.writers_in_flight, 1, memory_order_acq_rel);
  if (!atomic_load_explicit(&g_rec.active, memory_order_acquire) ||
      (int)g_rec.channels != channels) {
    atomic_fetch_sub_explicit(&g_rec.writers_in_flight, 1, memory_order_release);
    return;
  }

  int16_t pcm[4096];
  size_t total = frame_count * (size_t)channels;
  size_t off = 0;
  while (off < total) {
    size_t chunk = total - off;
    if (chunk > 4096)
      chunk = 4096;
    for (size_t i = 0; i < chunk; i++) {
      float v = samples[off + i];
      if (v > 1.0f)
        v = 1.0f;
      else if (v < -1.0f)
        v = -1.0f;
      pcm[i] = (int16_t)lrintf(v * 32767.0f);
    }
    size_t bytes = chunk * sizeof(int16_t);
    size_t written_bytes = 0;
    while (written_bytes < bytes) {
      size_t req = bytes - written_bytes;
      void *dst = NULL;
      if (ma_rb_acquire_write(&g_rec.rb, &req, &dst) != MA_SUCCESS || req == 0) {
        atomic_fetch_add(&g_rec.dropped_bytes, bytes - written_bytes);
        break;
      }
      memcpy(dst, (const uint8_t *)pcm + written_bytes, req);
      ma_rb_commit_write(&g_rec.rb, req);
      written_bytes += req;
    }
    off += chunk;
  }
  atomic_fetch_add_explicit(&g_rec.frames_pushed,
                            (unsigned long long)frame_count,
                            memory_order_relaxed);
  atomic_fetch_sub_explicit(&g_rec.writers_in_flight, 1, memory_order_release);
}

int wav_rec_log_annotation(DecoderState *state, const char *text) {
  if (!state || !text)
    return 0;
  char clean[128];
  size_t n = 0;
  for (const char *p = text; *p && n + 1 < sizeof(clean); p++) {
    char c = *p;
    if (c == '\r' || c == '\n')
      continue;
    if (c >= 'a' && c <= 'z')
      c = (char)(c - 'a' + 'A');
    clean[n++] = c;
  }
  while (n > 0 && clean[n - 1] == ' ')
    n--;
  clean[n] = '\0';
  const char *s = clean;
  while (*s == ' ')
    s++;
  if (!s[0])
    return 0;

  pthread_mutex_lock(&g_rec_lock);
  if (!atomic_load_explicit(&g_rec.active, memory_order_acquire) ||
      !g_rec.ann_fp) {
    pthread_mutex_unlock(&g_rec_lock);
    return 0;
  }
  unsigned long long frame_end =
      atomic_load_explicit(&g_rec.frames_pushed, memory_order_relaxed);
  double sec = (g_rec.sample_rate > 0)
                   ? ((double)frame_end / (double)g_rec.sample_rate)
                   : 0.0;

  ma_mutex_lock(&state->state_mutex);
  double audio_hz = state->monitor_hz;
  double dial_khz = state->dial_khz;
  double rf_khz = (dial_khz > 0.0) ? (dial_khz + (audio_hz / 1000.0)) : 0.0;
  ma_mutex_unlock(&state->state_mutex);

  time_t now = time(NULL);
  struct tm utc;
  gmtime_r(&now, &utc);
  char utc_buf[32];
  strftime(utc_buf, sizeof(utc_buf), "%Y-%m-%dT%H:%M:%SZ", &utc);

  fprintf(g_rec.ann_fp,
          "frame_end=%llu sec=%.3f utc=%s audio_hz=%.1f rf_khz=%.3f text=%s\n",
          frame_end, sec, utc_buf, audio_hz, rf_khz, s);
  fflush(g_rec.ann_fp);
  pthread_mutex_unlock(&g_rec_lock);

  ma_mutex_lock(&state->state_mutex);
  if (rf_khz > 0.0)
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
             "Logged %.48s @ %.2f kHz (%.1fs)", s, rf_khz, sec);
  else
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
             "Logged %.48s @ %.0f Hz (%.1fs)", s, audio_hz, sec);
  ma_mutex_unlock(&state->state_mutex);
  fprintf(stderr, "[REC-ANN] %s @ %.1f Hz (%.3f kHz, %.1fs)\n", s, audio_hz,
          rf_khz, sec);
  return 1;
}

int wav_rec_is_active(DecoderState *state) {
  (void)state;
  return atomic_load_explicit(&g_rec.active, memory_order_acquire) != 0;
}
