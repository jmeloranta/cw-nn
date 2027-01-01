#define _DEFAULT_SOURCE
#include "spyserver_in.h"
#include "audio_internal.h"
#include "morse.h"
#include "wav_rec.h"
#include "window.h"
#include "dsp.h"

static inline double sdr_vis_center_khz(const DecoderState *st) {
  int ab = (st && st->active_bins >= 160 && st->active_bins <= NUM_BINS)
               ? st->active_bins
               : 413;
  return 0.5 * (bin_to_hz(0) + bin_to_hz(ab - 1)) / 1000.0;
}

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define SPYSERVER_PROTOCOL_VERSION (((2) << 24) | ((0) << 16) | (1700))
#define SPYSERVER_MAX_BODY (1024u * 1024u)
#define SPYSERVER_IQ_RING_BYTES (8u * 1024u * 1024u)
#define SPYSERVER_IQ_RING_MASK (SPYSERVER_IQ_RING_BYTES - 1u)

enum {
  SPYSERVER_CMD_HELLO = 0,
  SPYSERVER_CMD_GET_SETTING = 1,
  SPYSERVER_CMD_SET_SETTING = 2,
  SPYSERVER_CMD_PING = 3
};

enum {
  SPYSERVER_SETTING_STREAMING_MODE = 0,
  SPYSERVER_SETTING_STREAMING_ENABLED = 1,
  SPYSERVER_SETTING_GAIN = 2,
  SPYSERVER_SETTING_IQ_FORMAT = 100,
  SPYSERVER_SETTING_IQ_FREQUENCY = 101,
  SPYSERVER_SETTING_IQ_DECIMATION = 102,
  SPYSERVER_SETTING_FFT_FORMAT = 200,
  SPYSERVER_SETTING_FFT_FREQUENCY = 201,
  SPYSERVER_SETTING_FFT_DECIMATION = 202
};

enum {
  SPYSERVER_STREAM_MODE_IQ_ONLY = 1,
  SPYSERVER_STREAM_FORMAT_UINT8 = 1,
  SPYSERVER_STREAM_FORMAT_INT16 = 2,
  SPYSERVER_STREAM_FORMAT_INT24 = 3,
  SPYSERVER_STREAM_FORMAT_FLOAT = 4
};

enum {
  SPYSERVER_MSG_DEVICE_INFO = 0,
  SPYSERVER_MSG_CLIENT_SYNC = 1,
  SPYSERVER_MSG_UINT8_IQ = 100,
  SPYSERVER_MSG_INT16_IQ = 101,
  SPYSERVER_MSG_INT24_IQ = 102,
  SPYSERVER_MSG_FLOAT_IQ = 103
};

#pragma pack(push, 1)
typedef struct {
  uint32_t CommandType;
  uint32_t BodySize;
} SpyCmdHeader;

typedef struct {
  uint32_t ProtocolID;
  uint32_t MessageType;
  uint32_t StreamType;
  uint32_t SequenceNumber;
  uint32_t BodySize;
} SpyMsgHeader;

typedef struct {
  uint32_t DeviceType;
  uint32_t DeviceSerial;
  uint32_t MaximumSampleRate;
  uint32_t MaximumBandwidth;
  uint32_t DecimationStages;
  uint32_t GainStageCount;
  uint32_t MaximumGainIndex;
  uint32_t MinimumFrequency;
  uint32_t MaximumFrequency;
  uint32_t Resolution;
  uint32_t MinimumIQDecimation;
  uint32_t ForcedIQFormat;
} SpyDeviceInfo;

typedef struct {
  uint32_t CanControl;
  uint32_t Gain;
  uint32_t DeviceCenterFrequency;
  uint32_t IQCenterFrequency;
  uint32_t FFTCenterFrequency;
  uint32_t MinimumIQCenterFrequency;
  uint32_t MaximumIQCenterFrequency;
  uint32_t MinimumFFTCenterFrequency;
  uint32_t MaximumFFTCenterFrequency;
} SpyClientSync;
#pragma pack(pop)

struct SpyServerSession {
  DecoderState *state;
  char host_spec[256];
  int sock_fd;
  int net_thread_running;
  int dsp_thread_running;
  atomic_int stop_flag;
  pthread_t net_thread;
  pthread_t dsp_thread;
  pthread_mutex_t tx_lock;
  pthread_mutex_t ring_lock;
  pthread_cond_t ring_cond;
  uint8_t *iq_ring;
  atomic_uint ring_head;
  atomic_uint ring_tail;
  atomic_uint ring_fmt;
  atomic_uint gain_flags;
  double gain_smooth;
  SpyDeviceInfo dev;
  uint32_t fs_hz;
  uint32_t decim_stage;
  uint32_t iq_format;
  uint32_t target_hz;
  double wanted_edge_khz;
  double dynamic_shift_khz;
  int sync_retries;
  int have_sync;
  int decim_ready;
  uint32_t can_control;
  uint32_t dev_center_hz;
  uint32_t cur_iq_hz;
  uint32_t min_iq_hz;
  uint32_t max_iq_hz;
  SdrPolyDecimator decim;
};
static void spy_set_status(SpyServerSession *spy, const char *fmt, ...) {
  if (!spy || !spy->state)
    return;
  char msg[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof(msg), fmt, ap);
  va_end(ap);
  ma_mutex_lock(&spy->state->state_mutex);
  snprintf(spy->state->last_spot_banner, sizeof(spy->state->last_spot_banner),
           "%s", msg);
  ma_mutex_unlock(&spy->state->state_mutex);
}

static inline double spy_center_shift_khz(uint32_t fs_hz) {
  if (fs_hz == 0)
    return 40.0;
  double half_khz = ((double)fs_hz / 1000.0) * 0.36;
  if (half_khz > 40.0)
    half_khz = 40.0;
  return (half_khz >= 5.0) ? half_khz : 0.0;
}

static inline double spy_max_pan_khz(uint32_t fs_hz) {
  if (fs_hz == 0)
    return 50.0;
  double half_fs = ((double)fs_hz / 1000.0) * 0.48;
  return (half_fs > 105.0) ? 105.0 : half_fs;
}

static int send_all(int fd, const void *buf, size_t len) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0)
      return -1;
    sent += (size_t)n;
  }
  return 0;
}

static int recv_all(int fd, void *buf, size_t len) {
  uint8_t *p = (uint8_t *)buf;
  size_t got = 0;
  while (got < len) {
    ssize_t n = recv(fd, p + got, len - got, 0);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return -1;
    got += (size_t)n;
  }
  return 0;
}

static int spy_set_setting_locked(SpyServerSession *spy, uint32_t setting,
                                  uint32_t value) {
  if (!spy || spy->sock_fd < 0)
    return -1;
  uint8_t pkt[sizeof(SpyCmdHeader) + 8];
  SpyCmdHeader hdr = {SPYSERVER_CMD_SET_SETTING, 8};
  memcpy(pkt, &hdr, sizeof(hdr));
  memcpy(pkt + sizeof(hdr), &setting, 4);
  memcpy(pkt + sizeof(hdr) + 4, &value, 4);
  return send_all(spy->sock_fd, pkt, sizeof(pkt));
}

static int spy_set_setting(SpyServerSession *spy, uint32_t setting,
                           uint32_t value) {
  if (!spy)
    return -1;
  pthread_mutex_lock(&spy->tx_lock);
  int rc = spy_set_setting_locked(spy, setting, value);
  pthread_mutex_unlock(&spy->tx_lock);
  return rc;
}

static int spy_send_ping(SpyServerSession *spy) {
  if (!spy)
    return -1;
  SpyCmdHeader pkt = {SPYSERVER_CMD_PING, 0};
  pthread_mutex_lock(&spy->tx_lock);
  int rc = (spy->sock_fd >= 0) ? send_all(spy->sock_fd, &pkt, sizeof(pkt)) : -1;
  pthread_mutex_unlock(&spy->tx_lock);
  return rc;
}

int spyserver_in_get_gain_count(SpyServerSession *spy) {
  if (!spy || spy->dev.MaximumGainIndex == 0)
    return 1;
  return (int)spy->dev.MaximumGainIndex + 1;
}

const char *spyserver_in_get_gain_label(SpyServerSession *spy, int index,
                                        char *buf, size_t sz,
                                        int *is_selected) {
  if (is_selected)
    *is_selected = 0;
  int cur = (spy && spy->state) ? spy->state->spyserver_gain : -1;
  if (index <= 0 || !spy || index > (int)spy->dev.MaximumGainIndex) {
    if (is_selected && index <= 0 && cur < 0)
      *is_selected = 1;
    snprintf(buf, sz, "Default Gain");
    return buf;
  }
  if (is_selected && cur == index)
    *is_selected = 1;
  snprintf(buf, sz, "Step %d", index);
  return buf;
}

void spyserver_in_set_gain_index(SpyServerSession *spy, int index) {
  if (!spy || !spy->state)
    return;
  if (index <= 0 || index > (int)spy->dev.MaximumGainIndex) {
    spy->state->spyserver_gain = -1;
    uint32_t def_gain = (spy->dev.MaximumGainIndex * 3u) / 4u;
    spy_set_setting(spy, SPYSERVER_SETTING_GAIN, def_gain);
  } else {
    spy->state->spyserver_gain = index;
    spy_set_setting(spy, SPYSERVER_SETTING_GAIN, (uint32_t)index);
  }
}
void spyserver_in_set_freq_khz(SpyServerSession *spy, double user_khz) {
  if (!spy || !spy->state)
    return;
  if (user_khz < 10.0)
    user_khz = 10.0;

  double shift_khz = spy_center_shift_khz(spy->fs_hz);

  ma_mutex_lock(&spy->state->state_mutex);
  double vis_center_khz = sdr_vis_center_khz(spy->state);
  double left_edge_khz = user_khz - vis_center_khz;
  double up_khz = spy->state->upconverter_khz;
  double iq_off_khz = spy->state->iq_offset_khz;
  ma_mutex_unlock(&spy->state->state_mutex);

  double hz_d = llround((left_edge_khz + shift_khz + up_khz) * 1000.0);
  if (hz_d < 0.0)
    hz_d = 0.0;
  if (hz_d > 4294967295.0)
    hz_d = 4294967295.0;
  uint32_t hz32 = (uint32_t)hz_d;

  pthread_mutex_lock(&spy->tx_lock);
  spy->wanted_edge_khz = left_edge_khz;
  spy->dynamic_shift_khz = shift_khz;
  int locked_out = (spy->have_sync && !spy->can_control && spy->max_iq_hz > 0 &&
                    (hz32 < spy->min_iq_hz || hz32 > spy->max_iq_hz));
  uint32_t min_iq = spy->min_iq_hz;
  uint32_t max_iq = spy->max_iq_hz;
  if (!locked_out) {
    spy->target_hz = hz32;
    spy->sync_retries = 0;
    spy_set_setting_locked(spy, SPYSERVER_SETTING_IQ_FREQUENCY, hz32);
  }
  pthread_mutex_unlock(&spy->tx_lock);
  if (locked_out) {
    ma_mutex_lock(&spy->state->state_mutex);
    snprintf(spy->state->last_spot_banner, sizeof(spy->state->last_spot_banner),
             "SpyServer locked by host (allowed DDC: %.1f-%.1f kHz)",
             ((double)min_iq / 1000.0) - shift_khz,
             ((double)max_iq / 1000.0) - shift_khz);
    ma_mutex_unlock(&spy->state->state_mutex);
    return;
  }

  ma_mutex_lock(&spy->state->state_mutex);
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (spy->state->stations[i].active) {
      flush_station_log(spy->state, &spy->state->stations[i]);
      spy->state->stations[i].active = 0;
    }
  }
  memset(spy->state->acq_accum, 0, sizeof(spy->state->acq_accum));
  spy->state->avg_noise_floor = 0.0;
  memset(spy->state->local_noise_floor, 0, sizeof(spy->state->local_noise_floor));
  spy->state->dyn_squelch_offset = 0.0;
  spy->state->spot_count = 0;
  spy->state->dial_khz = left_edge_khz + iq_off_khz - IF_CENTER_KHZ;
  ma_mutex_unlock(&spy->state->state_mutex);
}

static void iq_ring_push(SpyServerSession *spy, const uint8_t *data,
                         uint32_t len, uint32_t fmt) {
  if (!data || len == 0 || len > SPYSERVER_IQ_RING_BYTES)
    return;
  uint32_t h = atomic_load_explicit(&spy->ring_head, memory_order_relaxed);
  uint32_t t = atomic_load_explicit(&spy->ring_tail, memory_order_acquire);
  uint32_t used = h - t;
  uint32_t cur_fmt = atomic_load_explicit(&spy->ring_fmt, memory_order_relaxed);
  if (fmt != cur_fmt) {
    if (used != 0)
      return;
    atomic_store_explicit(&spy->ring_fmt, fmt, memory_order_relaxed);
  }
  if (used + len > SPYSERVER_IQ_RING_BYTES) {
    static time_t last_ovf = 0;
    time_t now = time(NULL);
    if (now != last_ovf) {
      fprintf(stderr, "[SPYSERVER] IQ ring overflow: dropped %u bytes\n", len);
      last_ovf = now;
    }
    return;
  }
  uint32_t idx = h & SPYSERVER_IQ_RING_MASK;
  uint32_t first = SPYSERVER_IQ_RING_BYTES - idx;
  if (first >= len) {
    memcpy(spy->iq_ring + idx, data, len);
  } else {
    memcpy(spy->iq_ring + idx, data, first);
    memcpy(spy->iq_ring, data + first, len - first);
  }
  atomic_store_explicit(&spy->ring_head, h + len, memory_order_release);
  if (used < 32768u) {
    pthread_mutex_lock(&spy->ring_lock);
    pthread_cond_signal(&spy->ring_cond);
    pthread_mutex_unlock(&spy->ring_lock);
  }
}

static void *spyserver_dsp_worker(void *p) {
  SpyServerSession *spy = (SpyServerSession *)p;
  uint8_t *chunk = malloc(8192);
  if (!chunk)
    return NULL;
  double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;

  while (!atomic_load(&spy->stop_flag)) {
    uint32_t fmt = atomic_load_explicit(&spy->ring_fmt, memory_order_relaxed);
    uint32_t align = (fmt == SPYSERVER_MSG_FLOAT_IQ)
                         ? 8u
                         : ((fmt == SPYSERVER_MSG_INT16_IQ) ? 4u : 2u);
    uint32_t min_bytes = 2048u * align;

    uint32_t h = atomic_load_explicit(&spy->ring_head, memory_order_acquire);
    uint32_t t = atomic_load_explicit(&spy->ring_tail, memory_order_relaxed);
    uint32_t avail = h - t;

    pthread_mutex_lock(&spy->ring_lock);
    h = atomic_load_explicit(&spy->ring_head, memory_order_acquire);
    t = atomic_load_explicit(&spy->ring_tail, memory_order_relaxed);
    avail = h - t;
    if (avail < min_bytes || !spy->decim_ready) {
      while (!atomic_load(&spy->stop_flag)) {
        h = atomic_load_explicit(&spy->ring_head, memory_order_acquire);
        t = atomic_load_explicit(&spy->ring_tail, memory_order_relaxed);
        if ((h - t) >= min_bytes && spy->decim_ready)
          break;
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 5000000L;
        if (ts.tv_nsec >= 1000000000L) {
          ts.tv_sec += 1;
          ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&spy->ring_cond, &spy->ring_lock, &ts);
      }
      pthread_mutex_unlock(&spy->ring_lock);
      continue;
    }
    uint32_t take = (avail > 4096u) ? 4096u : avail;
    take &= ~(align - 1u);
    if (take == 0) {
      pthread_mutex_unlock(&spy->ring_lock);
      continue;
    }
    uint32_t idx = t & SPYSERVER_IQ_RING_MASK;
    uint32_t first = SPYSERVER_IQ_RING_BYTES - idx;
    if (first >= take) {
      memcpy(chunk, spy->iq_ring + idx, take);
    } else {
      memcpy(chunk, spy->iq_ring + idx, first);
      memcpy(chunk + first, spy->iq_ring, take - first);
    }
    atomic_store_explicit(&spy->ring_tail, t + take, memory_order_release);
    pthread_mutex_unlock(&spy->ring_lock);

    pthread_mutex_lock(&spy->tx_lock);
    double shift_khz = spy->dynamic_shift_khz;
    pthread_mutex_unlock(&spy->tx_lock);

    ma_mutex_lock(&spy->state->state_mutex);
    double offset_khz = spy->state->iq_offset_khz - shift_khz;
    ma_mutex_unlock(&spy->state->state_mutex);

    uint32_t gf = atomic_load_explicit(&spy->gain_flags, memory_order_relaxed);
    double target_g = (gf > 0 && gf < 31u) ? (double)(1u << gf) : 1.0;
    if (target_g > 32.0) target_g = 32.0;
    spy->gain_smooth = target_g;
    float gs = (float)target_g;
    if (fmt == SPYSERVER_MSG_FLOAT_IQ) {
      float *fp = (float *)chunk;
      uint32_t nf = take / 4u;
      if (fabsf(gs - 1.0f) > 0.005f)
        for (uint32_t j = 0; j < nf; j++) fp[j] *= gs;
      sdr_decim_process_f32(&spy->decim, spy->state, fp,
                            take / 8u, offset_khz, step_ms);
    } else if (fmt == SPYSERVER_MSG_INT16_IQ) {
      int16_t *sp = (int16_t *)chunk;
      uint32_t ns = take / 2u;
      if (fabsf(gs - 1.0f) > 0.005f) {
        for (uint32_t j = 0; j < ns; j++) {
          float v = (float)sp[j] * gs;
          sp[j] = (v > 32767.0f) ? 32767 : ((v < -32768.0f) ? -32768 : (int16_t)v);
        }
      }
      sdr_decim_process_s16(&spy->decim, spy->state, sp,
                            take / 4u, offset_khz, step_ms);
    } else {
      if (fabsf(gs - 1.0f) > 0.005f) {
        for (uint32_t j = 0; j < take; j++) {
          float v = ((float)chunk[j] - 127.5f) * gs + 127.5f;
          chunk[j] = (v > 255.0f) ? 255u : ((v < 0.0f) ? 0u : (uint8_t)v);
        }
      }
      sdr_decim_process_u8(&spy->decim, spy->state, chunk, take / 2u,
                           offset_khz, step_ms);
    }
  }
  free(chunk);
  return NULL;
}

static int connect_with_timeout(int fd, const struct sockaddr *addr,
                                socklen_t alen, atomic_int *stop_flag) {
  int flags = fcntl(fd, F_GETFL, 0);
  fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  int rc = connect(fd, addr, alen);
  if (rc < 0 && errno == EINPROGRESS) {
    for (int ms = 0; ms < 5000 && !atomic_load(stop_flag); ms += 100) {
      struct pollfd pfd = {.fd = fd, .events = POLLOUT};
      int pr = poll(&pfd, 1, 100);
      if (pr > 0) {
        int err = 0;
        socklen_t elen = sizeof(err);
        rc =
            (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0)
                ? 0
                : -1;
        break;
      }
      if (pr < 0) {
        rc = -1;
        break;
      }
    }
    if (atomic_load(stop_flag))
      rc = -1;
  }
  fcntl(fd, F_SETFL, flags);
  return rc;
}

static int connect_host_port(const char *spec, const char *default_port,
                             atomic_int *stop_flag) {
  char host[256], port[16];
  snprintf(host, sizeof(host), "%s", spec);
  snprintf(port, sizeof(port), "%s", default_port);
  char *colon = strrchr(host, ':');
  char *first_colon = strchr(host, ':');
  if (colon && (colon == first_colon || host[0] == '[') && !strchr(colon, ']')) {
    *colon = '\0';
    snprintf(port, sizeof(port), "%s", colon + 1);
  }
  if (host[0] == '[') {
    size_t hlen = strlen(host);
    if (hlen >= 2 && host[hlen - 1] == ']') {
      memmove(host, host + 1, hlen - 2);
      host[hlen - 2] = '\0';
    }
  }
  struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM},
                  *res = NULL;
  if (getaddrinfo(host, port, &hints, &res) != 0)
    return -1;
  int fd = -1, one = 1;
  for (struct addrinfo *rp = res; rp && !atomic_load(stop_flag);
       rp = rp->ai_next) {
    fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd >= 0 &&
        connect_with_timeout(fd, rp->ai_addr, rp->ai_addrlen, stop_flag) == 0) {
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      int rcvbuf = 2097152;
      setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
#ifdef SO_NOSIGPIPE
      setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
      struct timeval tv = {.tv_sec = 5, .tv_usec = 0};
      setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
      break;
    }
    if (fd >= 0) {
      close(fd);
      fd = -1;
    }
  }
  freeaddrinfo(res);
  return fd;
}

static void close_spy_fd(SpyServerSession *spy) {
  pthread_mutex_lock(&spy->tx_lock);
  int fd = spy->sock_fd;
  spy->sock_fd = -1;
  pthread_mutex_unlock(&spy->tx_lock);
  if (fd >= 0) {
    uint8_t pkt[sizeof(SpyCmdHeader) + 8];
    SpyCmdHeader hdr = {SPYSERVER_CMD_SET_SETTING, 8};
    uint32_t setting = SPYSERVER_SETTING_STREAMING_ENABLED;
    uint32_t val = 0;
    memcpy(pkt, &hdr, sizeof(hdr));
    memcpy(pkt + sizeof(hdr), &setting, 4);
    memcpy(pkt + sizeof(hdr) + 4, &val, 4);
    (void)send(fd, pkt, sizeof(pkt), MSG_DONTWAIT | MSG_NOSIGNAL);
    shutdown(fd, SHUT_RDWR);
    close(fd);
  }
}
static int spyserver_connect_and_init(SpyServerSession *spy) {
  if (atomic_load(&spy->stop_flag))
    return -1;
  int fd = connect_host_port(spy->host_spec, "5555", &spy->stop_flag);
  if (fd < 0)
    return -1;
  const char *client_name = "cwskimmer";
  uint32_t name_len = (uint32_t)strlen(client_name);
  uint32_t ver = SPYSERVER_PROTOCOL_VERSION;
  SpyCmdHeader hello_hdr = {SPYSERVER_CMD_HELLO, 4 + name_len};
  uint8_t hello_buf[64];
  memcpy(hello_buf, &hello_hdr, sizeof(hello_hdr));
  memcpy(hello_buf + sizeof(hello_hdr), &ver, 4);
  memcpy(hello_buf + sizeof(hello_hdr) + 4, client_name, name_len);
  if (send_all(fd, hello_buf, sizeof(hello_hdr) + 4 + name_len) < 0) {
    close(fd);
    return -1;
  }
  SpyMsgHeader mhdr;
  SpyDeviceInfo dinfo;
  memset(&dinfo, 0, sizeof(dinfo));
  for (int tries = 0; tries < 8; tries++) {
    if (recv_all(fd, &mhdr, sizeof(mhdr)) < 0 ||
        mhdr.BodySize > SPYSERVER_MAX_BODY) {
      close(fd);
      return -1;
    }
    if ((mhdr.MessageType & 0xFFFFu) == SPYSERVER_MSG_DEVICE_INFO &&
        mhdr.BodySize >= sizeof(SpyDeviceInfo)) {
      if (recv_all(fd, &dinfo, sizeof(dinfo)) < 0) {
        close(fd);
        return -1;
      }
      size_t rem = mhdr.BodySize - sizeof(dinfo);
      while (rem > 0) {
        uint8_t skip[256];
        size_t chunk = rem > sizeof(skip) ? sizeof(skip) : rem;
        if (recv_all(fd, skip, chunk) < 0) {
          close(fd);
          return -1;
        }
        rem -= chunk;
      }
      break;
    } else if (mhdr.BodySize > 0) {
      uint8_t *tmp = malloc(mhdr.BodySize);
      if (!tmp || recv_all(fd, tmp, mhdr.BodySize) < 0) {
        free(tmp);
        close(fd);
        return -1;
      }
      free(tmp);
    }
  }
  if (dinfo.MaximumSampleRate == 0 || dinfo.DecimationStages > 30u ||
      dinfo.MinimumIQDecimation > 30u) {
    close(fd);
    return -1;
  }
  uint32_t decim_stage = dinfo.MinimumIQDecimation;
  if (decim_stage > dinfo.DecimationStages)
    decim_stage = dinfo.DecimationStages;
  uint32_t min_target_rate = 110000u;
  for (uint32_t d = decim_stage; d <= dinfo.DecimationStages; d++) {
    uint32_t rate = dinfo.MaximumSampleRate >> d;
    if (rate >= min_target_rate)
      decim_stage = d;
    else
      break;
  }
  if ((dinfo.MaximumSampleRate >> decim_stage) < 90000u &&
      decim_stage > dinfo.MinimumIQDecimation)
    decim_stage--;
  uint32_t out_rate = dinfo.MaximumSampleRate >> decim_stage;

  pthread_mutex_lock(&spy->ring_lock);
  pthread_mutex_lock(&spy->tx_lock);
  if (atomic_load(&spy->stop_flag)) {
    pthread_mutex_unlock(&spy->tx_lock);
    pthread_mutex_unlock(&spy->ring_lock);
    close(fd);
    return -1;
  }
  spy->decim_ready = 0;
  atomic_store_explicit(&spy->ring_head, 0, memory_order_relaxed);
  atomic_store_explicit(&spy->ring_tail, 0, memory_order_relaxed);
  spy->sock_fd = fd;
  spy->dev = dinfo;
  spy->fs_hz = out_rate;
  spy->decim_stage = decim_stage;
  spy->have_sync = 0;
  spy->dynamic_shift_khz = spy_center_shift_khz(out_rate);
  uint32_t pref_fmt = spy->state->spyserver_int16
                          ? SPYSERVER_STREAM_FORMAT_INT16
                          : SPYSERVER_STREAM_FORMAT_UINT8;
  spy->iq_format =
      (dinfo.ForcedIQFormat != 0) ? dinfo.ForcedIQFormat : pref_fmt;
  uint32_t init_msg_fmt =
      (spy->iq_format == SPYSERVER_STREAM_FORMAT_FLOAT)
          ? SPYSERVER_MSG_FLOAT_IQ
          : ((spy->iq_format == SPYSERVER_STREAM_FORMAT_INT16 ||
              spy->iq_format == SPYSERVER_STREAM_FORMAT_INT24)
                 ? SPYSERVER_MSG_INT16_IQ
                 : SPYSERVER_MSG_UINT8_IQ);
  atomic_store_explicit(&spy->ring_fmt, init_msg_fmt, memory_order_relaxed);
  sdr_decim_init(&spy->decim, spy->fs_hz, SAMPLE_RATE);
  spy->decim_ready = 1;
  pthread_mutex_unlock(&spy->tx_lock);
  pthread_mutex_unlock(&spy->ring_lock);

  ma_mutex_lock(&spy->state->state_mutex);
  snprintf(spy->state->source_name, sizeof(spy->state->source_name),
           "SpyServer %.96s (%.0f kSPS)", spy->host_spec, spy->fs_hz / 1000.0);
  ma_mutex_unlock(&spy->state->state_mutex);
  spy_set_setting(spy, SPYSERVER_SETTING_STREAMING_MODE,
                  SPYSERVER_STREAM_MODE_IQ_ONLY);
  spy_set_setting(spy, SPYSERVER_SETTING_IQ_FORMAT, spy->iq_format);
  spy_set_setting(spy, SPYSERVER_SETTING_IQ_DECIMATION, decim_stage);
  ma_mutex_lock(&spy->state->state_mutex);
  double user_khz =
      (spy->state->dial_khz > 0.0)
          ? (spy->state->dial_khz - spy->state->iq_offset_khz + IF_CENTER_KHZ +
             sdr_vis_center_khz(spy->state))
          : 7020.0;
  int init_gain = spy->state->spyserver_gain;
  ma_mutex_unlock(&spy->state->state_mutex);
  spyserver_in_set_gain_index(spy, init_gain);
  spyserver_in_set_freq_khz(spy, user_khz);
  spy_set_setting(spy, SPYSERVER_SETTING_STREAMING_ENABLED, 1);
  spy_set_status(spy, "Connected: SpyServer %s (%.0f kSPS)", spy->host_spec,
                 spy->fs_hz / 1000.0);
  return 0;
}

static void *spyserver_net_worker(void *p) {
  SpyServerSession *spy = (SpyServerSession *)p;
  uint8_t *body = malloc(SPYSERVER_MAX_BODY);
  if (!body)
    return NULL;

  while (!atomic_load(&spy->stop_flag)) {
    if (spyserver_connect_and_init(spy) < 0) {
      if (atomic_load(&spy->stop_flag))
        break;
      fprintf(stderr, "[SPYSERVER] Connect failed (%s), retrying in 3s...\n",
              spy->host_spec);
      spy_set_status(spy, "Failed: SpyServer %s unreachable (retrying...)",
                     spy->host_spec);
      for (int s = 0; s < 30 && !atomic_load(&spy->stop_flag); s++)
        usleep(100000);
      continue;
    }

    uint32_t expected_seq = 0;
    int have_seq = 0;
    time_t last_ping = time(NULL);
    while (!atomic_load(&spy->stop_flag)) {
      time_t now = time(NULL);
      if (now - last_ping >= 5) {
        if (spy_send_ping(spy) < 0)
          break;
        last_ping = now;
      }
      pthread_mutex_lock(&spy->tx_lock);
      int cur_fd = spy->sock_fd;
      pthread_mutex_unlock(&spy->tx_lock);
      if (cur_fd < 0)
        break;
      SpyMsgHeader hdr;
      if (recv_all(cur_fd, &hdr, sizeof(hdr)) < 0)
        break;
      if (hdr.BodySize > SPYSERVER_MAX_BODY)
        break;
      if (hdr.BodySize > 0 && recv_all(cur_fd, body, hdr.BodySize) < 0)
        break;
      double default_shift = spy_center_shift_khz(spy->fs_hz);
      double max_pan = spy_max_pan_khz(spy->fs_hz);
      uint32_t msg_type = hdr.MessageType & 0xFFFFu;
      uint32_t gain_flags = hdr.MessageType >> 16;
      if (msg_type == SPYSERVER_MSG_CLIENT_SYNC &&
          hdr.BodySize >= sizeof(SpyClientSync)) {
        const SpyClientSync *sync = (const SpyClientSync *)body;
        pthread_mutex_lock(&spy->tx_lock);
        uint32_t prev_control = spy->can_control;
        int first_sync = !spy->have_sync;
        spy->have_sync = 1;
        spy->can_control = sync->CanControl;
        if ((first_sync || prev_control == 0) && sync->CanControl != 0)
          spy->sync_retries = 0;
        uint32_t prev_iq_hz = spy->cur_iq_hz;
        spy->dev_center_hz = sync->DeviceCenterFrequency;
        spy->cur_iq_hz = sync->IQCenterFrequency;
        spy->min_iq_hz = sync->MinimumIQCenterFrequency;
        spy->max_iq_hz = sync->MaximumIQCenterFrequency;
        int iq_jumped = (sync->IQCenterFrequency > 0 && prev_iq_hz > 0 &&
                         abs((int)sync->IQCenterFrequency - (int)prev_iq_hz) > 2000);
        uint32_t target_hz = spy->target_hz;
        double wanted_edge = spy->wanted_edge_khz;
        int in_range = (target_hz >= sync->MinimumIQCenterFrequency &&
                        target_hz <= sync->MaximumIQCenterFrequency);
        int64_t diff_hz = (int64_t)sync->IQCenterFrequency - (int64_t)target_hz;
        if (diff_hz < 0)
          diff_hz = -diff_hz;
        int retry_tune = (in_range && diff_hz > 100 && spy->sync_retries < 3);
        if (retry_tune)
          spy->sync_retries++;
        int retries = spy->sync_retries;
        double actual_iq_khz = (double)sync->IQCenterFrequency / 1000.0;
        double pan_delta = actual_iq_khz - wanted_edge;
        int can_pan = (sync->IQCenterFrequency > 0 && wanted_edge > 0.0 &&
                       fabs(pan_delta) <= max_pan);
        double expected_iq_khz = wanted_edge + default_shift;
        int has_server_upconv =
            (sync->CanControl != 0 && wanted_edge > 0.0 &&
             wanted_edge < 30000.0 && actual_iq_khz >= 100000.0 &&
             actual_iq_khz <= 150000.0 &&
             fabs((actual_iq_khz - 120000.0) - expected_iq_khz) < 2000.0);
        double applied_shift = can_pan ? pan_delta : default_shift;
        if (!retry_tune && sync->IQCenterFrequency > 0) {
          spy->dynamic_shift_khz = applied_shift;
          wav_rec_set_center_khz(spy->state, has_server_upconv ? expected_iq_khz
                                                               : actual_iq_khz);
        }
        pthread_mutex_unlock(&spy->tx_lock);
        if (iq_jumped) {
          pthread_mutex_lock(&spy->ring_lock);
          uint32_t rh = atomic_load_explicit(&spy->ring_head, memory_order_acquire);
          atomic_store_explicit(&spy->ring_tail, rh, memory_order_release);
          pthread_mutex_unlock(&spy->ring_lock);
          ma_mutex_lock(&spy->state->state_mutex);
          for (int i = 0; i < MAX_STATIONS; i++) {
            if (spy->state->stations[i].active) {
              flush_station_log(spy->state, &spy->state->stations[i]);
              spy->state->stations[i].active = 0;
            }
          }
          memset(spy->state->acq_accum, 0, sizeof(spy->state->acq_accum));
          memset(spy->state->acq_tf_ring, 0, sizeof(spy->state->acq_tf_ring));
          spy->state->acq_tf_rows = 0;
          spy->state->acq_tf_due = 0;
          memset(spy->state->display_spectrum, 0, sizeof(spy->state->display_spectrum));
          spy->state->avg_noise_floor = 0.0;
          memset(spy->state->local_noise_floor, 0, sizeof(spy->state->local_noise_floor));
          spy->state->dyn_squelch_offset = 0.0;
          spy->state->spot_count = 0;
          ma_mutex_unlock(&spy->state->state_mutex);
        }

        fprintf(stderr,
                "[SPYSERVER] SYNC: control=%u, dev=%u Hz, iq=%u Hz (range "
                "%u..%u)\n",
                sync->CanControl, sync->DeviceCenterFrequency,
                sync->IQCenterFrequency, sync->MinimumIQCenterFrequency,
                sync->MaximumIQCenterFrequency);

        if (retry_tune) {
          pthread_mutex_lock(&spy->tx_lock);
          if (spy->sock_fd >= 0 && spy->target_hz == target_hz) {
            spy_set_setting_locked(spy, SPYSERVER_SETTING_IQ_FREQUENCY,
                                   target_hz);
            spy_set_setting_locked(spy, SPYSERVER_SETTING_STREAMING_ENABLED, 1);
          }
          pthread_mutex_unlock(&spy->tx_lock);
        }

        if (!retry_tune && sync->IQCenterFrequency > 0) {
          double actual_edge_khz =
              has_server_upconv ? wanted_edge : (actual_iq_khz - applied_shift);
          ma_mutex_lock(&spy->state->state_mutex);
          spy->state->dial_khz = actual_edge_khz - spy->state->upconverter_khz +
                                 spy->state->iq_offset_khz - IF_CENTER_KHZ;
          if (!has_server_upconv && !can_pan &&
              ((!sync->CanControl && !in_range) ||
               (diff_hz > 1000 && retries >= 3))) {
            snprintf(
                spy->state->last_spot_banner,
                sizeof(spy->state->last_spot_banner),
                "SpyServer pinned at %.1f kHz (out of pan range for %.1f kHz)",
                actual_iq_khz, wanted_edge);
          }
          ma_mutex_unlock(&spy->state->state_mutex);
        }
      } else if (msg_type == SPYSERVER_MSG_INT24_IQ && hdr.BodySize >= 6) {
        if (have_seq && hdr.SequenceNumber != expected_seq)
          fprintf(stderr, "[SPYSERVER] Dropped %u IQ frames\n",
                  hdr.SequenceNumber - expected_seq);
        expected_seq = hdr.SequenceNumber + 1;
        have_seq = 1;
        uint32_t pairs = hdr.BodySize / 6u;
        int16_t *s16 = (int16_t *)body;
        for (uint32_t p = 0; p < pairs; p++) {
          const uint8_t *src = body + p * 6u;
          s16[2u * p] = (int16_t)((uint16_t)src[1] | ((uint16_t)src[2] << 8));
          s16[2u * p + 1u] = (int16_t)((uint16_t)src[4] | ((uint16_t)src[5] << 8));
        }
        if (gain_flags < 31u)
          atomic_store_explicit(&spy->gain_flags, gain_flags, memory_order_relaxed);
        iq_ring_push(spy, body, pairs * 4u, SPYSERVER_MSG_INT16_IQ);
      } else if ((msg_type == SPYSERVER_MSG_FLOAT_IQ &&
                  hdr.BodySize >= 8) ||
                 (msg_type == SPYSERVER_MSG_INT16_IQ &&
                  hdr.BodySize >= 4) ||
                 (msg_type == SPYSERVER_MSG_UINT8_IQ &&
                  hdr.BodySize >= 2)) {
        if (have_seq && hdr.SequenceNumber != expected_seq)
          fprintf(stderr, "[SPYSERVER] Dropped %u IQ frames\n",
                  hdr.SequenceNumber - expected_seq);
        expected_seq = hdr.SequenceNumber + 1;
        have_seq = 1;
        uint32_t align =
            (msg_type == SPYSERVER_MSG_FLOAT_IQ)
                ? 8u
                : ((msg_type == SPYSERVER_MSG_INT16_IQ) ? 4u : 2u);
        uint32_t aligned = hdr.BodySize & ~(align - 1u);
        if (gain_flags < 31u)
          atomic_store_explicit(&spy->gain_flags, gain_flags, memory_order_relaxed);
        iq_ring_push(spy, body, aligned, msg_type);
      } else if (msg_type != 2u) {
        fprintf(stderr, "[SPYSERVER] Unhandled msg_type=%u (body=%u bytes)\n",
                msg_type, hdr.BodySize);
      }
    }

    close_spy_fd(spy);
    if (!atomic_load(&spy->stop_flag)) {
      spy_set_status(spy, "Disconnected: SpyServer %s (reconnecting...)",
                     spy->host_spec);
      for (int s = 0; s < 20 && !atomic_load(&spy->stop_flag); s++)
        usleep(100000);
    }
  }
  free(body);
  return NULL;
}

SpyServerSession *spyserver_in_start(DecoderState *state) {
  if (!state || !state->spyserver_host[0])
    return NULL;
  SpyServerSession *spy = calloc(1, sizeof(SpyServerSession));
  if (!spy)
    return NULL;
  spy->iq_ring = malloc(SPYSERVER_IQ_RING_BYTES);
  if (!spy->iq_ring) {
    free(spy);
    return NULL;
  }
  pthread_mutex_init(&spy->tx_lock, NULL);
  pthread_mutex_init(&spy->ring_lock, NULL);
  pthread_cond_init(&spy->ring_cond, NULL);
  atomic_init(&spy->stop_flag, 0);
  atomic_init(&spy->ring_head, 0);
  atomic_init(&spy->ring_tail, 0);
  atomic_init(&spy->ring_fmt, SPYSERVER_MSG_INT16_IQ);
  atomic_init(&spy->gain_flags, 0);
  spy->gain_smooth = 1.0;
  spy->state = state;
  spy->sock_fd = -1;
  snprintf(spy->host_spec, sizeof(spy->host_spec), "%s", state->spyserver_host);
  snprintf(state->source_name, sizeof(state->source_name), "SpyServer %.96s",
           state->spyserver_host);
  spy_set_status(spy, "Connecting to SpyServer %s...", spy->host_spec);

  if (pthread_create(&spy->dsp_thread, NULL, spyserver_dsp_worker, spy) != 0) {
    pthread_cond_destroy(&spy->ring_cond);
    pthread_mutex_destroy(&spy->ring_lock);
    pthread_mutex_destroy(&spy->tx_lock);
    free(spy->iq_ring);
    free(spy);
    return NULL;
  }
  spy->dsp_thread_running = 1;
  if (pthread_create(&spy->net_thread, NULL, spyserver_net_worker, spy) != 0) {
    atomic_store(&spy->stop_flag, 1);
    pthread_cond_broadcast(&spy->ring_cond);
    pthread_join(spy->dsp_thread, NULL);
    pthread_cond_destroy(&spy->ring_cond);
    pthread_mutex_destroy(&spy->ring_lock);
    pthread_mutex_destroy(&spy->tx_lock);
    free(spy->iq_ring);
    free(spy);
    return NULL;
  }
  spy->net_thread_running = 1;
  return spy;
}

void spyserver_in_stop(SpyServerSession *spy) {
  if (!spy)
    return;
  atomic_store(&spy->stop_flag, 1);
  pthread_mutex_lock(&spy->ring_lock);
  pthread_cond_broadcast(&spy->ring_cond);
  pthread_mutex_unlock(&spy->ring_lock);
  close_spy_fd(spy);
  if (spy->net_thread_running) {
    pthread_join(spy->net_thread, NULL);
    spy->net_thread_running = 0;
  }
  if (spy->dsp_thread_running) {
    pthread_join(spy->dsp_thread, NULL);
    spy->dsp_thread_running = 0;
  }
  pthread_cond_destroy(&spy->ring_cond);
  pthread_mutex_destroy(&spy->ring_lock);
  pthread_mutex_destroy(&spy->tx_lock);
  free(spy->iq_ring);
  free(spy);
}

int run_spyserver_quiet(DecoderState *state,
                        volatile sig_atomic_t *keep_running) {
  SpyServerSession *spy = spyserver_in_start(state);
  if (!spy)
    return 0;
  while (*keep_running && !atomic_load(&spy->stop_flag))
    usleep(65000);
  spyserver_in_stop(spy);
  return 1;
}
