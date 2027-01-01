#define _DEFAULT_SOURCE
#include "rtltcp_in.h"
#include "audio_internal.h"
#include "morse.h"
#include "rtlsdr_in.h"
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
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

static const int k_e4k_gains[] = {-10, 15,  40,  65,  90,  115, 140,
                                  165, 190, 215, 240, 290, 340, 420};
static const int k_fc0012_gains[] = {-99, -40, 71, 179, 192};
static const int k_fc0013_gains[] = {-99, -73, -65, -63, -60, -58, -54, 58,
                                     61,  63,  65,  67,  68,  70,  71,  179,
                                     181, 182, 184, 186, 188, 191, 197};
static const int k_r820t_gains[] = {
    0,   9,   14,  27,  37,  77,  87,  125, 144, 157, 166, 197, 207, 229, 254,
    280, 297, 328, 338, 364, 372, 386, 402, 421, 434, 439, 445, 480, 496};

struct RtlTcpSession {
  DecoderState *state;
  char host_spec[128];
  int sock_fd, thread_running, num_gains, gains[64];
  atomic_int stop_flag;
  pthread_t thread;
  pthread_mutex_t tx_lock;
  uint32_t fs_hz;
  SdrPolyDecimator decim;
};

static void rtltcp_set_status(RtlTcpSession *tcp, const char *fmt, ...) {
  if (!tcp || !tcp->state)
    return;
  char msg[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof(msg), fmt, ap);
  va_end(ap);
  ma_mutex_lock(&tcp->state->state_mutex);
  snprintf(tcp->state->last_spot_banner, sizeof(tcp->state->last_spot_banner),
           "%s", msg);
  ma_mutex_unlock(&tcp->state->state_mutex);
}

static int send_cmd_locked(int fd, uint8_t cmd, uint32_t param) {
  if (fd < 0)
    return -1;
  uint8_t pkt[5] = {cmd, (uint8_t)(param >> 24), (uint8_t)(param >> 16),
                    (uint8_t)(param >> 8), (uint8_t)param};
  size_t sent = 0;
  while (sent < 5) {
    ssize_t n = send(fd, pkt + sent, 5 - sent, MSG_NOSIGNAL);
    if (n <= 0)
      return -1;
    sent += (size_t)n;
  }
  return 0;
}

static int send_cmd(RtlTcpSession *tcp, uint8_t cmd, uint32_t param) {
  if (!tcp)
    return -1;
  pthread_mutex_lock(&tcp->tx_lock);
  int rc = send_cmd_locked(tcp->sock_fd, cmd, param);
  pthread_mutex_unlock(&tcp->tx_lock);
  return rc;
}

static void populate_tuner_gains(RtlTcpSession *tcp, uint32_t tuner_type) {
  const int *src = k_r820t_gains;
  int cnt = (int)(sizeof(k_r820t_gains) / sizeof(k_r820t_gains[0]));
  if (tuner_type == 1) {
    src = k_e4k_gains;
    cnt = (int)(sizeof(k_e4k_gains) / sizeof(k_e4k_gains[0]));
  } else if (tuner_type == 2) {
    src = k_fc0012_gains;
    cnt = (int)(sizeof(k_fc0012_gains) / sizeof(k_fc0012_gains[0]));
  } else if (tuner_type == 3) {
    src = k_fc0013_gains;
    cnt = (int)(sizeof(k_fc0013_gains) / sizeof(k_fc0013_gains[0]));
  }
  tcp->num_gains = (cnt > 64) ? 64 : cnt;
  memcpy(tcp->gains, src, (size_t)tcp->num_gains * sizeof(int));
}

int rtltcp_in_get_gain_count(RtlTcpSession *tcp) {
  return tcp ? (tcp->num_gains + 1) : 1;
}

const char *rtltcp_in_get_gain_label(RtlTcpSession *tcp, int index, char *buf,
                                     size_t sz, int *is_selected) {
  if (is_selected)
    *is_selected = 0;
  int cur_gain = (tcp && tcp->state) ? tcp->state->rtlsdr_gain_tenths : -1;
  if (index <= 0 || !tcp || index > tcp->num_gains) {
    if (is_selected && index <= 0 && (!tcp || cur_gain < 0))
      *is_selected = 1;
    snprintf(buf, sz, "Auto Gain");
    return buf;
  }
  int g = tcp->gains[index - 1];
  if (is_selected && cur_gain >= 0 && tcp->num_gains > 0) {
    int best = 0, best_d = abs(tcp->gains[0] - cur_gain);
    for (int i = 1; i < tcp->num_gains; i++) {
      int d = abs(tcp->gains[i] - cur_gain);
      if (d < best_d) {
        best = i;
        best_d = d;
      }
    }
    if (best == index - 1)
      *is_selected = 1;
  }
  snprintf(buf, sz, "%.1f dB", g / 10.0);
  return buf;
}
void rtltcp_in_set_gain_index(RtlTcpSession *tcp, int index) {
  if (!tcp || !tcp->state)
    return;
  if (index <= 0 || index > tcp->num_gains) {
    tcp->state->rtlsdr_gain_tenths = -1;
    send_cmd(tcp, 0x03, 0);
  } else {
    int g = tcp->gains[index - 1];
    tcp->state->rtlsdr_gain_tenths = g;
    send_cmd(tcp, 0x03, 1);
    send_cmd(tcp, 0x04, (uint32_t)g);
  }
}

void rtltcp_in_set_freq_khz(RtlTcpSession *tcp, double user_khz) {
  if (!tcp || !tcp->state)
    return;
  if (user_khz < 10.0)
    user_khz = 10.0;
  ma_mutex_lock(&tcp->state->state_mutex);
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (tcp->state->stations[i].active) {
      flush_station_log(tcp->state, &tcp->state->stations[i]);
      tcp->state->stations[i].active = 0;
    }
  }
  memset(tcp->state->acq_accum, 0, sizeof(tcp->state->acq_accum));
  tcp->state->avg_noise_floor = 0.0;
  memset(tcp->state->local_noise_floor, 0, sizeof(tcp->state->local_noise_floor));
  tcp->state->dyn_squelch_offset = 0.0;
  tcp->state->spot_count = 0;
  tcp->state->dial_khz = user_khz + tcp->state->iq_offset_khz - IF_CENTER_KHZ - sdr_vis_center_khz(tcp->state);
  double up_khz = tcp->state->upconverter_khz;
  ma_mutex_unlock(&tcp->state->state_mutex);
  wav_rec_set_center_khz(tcp->state, user_khz);
  send_cmd(tcp, 0x01, (uint32_t)llround((user_khz + up_khz) * 1000.0));
}

static int connect_with_timeout(int fd, const struct sockaddr *addr,
                                socklen_t alen, atomic_int *stop_flag) {
  int flags = fcntl(fd, F_GETFL, 0);
  fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  int rc = connect(fd, addr, alen);
  if (rc < 0 && errno == EINPROGRESS) {
    for (int ms = 0; ms < 4000 && !atomic_load(stop_flag); ms += 100) {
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

static int connect_host(const char *spec, atomic_int *stop_flag) {
  char host[128], port[16] = "1234";
  snprintf(host, sizeof(host), "%s", spec);
  char *colon = strrchr(host, ':');
  char *first_colon = strchr(host, ':');
  if (colon && (colon == first_colon || host[0] == '[') && !strchr(colon, ']')) {
    *colon = '\0';
    snprintf(port, sizeof(port), "%s", colon + 1);
  }
  size_t hlen = strlen(host);
  if (hlen >= 2 && host[0] == '[' && host[hlen - 1] == ']') {
    memmove(host, host + 1, hlen - 2);
    host[hlen - 2] = '\0';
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
      struct timeval tv = {.tv_sec = 4, .tv_usec = 0};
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

static int rtltcp_connect_and_init(RtlTcpSession *tcp) {
  if (atomic_load(&tcp->stop_flag))
    return -1;
  int fd = connect_host(tcp->host_spec, &tcp->stop_flag);
  if (fd < 0)
    return -1;

  uint8_t hdr[12];
  size_t got = 0;
  while (got < 12 && !atomic_load(&tcp->stop_flag)) {
    ssize_t r = recv(fd, hdr + got, 12 - got, 0);
    if (r < 0 && errno == EINTR)
      continue;
    if (r <= 0) {
      close(fd);
      return -1;
    }
    got += (size_t)r;
  }
  if (got < 12 || memcmp(hdr, "RTL0", 4) != 0) {
    fprintf(stderr, "[RTL-TCP] Invalid header from %s\n", tcp->host_spec);
    close(fd);
    return -1;
  }
  uint32_t tuner_type = ((uint32_t)hdr[4] << 24) | ((uint32_t)hdr[5] << 16) |
                        ((uint32_t)hdr[6] << 8) | hdr[7];
  populate_tuner_gains(tcp, tuner_type);

  pthread_mutex_lock(&tcp->tx_lock);
  if (atomic_load(&tcp->stop_flag)) {
    pthread_mutex_unlock(&tcp->tx_lock);
    close(fd);
    return -1;
  }
  tcp->sock_fd = fd;
  pthread_mutex_unlock(&tcp->tx_lock);

  DecoderState *state = tcp->state;
  ma_mutex_lock(&state->state_mutex);
  double user_khz = (state->dial_khz > 0.0)
                        ? (state->dial_khz - state->iq_offset_khz + IF_CENTER_KHZ + sdr_vis_center_khz(state))
                        : 7020.0;
  double up_khz = state->upconverter_khz;
  int init_gain = state->rtlsdr_gain_tenths;
  int ppm = state->rtlsdr_ppm;
  int direct = state->rtlsdr_direct;
  int bw_khz = state->rtlsdr_bw_khz;
  ma_mutex_unlock(&state->state_mutex);

  send_cmd(tcp, 0x02, tcp->fs_hz);
  if (ppm != 0)
    send_cmd(tcp, 0x05, (uint32_t)ppm);
  if (direct > 0)
    send_cmd(tcp, 0x09, (uint32_t)direct);
  if (bw_khz > 0)
    send_cmd(tcp, 0x0e, (uint32_t)bw_khz * 1000u);
  send_cmd(tcp, 0x08, 0);
  send_cmd(tcp, 0x01, (uint32_t)llround((user_khz + up_khz) * 1000.0));

  int g_idx = 0;
  if (init_gain >= 0 && tcp->num_gains > 0) {
    int best = 0, best_d = abs(tcp->gains[0] - init_gain);
    for (int i = 1; i < tcp->num_gains; i++) {
      int d = abs(tcp->gains[i] - init_gain);
      if (d < best_d) {
        best = i;
        best_d = d;
      }
    }
    g_idx = best + 1;
  }
  rtltcp_in_set_gain_index(tcp, g_idx);
  rtltcp_set_status(tcp, "Connected: rtl_tcp %s", tcp->host_spec);
  return 0;
}

static void close_tcp_fd(RtlTcpSession *tcp) {
  pthread_mutex_lock(&tcp->tx_lock);
  int fd = tcp->sock_fd;
  tcp->sock_fd = -1;
  pthread_mutex_unlock(&tcp->tx_lock);
  if (fd >= 0) {
    shutdown(fd, SHUT_RDWR);
    close(fd);
  }
}

static void *rtltcp_worker(void *p) {
  RtlTcpSession *tcp = (RtlTcpSession *)p;
  uint8_t buf[32768];
  double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;

  while (!atomic_load(&tcp->stop_flag)) {
    if (rtltcp_connect_and_init(tcp) < 0) {
      if (atomic_load(&tcp->stop_flag))
        break;
      fprintf(stderr, "[RTL-TCP] Connect failed (%s), retrying in 3s...\n",
              tcp->host_spec);
      rtltcp_set_status(tcp, "Failed: rtl_tcp %s unreachable (retrying...)",
                        tcp->host_spec);
      for (int s = 0; s < 30 && !atomic_load(&tcp->stop_flag); s++)
        usleep(100000);
      continue;
    }

    size_t carry = 0;
    while (!atomic_load(&tcp->stop_flag)) {
      pthread_mutex_lock(&tcp->tx_lock);
      int fd = tcp->sock_fd;
      pthread_mutex_unlock(&tcp->tx_lock);
      if (fd < 0)
        break;

      ssize_t n = recv(fd, buf + carry, sizeof(buf) - carry, 0);
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0) {
        if (!atomic_load(&tcp->stop_flag)) {
          fprintf(stderr,
                  "[RTL-TCP] Stream disconnected (%s), reconnecting...\n",
                  tcp->host_spec);
          rtltcp_set_status(tcp, "Disconnected: rtl_tcp %s (reconnecting...)",
                            tcp->host_spec);
        }
        break;
      }

      ma_mutex_lock(&tcp->state->state_mutex);
      double offset_khz =
          tcp->state->iq_offset_khz - sdr_vis_center_khz(tcp->state);
      ma_mutex_unlock(&tcp->state->state_mutex);

      size_t total = carry + (size_t)n, pairs = total / 2;
      carry = total & 1u;
      sdr_decim_process_u8(&tcp->decim, tcp->state, buf, pairs, offset_khz,
                           step_ms);
      if (carry)
        buf[0] = buf[total - 1];
    }

    close_tcp_fd(tcp);
    if (!atomic_load(&tcp->stop_flag)) {
      for (int s = 0; s < 20 && !atomic_load(&tcp->stop_flag); s++)
        usleep(100000);
    }
  }
  return NULL;
}

RtlTcpSession *rtltcp_in_start(DecoderState *state, int rate_index) {
  if (!state || !state->rtltcp_host[0])
    return NULL;
  RtlTcpSession *tcp = calloc(1, sizeof(RtlTcpSession));
  if (!tcp)
    return NULL;
  pthread_mutex_init(&tcp->tx_lock, NULL);
  atomic_init(&tcp->stop_flag, 0);
  tcp->state = state;
  tcp->sock_fd = -1;
  snprintf(tcp->host_spec, sizeof(tcp->host_spec), "%s", state->rtltcp_host);
  tcp->fs_hz = rtlsdr_in_get_rate_hz(rate_index);
  sdr_decim_init(&tcp->decim, tcp->fs_hz, SAMPLE_RATE);
  populate_tuner_gains(tcp, 0);

  ma_mutex_lock(&state->state_mutex);
  snprintf(state->source_name, sizeof(state->source_name),
           "RTL-TCP %.100s (%.0f kSPS)", state->rtltcp_host,
           tcp->fs_hz / 1000.0);
  ma_mutex_unlock(&state->state_mutex);
  rtltcp_set_status(tcp, "Connecting to rtl_tcp %s...", tcp->host_spec);

  if (pthread_create(&tcp->thread, NULL, rtltcp_worker, tcp) != 0) {
    pthread_mutex_destroy(&tcp->tx_lock);
    free(tcp);
    return NULL;
  }
  tcp->thread_running = 1;
  return tcp;
}

void rtltcp_in_stop(RtlTcpSession *tcp) {
  if (!tcp)
    return;
  atomic_store(&tcp->stop_flag, 1);
  close_tcp_fd(tcp);
  if (tcp->thread_running) {
    pthread_join(tcp->thread, NULL);
    tcp->thread_running = 0;
  }
  pthread_mutex_destroy(&tcp->tx_lock);
  free(tcp);
}

int run_rtltcp_quiet(DecoderState *state, volatile sig_atomic_t *keep_running) {
  RtlTcpSession *tcp = rtltcp_in_start(state, 1);
  if (!tcp)
    return 0;
  while (*keep_running)
    usleep(65000);
  rtltcp_in_stop(tcp);
  return 1;
}
