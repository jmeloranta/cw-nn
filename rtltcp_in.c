#define _DEFAULT_SOURCE
#include "rtltcp_in.h"
#include "audio_internal.h"
#include "morse.h"
#include "rtlsdr_in.h"
#include <arpa/inet.h>
#include <math.h>
#include <netdb.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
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
  int sock_fd, thread_running, num_gains, gains[64];
  atomic_int stop_flag;
  pthread_t thread;
  pthread_mutex_t tx_lock;
  uint32_t fs_hz, resamp_acc, count_in;
  double dc_i, dc_q, acc_i, acc_q, stg1_i, stg1_q, iq_phase, agc_peak;
};

static int send_cmd(RtlTcpSession *tcp, uint8_t cmd, uint32_t param) {
  if (!tcp)
    return -1;
  uint8_t pkt[5] = {cmd, (uint8_t)(param >> 24), (uint8_t)(param >> 16),
                    (uint8_t)(param >> 8), (uint8_t)param};
  pthread_mutex_lock(&tcp->tx_lock);
  int fd = tcp->sock_fd, rc = 0;
  if (fd < 0) {
    pthread_mutex_unlock(&tcp->tx_lock);
    return -1;
  }
  size_t sent = 0;
  while (sent < 5) {
    ssize_t n = send(fd, pkt + sent, 5 - sent, MSG_NOSIGNAL);
    if (n <= 0) {
      rc = -1;
      break;
    }
    sent += (size_t)n;
  }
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
  int cur_gain = -1;
  if (tcp && tcp->state) {
    ma_mutex_lock(&tcp->state->state_mutex);
    cur_gain = tcp->state->rtlsdr_gain_tenths;
    ma_mutex_unlock(&tcp->state->state_mutex);
  }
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
    ma_mutex_lock(&tcp->state->state_mutex);
    tcp->state->rtlsdr_gain_tenths = -1;
    ma_mutex_unlock(&tcp->state->state_mutex);
    send_cmd(tcp, 0x03, 0);
  } else {
    int g = tcp->gains[index - 1];
    ma_mutex_lock(&tcp->state->state_mutex);
    tcp->state->rtlsdr_gain_tenths = g;
    ma_mutex_unlock(&tcp->state->state_mutex);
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
  tcp->state->spot_count = 0;
  tcp->state->dial_khz = user_khz + tcp->state->iq_offset_khz - 1.5;
  double up_khz = tcp->state->upconverter_khz;
  ma_mutex_unlock(&tcp->state->state_mutex);
  send_cmd(tcp, 0x01, (uint32_t)llround((user_khz + up_khz) * 1000.0));
}

static void *rtltcp_worker(void *p) {
  RtlTcpSession *tcp = (RtlTcpSession *)p;
  uint8_t buf[32768];
  float iq_dec[2048], mono[1024];
  double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;
  size_t carry = 0;
  while (!atomic_load(&tcp->stop_flag)) {
    ssize_t n = recv(tcp->sock_fd, buf + carry, sizeof(buf) - carry, 0);
    if (n <= 0)
      break;
    ma_mutex_lock(&tcp->state->state_mutex);
    double offset_khz = tcp->state->iq_offset_khz;
    ma_mutex_unlock(&tcp->state->state_mutex);

    size_t total = carry + (size_t)n, pairs = total / 2;
    carry = total & 1u;
    uint32_t out_n = 0;
    for (size_t i = 0; i < pairs; i++) {
      double vi = ((double)buf[2 * i] - 127.5) * (1.0 / 127.5),
             vq = ((double)buf[2 * i + 1] - 127.5) * (1.0 / 127.5);
      tcp->dc_i += 0.0005 * (vi - tcp->dc_i);
      tcp->dc_q += 0.0005 * (vq - tcp->dc_q);
      tcp->acc_i += (vi - tcp->dc_i);
      tcp->acc_q += (vq - tcp->dc_q);
      tcp->count_in++;
      tcp->resamp_acc += SAMPLE_RATE;
      if (tcp->resamp_acc >= tcp->fs_hz) {
        tcp->resamp_acc -= tcp->fs_hz;
        if (tcp->count_in == 0)
          continue;
        double inv_c = 1.0 / (double)tcp->count_in, d1_i = tcp->acc_i * inv_c,
               d1_q = tcp->acc_q * inv_c;
        tcp->acc_i = 0.0;
        tcp->acc_q = 0.0;
        tcp->count_in = 0;
        iq_dec[2 * out_n] = (float)(0.5 * (d1_i + tcp->stg1_i));
        iq_dec[2 * out_n + 1] = (float)(0.5 * (d1_q + tcp->stg1_q));
        tcp->stg1_i = d1_i;
        tcp->stg1_q = d1_q;
        if (++out_n == 1024) {
          mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &tcp->iq_phase,
                       &tcp->agc_peak);
          audio_process_chunk(tcp->state, mono, out_n, step_ms);
          out_n = 0;
        }
      }
    }
    if (out_n > 0) {
      mix_iq_to_if(iq_dec, mono, out_n, offset_khz, &tcp->iq_phase,
                   &tcp->agc_peak);
      audio_process_chunk(tcp->state, mono, out_n, step_ms);
    }
    if (carry)
      buf[0] = buf[total - 1];
  }
  return NULL;
}

static int connect_host(const char *spec) {
  char host[128], port[16] = "1234";
  snprintf(host, sizeof(host), "%s", spec);
  char *colon = strrchr(host, ':');
  if (colon && !strchr(colon, ']')) {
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
  int fd = -1;
  for (struct addrinfo *rp = res; rp; rp = rp->ai_next) {
    fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd >= 0 && connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
#ifdef SO_NOSIGPIPE
      int yes = 1;
      setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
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

RtlTcpSession *rtltcp_in_start(DecoderState *state, int rate_index) {
  if (!state || !state->rtltcp_host[0])
    return NULL;
  int fd = connect_host(state->rtltcp_host);
  if (fd < 0) {
    fprintf(stderr, "[RTL-TCP] Failed to connect to %s\n", state->rtltcp_host);
    return NULL;
  }
  uint8_t hdr[12];
  size_t got = 0;
  while (got < 12) {
    ssize_t r = recv(fd, hdr + got, 12 - got, 0);
    if (r <= 0) {
      close(fd);
      return NULL;
    }
    got += (size_t)r;
  }
  if (memcmp(hdr, "RTL0", 4) != 0) {
    fprintf(stderr, "[RTL-TCP] Invalid header from %s\n", state->rtltcp_host);
    close(fd);
    return NULL;
  }
  RtlTcpSession *tcp = calloc(1, sizeof(RtlTcpSession));
  if (!tcp) {
    close(fd);
    return NULL;
  }
  pthread_mutex_init(&tcp->tx_lock, NULL);
  atomic_init(&tcp->stop_flag, 0);
  tcp->state = state;
  tcp->sock_fd = fd;
  tcp->agc_peak = 1e-4;
  uint32_t tuner_type = ((uint32_t)hdr[4] << 24) | ((uint32_t)hdr[5] << 16) |
                        ((uint32_t)hdr[6] << 8) | hdr[7];
  populate_tuner_gains(tcp, tuner_type);
  tcp->fs_hz = rtlsdr_in_get_rate_hz(rate_index);
  send_cmd(tcp, 0x02, tcp->fs_hz);
  if (state->rtlsdr_ppm != 0)
    send_cmd(tcp, 0x05, (uint32_t)state->rtlsdr_ppm);
  if (state->rtlsdr_direct > 0)
    send_cmd(tcp, 0x09, (uint32_t)state->rtlsdr_direct);
  if (state->rtlsdr_bw_khz > 0)
    send_cmd(tcp, 0x0e, (uint32_t)state->rtlsdr_bw_khz * 1000u);
  send_cmd(tcp, 0x08, 0);

  ma_mutex_lock(&state->state_mutex);
  double user_khz = (state->dial_khz > 0.0)
                        ? (state->dial_khz - state->iq_offset_khz + 1.5)
                        : 7020.0;
  int init_gain = state->rtlsdr_gain_tenths;
  ma_mutex_unlock(&state->state_mutex);

  rtltcp_in_set_freq_khz(tcp, user_khz);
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
  snprintf(state->source_name, sizeof(state->source_name),
           "RTL-TCP %.100s (%.0f kSPS)", state->rtltcp_host,
           tcp->fs_hz / 1000.0);
  if (pthread_create(&tcp->thread, NULL, rtltcp_worker, tcp) != 0) {
    close(fd);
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
  pthread_mutex_lock(&tcp->tx_lock);
  int fd = tcp->sock_fd;
  tcp->sock_fd = -1;
  if (fd >= 0)
    shutdown(fd, SHUT_RDWR);
  pthread_mutex_unlock(&tcp->tx_lock);
  if (tcp->thread_running) {
    pthread_join(tcp->thread, NULL);
    tcp->thread_running = 0;
  }
  if (fd >= 0)
    close(fd);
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
