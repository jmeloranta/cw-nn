#define _DEFAULT_SOURCE
#include "kiwisdr_in.h"
#include "audio_internal.h"
#include "morse.h"
#include "ui_kiwisdr.h"
#include "wav_rec.h"
#include "window.h"
#include "dsp.h"

static inline double sdr_vis_center_khz(const DecoderState *st) {
  int ab = (st && st->active_bins >= 160 && st->active_bins <= NUM_BINS)
               ? st->active_bins
               : 413;
  return 0.5 * (bin_to_hz(0) + bin_to_hz(ab - 1)) / 1000.0;
}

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
#ifdef HAVE_OPENSSL
#include <openssl/err.h>
#include <openssl/ssl.h>
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define RING_CAP 1048576u
#define RING_MASK (RING_CAP - 1u)
#define KIWI_CENTER_OFFSET_KHZ 5.0
#define KIWI_AUDIO_IF_KHZ 1.5
#define DEFAULT_USER_KHZ 7020.0
#define SINC_TAPS 64
#define SINC_HALF (SINC_TAPS / 2)

struct KiwiSdrSession {
  DecoderState *state;
  char host[128], port[16];
  const char *ws_pfx;
  int sock_fd, wf_fd, use_tls, rx_running, tx_running, has_seq, has_user_khz, gain_idx;
#ifdef HAVE_OPENSSL
  SSL_CTX *ssl_ctx;
  SSL *sock_ssl;
  SSL *wf_ssl;
#else
  void *ssl_ctx;
  void *sock_ssl;
  void *wf_ssl;
#endif
  atomic_int stop_flag, flush_req, skip_pkts, fade_rem, reset_dsp;
  pthread_t rx_thread, tx_thread;
  pthread_mutex_t tx_lock;
  pthread_mutex_t ssl_lock;
  double fs_hz, resamp_pos, iq_phase, agc_peak;
  double i_hist[SINC_TAPS], q_hist[SINC_TAPS];
  int hist_head;
  double poly_fs_hz;
  float poly[64][SINC_TAPS];
  double last_user_khz;
  float ring[RING_CAP];
  atomic_uint r_head, r_tail;
  uint32_t last_seq, pkt_drops, pkt_stalls, underruns, pkts_rx;
  uint64_t last_pkt_ns;
};

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void kiwi_set_status(KiwiSdrSession *k, const char *fmt, ...) {
  if (!k || !k->state)
    return;
  char msg[96];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof(msg), fmt, ap);
  va_end(ap);
  ma_mutex_lock(&k->state->state_mutex);
  snprintf(k->state->last_spot_banner, sizeof(k->state->last_spot_banner), "%s",
           msg);
  ma_mutex_unlock(&k->state->state_mutex);
}

static void make_ws_key(char out[28]) {
  static const char b64[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  uint8_t rnd[16];
  uint64_t seed = now_ns() ^ ((uint64_t)getpid() << 16);
  for (int i = 0; i < 16; i++) {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    rnd[i] = (uint8_t)(seed & 0xFFu);
  }
  int j = 0;
  for (int i = 0; i < 15; i += 3) {
    uint32_t v = ((uint32_t)rnd[i] << 16) | ((uint32_t)rnd[i + 1] << 8) |
                 (uint32_t)rnd[i + 2];
    out[j++] = b64[(v >> 18) & 0x3Fu];
    out[j++] = b64[(v >> 12) & 0x3Fu];
    out[j++] = b64[(v >> 6) & 0x3Fu];
    out[j++] = b64[v & 0x3Fu];
  }
  uint32_t last = (uint32_t)rnd[15] << 16;
  out[j++] = b64[(last >> 18) & 0x3Fu];
  out[j++] = b64[(last >> 12) & 0x3Fu];
  out[j++] = '=';
  out[j++] = '=';
  out[j] = '\0';
}

static int raw_send_all(pthread_mutex_t *ssl_mtx, int fd, void *ssl_ptr,
                        const void *buf, size_t len) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t sent = 0;
  while (sent < len) {
#ifdef HAVE_OPENSSL
    if (ssl_ptr) {
      if (ssl_mtx)
        pthread_mutex_lock(ssl_mtx);
      int n = SSL_write((SSL *)ssl_ptr, p + sent, (int)(len - sent));
      if (ssl_mtx)
        pthread_mutex_unlock(ssl_mtx);
      if (n <= 0)
        return -1;
      sent += (size_t)n;
      continue;
    }
#else
    (void)ssl_mtx;
    (void)ssl_ptr;
#endif
    ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0)
      return -1;
    sent += (size_t)n;
  }
  return 0;
}

static ssize_t raw_recv_some(pthread_mutex_t *ssl_mtx, int fd, void *ssl_ptr,
                             void *buf, size_t len) {
#ifdef HAVE_OPENSSL
  if (ssl_ptr) {
    if (ssl_mtx)
      pthread_mutex_lock(ssl_mtx);
    int r = SSL_read((SSL *)ssl_ptr, buf, (int)len);
    if (ssl_mtx)
      pthread_mutex_unlock(ssl_mtx);
    return (r > 0) ? (ssize_t)r : -1;
  }
#else
  (void)ssl_mtx;
  (void)ssl_ptr;
#endif
  return recv(fd, buf, len, 0);
}

static int ws_send_locked(pthread_mutex_t *ssl_mtx, int fd, void *ssl_ptr,
                          uint8_t op, const void *data, size_t len) {
  if (fd < 0 || len > 125)
    return -1;
  uint8_t mask[4] = {0x12, 0x34, 0x56, 0x78}, frame[140];
  frame[0] = (uint8_t)(0x80u | op);
  frame[1] = (uint8_t)(0x80u | len);
  memcpy(frame + 2, mask, 4);
  const uint8_t *src = (const uint8_t *)data;
  for (size_t i = 0; i < len; i++)
    frame[6 + i] = src[i] ^ mask[i & 3];
  return raw_send_all(ssl_mtx, fd, ssl_ptr, frame, 6 + len);
}

static int ws_send_fd(KiwiSdrSession *k, int *fd_ptr, uint8_t op,
                      const void *data, size_t len) {
  if (!k)
    return -1;
  pthread_mutex_lock(&k->tx_lock);
  void *ssl_ptr = (fd_ptr == &k->wf_fd) ? (void *)k->wf_ssl : (void *)k->sock_ssl;
  int rc = ws_send_locked(&k->ssl_lock, *fd_ptr, ssl_ptr, op, data, len);
  pthread_mutex_unlock(&k->tx_lock);
  return rc;
}

static int ws_send_text(KiwiSdrSession *k, int *fd_ptr, const char *txt) {
  return ws_send_fd(k, fd_ptr, 0x01, txt, strlen(txt));
}
static int recv_exact(pthread_mutex_t *ssl_mtx, int fd, void *ssl_ptr,
                      void *buf, size_t n) {
  size_t got = 0;
  while (got < n) {
    ssize_t r =
        raw_recv_some(ssl_mtx, fd, ssl_ptr, (uint8_t *)buf + got, n - got);
    if (r == 0)
      return -1;
    if (r < 0) {
      if (!ssl_ptr && errno == EINTR)
        continue;
      return -1;
    }
    got += (size_t)r;
  }
  return 0;
}

static int ws_recv_frame(pthread_mutex_t *ssl_mtx, int fd, void *ssl_ptr,
                         uint8_t *out, size_t max_sz, size_t *out_len) {
  uint8_t h[2], tmp[1024];
  if (recv_exact(ssl_mtx, fd, ssl_ptr, h, 2) < 0)
    return -1;
  uint64_t plen = h[1] & 0x7Fu;
  if (plen == 126) {
    uint8_t b[2];
    if (recv_exact(ssl_mtx, fd, ssl_ptr, b, 2) < 0)
      return -1;
    plen = ((uint64_t)b[0] << 8) | b[1];
  } else if (plen == 127) {
    uint8_t b[8];
    if (recv_exact(ssl_mtx, fd, ssl_ptr, b, 8) < 0)
      return -1;
    plen = 0;
    for (int i = 0; i < 8; i++)
      plen = (plen << 8) | b[i];
  }
  if (h[1] & 0x80u) {
    uint8_t m[4];
    if (recv_exact(ssl_mtx, fd, ssl_ptr, m, 4) < 0)
      return -1;
  }
  uint64_t keep = (plen > max_sz) ? max_sz : plen, skip = plen - keep;
  if (keep > 0 && recv_exact(ssl_mtx, fd, ssl_ptr, out, (size_t)keep) < 0)
    return -1;
  while (skip > 0) {
    size_t c = (skip > sizeof(tmp)) ? sizeof(tmp) : (size_t)skip;
    if (recv_exact(ssl_mtx, fd, ssl_ptr, tmp, c) < 0)
      return -1;
    skip -= c;
  }
  *out_len = (size_t)keep;
  return h[0] & 0x0Fu;
}

int kiwisdr_in_get_gain_count(KiwiSdrSession *kiwi) {
  (void)kiwi;
  return 11;
}

const char *kiwisdr_in_get_gain_label(KiwiSdrSession *kiwi, int index,
                                      char *buf, size_t sz, int *is_selected) {
  if (is_selected)
    *is_selected = 0;
  int sel = 3;
  if (kiwi) {
    pthread_mutex_lock(&kiwi->tx_lock);
    sel = kiwi->gain_idx;
    pthread_mutex_unlock(&kiwi->tx_lock);
  }
  if (sel < 0)
    sel = 0;
  else if (sel > 10)
    sel = 10;
  if (is_selected && index == sel)
    *is_selected = 1;
  snprintf(buf, sz, "%d dB", 50 + index * 5);
  return buf;
}

void kiwisdr_in_set_gain_index(KiwiSdrSession *kiwi, int index) {
  if (!kiwi || !kiwi->state)
    return;
  if (index < 0)
    index = 0;
  else if (index > 10)
    index = 10;
  int db = 50 + index * 5;
  pthread_mutex_lock(&kiwi->tx_lock);
  kiwi->gain_idx = index;
  pthread_mutex_unlock(&kiwi->tx_lock);
  char cmd[96];
  snprintf(cmd, sizeof(cmd),
           "SET agc=0 hang=0 thresh=-100 slope=6 decay=1000 manGain=%d", db);
  ws_send_text(kiwi, &kiwi->sock_fd, cmd);
}

static double get_user_khz_locked(KiwiSdrSession *k) {
  pthread_mutex_lock(&k->tx_lock);
  int have_cached = k->has_user_khz;
  double cached = k->last_user_khz;
  pthread_mutex_unlock(&k->tx_lock);
  if (have_cached && cached >= 10.0)
    return cached;

  DecoderState *st = k->state;
  ma_mutex_lock(&st->state_mutex);
  double u = (st->dial_khz > 0.0)
                 ? (st->dial_khz - st->iq_offset_khz + sdr_vis_center_khz(st))
                 : DEFAULT_USER_KHZ;
  ma_mutex_unlock(&st->state_mutex);
  return u;
}

void kiwisdr_in_set_freq_khz(KiwiSdrSession *kiwi, double user_khz) {
  if (!kiwi || !kiwi->state)
    return;
  if (user_khz < 10.0)
    user_khz = 10.0;

  int max_kiwi_bins = (int)llround(10000.0 / BIN_HZ);
  ma_mutex_lock(&kiwi->state->state_mutex);
  if (kiwi->state->active_bins > max_kiwi_bins ||
      kiwi->state->active_bins <= 0) {
    kiwi->state->active_bins = max_kiwi_bins;
  }
  double vis_center_khz = sdr_vis_center_khz(kiwi->state);
  double left_edge_khz = user_khz - vis_center_khz;
  double center_khz = left_edge_khz + KIWI_CENTER_OFFSET_KHZ;
  double new_dial = left_edge_khz + kiwi->state->iq_offset_khz;
  int changed = fabs(new_dial - kiwi->state->dial_khz) > 0.01;
  double rf_khz = center_khz + kiwi->state->upconverter_khz;
  if (changed) {
    for (int i = 0; i < MAX_STATIONS; i++)
      if (kiwi->state->stations[i].active) {
        flush_station_log(kiwi->state, &kiwi->state->stations[i]);
        kiwi->state->stations[i].active = 0;
      }
    memset(kiwi->state->acq_accum, 0, sizeof(kiwi->state->acq_accum));
    kiwi->state->avg_noise_floor = 0.0;
    memset(kiwi->state->local_noise_floor, 0, sizeof(kiwi->state->local_noise_floor));
    kiwi->state->dyn_squelch_offset = 0.0;
    kiwi->state->spot_count = 0;
    kiwi->state->dial_khz = new_dial;
  }
  ma_mutex_unlock(&kiwi->state->state_mutex);

  if (changed)
    wav_rec_set_center_khz(kiwi->state, user_khz);
  pthread_mutex_lock(&kiwi->tx_lock);
  kiwi->last_user_khz = user_khz;
  kiwi->has_user_khz = 1;
  int has_wf = kiwi->wf_fd >= 0;
  int cur_gain_idx = kiwi->gain_idx;
  pthread_mutex_unlock(&kiwi->tx_lock);
  if (changed) {
    atomic_store(&kiwi->flush_req, 1);
    atomic_store(&kiwi->reset_dsp, 1);
    atomic_store(&kiwi->skip_pkts, 2);
    atomic_store(&kiwi->fade_rem, 1920);
  }

  char cmd[128];
  snprintf(cmd, sizeof(cmd), "SET mod=iq low_cut=-5000 high_cut=5000 freq=%.3f",
           rf_khz);
  ws_send_text(kiwi, &kiwi->sock_fd, cmd);
  ws_send_text(kiwi, &kiwi->sock_fd, "SET compression=0");
  if (has_wf) {
    snprintf(cmd, sizeof(cmd), "SET zoom=8 cf=%.3f", rf_khz);
    ws_send_text(kiwi, &kiwi->wf_fd, cmd);
  }
  kiwisdr_in_set_gain_index(kiwi, cur_gain_idx);
}

static void kiwi_send_init(KiwiSdrSession *k, double user_khz) {
  char ar[64], ident[64], call[24] = {0};
  ma_mutex_lock(&k->state->state_mutex);
  snprintf(call, sizeof(call), "%s", k->state->my_call);
  ma_mutex_unlock(&k->state->state_mutex);

  snprintf(ar, sizeof(ar), "SET AR OK in=%d out=44100", (int)llround(k->fs_hz));
  snprintf(ident, sizeof(ident), "SET ident_user=%s",
           call[0] ? call : "CWSkimmer");
  ws_send_text(k, &k->sock_fd, ar);
  ws_send_text(k, &k->sock_fd, "SET squelch=0 max=0");
  ws_send_text(k, &k->sock_fd, "SET genattn=0");
  ws_send_text(k, &k->sock_fd, "SET gen=0 mix=-1");
  ws_send_text(k, &k->sock_fd, ident);
  ws_send_text(k, &k->sock_fd, "SET geo=USA");
  ws_send_text(k, &k->sock_fd, "SET compression=0");
  kiwisdr_in_set_freq_khz(k, user_khz);
  ws_send_text(k, &k->sock_fd, "SET GET_USERS");
  ws_send_text(k, &k->sock_fd, "SET keepalive");
}

static void kiwi_send_wf_init(KiwiSdrSession *k, double user_khz) {
  if (k->wf_fd < 0)
    return;
  char ident[64], zcmd[64], call[24] = {0};
  double up_khz = 0.0;
  ma_mutex_lock(&k->state->state_mutex);
  snprintf(call, sizeof(call), "%s", k->state->my_call);
  up_khz = k->state->upconverter_khz;
  ma_mutex_unlock(&k->state->state_mutex);

  snprintf(ident, sizeof(ident), "SET ident_user=%s",
           call[0] ? call : "CWSkimmer");
  snprintf(zcmd, sizeof(zcmd), "SET zoom=8 cf=%.3f",
           user_khz - sdr_vis_center_khz(k->state) + KIWI_CENTER_OFFSET_KHZ + up_khz);

  ws_send_text(k, &k->wf_fd, "SET send_dB=1");
  ws_send_text(k, &k->wf_fd, ident);
  ws_send_text(k, &k->wf_fd, zcmd);
  ws_send_text(k, &k->wf_fd, "SET maxdb=0 mindb=-100");
  ws_send_text(k, &k->wf_fd, "SET wf_speed=1");
  ws_send_text(k, &k->wf_fd, "SET wf_comp=0");
  ws_send_text(k, &k->wf_fd, "SET keepalive");
}

static void ring_push(KiwiSdrSession *k, float *s, uint32_t n) {
  int rem = atomic_load(&k->fade_rem);
  if (rem > 0) {
    uint32_t applied = 0;
    for (uint32_t i = 0; i < n && rem > 0; i++, rem--, applied++)
      s[i] *= (float)(1920 - rem) / 1920.0f;
    int prev = atomic_fetch_sub(&k->fade_rem, (int)applied);
    if (prev - (int)applied < 0)
      atomic_store(&k->fade_rem, 0);
  }
  unsigned int h = atomic_load_explicit(&k->r_head, memory_order_relaxed),
               t = atomic_load_explicit(&k->r_tail, memory_order_acquire);
  for (uint32_t i = 0; i < n && (h - t) < RING_CAP; i++, h++)
    k->ring[h & RING_MASK] = s[i];
  atomic_store_explicit(&k->r_head, h, memory_order_release);
}

static void push_kiwi_iq(KiwiSdrSession *k, const uint8_t *pkt, size_t len) {
  if ((pkt[3] & 0x10u) && k->pkts_rx == 0)
    fprintf(stderr, "[KIWISDR] Warning: compressed SND packet (flags=0x%02x)\n",
            pkt[3]);
  if (!(pkt[3] & 0x08u) || len <= 20 || ((len - 20) & 3u) != 0)
    return;

  if (atomic_exchange(&k->reset_dsp, 0)) {
    memset(k->i_hist, 0, sizeof(k->i_hist));
    memset(k->q_hist, 0, sizeof(k->q_hist));
    k->hist_head = 0;
    k->resamp_pos = 0.0;
    k->iq_phase = 0.0;
    k->agc_peak = 0.0035;
  }
  if (atomic_load(&k->skip_pkts) > 0) {
    atomic_fetch_sub(&k->skip_pkts, 1);
    return;
  }
  uint64_t t_ns = now_ns();
  uint32_t seq = (uint32_t)pkt[4] | ((uint32_t)pkt[5] << 8) |
                 ((uint32_t)pkt[6] << 16) | ((uint32_t)pkt[7] << 24);
  if (k->has_seq) {
    if (seq != k->last_seq + 1u) {
      k->pkt_drops++;
      atomic_store(&k->fade_rem, 1920);
      fprintf(stderr, "[KIWISDR] Seq drop: %u -> %u\n", k->last_seq, seq);
    }
    double gap_ms = (double)(t_ns - k->last_pkt_ns) * 1e-6;
    if (gap_ms > 550.0) {
      k->pkt_stalls++;
      fprintf(stderr, "[KIWISDR] Stall: %.1f ms\n", gap_ms);
    }
  }
  k->last_seq = seq;
  k->last_pkt_ns = t_ns;
  k->has_seq = 1;
  k->pkts_rx++;
  if (k->pkts_rx == 1)
    kiwi_set_status(k, "Connected: KiwiSDR %s:%s%s", k->host, k->port,
                    k->use_tls ? " (TLS)" : "");
  ma_mutex_lock(&k->state->state_mutex);
  double off_khz =
      k->state->iq_offset_khz - (KIWI_CENTER_OFFSET_KHZ - KIWI_AUDIO_IF_KHZ);
  ma_mutex_unlock(&k->state->state_mutex);
  const uint8_t *pcm = pkt + 20;
  size_t pairs = (len - 20) / 4;
  float iq_up[2048], mono[1024];
  uint32_t out_n = 0;
  double cur_fs = (k->fs_hz > 1000.0) ? k->fs_hz : 12000.0;
  if (fabs(cur_fs - k->poly_fs_hz) > 0.01) {
    double fc = 5200.0 / cur_fs;
    if (fc > 0.45)
      fc = 0.45;
    double tmp[SINC_TAPS];
    for (int ph = 0; ph < 64; ph++) {
      compute_sinc_weights((double)ph / 64.0, fc, tmp, SINC_TAPS);
      for (int m = 0; m < SINC_TAPS; m++)
        k->poly[ph][m] = (float)tmp[m];
    }
    k->poly_fs_hz = cur_fs;
  }
  double step = cur_fs / (double)SAMPLE_RATE;
  for (size_t i = 0; i < pairs; i++) {
    int16_t ir =
        (int16_t)(((uint16_t)pcm[4 * i] << 8) | (uint16_t)pcm[4 * i + 1]);
    int16_t qr =
        (int16_t)(((uint16_t)pcm[4 * i + 2] << 8) | (uint16_t)pcm[4 * i + 3]);
    k->hist_head = (k->hist_head + 1) & (SINC_TAPS - 1);
    k->i_hist[k->hist_head] = (double)ir * (1.0 / 32768.0);
    k->q_hist[k->hist_head] = (double)qr * (1.0 / 32768.0);
    while (k->resamp_pos < 1.0) {
      int ph = (int)(k->resamp_pos * 64.0);
      if (ph < 0)
        ph = 0;
      else if (ph >= 64)
        ph = 63;
      const float *weights = k->poly[ph];
      double i_acc = 0.0, q_acc = 0.0;
      for (int m = 0; m < SINC_TAPS; m++) {
        int idx = (k->hist_head - (SINC_TAPS - 1) + m) & (SINC_TAPS - 1);
        double w = (double)weights[m];
        i_acc += k->i_hist[idx] * w;
        q_acc += k->q_hist[idx] * w;
      }
      iq_up[2 * out_n] = (float)i_acc;
      iq_up[2 * out_n + 1] = (float)q_acc;
      k->resamp_pos += step;
      if (++out_n == 1024) {
        wav_rec_push_f32(k->state, iq_up, out_n, 2);
        mix_iq_to_if(iq_up, mono, out_n, off_khz, &k->iq_phase, &k->agc_peak);
        ring_push(k, mono, out_n);
        out_n = 0;
      }
    }
    k->resamp_pos -= 1.0;
  }
  if (out_n > 0) {
    wav_rec_push_f32(k->state, iq_up, out_n, 2);
    mix_iq_to_if(iq_up, mono, out_n, off_khz, &k->iq_phase, &k->agc_peak);
    ring_push(k, mono, out_n);
  }
}

static void *kiwisdr_playout(void *p) {
  enum { PLAY_CHUNK = 2048 };
  KiwiSdrSession *k = (KiwiSdrSession *)p;
  float blk[PLAY_CHUNK] = {0};
  double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;
  int primed = 0;
  const unsigned int target_fill = (unsigned int)(SAMPLE_RATE * 55 / 100);
  const unsigned int resume_fill = (unsigned int)(SAMPLE_RATE * 20 / 100);
  uint64_t next_ns = now_ns();
  double base_dt_ns = (double)PLAY_CHUNK * 1e9 / SAMPLE_RATE;
  while (!atomic_load(&k->stop_flag)) {
    unsigned int h = atomic_load_explicit(&k->r_head, memory_order_acquire),
                 t = atomic_load_explicit(&k->r_tail, memory_order_relaxed);
    if (atomic_exchange(&k->flush_req, 0)) {
      atomic_store_explicit(&k->r_tail, h, memory_order_release);
      primed = 0;
      continue;
    }
    unsigned int avail = h - t;
    if (!primed) {
      if (avail < target_fill) {
        usleep(3000);
        next_ns = now_ns();
        continue;
      }
      primed = 1;
      next_ns = now_ns();
    }
    if (avail < PLAY_CHUNK) {
      k->underruns++;
      atomic_store(&k->fade_rem, 1920);
      while (!atomic_load(&k->stop_flag) && !atomic_load(&k->flush_req)) {
        unsigned int h2 = atomic_load_explicit(&k->r_head, memory_order_acquire);
        unsigned int t2 = atomic_load_explicit(&k->r_tail, memory_order_relaxed);
        if ((h2 - t2) >= resume_fill)
          break;
        usleep(3000);
      }
      next_ns = now_ns();
      continue;
    }
    for (uint32_t i = 0; i < PLAY_CHUNK; i++)
      blk[i] = k->ring[(t + i) & RING_MASK];
    atomic_store_explicit(&k->r_tail, t + PLAY_CHUNK, memory_order_release);
    audio_process_chunk(k->state, blk, PLAY_CHUNK, step_ms);
    double err = ((double)avail - (double)target_fill) / (double)target_fill;
    if (err > 1.0)
      err = 1.0;
    else if (err < -1.0)
      err = -1.0;
    next_ns += (uint64_t)(base_dt_ns * (1.0 - 0.025 * err));
    uint64_t cur = now_ns();
    if (next_ns > cur)
      usleep((useconds_t)((next_ns - cur) / 1000ull));
    else if (cur - next_ns > 50000000ull)
      next_ns = cur;
  }
  return NULL;
}

static int connect_with_timeout(int fd, const struct sockaddr *addr,
                                socklen_t alen, atomic_int *stop_flag) {
  int flags = fcntl(fd, F_GETFL, 0);
  fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  int rc = connect(fd, addr, alen);
  if (rc < 0 && errno == EINPROGRESS) {
    for (int ms = 0; ms < 8000 && !atomic_load(stop_flag); ms += 100) {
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
static void *kiwi_ssl_wrap(KiwiSdrSession *k, int fd) {
  if (!k->use_tls)
    return NULL;
#ifdef HAVE_OPENSSL
  if (!k->ssl_ctx) {
    k->ssl_ctx = SSL_CTX_new(TLS_client_method());
    if (k->ssl_ctx) {
      static const unsigned char alpn[] = {8, 'h', 't', 't', 'p', '/', '1', '.', '1'};
      SSL_CTX_set_default_verify_paths(k->ssl_ctx);
      SSL_CTX_set_verify(k->ssl_ctx, SSL_VERIFY_PEER, NULL);
      SSL_CTX_set_alpn_protos(k->ssl_ctx, alpn, sizeof(alpn));
    }
  }
  if (!k->ssl_ctx)
    return NULL;
  SSL *ssl = SSL_new(k->ssl_ctx);
  if (!ssl)
    return NULL;
  SSL_set_fd(ssl, fd);
  SSL_set_tlsext_host_name(ssl, k->host);
  SSL_set1_host(ssl, k->host);
  if (SSL_connect(ssl) != 1) {
    SSL_free(ssl);
    return NULL;
  }
  return ssl;
#else
  (void)fd;
  return NULL;
#endif
}

static void kiwi_ssl_free(void *ssl_ptr) {
#ifdef HAVE_OPENSSL
  if (ssl_ptr) {
    SSL_shutdown((SSL *)ssl_ptr);
    SSL_free((SSL *)ssl_ptr);
  }
#else
  (void)ssl_ptr;
#endif
}

static int open_kiwi_ws(KiwiSdrSession *k, const char *prefix, long long ts,
                        const char *ep, void **out_ssl) {
  if (out_ssl)
    *out_ssl = NULL;
  if (atomic_load(&k->stop_flag))
    return -1;
#ifndef HAVE_OPENSSL
  if (k->use_tls)
    return -1;
#endif
  struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM},
                  *res = NULL;
  if (getaddrinfo(k->host, k->port, &hints, &res) != 0)
    return -1;
  int fd = -1, one = 1, rcvbuf = 262144;
  for (struct addrinfo *rp = res; rp && !atomic_load(&k->stop_flag);
       rp = rp->ai_next) {
    fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd >= 0 && connect_with_timeout(fd, rp->ai_addr, rp->ai_addrlen,
                                        &k->stop_flag) == 0) {
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
      setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
      setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
#ifdef SO_NOSIGPIPE
      setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
      struct timeval rto = {.tv_sec = 6, .tv_usec = 0};
      setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rto, sizeof(rto));
      setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &rto, sizeof(rto));
      break;
    }
    if (fd >= 0) {
      close(fd);
      fd = -1;
    }
  }
  freeaddrinfo(res);
  if (fd < 0)
    return -1;
  void *ssl = k->use_tls ? kiwi_ssl_wrap(k, fd) : NULL;
  if (k->use_tls && !ssl) {
    close(fd);
    return -1;
  }
  char ws_key[28], host_hdr[160];
  make_ws_key(ws_key);
  if ((k->use_tls && strcmp(k->port, "443") == 0) ||
      (!k->use_tls && strcmp(k->port, "80") == 0))
    snprintf(host_hdr, sizeof(host_hdr), "%s", k->host);
  else
    snprintf(host_hdr, sizeof(host_hdr), "%s:%s", k->host, k->port);
  char req[768], resp[1024] = {0};
  snprintf(req, sizeof(req),
           "GET %s/%lld/%s HTTP/1.1\r\n"
           "Host: %s\r\n"
           "User-Agent: Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
           "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36\r\n"
           "Origin: %s://%s\r\n"
           "Upgrade: websocket\r\n"
           "Connection: Upgrade\r\n"
           "Sec-WebSocket-Key: %s\r\n"
           "Sec-WebSocket-Version: 13\r\n\r\n",
           prefix, ts, ep, host_hdr, k->use_tls ? "https" : "http", host_hdr,
           ws_key);
  if (raw_send_all(NULL, fd, ssl, req, strlen(req)) < 0) {
    kiwi_ssl_free(ssl);
    close(fd);
    return -1;
  }
  size_t rlen = 0;
  while (rlen + 1 < sizeof(resp)) {
    ssize_t r = raw_recv_some(NULL, fd, ssl, resp + rlen, 1);
    if (r < 0 && !ssl && errno == EINTR)
      continue;
    if (r <= 0) {
      kiwi_ssl_free(ssl);
      close(fd);
      return -1;
    }
    rlen += (size_t)r;
    resp[rlen] = '\0';
    if (rlen >= 4 && memcmp(resp + rlen - 4, "\r\n\r\n", 4) == 0)
      break;
  }
  if (!strstr(resp, " 101 ")) {
    kiwi_ssl_free(ssl);
    close(fd);
    return -1;
  }
  if (out_ssl)
    *out_ssl = ssl;
  return fd;
}

static void close_kiwi_sockets_only(KiwiSdrSession *k) {
  pthread_mutex_lock(&k->tx_lock);
  int sfd = k->sock_fd;
  int wfd = k->wf_fd;
  k->sock_fd = -1;
  k->wf_fd = -1;
  pthread_mutex_unlock(&k->tx_lock);
  if (sfd >= 0) {
    shutdown(sfd, SHUT_RDWR);
    close(sfd);
  }
  if (wfd >= 0) {
    shutdown(wfd, SHUT_RDWR);
    close(wfd);
  }
}

static void free_kiwi_ssl_only(KiwiSdrSession *k) {
  pthread_mutex_lock(&k->tx_lock);
  void *sssl = k->sock_ssl;
  void *wssl = k->wf_ssl;
  k->sock_ssl = NULL;
  k->wf_ssl = NULL;
  pthread_mutex_unlock(&k->tx_lock);
  if (sssl)
    kiwi_ssl_free(sssl);
  if (wssl)
    kiwi_ssl_free(wssl);
}

static void close_kiwi_fd(KiwiSdrSession *k) {
  close_kiwi_sockets_only(k);
  free_kiwi_ssl_only(k);
}

/* Returns 1 if server allows external API (or status unreachable),
 * 0 if offline=yes (can retry),
 * -1 if ext_api=0 (permanent refusal, do not retry). */
static int kiwi_check_ext_api(KiwiSdrSession *k) {
  struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM},
                  *res = NULL;
  if (getaddrinfo(k->host, k->port, &hints, &res) != 0)
    return 1;
  int fd = -1;
  for (struct addrinfo *rp = res; rp && !atomic_load(&k->stop_flag);
       rp = rp->ai_next) {
    fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd >= 0 && connect_with_timeout(fd, rp->ai_addr, rp->ai_addrlen,
                                        &k->stop_flag) == 0) {
      struct timeval rto = {.tv_sec = 4, .tv_usec = 0};
      setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rto, sizeof(rto));
      setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &rto, sizeof(rto));
      break;
    }
    if (fd >= 0) {
      close(fd);
      fd = -1;
    }
  }
  freeaddrinfo(res);
  if (fd < 0)
    return 1;
  void *ssl = k->use_tls ? kiwi_ssl_wrap(k, fd) : NULL;
  if (k->use_tls && !ssl) {
    close(fd);
    return 1;
  }
  char req[256], buf[4096], host_hdr[160];
  if ((k->use_tls && strcmp(k->port, "443") == 0) ||
      (!k->use_tls && strcmp(k->port, "80") == 0))
    snprintf(host_hdr, sizeof(host_hdr), "%s", k->host);
  else
    snprintf(host_hdr, sizeof(host_hdr), "%s:%s", k->host, k->port);
  snprintf(req, sizeof(req),
           "GET /status HTTP/1.0\r\nHost: %s\r\nConnection: close\r\n\r\n",
           host_hdr);
  if (raw_send_all(NULL, fd, ssl, req, strlen(req)) < 0) {
    kiwi_ssl_free(ssl);
    close(fd);
    return 1;
  }
  size_t got = 0;
  while (got + 1 < sizeof(buf)) {
    ssize_t n = raw_recv_some(NULL, fd, ssl, buf + got, sizeof(buf) - 1 - got);
    if (n <= 0)
      break;
    got += (size_t)n;
  }
  kiwi_ssl_free(ssl);
  close(fd);
  buf[got] = '\0';
  char *body = strstr(buf, "\r\n\r\n");
  if (!body)
    return 1;
  body += 4;
  char *ea = strstr(body, "ext_api=");
  if (ea && atoi(ea + 8) <= 0) {
    fprintf(stderr,
            "[KIWISDR] %s:%s has ext_api=0 (non-Kiwi apps disabled by owner)\n",
            k->host, k->port);
    kiwi_set_status(k, "Refused: %s:%s sets ext_api=0 (pick another)", k->host,
                    k->port);
    ui_kiwisdr_mark_refused(k->host, k->port);
    return -1;
  }
  if (strstr(body, "offline=yes")) {
    kiwi_set_status(k, "Offline: KiwiSDR %s:%s (retrying...)", k->host,
                    k->port);
    return 0;
  }
  return 1;
}

static int kiwi_connect(KiwiSdrSession *k) {
#ifndef HAVE_OPENSSL
  if (k->use_tls) {
    kiwi_set_status(k, "Unsupported: %s requires HTTPS/WSS (build with OpenSSL)",
                    k->host);
    ui_kiwisdr_mark_refused(k->host, k->port);
    return -2;
  }
#endif
  int api_rc = kiwi_check_ext_api(k);
  if (api_rc < 0)
    return -2;
  if (api_rc == 0)
    return -1;
  struct timeval tv;
  gettimeofday(&tv, NULL);
  long long ts = (long long)tv.tv_sec * 1000LL + tv.tv_usec / 1000LL;
  const char *pfx = k->ws_pfx ? k->ws_pfx : "/kiwi";
  char auth[96];
  void *sssl = NULL, *wssl = NULL;
  int fd = open_kiwi_ws(k, pfx, ts, "SND", &sssl);
  if (fd < 0 && !k->ws_pfx && !atomic_load(&k->stop_flag)) {
    pfx = "";
    fd = open_kiwi_ws(k, pfx, ts, "SND", &sssl);
  }
  if (fd < 0) {
    if (!atomic_load(&k->stop_flag))
      kiwi_set_status(k, "Timeout: KiwiSDR %s:%s unreachable (retrying...)",
                      k->host, k->port);
    return -1;
  }
  int wfd = open_kiwi_ws(k, pfx, ts, "W/F", &wssl);
  pthread_mutex_lock(&k->tx_lock);
  if (atomic_load(&k->stop_flag)) {
    pthread_mutex_unlock(&k->tx_lock);
    kiwi_ssl_free(sssl);
    kiwi_ssl_free(wssl);
    close(fd);
    if (wfd >= 0)
      close(wfd);
    return -1;
  }
  k->ws_pfx = pfx;
  k->sock_fd = fd;
  k->wf_fd = wfd;
  k->sock_ssl = sssl;
  k->wf_ssl = wssl;
  k->has_seq = 0;
  atomic_store(&k->skip_pkts, 3);
  atomic_store(&k->reset_dsp, 1);
  atomic_store(&k->fade_rem, 1920);
  memset(k->i_hist, 0, sizeof(k->i_hist));
  memset(k->q_hist, 0, sizeof(k->q_hist));
  k->hist_head = 0;
  pthread_mutex_unlock(&k->tx_lock);
  snprintf(auth, sizeof(auth), "SET auth t=kiwi p=%s ipl=",
           k->state->kiwisdr_pwd[0] ? k->state->kiwisdr_pwd : "#");
  ws_send_text(k, &k->sock_fd, auth);
  ws_send_text(k, &k->sock_fd, "SET browser=Mozilla/5.0");
  if (wfd >= 0) {
    ws_send_text(k, &k->wf_fd, auth);
    ws_send_text(k, &k->wf_fd, "SET browser=Mozilla/5.0");
  }
  return 0;
}

static void *kiwisdr_worker(void *p) {
  KiwiSdrSession *k = (KiwiSdrSession *)p;
  static _Thread_local uint8_t msg[65536];
  size_t len = 0;
  uint64_t conn_ns = now_ns();
  uint64_t last_ka = conn_ns;
  int busy_slots = 0;
  int init_sent = 0;
  int wf_init_sent = 0;

  int conn_rc = -1;
  while (!atomic_load(&k->stop_flag)) {
    conn_rc = kiwi_connect(k);
    if (conn_rc == 0 || conn_rc == -2)
      break;
    fprintf(stderr, "[KIWISDR] Initial connect retry in 3s (%s:%s)...\n",
            k->host, k->port);
    for (int s = 0; s < 30 && !atomic_load(&k->stop_flag); s++)
      usleep(100000);
  }
  if (conn_rc != 0 || atomic_load(&k->stop_flag)) {
    if (!atomic_load(&k->stop_flag))
      fprintf(stderr, "[KIWISDR] Connect refused (%s:%s)\n", k->host, k->port);
    atomic_store(&k->stop_flag, 1);
    return NULL;
  }

  conn_ns = now_ns();
  last_ka = conn_ns;
  while (!atomic_load(&k->stop_flag)) {
    pthread_mutex_lock(&k->tx_lock);
    int sfd = k->sock_fd;
    int wfd = k->wf_fd;
    void *sssl = k->sock_ssl;
    void *wssl = k->wf_ssl;
    pthread_mutex_unlock(&k->tx_lock);
    if (sfd < 0)
      break;
    struct pollfd pfds[2] = {{.fd = sfd, .events = POLLIN},
                             {.fd = wfd, .events = POLLIN}};
    nfds_t nfds = (wfd >= 0) ? 2 : 1;
    if (poll(pfds, nfds, 200) < 0)
      break;
    if (wfd >= 0 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
      size_t wlen = 0;
      int wop = ws_recv_frame(&k->ssl_lock, wfd, wssl, msg, sizeof(msg) - 1, &wlen);
      if (wop < 0 || wop == 8) {
        pthread_mutex_lock(&k->tx_lock);
        if (k->wf_fd == wfd) {
          k->wf_fd = -1;
          k->wf_ssl = NULL;
        }
        pthread_mutex_unlock(&k->tx_lock);
        kiwi_ssl_free(wssl);
        shutdown(wfd, SHUT_RDWR);
        close(wfd);
        wfd = -1;
      } else if (wop == 9) {
        ws_send_fd(k, &k->wf_fd, 0x0A, msg, wlen);
      } else if (!wf_init_sent && wlen > 0) {
        wf_init_sent = 1;
        kiwi_send_wf_init(k, get_user_khz_locked(k));
      }
    }
    if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
      int op = ws_recv_frame(&k->ssl_lock, sfd, sssl, msg, sizeof(msg) - 1, &len);
      if (op < 0 || op == 8) {
        if (atomic_load(&k->stop_flag))
          break;
        double up_s = (double)(now_ns() - conn_ns) * 1e-9;
        if (op == 8) {
          unsigned code = (len >= 2) ? (((unsigned)msg[0] << 8) | msg[1]) : 0u;
          msg[len] = '\0';
          fprintf(stderr,
                  "[KIWISDR] Close len=%zu code=%u pkts=%u up=%.2fs "
                  "reason='%s'\n",
                  len, code, k->pkts_rx, up_s,
                  (len > 2) ? (char *)msg + 2 : "");
        }
        if (op == 8 && len == 0 && busy_slots == 0 && up_s < 15.0) {
          fprintf(stderr,
                  "[KIWISDR] Refused by server (non-Kiwi app limit or policy); "
                  "not reconnecting\n");
          kiwi_set_status(
              k, "Disconnected: %s:%s refused non-Kiwi client (pick another)",
              k->host, k->port);
          ui_kiwisdr_mark_refused(k->host, k->port);
          close_kiwi_fd(k);
          break;
        }
        unsigned int wait_s = (busy_slots > 0) ? 10u : 1u;
        if (busy_slots > 0)
          kiwi_set_status(k, "Failed: KiwiSDR %s:%s full (%d busy, retry %us)",
                          k->host, k->port, busy_slots, wait_s);
        else
          kiwi_set_status(k, "Failed: KiwiSDR %s:%s (retrying in %us)", k->host,
                          k->port, wait_s);
        busy_slots = 0;
        init_sent = 0;
        wf_init_sent = 0;
        close_kiwi_fd(k);
        int reconnected = 0;
        unsigned int backoff_s = wait_s;
        while (!atomic_load(&k->stop_flag)) {
          fprintf(stderr, "[KIWISDR] Reconnecting in %us (%s:%s)...\n",
                  backoff_s, k->host, k->port);
          for (unsigned int s = 0;
               s < backoff_s * 10u && !atomic_load(&k->stop_flag); s++)
            usleep(100000);
          if (atomic_load(&k->stop_flag))
            break;
          int rc = kiwi_connect(k);
          if (rc == 0) {
            reconnected = 1;
            break;
          }
          if (rc == -2)
            break;
          if (backoff_s < 15u)
            backoff_s = (backoff_s * 2u > 15u) ? 15u : (backoff_s * 2u);
        }
        if (reconnected) {
          conn_ns = now_ns();
          last_ka = conn_ns;
          continue;
        }
        break;
      }
      if (op == 9) {
        ws_send_fd(k, &k->sock_fd, 0x0A, msg, len);
        continue;
      }
      if (op == 2 && len > 20 && memcmp(msg, "SND", 3) == 0)
        push_kiwi_iq(k, msg, len);
      else if ((op == 1 || op == 2) && len > 0) {
        msg[len] = '\0';
        char *txt =
                 (memcmp(msg, "MSG ", 4) == 0) ? (char *)msg + 4 : (char *)msg,
             *sr = strstr(txt, "sample_rate=");
        char *tb = strstr(txt, "too_busy=");
        if (tb) {
          busy_slots = atoi(tb + 9);
          if (busy_slots > 0)
            fprintf(stderr, "[KIWISDR] Server full (%d channels busy)\n",
                    busy_slots);
        }
        if (strstr(txt, "badp=") && !strstr(txt, "badp=0")) {
          fprintf(stderr, "[KIWISDR] Auth rejected: %.80s\n", txt);
          kiwi_set_status(k, "Failed: KiwiSDR %s:%s bad password", k->host,
                          k->port);
        }
        if (sr) {
          double r = atof(sr + 12);
          if (r > 1000.0)
            k->fs_hz = r;
        }
        if (!init_sent && strstr(txt, "audio_init=")) {
          init_sent = 1;
          kiwi_send_init(k, get_user_khz_locked(k));
        }
      }
    }
    uint64_t now = now_ns();
    if (now - last_ka >= 5000000000ull) {
      ws_send_text(k, &k->sock_fd, "SET keepalive");
      if (wfd >= 0)
        ws_send_text(k, &k->wf_fd, "SET keepalive");
      last_ka = now;
    }
  }
  atomic_store(&k->stop_flag, 1);
  return NULL;
}

KiwiSdrSession *kiwisdr_in_start(DecoderState *state) {
  if (!state || !state->kiwisdr_host[0])
    return NULL;
  KiwiSdrSession *k = calloc(1, sizeof(KiwiSdrSession));
  if (!k)
    return NULL;
  pthread_mutex_init(&k->tx_lock, NULL);
  pthread_mutex_init(&k->ssl_lock, NULL);
  atomic_init(&k->stop_flag, 0);
  atomic_init(&k->flush_req, 0);
  atomic_init(&k->skip_pkts, 0);
  atomic_init(&k->fade_rem, 0);
  atomic_init(&k->reset_dsp, 0);
  const char *raw = state->kiwisdr_host;
  int want_tls = 0;
  if (strncmp(raw, "https://", 8) == 0) {
    raw += 8;
    want_tls = 1;
  } else if (strncmp(raw, "wss://", 6) == 0) {
    raw += 6;
    want_tls = 1;
  } else if (strncmp(raw, "http://", 7) == 0) {
    raw += 7;
  } else if (strncmp(raw, "ws://", 5) == 0) {
    raw += 5;
  }
  snprintf(k->host, sizeof(k->host), "%s", raw);
  snprintf(k->port, sizeof(k->port), want_tls ? "443" : "8073");
  char *slash = strchr(k->host, '/');
  if (slash)
    *slash = '\0';
  char *colon = strrchr(k->host, ':');
  char *first_colon = strchr(k->host, ':');
  if (colon && (colon == first_colon || k->host[0] == '[') && !strchr(colon, ']')) {
    *colon = '\0';
    snprintf(k->port, sizeof(k->port), "%s", colon + 1);
  }
  size_t hlen = strlen(k->host);
  if (hlen >= 2 && k->host[0] == '[' && k->host[hlen - 1] == ']') {
    memmove(k->host, k->host + 1, hlen - 2);
    k->host[hlen - 2] = '\0';
  }
  if (strcmp(k->port, "443") == 0)
    want_tls = 1;
  k->use_tls = want_tls;
  k->state = state;
  k->sock_fd = -1;
  k->wf_fd = -1;
  k->fs_hz = 12000.0;
  k->agc_peak = 0.05;
  k->gain_idx = 3;
  int max_kiwi_bins = (int)llround(10000.0 / BIN_HZ);
  ma_mutex_lock(&state->state_mutex);
  state->iq_offset_khz = 0.0;
  if (state->active_bins > max_kiwi_bins || state->active_bins <= 0)
    state->active_bins = max_kiwi_bins;
  snprintf(state->source_name, sizeof(state->source_name),
           "KiwiSDR %.100s:%.15s", k->host, k->port);
  ma_mutex_unlock(&state->state_mutex);
  kiwi_set_status(k, "Connecting to KiwiSDR %s:%s...", k->host, k->port);
  if (pthread_create(&k->tx_thread, NULL, kiwisdr_playout, k) != 0) {
    kiwisdr_in_stop(k);
    return NULL;
  }
  k->tx_running = 1;
  if (pthread_create(&k->rx_thread, NULL, kiwisdr_worker, k) != 0) {
    kiwisdr_in_stop(k);
    return NULL;
  }
  k->rx_running = 1;
  return k;
}

void kiwisdr_in_stop(KiwiSdrSession *k) {
  if (!k)
    return;
  int was_running = k->rx_running || k->tx_running;
  atomic_store(&k->stop_flag, 1);
  close_kiwi_sockets_only(k);
  if (k->rx_running) {
    pthread_join(k->rx_thread, NULL);
    k->rx_running = 0;
  }
  free_kiwi_ssl_only(k);
  if (k->tx_running) {
    pthread_join(k->tx_thread, NULL);
    k->tx_running = 0;
  }
  pthread_mutex_destroy(&k->ssl_lock);
  pthread_mutex_destroy(&k->tx_lock);
  if (was_running) {
    unsigned long nb = 0;
    if (k->state) {
      ma_mutex_lock(&k->state->state_mutex);
      nb = k->state->nb_blanked_frames;
      ma_mutex_unlock(&k->state->state_mutex);
    }
    fprintf(stderr,
            "[KIWISDR] Session summary: pkts=%u, drops=%u, stalls=%u, "
            "underruns=%u, nb_blanked=%lu\n",
            k->pkts_rx, k->pkt_drops, k->pkt_stalls, k->underruns, nb);
  }
#ifdef HAVE_OPENSSL
  if (k->ssl_ctx) {
    SSL_CTX_free(k->ssl_ctx);
    k->ssl_ctx = NULL;
  }
#endif
  free(k);
}
int run_kiwisdr_quiet(DecoderState *state,
                      volatile sig_atomic_t *keep_running) {
  KiwiSdrSession *k = kiwisdr_in_start(state);
  if (!k)
    return 0;
  while (*keep_running && !atomic_load(&k->stop_flag))
    usleep(65000);
  kiwisdr_in_stop(k);
  return 1;
}
