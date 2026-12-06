#define _DEFAULT_SOURCE
#include "kiwisdr_in.h"
#include "audio_internal.h"
#include "morse.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <math.h>
#include <time.h>
#include <sys/socket.h>
#include <netdb.h>

#define RING_CAP 131072u
#define RING_MASK (RING_CAP - 1u)

struct KiwiSdrSession {
    DecoderState *state;
    char host[128], port[16];
    int sock_fd, wf_fd, rx_running, tx_running, has_seq;
    volatile int stop_flag;
    pthread_t rx_thread, tx_thread;
    double fs_hz, resamp_pos, i0, i1, i2, i3, q0, q1, q2, q3, iq_phase, agc_peak;
    float ring[RING_CAP];
    atomic_uint r_head, r_tail;
    uint32_t last_seq, pkt_drops, pkt_stalls, underruns, pkts_rx;
    uint64_t last_pkt_ns;
};

static uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }

static int ws_send_text(int fd, const char *txt) {
    if (fd < 0) return -1;
    size_t len = strlen(txt), hlen = (len >= 126) ? 8 : 6;
    uint8_t hdr[8] = { 0x81, (uint8_t)(0x80 | (len < 126 ? len : 126)), 0, 0, 0, 0, 0, 0 };
    if (len >= 126) { hdr[2] = (uint8_t)(len >> 8); hdr[3] = (uint8_t)len; }
    uint8_t mask[4] = { 0x12, 0x34, 0x56, 0x78 }, frame[512];
    if (hlen + len > sizeof(frame)) return -1;
    memcpy(hdr + hlen - 4, mask, 4); memcpy(frame, hdr, hlen);
    for (size_t i = 0; i < len; i++) frame[hlen + i] = (uint8_t)txt[i] ^ mask[i & 3];
    size_t tot = hlen + len, sent = 0;
    while (sent < tot) { ssize_t n = send(fd, frame + sent, tot - sent, MSG_NOSIGNAL); if (n <= 0) return -1; sent += (size_t)n; }
    return 0;
}

static int recv_exact(int fd, void *buf, size_t n) {
    size_t got = 0;
    while (got < n) { ssize_t r = recv(fd, (uint8_t *)buf + got, n - got, 0); if (r <= 0) return -1; got += (size_t)r; }
    return 0;
}

static int ws_recv_frame(int fd, uint8_t *out, size_t max_sz, size_t *out_len) {
    uint8_t h[2], tmp[1024];
    if (recv_exact(fd, h, 2) < 0) return -1;
    uint64_t plen = h[1] & 0x7Fu;
    if (plen == 126) { uint8_t b[2]; if (recv_exact(fd, b, 2) < 0) return -1; plen = ((uint64_t)b[0] << 8) | b[1]; }
    else if (plen == 127) { uint8_t b[8]; if (recv_exact(fd, b, 8) < 0) return -1; plen = 0; for (int i = 0; i < 8; i++) plen = (plen << 8) | b[i]; }
    if (h[1] & 0x80u) { uint8_t m[4]; if (recv_exact(fd, m, 4) < 0) return -1; }
    uint64_t keep = (plen > max_sz) ? max_sz : plen, skip = plen - keep;
    if (keep > 0 && recv_exact(fd, out, (size_t)keep) < 0) return -1;
    while (skip > 0) { size_t c = (skip > sizeof(tmp)) ? sizeof(tmp) : (size_t)skip; if (recv_exact(fd, tmp, c) < 0) return -1; skip -= c; }
    *out_len = (size_t)keep; return h[0] & 0x0Fu;
}

int kiwisdr_in_get_gain_count(KiwiSdrSession *kiwi) { (void)kiwi; return 11; }
const char *kiwisdr_in_get_gain_label(KiwiSdrSession *kiwi, int index, char *buf, size_t sz, int *is_selected) {
    if (is_selected) *is_selected = 0;
    int sel = (!kiwi || kiwi->state->rtlsdr_gain_tenths < 0) ? 7 : ((kiwi->state->rtlsdr_gain_tenths / 10 - 50) / 5);
    if (sel < 0) sel = 0; else if (sel > 10) sel = 10;
    if (is_selected && index == sel) *is_selected = 1;
    snprintf(buf, sz, "%d dB", 50 + index * 5); return buf;
}

void kiwisdr_in_set_gain_index(KiwiSdrSession *kiwi, int index) {
    if (!kiwi || kiwi->sock_fd < 0 || !kiwi->state) return;
    if (index < 0) index = 0; else if (index > 10) index = 10;
    int db = 50 + index * 5; kiwi->state->rtlsdr_gain_tenths = db * 10;
    char cmd[96]; snprintf(cmd, sizeof(cmd), "SET agc=0 hang=0 thresh=-100 slope=6 decay=1000 manGain=%d", db);
    ws_send_text(kiwi->sock_fd, cmd);
}

static void reapply_gain(KiwiSdrSession *k) {
    int idx = (k->state->rtlsdr_gain_tenths >= 0) ? ((k->state->rtlsdr_gain_tenths / 10 - 50) / 5) : 7;
    kiwisdr_in_set_gain_index(k, idx);
}

void kiwisdr_in_set_freq_khz(KiwiSdrSession *kiwi, double user_khz) {
    if (!kiwi || kiwi->sock_fd < 0 || !kiwi->state) return;
    if (user_khz < 10.0) user_khz = 10.0;
    ma_mutex_lock(&kiwi->state->state_mutex);
    for (int i = 0; i < MAX_STATIONS; i++) if (kiwi->state->stations[i].active) { flush_station_log(kiwi->state, &kiwi->state->stations[i]); kiwi->state->stations[i].active = 0; }
    memset(kiwi->state->acq_accum, 0, sizeof(kiwi->state->acq_accum));
    kiwi->state->spot_count = 0; kiwi->state->dial_khz = user_khz + kiwi->state->iq_offset_khz;
    double rf_khz = user_khz + 5.0 + kiwi->state->upconverter_khz;
    ma_mutex_unlock(&kiwi->state->state_mutex);
    char cmd[128]; snprintf(cmd, sizeof(cmd), "SET mod=iq low_cut=-5000 high_cut=5000 freq=%.3f", rf_khz);
    ws_send_text(kiwi->sock_fd, cmd); reapply_gain(kiwi);
}

static void ring_push(KiwiSdrSession *k, const float *s, uint32_t n) {
    unsigned int h = atomic_load_explicit(&k->r_head, memory_order_relaxed), t = atomic_load_explicit(&k->r_tail, memory_order_acquire);
    for (uint32_t i = 0; i < n && (h - t) < RING_CAP; i++, h++) k->ring[h & RING_MASK] = s[i];
    atomic_store_explicit(&k->r_head, h, memory_order_release);
}

static inline double catmull(double p0, double p1, double p2, double p3, double a) {
    return 0.5 * ((2.0 * p1) + (-p0 + p2) * a + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * a * a + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * a * a * a);
}

static void push_kiwi_iq(KiwiSdrSession *k, const uint8_t *pkt, size_t len) {
    uint64_t t_ns = now_ns();
    uint32_t seq = (uint32_t)pkt[4] | ((uint32_t)pkt[5] << 8) | ((uint32_t)pkt[6] << 16) | ((uint32_t)pkt[7] << 24);
    if (k->has_seq) {
        if (seq != k->last_seq + 1u) { k->pkt_drops++; fprintf(stderr, "[KIWISDR] Seq drop: %u -> %u (drops=%u)\n", k->last_seq, seq, k->pkt_drops); }
        double gap_ms = (double)(t_ns - k->last_pkt_ns) * 1e-6;
        if (gap_ms > 80.0) { k->pkt_stalls++; fprintf(stderr, "[KIWISDR] Jitter stall: %.1f ms (stalls=%u)\n", gap_ms, k->pkt_stalls); }
    }
    k->last_seq = seq; k->last_pkt_ns = t_ns; k->has_seq = 1; k->pkts_rx++;
    const uint8_t *pcm = pkt + 10; size_t pairs = (len - 10) / 4;
    float iq_up[2048], mono[1024]; uint32_t out_n = 0;
    double step = k->fs_hz / (double)SAMPLE_RATE, off_khz = k->state->iq_offset_khz - 3.5;
    for (size_t i = 0; i < pairs; i++) {
        k->i0 = k->i1; k->i1 = k->i2; k->i2 = k->i3; k->q0 = k->q1; k->q1 = k->q2; k->q2 = k->q3;
        k->i3 = (double)(int16_t)((pcm[4 * i] << 8) | pcm[4 * i + 1]) * (1.0 / 32768.0);
        k->q3 = (double)(int16_t)((pcm[4 * i + 2] << 8) | pcm[4 * i + 3]) * (1.0 / 32768.0);
        while (k->resamp_pos < 1.0) {
            iq_up[2 * out_n] = (float)catmull(k->i0, k->i1, k->i2, k->i3, k->resamp_pos);
            iq_up[2 * out_n + 1] = (float)catmull(k->q0, k->q1, k->q2, k->q3, k->resamp_pos);
            k->resamp_pos += step;
            if (++out_n == 1024) { mix_iq_to_if(iq_up, mono, out_n, off_khz, &k->iq_phase, &k->agc_peak); ring_push(k, mono, out_n); out_n = 0; }
        }
        k->resamp_pos -= 1.0;
    }
    if (out_n > 0) { mix_iq_to_if(iq_up, mono, out_n, off_khz, &k->iq_phase, &k->agc_peak); ring_push(k, mono, out_n); }
}

static void *kiwisdr_playout(void *p) {
    KiwiSdrSession *k = (KiwiSdrSession *)p; float blk[HOP_SIZE] = { 0 }; double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;
    int primed = 0; uint64_t next_ns = now_ns();
    while (!k->stop_flag) {
        unsigned int h = atomic_load_explicit(&k->r_head, memory_order_acquire), t = atomic_load_explicit(&k->r_tail, memory_order_relaxed), avail = h - t;
        if (!primed) { if (avail < 38400u) { usleep(10000); next_ns = now_ns(); continue; } primed = 1; }
        if (avail >= HOP_SIZE) { for (uint32_t i = 0; i < HOP_SIZE; i++) blk[i] = k->ring[(t + i) & RING_MASK]; atomic_store_explicit(&k->r_tail, t + HOP_SIZE, memory_order_release); }
        else { memset(blk, 0, sizeof(blk)); k->underruns++; }
        audio_process_chunk(k->state, blk, HOP_SIZE, step_ms);
        next_ns += (avail > 76800u) ? 4600000ull : 5000000ull;
        uint64_t cur = now_ns(); if (next_ns > cur) usleep((useconds_t)((next_ns - cur) / 1000ull)); else if (cur - next_ns > 50000000ull) next_ns = cur;
    }
    return NULL;
}

static int open_kiwi_ws(const char *host, const char *port, const char *prefix, long long ts, const char *ep) {
    struct addrinfo hints = { .ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM }, *res = NULL;
    if (getaddrinfo(host, port, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo *rp = res; rp; rp = rp->ai_next) { fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol); if (fd >= 0 && connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break; if (fd >= 0) { close(fd); fd = -1; } }
    freeaddrinfo(res); if (fd < 0) return -1;
    char req[512], resp[1024] = { 0 };
    snprintf(req, sizeof(req), "GET %s/%lld/%s HTTP/1.1\r\nHost: %s:%s\r\nOrigin: http://%s:%s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n", prefix, ts, ep, host, port, host, port);
    if (send(fd, req, strlen(req), 0) <= 0) { close(fd); return -1; }
    size_t rtot = 0; while (rtot + 1 < sizeof(resp) && !strstr(resp, "\r\n\r\n")) { ssize_t r = recv(fd, resp + rtot, 1, 0); if (r <= 0) { close(fd); return -1; } rtot += (size_t)r; }
    if (!strstr(resp, " 101 ")) { close(fd); return -1; }
    return fd;
}

static int kiwi_connect_pair(KiwiSdrSession *k, double user_khz) {
    long long ts = (long long)time(NULL) * 1000LL; const char *pfx = "/kiwi"; char auth[96];
    int fd = open_kiwi_ws(k->host, k->port, pfx, ts, "SND");
    if (fd < 0) { pfx = ""; fd = open_kiwi_ws(k->host, k->port, pfx, ts, "SND"); }
    if (fd < 0) return -1;
    k->sock_fd = fd; k->has_seq = 0;
    snprintf(auth, sizeof(auth), "SET auth t=kiwi p=%s", k->state->kiwisdr_pwd[0] ? k->state->kiwisdr_pwd : "#");
    ws_send_text(fd, auth); ws_send_text(fd, "SET ident_user=cw-nn"); ws_send_text(fd, "SET geo=36.1,-91.1"); ws_send_text(fd, "SET compression=0"); ws_send_text(fd, "SET squelch=0 max=0"); ws_send_text(fd, "SET keepalive");
    k->wf_fd = open_kiwi_ws(k->host, k->port, pfx, ts, "W/F");
    if (k->wf_fd >= 0) { ws_send_text(k->wf_fd, auth); ws_send_text(k->wf_fd, "SET wf_comp=0"); ws_send_text(k->wf_fd, "SET zoom=0 start=0"); ws_send_text(k->wf_fd, "SET maxdb=0 mindb=-100"); ws_send_text(k->wf_fd, "SET wf_speed=1"); }
    kiwisdr_in_set_freq_khz(k, user_khz); return 0;
}

static void *kiwisdr_worker(void *p) {
  KiwiSdrSession *k = (KiwiSdrSession *)p; uint8_t msg[32768], wfb[4096]; size_t len = 0; time_t last_ka = time(NULL);
  while (!k->stop_flag) {
    int op = ws_recv_frame(k->sock_fd, msg, sizeof(msg) - 1, &len);
    if (op < 0 || op == 8) {
      if (k->stop_flag) break;
      if (k->sock_fd >= 0) { close(k->sock_fd); k->sock_fd = -1; }
      if (k->wf_fd >= 0) { close(k->wf_fd); k->wf_fd = -1; }
      usleep(250000);
      if (!k->stop_flag && kiwi_connect_pair(k, k->state->dial_khz - k->state->iq_offset_khz) == 0) continue;
      break;
    }
    if (op == 9) { uint8_t pong[6] = { 0x8A, 0x80, 1, 2, 3, 4 }; send(k->sock_fd, pong, 6, MSG_NOSIGNAL); continue; }
    if (op == 2 && len > 10 && memcmp(msg, "SND", 3) == 0) push_kiwi_iq(k, msg, len);
    else if ((op == 1 || op == 2) && len > 4 && memcmp(msg, "MSG ", 4) == 0) {
      msg[len] = '\0'; char *txt = (char *)msg + 4, *sr = strstr(txt, "sample_rate=");
      if (strncmp(txt, "load_cfg=", 9) != 0) fprintf(stderr, "[KIWISDR] %s\n", txt);
      if (sr || strstr(txt, "audio_init=") || strstr(txt, "cfg_loaded")) {
	double r = sr ? atof(sr + 12) : k->fs_hz; if (r > 1000.0) k->fs_hz = r;
	char ar[64]; snprintf(ar, sizeof(ar), "SET AR OK in=%d out=44100", (int)llround(k->fs_hz)); ws_send_text(k->sock_fd, ar);
	if (k->wf_fd >= 0) ws_send_text(k->wf_fd, ar);
	kiwisdr_in_set_freq_khz(k, k->state->dial_khz - k->state->iq_offset_khz);
      }
    }
    if (k->wf_fd >= 0) while (recv(k->wf_fd, wfb, sizeof(wfb), MSG_DONTWAIT) > 0) {}
    time_t now = time(NULL); if (now - last_ka >= 1) { ws_send_text(k->sock_fd, "SET keepalive"); if (k->wf_fd >= 0) ws_send_text(k->wf_fd, "SET keepalive"); reapply_gain(k); last_ka = now; }
  }
  k->stop_flag = 1; fprintf(stderr, "[KIWISDR] Worker exited (pkts=%u)\n", k->pkts_rx); return NULL;
}

KiwiSdrSession *kiwisdr_in_start(DecoderState *state) {
  if (!state || !state->kiwisdr_host[0]) return NULL;
  KiwiSdrSession *k = calloc(1, sizeof(KiwiSdrSession)); if (!k) return NULL;
  const char *raw = state->kiwisdr_host; if (strncmp(raw, "http://", 7) == 0) raw += 7; else if (strncmp(raw, "ws://", 5) == 0) raw += 5;
  snprintf(k->host, sizeof(k->host), "%s", raw); snprintf(k->port, sizeof(k->port), "8073");
  char *slash = strchr(k->host, '/'); if (slash) *slash = '\0';
  char *colon = strrchr(k->host, ':'); if (colon && !strchr(colon, ']')) { *colon = '\0'; snprintf(k->port, sizeof(k->port), "%s", colon + 1); }
  k->state = state; k->sock_fd = -1; k->wf_fd = -1; k->fs_hz = 12000.0; k->agc_peak = 1e-4;
  if (kiwi_connect_pair(k, (state->dial_khz > 0.0) ? (state->dial_khz - state->iq_offset_khz + 1.5) : 7020.0) < 0) { fprintf(stderr, "[KIWISDR] Connect/WS failed: %s:%s\n", k->host, k->port); free(k); return NULL; }
  snprintf(state->source_name, sizeof(state->source_name), "KiwiSDR %s:%s", k->host, k->port);
  if (pthread_create(&k->tx_thread, NULL, kiwisdr_playout, k) != 0) { kiwisdr_in_stop(k); return NULL; }
  k->tx_running = 1;
  if (pthread_create(&k->rx_thread, NULL, kiwisdr_worker, k) != 0) { kiwisdr_in_stop(k); return NULL; }
  k->rx_running = 1; return k;
}

void kiwisdr_in_stop(KiwiSdrSession *k) {
  if (!k) return;
  k->stop_flag = 1;
  if (k->sock_fd >= 0) { shutdown(k->sock_fd, SHUT_RDWR); close(k->sock_fd); k->sock_fd = -1; }
  if (k->wf_fd >= 0) { shutdown(k->wf_fd, SHUT_RDWR); close(k->wf_fd); k->wf_fd = -1; }
  if (k->rx_running) { pthread_join(k->rx_thread, NULL); k->rx_running = 0; }
  if (k->tx_running) { pthread_join(k->tx_thread, NULL); k->tx_running = 0; }
  fprintf(stderr, "[KIWISDR] Session summary: pkts=%u, seq_drops=%u, jitter_stalls=%u, underruns=%u\n", k->pkts_rx, k->pkt_drops, k->pkt_stalls, k->underruns);
  free(k);
}

int run_kiwisdr_quiet(DecoderState *state, volatile sig_atomic_t *keep_running) {
  KiwiSdrSession *k = kiwisdr_in_start(state); if (!k) return 0;
  while (*keep_running) usleep(65000);
  kiwisdr_in_stop(k); return 1;
}
