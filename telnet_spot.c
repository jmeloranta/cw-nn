#define _POSIX_C_SOURCE 200809L
#include "telnet_spot.h"
#include "audio_internal.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#ifndef SPOTTER_CALL
#define SPOTTER_CALL "SKIMMER-#"
#endif

#define MAX_TELNET_CLIENTS 16

typedef struct {
  int fd;
  int logged_in;
  time_t connected_at;
  char login_buf[32];
  size_t login_len;
} TelnetClient;

static pthread_mutex_t g_telnet_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_telnet_init = 0;
static int g_srv_fd = -1;
static pthread_t g_poll_thread;
static int g_poll_running = 0;
static atomic_int g_poll_stop = 0;

static void *telnet_poll_worker(void *arg) {
  (void)arg;
  while (!atomic_load(&g_poll_stop)) {
    telnet_spot_poll();
    nanosleep(&(struct timespec){0, 100000000L}, NULL);
  }
  return NULL;
}
static char g_spotter[32] = SPOTTER_CALL;
static TelnetClient g_clients[MAX_TELNET_CLIENTS];

static void set_nonblock(int fd) {
  int fl = fcntl(fd, F_GETFL, 0);
  if (fl >= 0)
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
#ifdef SO_NOSIGPIPE
  int yes = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
}

static void format_spotter(const char *call, char *out, size_t sz) {
  if (call && call[0]) {
    size_t clen = strlen(call);
    if (clen >= 2 && strcmp(call + clen - 2, "-#") == 0)
      snprintf(out, sz, "%s", call);
    else
      snprintf(out, sz, "%s-#", call);
  } else {
    snprintf(out, sz, "%s", SPOTTER_CALL);
  }
}

static void close_client(TelnetClient *c) {
  if (c->fd >= 0)
    close(c->fd);
  memset(c, 0, sizeof(*c));
  c->fd = -1;
}

static void telnet_poll_locked(void) {
  if (g_srv_fd < 0)
    return;
  for (;;) {
    int cfd = accept(g_srv_fd, NULL, NULL);
    if (cfd < 0)
      break;
    set_nonblock(cfd);
    int placed = 0;
    for (int i = 0; i < MAX_TELNET_CLIENTS; i++) {
      if (g_clients[i].fd < 0) {
        memset(&g_clients[i], 0, sizeof(g_clients[i]));
        g_clients[i].fd = cfd;
        g_clients[i].connected_at = time(NULL);
        const char *prompt = "Please enter your call:\r\n";
        (void)send(cfd, prompt, strlen(prompt), MSG_NOSIGNAL);
        placed = 1;
        break;
      }
    }
    if (!placed)
      close(cfd);
  }
  char buf[64];
  time_t now_poll = time(NULL);
  for (int i = 0; i < MAX_TELNET_CLIENTS; i++) {
    TelnetClient *c = &g_clients[i];
    if (c->fd < 0)
      continue;
    if (!c->logged_in && c->connected_at > 0 &&
        (now_poll - c->connected_at) > 30) {
      close_client(c);
      continue;
    }
    ssize_t r = recv(c->fd, buf, sizeof(buf), 0);
    if (r == 0 ||
        (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
      close_client(c);
      continue;
    }
    if (r > 0 && !c->logged_in) {
      for (ssize_t k = 0; k < r; k++) {
        char ch = buf[k];
        if (ch == '\r' || ch == '\n') {
          if (c->login_len > 0) {
            c->login_buf[c->login_len] = '\0';
            c->logged_in = 1;
            char greet[96];
            int glen =
                snprintf(greet, sizeof(greet), "Hello %s\r\n%s de %s >\r\n",
                         c->login_buf, c->login_buf, g_spotter);
            if (glen > 0)
              (void)send(c->fd, greet, (size_t)glen, MSG_NOSIGNAL);
          }
          break;
        }
        if (c->login_len + 1 < sizeof(c->login_buf) && ch >= 0x21 && ch <= 0x7E)
          c->login_buf[c->login_len++] = ch;
      }
    }
  }
}

int telnet_spot_start(int port) {
  telnet_spot_stop();
  if (port <= 0)
    return 0;

  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0)
    return -1;
  int yes = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  set_nonblock(fd);

  struct sockaddr_in addr = {0};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  addr.sin_port = htons((uint16_t)port);
  if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 ||
      listen(fd, 8) < 0) {
    close(fd);
    return -1;
  }

  pthread_mutex_lock(&g_telnet_lock);
  for (int i = 0; i < MAX_TELNET_CLIENTS; i++) {
    memset(&g_clients[i], 0, sizeof(g_clients[i]));
    g_clients[i].fd = -1;
  }
  g_srv_fd = fd;
  atomic_store(&g_poll_stop, 0);
  if (pthread_create(&g_poll_thread, NULL, telnet_poll_worker, NULL) == 0)
    g_poll_running = 1;
  pthread_mutex_unlock(&g_telnet_lock);
  return 0;
}

void telnet_spot_poll(void) {
  pthread_mutex_lock(&g_telnet_lock);
  telnet_poll_locked();
  pthread_mutex_unlock(&g_telnet_lock);
}

void telnet_spot_broadcast(const DecoderState *state, const DxSpot *sp) {
  if (!state || !sp)
    return;

  time_t now = time(NULL);
  struct tm utc_buf;
  gmtime_r(&now, &utc_buf);
  double freq_khz = (state->dial_khz > 0.0)
                        ? (state->dial_khz + sp->freq_hz / 1000.0)
                        : (sp->freq_hz / 1000.0);

  char spotter_base[32], spotter[36];
  format_spotter(state->my_call, spotter_base, sizeof(spotter_base));
  snprintf(spotter, sizeof(spotter), "%s:", spotter_base);

  char line[128];
  int len = snprintf(line, sizeof(line),
                     "DX de %-10s %8.1f  %-12s CW    %2d dB  %2d WPM  "
                     "%-13s %02d%02dZ\r\n",
                     spotter, freq_khz, sp->callsign, sp->snr_db, sp->wpm,
                     sp->mode_tag, utc_buf.tm_hour, utc_buf.tm_min);
  if (len <= 0)
    return;
  if (len >= (int)sizeof(line))
    len = (int)sizeof(line) - 1;

  pthread_mutex_lock(&g_telnet_lock);
  snprintf(g_spotter, sizeof(g_spotter), "%s", spotter_base);
  if (g_srv_fd >= 0) {
    telnet_poll_locked();
    for (int i = 0; i < MAX_TELNET_CLIENTS; i++) {
      TelnetClient *c = &g_clients[i];
      if (c->fd < 0 || !c->logged_in)
        continue;
      size_t sent = 0;
      while (sent < (size_t)len) {
        ssize_t n = send(c->fd, line + sent, (size_t)len - sent, MSG_NOSIGNAL);
        if (n > 0) {
          sent += (size_t)n;
          continue;
        }
        if (n < 0 && errno == EINTR)
          continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
          break;
        close_client(c);
        break;
      }
    }
  }
  pthread_mutex_unlock(&g_telnet_lock);
}

void telnet_spot_stop(void) {
  int join_poll = 0;
  pthread_mutex_lock(&g_telnet_lock);
  if (g_poll_running) {
    atomic_store(&g_poll_stop, 1);
    g_poll_running = 0;
    join_poll = 1;
  }
  if (!g_telnet_init) {
    for (int i = 0; i < MAX_TELNET_CLIENTS; i++) {
      memset(&g_clients[i], 0, sizeof(g_clients[i]));
      g_clients[i].fd = -1;
    }
    g_telnet_init = 1;
  }
  for (int i = 0; i < MAX_TELNET_CLIENTS; i++)
    close_client(&g_clients[i]);
  if (g_srv_fd >= 0) {
    close(g_srv_fd);
    g_srv_fd = -1;
  }
  pthread_mutex_unlock(&g_telnet_lock);
  if (join_poll)
    pthread_join(g_poll_thread, NULL);
}
