#define _POSIX_C_SOURCE 200809L
#include "telnet_spot.h"
#include "audio_internal.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define MAX_TELNET_CLIENTS 16

static pthread_mutex_t g_telnet_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_srv_fd = -1;
static int g_clients[MAX_TELNET_CLIENTS] = {-1, -1, -1, -1, -1, -1, -1, -1,
                                            -1, -1, -1, -1, -1, -1, -1, -1};

static void set_nonblock(int fd) {
  int fl = fcntl(fd, F_GETFL, 0);
  if (fl >= 0)
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
#ifdef SO_NOSIGPIPE
  int yes = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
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
      if (g_clients[i] < 0) {
        g_clients[i] = cfd;
        const char *hello = "login: CW Skimmer DX Cluster Ready\r\n>";
        (void)send(cfd, hello, strlen(hello), MSG_NOSIGNAL);
        placed = 1;
        break;
      }
    }
    if (!placed)
      close(cfd);
  }
  char drain[64];
  for (int i = 0; i < MAX_TELNET_CLIENTS; i++) {
    if (g_clients[i] < 0)
      continue;
    ssize_t r = recv(g_clients[i], drain, sizeof(drain), 0);
    if (r == 0 ||
        (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
      close(g_clients[i]);
      g_clients[i] = -1;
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
  for (int i = 0; i < MAX_TELNET_CLIENTS; i++)
    g_clients[i] = -1;
  g_srv_fd = fd;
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

  char line[128];
  int len = snprintf(line, sizeof(line),
                     "DX de SKIMMER-#:  %8.1f  %-12s CW    %2d dB  %2d WPM  "
                     "%-13s %02d%02dZ\r\n",
                     freq_khz, sp->callsign, sp->snr_db, sp->wpm, sp->mode_tag,
                     utc_buf.tm_hour, utc_buf.tm_min);
  if (len <= 0)
    return;

  pthread_mutex_lock(&g_telnet_lock);
  if (g_srv_fd >= 0) {
    telnet_poll_locked();
    for (int i = 0; i < MAX_TELNET_CLIENTS; i++) {
      if (g_clients[i] < 0)
        continue;
      size_t sent = 0;
      while (sent < (size_t)len) {
        ssize_t n =
            send(g_clients[i], line + sent, (size_t)len - sent, MSG_NOSIGNAL);
        if (n > 0) {
          sent += (size_t)n;
          continue;
        }
        if (n < 0 && errno == EINTR)
          continue;
        close(g_clients[i]);
        g_clients[i] = -1;
        break;
      }
    }
  }
  pthread_mutex_unlock(&g_telnet_lock);
}

void telnet_spot_stop(void) {
  pthread_mutex_lock(&g_telnet_lock);
  for (int i = 0; i < MAX_TELNET_CLIENTS; i++) {
    if (g_clients[i] >= 0) {
      close(g_clients[i]);
      g_clients[i] = -1;
    }
  }
  if (g_srv_fd >= 0) {
    close(g_srv_fd);
    g_srv_fd = -1;
  }
  pthread_mutex_unlock(&g_telnet_lock);
}
