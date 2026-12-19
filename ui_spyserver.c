#define _POSIX_C_SOURCE 200809L

#include "ui_spyserver.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#ifdef HAVE_LIBCURL
#include <curl/curl.h>
#endif

#define SPYSERVER_LIST_URL "https://airspy.com"
#define SPYSERVER_CACHE_REL "/.cache/cwskimmer_spyserver.json"
#define SPYSERVER_CACHE_TTL_SEC 900
#define SPYSERVER_MAX_BODY (8u * 1024u * 1024u)
#define PROBE_WORKERS 8
#define SPYSERVER_PROTO_VER (((2) << 24) | ((0) << 16) | (1700))

typedef struct {
  char *name;
  char *device;
  char *host;
  int port;
  int streaming;
  int online;
  int clients;
  int max_clients;
  long long min_freq_hz;
  long long max_freq_hz;
} SpyEntry;

typedef struct {
  SpyEntry *items;
  size_t count;
  size_t cap;
} SpyList;

#define SPY_TYPE_ROW (spy_row_get_type())
G_DECLARE_FINAL_TYPE(SpyRow, spy_row, SPY, ROW, GObject)

struct _SpyRow {
  GObject parent_instance;
  char *name;
  char *device;
  char *host;
  int port;
  int streaming;
  int online;
  int clients;
  int max_clients;
  long long min_freq_hz;
  long long max_freq_hz;
  int verified;    /* 0 = untested, 1 = reachable, -1 = unreachable */
  int can_control; /* -1 = unknown, 0 = locked, 1 = tunable */
  uint32_t max_rate_hz;
  uint32_t current_iq_hz;
};

G_DEFINE_TYPE(SpyRow, spy_row, G_TYPE_OBJECT)

static void spy_row_finalize(GObject *obj) {
  SpyRow *r = SPY_ROW(obj);
  g_free(r->name);
  g_free(r->device);
  g_free(r->host);
  G_OBJECT_CLASS(spy_row_parent_class)->finalize(obj);
}

static void spy_row_class_init(SpyRowClass *klass) {
  G_OBJECT_CLASS(klass)->finalize = spy_row_finalize;
}

static void spy_row_init(SpyRow *self) { self->can_control = -1; }

typedef struct {
  char host[128];
  int port;
  guint store_idx;
} ProbeTarget;

typedef struct SpyDialog {
  GtkWindow *window;
  GtkWidget *search_entry;
  GtkWidget *avail_only_check;
  GtkWidget *hf_only_check;
  GtkWidget *refresh_btn;
  GtkWidget *auto_btn;
  GtkWidget *connect_btn;
  GtkWidget *status_label;
  GListStore *store;
  GtkFilter *filter;
  GtkSingleSelection *selection;
  SpyServerSelectCb on_select;
  void *user_data;
  int busy;
  int destroyed;
  int auto_pick_pending;
  atomic_int probe_gen;
  atomic_int active_probes;
} SpyDialog;

typedef struct {
  SpyDialog *dlg;
  int gen;
  ProbeTarget *targets;
  size_t count;
  atomic_size_t next_idx;
} ProbeBatch;

typedef struct {
  SpyDialog *dlg;
  int gen;
  guint store_idx;
  char host[128];
  int port;
  int ok;
  int can_control;
  uint32_t max_rate_hz;
  uint32_t min_freq_hz;
  uint32_t current_iq_hz;
} ProbeUpdate;
typedef struct {
  SpyDialog *dlg;
  SpyList list;
  int from_cache;
  int force_net;
  char err[256];
} FetchResult;

#pragma pack(push, 1)
typedef struct {
  uint32_t ProtocolID;
  uint32_t MessageType;
  uint32_t StreamType;
  uint32_t SequenceNumber;
  uint32_t BodySize;
} ProbeMsgHdr;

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
} ProbeDevInfo;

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
} ProbeClientSync;
#pragma pack(pop)

static int probe_spyserver_tcp(const char *host, int port,
                               uint32_t *out_max_rate, uint32_t *out_min_freq,
                               int *out_can_control, uint32_t *out_iq_hz) {
  char port_str[16];
  snprintf(port_str, sizeof(port_str), "%d", port);
  struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM},
                  *res = NULL;
  if (getaddrinfo(host, port_str, &hints, &res) != 0)
    return 0;

  int fd = -1;
  for (struct addrinfo *rp = res; rp; rp = rp->ai_next) {
    fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
    if (fd < 0)
      continue;
    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int rc = connect(fd, rp->ai_addr, rp->ai_addrlen);
    if (rc < 0 && errno == EINPROGRESS) {
      struct pollfd pfd = {.fd = fd, .events = POLLOUT};
      if (poll(&pfd, 1, 1500) > 0) {
        int err = 0;
        socklen_t elen = sizeof(err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0)
          rc = 0;
      }
    }
    fcntl(fd, F_SETFL, flags);
    if (rc == 0)
      break;
    close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  if (fd < 0)
    return 0;

  struct timeval tv = {.tv_sec = 1, .tv_usec = 500000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  uint8_t hello[17];
  uint32_t cmd = 0, bsz = 9, ver = SPYSERVER_PROTO_VER;
  memcpy(hello, &cmd, 4);
  memcpy(hello + 4, &bsz, 4);
  memcpy(hello + 8, &ver, 4);
  memcpy(hello + 12, "probe", 5);
  if (send(fd, hello, sizeof(hello), 0) != (ssize_t)sizeof(hello)) {
    close(fd);
    return 0;
  }

  uint8_t mode_pkt[16];
  uint32_t set_cmd = 2, set_sz = 8, set_id = 0, set_val = 1;
  memcpy(mode_pkt, &set_cmd, 4);
  memcpy(mode_pkt + 4, &set_sz, 4);
  memcpy(mode_pkt + 8, &set_id, 4);
  memcpy(mode_pkt + 12, &set_val, 4);
  (void)send(fd, mode_pkt, sizeof(mode_pkt), 0);

  int ok = 0;
  if (out_can_control)
    *out_can_control = -1;
  if (out_iq_hz)
    *out_iq_hz = 0;

  for (int i = 0; i < 4; i++) {
    ProbeMsgHdr hdr;
    if (recv(fd, &hdr, sizeof(hdr), MSG_WAITALL) != (ssize_t)sizeof(hdr))
      break;
    if (hdr.BodySize > 65536)
      break;
    if (hdr.MessageType == 0 && hdr.BodySize >= sizeof(ProbeDevInfo)) {
      ProbeDevInfo info;
      if (recv(fd, &info, sizeof(info), MSG_WAITALL) != (ssize_t)sizeof(info))
        break;
      if (info.MaximumSampleRate > 0) {
        if (out_max_rate)
          *out_max_rate = info.MaximumSampleRate;
        if (out_min_freq)
          *out_min_freq = info.MinimumFrequency;
        ok = 1;
      }
      size_t rem = hdr.BodySize - sizeof(info);
      while (rem > 0) {
        uint8_t skip[128];
        size_t chunk = rem > sizeof(skip) ? sizeof(skip) : rem;
        if (recv(fd, skip, chunk, MSG_WAITALL) != (ssize_t)chunk)
          break;
        rem -= chunk;
      }
    } else if (hdr.MessageType == 1 &&
               hdr.BodySize >= sizeof(ProbeClientSync)) {
      ProbeClientSync sync;
      if (recv(fd, &sync, sizeof(sync), MSG_WAITALL) == (ssize_t)sizeof(sync)) {
        if (out_can_control)
          *out_can_control = sync.CanControl ? 1 : 0;
        if (out_iq_hz)
          *out_iq_hz = sync.IQCenterFrequency;
      }
      break;
    } else if (hdr.BodySize > 0) {
      uint8_t *tmp = malloc(hdr.BodySize);
      if (!tmp ||
          recv(fd, tmp, hdr.BodySize, MSG_WAITALL) != (ssize_t)hdr.BodySize) {
        free(tmp);
        break;
      }
      free(tmp);
    }
  }
  close(fd);
  return ok;
}
static void spy_entry_clear(SpyEntry *e) {
  free(e->name);
  free(e->device);
  free(e->host);
  memset(e, 0, sizeof(*e));
}

static void spy_list_free(SpyList *list) {
  for (size_t i = 0; i < list->count; i++)
    spy_entry_clear(&list->items[i]);
  free(list->items);
  list->items = NULL;
  list->count = 0;
  list->cap = 0;
}

static const char *skip_ws(const char *p, const char *end) {
  while (p < end && isspace((unsigned char)*p))
    p++;
  return p;
}

static const char *parse_json_string(const char *p, const char *end,
                                     char **out) {
  if (p >= end || *p != '"')
    return NULL;
  p++;
  size_t cap = 64, len = 0;
  char *buf = (char *)malloc(cap);
  if (!buf)
    return NULL;
  while (p < end && *p != '"') {
    char ch = *p++;
    if (ch == '\\' && p < end) {
      char esc = *p++;
      switch (esc) {
      case '"':
      case '\\':
      case '/':
        ch = esc;
        break;
      case 'n':
      case 'r':
      case 't':
        ch = ' ';
        break;
      case 'u':
        if (end - p >= 4)
          p += 4;
        ch = '?';
        break;
      default:
        ch = esc;
        break;
      }
    }
    if (len + 2 >= cap) {
      cap *= 2;
      char *tmp = (char *)realloc(buf, cap);
      if (!tmp) {
        free(buf);
        return NULL;
      }
      buf = tmp;
    }
    buf[len++] = ch;
  }
  if (p >= end || *p != '"') {
    free(buf);
    return NULL;
  }
  buf[len] = '\0';
  if (out)
    *out = buf;
  else
    free(buf);
  return p + 1;
}

static const char *skip_json_value(const char *p, const char *end) {
  p = skip_ws(p, end);
  if (p >= end)
    return end;
  if (*p == '"') {
    const char *next = parse_json_string(p, end, NULL);
    return next ? next : end;
  }
  if (*p == '{' || *p == '[') {
    char open = *p++;
    char close = (open == '{') ? '}' : ']';
    int depth = 1;
    while (p < end && depth > 0) {
      if (*p == '"') {
        const char *next = parse_json_string(p, end, NULL);
        p = next ? next : end;
        continue;
      }
      if (*p == open)
        depth++;
      else if (*p == close)
        depth--;
      p++;
    }
    return p;
  }
  while (p < end && *p != ',' && *p != '}' && *p != ']')
    p++;
  return p;
}

static void parse_spyserver_json(const char *text, size_t len, SpyList *out) {
  const char *end = text + len;
  const char *br = (const char *)memchr(text, '[', len);
  if (!br)
    return;
  const char *p = skip_ws(br + 1, end);
  while (p < end && *p != ']') {
    if (*p != '{') {
      p = skip_json_value(p, end);
      p = skip_ws(p, end);
      if (p < end && *p == ',')
        p++;
      p = skip_ws(p, end);
      continue;
    }
    p++;
    SpyEntry e;
    memset(&e, 0, sizeof(e));
    e.port = 5555;
    e.online = 1;
    e.max_clients = 1;
    char *ip_fallback = NULL;

    while (p < end && *p != '}') {
      p = skip_ws(p, end);
      if (p < end && *p == '}')
        break;
      char *key = NULL;
      const char *after_key = parse_json_string(p, end, &key);
      if (!after_key)
        break;
      p = skip_ws(after_key, end);
      if (p >= end || *p != ':') {
        free(key);
        break;
      }
      p = skip_ws(p + 1, end);
      char *sval = NULL;
      if (p < end && *p == '"') {
        const char *nv = parse_json_string(p, end, &sval);
        if (!nv) {
          free(key);
          break;
        }
        p = nv;
      } else {
        const char *nv = skip_json_value(p, end);
        size_t vlen = (size_t)(nv - p);
        sval = (char *)malloc(vlen + 1);
        if (sval) {
          memcpy(sval, p, vlen);
          sval[vlen] = '\0';
        }
        p = nv;
      }
      if (sval) {
        if (strcmp(key, "generalDescription") == 0 ||
            strcmp(key, "comment") == 0 || strcmp(key, "name") == 0) {
          if (sval[0] && (!e.name || !e.name[0])) {
            free(e.name);
            e.name = sval;
            sval = NULL;
          }
        } else if (strcmp(key, "deviceType") == 0) {
          free(e.device);
          e.device = sval;
          sval = NULL;
        } else if (strcmp(key, "streamingHost") == 0 ||
                   strcmp(key, "host") == 0) {
          if (sval[0]) {
            free(e.host);
            e.host = sval;
            sval = NULL;
          }
        } else if (strcmp(key, "ip") == 0) {
          free(ip_fallback);
          ip_fallback = sval;
          sval = NULL;
        } else if (strcmp(key, "streamingPort") == 0 ||
                   strcmp(key, "port") == 0) {
          int pv = (int)strtol(sval, NULL, 10);
          if (pv > 0 && pv <= 65535)
            e.port = pv;
        } else if (strcmp(key, "streaming") == 0) {
          e.streaming = (strcmp(sval, "true") == 0 || strcmp(sval, "1") == 0);
        } else if (strcmp(key, "online") == 0) {
          e.online = (strcmp(sval, "true") == 0 || strcmp(sval, "1") == 0);
        } else if (strcmp(key, "currentClients") == 0) {
          e.clients = (int)strtol(sval, NULL, 10);
        } else if (strcmp(key, "maximumClients") == 0) {
          e.max_clients = (int)strtol(sval, NULL, 10);
        } else if (strcmp(key, "minimumFrequency") == 0) {
          e.min_freq_hz = strtoll(sval, NULL, 10);
        } else if (strcmp(key, "maximumFrequency") == 0) {
          e.max_freq_hz = strtoll(sval, NULL, 10);
        }
      }
      free(sval);
      free(key);
      p = skip_ws(p, end);
      if (p < end && *p == ',')
        p++;
    }
    if (p < end && *p == '}')
      p++;

    if ((!e.host || !e.host[0]) && ip_fallback && ip_fallback[0]) {
      free(e.host);
      e.host = ip_fallback;
      ip_fallback = NULL;
    }
    free(ip_fallback);

    if (e.host && e.host[0]) {
      if (!e.name || !e.name[0]) {
        free(e.name);
        e.name = strdup(e.host);
      }
      if (!e.device)
        e.device = strdup("SpyServer");
      if (out->count == out->cap) {
        size_t ncap = out->cap ? out->cap * 2 : 128;
        SpyEntry *tmp =
            (SpyEntry *)realloc(out->items, ncap * sizeof(SpyEntry));
        if (tmp) {
          out->items = tmp;
          out->cap = ncap;
        }
      }
      if (out->count < out->cap)
        out->items[out->count++] = e;
      else
        spy_entry_clear(&e);
    } else {
      spy_entry_clear(&e);
    }

    p = skip_ws(p, end);
    if (p < end && *p == ',')
      p++;
    p = skip_ws(p, end);
  }
}
static int cache_path(char *buf, size_t sz) {
  const char *home = getenv("HOME");
  if (!home || !*home)
    return 0;
  int n = snprintf(buf, sz, "%s%s", home, SPYSERVER_CACHE_REL);
  return n > 0 && (size_t)n < sz;
}

static void save_cache(const char *data, size_t len) {
  const char *home = getenv("HOME");
  char dir[1024], path[1024];
  if (!home || !*home)
    return;
  if (snprintf(dir, sizeof(dir), "%s/.cache", home) < (int)sizeof(dir))
    (void)mkdir(dir, 0755);
  if (!cache_path(path, sizeof(path)))
    return;
  FILE *fp = fopen(path, "wb");
  if (!fp)
    return;
  (void)fwrite(data, 1, len, fp);
  fclose(fp);
}

static char *load_cache(size_t *out_len, int *out_fresh) {
  char path[1024];
  if (out_fresh)
    *out_fresh = 0;
  if (!cache_path(path, sizeof(path)))
    return NULL;
  struct stat st;
  if (stat(path, &st) == 0 && out_fresh) {
    time_t age = time(NULL) - st.st_mtime;
    if (age >= 0 && age < SPYSERVER_CACHE_TTL_SEC)
      *out_fresh = 1;
  }
  FILE *fp = fopen(path, "rb");
  if (!fp)
    return NULL;
  if (fseek(fp, 0, SEEK_END) != 0) {
    fclose(fp);
    return NULL;
  }
  long sz = ftell(fp);
  if (sz <= 0 || (size_t)sz > SPYSERVER_MAX_BODY) {
    fclose(fp);
    return NULL;
  }
  rewind(fp);
  char *buf = (char *)malloc((size_t)sz + 1);
  if (!buf) {
    fclose(fp);
    return NULL;
  }
  size_t got = fread(buf, 1, (size_t)sz, fp);
  fclose(fp);
  buf[got] = '\0';
  *out_len = got;
  return buf;
}

#ifdef HAVE_LIBCURL
typedef struct {
  char *data;
  size_t len;
  size_t cap;
} CurlBuf;

static size_t curl_write_cb(void *ptr, size_t size, size_t nmemb, void *ud) {
  size_t add = size * nmemb;
  CurlBuf *b = (CurlBuf *)ud;
  if (b->len + add + 1 > SPYSERVER_MAX_BODY)
    return 0;
  if (b->len + add + 1 > b->cap) {
    size_t ncap = b->cap ? b->cap * 2 : 65536;
    while (ncap < b->len + add + 1)
      ncap *= 2;
    char *tmp = (char *)realloc(b->data, ncap);
    if (!tmp)
      return 0;
    b->data = tmp;
    b->cap = ncap;
  }
  memcpy(b->data + b->len, ptr, add);
  b->len += add;
  b->data[b->len] = '\0';
  return add;
}
#endif

static void maybe_free_dialog(SpyDialog *dlg) {
  if (dlg->destroyed && !dlg->busy && atomic_load(&dlg->active_probes) == 0)
    g_free(dlg);
}

static gboolean on_probe_item_done(gpointer data) {
  ProbeUpdate *u = (ProbeUpdate *)data;
  SpyDialog *dlg = u->dlg;
  if (dlg->destroyed || atomic_load(&dlg->probe_gen) != u->gen) {
    free(u);
    return G_SOURCE_REMOVE;
  }
  guint n = g_list_model_get_n_items(G_LIST_MODEL(dlg->store));
  if (u->store_idx < n) {
    SpyRow *r =
        SPY_ROW(g_list_model_get_item(G_LIST_MODEL(dlg->store), u->store_idx));
    if (r) {
      r->verified = u->ok ? 1 : -1;
      if (u->ok) {
        r->max_rate_hz = u->max_rate_hz;
        r->can_control = u->can_control;
        r->current_iq_hz = u->current_iq_hz;
        if (u->min_freq_hz > 0)
          r->min_freq_hz = (long long)u->min_freq_hz;
      } else {
        r->online = 0;
      }
      g_object_unref(r);
      gtk_filter_changed(dlg->filter, GTK_FILTER_CHANGE_DIFFERENT);
      if (dlg->auto_pick_pending && u->ok && !r->streaming &&
          r->can_control != 0 && r->min_freq_hz <= 14000000LL) {
        dlg->auto_pick_pending = 0;
        if (dlg->on_select)
          dlg->on_select(u->host, u->port, dlg->user_data);
        gtk_window_close(dlg->window);
      }
    }
  }
  free(u);
  return G_SOURCE_REMOVE;
}

static gboolean on_probe_batch_done(gpointer data) {
  ProbeBatch *b = (ProbeBatch *)data;
  SpyDialog *dlg = b->dlg;
  atomic_fetch_sub(&dlg->active_probes, 1);
  if (!dlg->destroyed && dlg->auto_pick_pending) {
    dlg->auto_pick_pending = 0;
    gtk_widget_set_sensitive(dlg->auto_btn, TRUE);
    gtk_label_set_text(GTK_LABEL(dlg->status_label),
                       "No responsive tunable HF SpyServer found");
  }
  free(b->targets);
  free(b);
  maybe_free_dialog(dlg);
  return G_SOURCE_REMOVE;
}

static void *probe_worker(void *arg) {
  ProbeBatch *b = (ProbeBatch *)arg;
  SpyDialog *dlg = b->dlg;
  for (;;) {
    if (dlg->destroyed || atomic_load(&dlg->probe_gen) != b->gen)
      break;
    size_t idx = atomic_fetch_add(&b->next_idx, 1);
    if (idx >= b->count)
      break;
    ProbeTarget *t = &b->targets[idx];
    uint32_t max_rate = 0, min_freq = 0, iq_hz = 0;
    int can_ctrl = -1;
    int ok = probe_spyserver_tcp(t->host, t->port, &max_rate, &min_freq,
                                 &can_ctrl, &iq_hz);
    if (dlg->destroyed || atomic_load(&dlg->probe_gen) != b->gen)
      break;
    ProbeUpdate *u = (ProbeUpdate *)calloc(1, sizeof(*u));
    if (u) {
      u->dlg = dlg;
      u->gen = b->gen;
      u->store_idx = t->store_idx;
      snprintf(u->host, sizeof(u->host), "%s", t->host);
      u->port = t->port;
      u->ok = ok;
      u->can_control = can_ctrl;
      u->max_rate_hz = max_rate;
      u->min_freq_hz = min_freq;
      u->current_iq_hz = iq_hz;
      g_idle_add(on_probe_item_done, u);
    }
  }
  return NULL;
}

static void *probe_supervisor(void *arg) {
  ProbeBatch *b = (ProbeBatch *)arg;
  pthread_t workers[PROBE_WORKERS];
  int started = 0;
  for (int i = 0; i < PROBE_WORKERS && (size_t)i < b->count; i++) {
    if (pthread_create(&workers[i], NULL, probe_worker, b) == 0)
      started++;
  }
  for (int i = 0; i < started; i++)
    pthread_join(workers[i], NULL);
  g_idle_add(on_probe_batch_done, b);
  return NULL;
}
static void start_tcp_probe(SpyDialog *dlg, size_t max_candidates) {
  int gen = atomic_fetch_add(&dlg->probe_gen, 1) + 1;
  guint n = g_list_model_get_n_items(G_LIST_MODEL(dlg->store));
  if (n == 0)
    return;
  ProbeTarget *all = (ProbeTarget *)calloc(n, sizeof(ProbeTarget));
  if (!all)
    return;
  size_t cnt = 0;
  for (guint i = 0; i < n && cnt < max_candidates; i++) {
    SpyRow *r = SPY_ROW(g_list_model_get_item(G_LIST_MODEL(dlg->store), i));
    if (r) {
      if (r->online && !r->streaming && r->verified == 0 &&
          r->min_freq_hz <= 30000000LL) {
        snprintf(all[cnt].host, sizeof(all[cnt].host), "%s", r->host);
        all[cnt].port = r->port;
        all[cnt].store_idx = i;
        cnt++;
      }
      g_object_unref(r);
    }
  }
  if (cnt == 0) {
    free(all);
    return;
  }
  ProbeBatch *b = (ProbeBatch *)calloc(1, sizeof(*b));
  if (!b) {
    free(all);
    return;
  }
  b->dlg = dlg;
  b->gen = gen;
  b->targets = all;
  b->count = cnt;
  atomic_init(&b->next_idx, 0);
  atomic_fetch_add(&dlg->active_probes, 1);
  pthread_t sup_th;
  if (pthread_create(&sup_th, NULL, probe_supervisor, b) == 0) {
    pthread_detach(sup_th);
  } else {
    atomic_fetch_sub(&dlg->active_probes, 1);
    free(all);
    free(b);
  }
}

static gboolean on_fetch_done(gpointer data) {
  FetchResult *res = (FetchResult *)data;
  SpyDialog *dlg = res->dlg;
  dlg->busy = 0;
  if (dlg->destroyed) {
    spy_list_free(&res->list);
    free(res);
    maybe_free_dialog(dlg);
    return G_SOURCE_REMOVE;
  }
  gtk_widget_set_sensitive(dlg->refresh_btn, TRUE);
  gtk_widget_set_sensitive(dlg->auto_btn, TRUE);
  g_list_store_remove_all(dlg->store);
  for (size_t i = 0; i < res->list.count; i++) {
    SpyEntry *e = &res->list.items[i];
    SpyRow *row = (SpyRow *)g_object_new(SPY_TYPE_ROW, NULL);
    row->name = g_strdup(e->name ? e->name : "");
    row->device = g_strdup(e->device ? e->device : "");
    row->host = g_strdup(e->host ? e->host : "");
    row->port = e->port;
    row->streaming = e->streaming;
    row->online = e->online;
    row->clients = e->clients;
    row->max_clients = e->max_clients;
    row->min_freq_hz = e->min_freq_hz;
    row->max_freq_hz = e->max_freq_hz;
    g_list_store_append(dlg->store, row);
    g_object_unref(row);
  }
  char msg[320];
  if (res->list.count > 0) {
    snprintf(msg, sizeof(msg), "%zu SpyServers loaded%s — probing TCP...",
             res->list.count, res->from_cache ? " (cached)" : "");
    start_tcp_probe(dlg, 48);
  } else if (res->err[0] != '\0') {
    snprintf(msg, sizeof(msg), "%s", res->err);
  } else {
    snprintf(msg, sizeof(msg), "No SpyServers returned");
  }
  gtk_label_set_text(GTK_LABEL(dlg->status_label), msg);
  spy_list_free(&res->list);
  free(res);
  return G_SOURCE_REMOVE;
}

static void *fetch_worker(void *arg) {
  FetchResult *res = (FetchResult *)arg;
  char *body = NULL;
  size_t blen = 0;
  int fresh = 0;
  if (!res->force_net) {
    body = load_cache(&blen, &fresh);
    if (body && fresh) {
      parse_spyserver_json(body, blen, &res->list);
      free(body);
      body = NULL;
      if (res->list.count > 0) {
        res->from_cache = 1;
        g_idle_add(on_fetch_done, res);
        return NULL;
      }
    }
    free(body);
    body = NULL;
  }
#ifdef HAVE_LIBCURL
  CURL *curl = curl_easy_init();
  if (curl) {
    CurlBuf cb = {0};
    curl_easy_setopt(curl, CURLOPT_URL, SPYSERVER_LIST_URL);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 4L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 8L);
    curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "CWSkimmer/1.0");
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &cb);
    CURLcode rc = curl_easy_perform(curl);
    long code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    if (rc == CURLE_OK && code >= 200 && code < 300 && cb.data) {
      body = cb.data;
      blen = cb.len;
    } else {
      snprintf(res->err, sizeof(res->err), "Refresh failed (%s, HTTP %ld)",
               curl_easy_strerror(rc), code);
      free(cb.data);
    }
    curl_easy_cleanup(curl);
  }
#else
  snprintf(res->err, sizeof(res->err),
           "Built without libcurl; showing cached list if present");
#endif
  if (body) {
    parse_spyserver_json(body, blen, &res->list);
    if (res->list.count > 0)
      save_cache(body, blen);
    free(body);
    body = NULL;
  }
  if (res->list.count == 0) {
    body = load_cache(&blen, NULL);
    if (body) {
      parse_spyserver_json(body, blen, &res->list);
      if (res->list.count > 0)
        res->from_cache = 1;
      free(body);
    }
  }
  g_idle_add(on_fetch_done, res);
  return NULL;
}

static void start_refresh(SpyDialog *dlg, int force_net) {
  if (dlg->busy)
    return;
  FetchResult *res = (FetchResult *)calloc(1, sizeof(*res));
  if (!res)
    return;
  res->dlg = dlg;
  res->force_net = force_net;
  dlg->busy = 1;
  gtk_widget_set_sensitive(dlg->refresh_btn, FALSE);
  gtk_label_set_text(GTK_LABEL(dlg->status_label),
                     force_net ? "Refreshing SpyServer directory..."
                               : "Loading SpyServer directory...");
  pthread_t th;
  if (pthread_create(&th, NULL, fetch_worker, res) == 0) {
    pthread_detach(th);
  } else {
    free(res);
    dlg->busy = 0;
    gtk_widget_set_sensitive(dlg->refresh_btn, TRUE);
    gtk_label_set_text(GTK_LABEL(dlg->status_label),
                       "Failed to start fetch thread");
  }
}

static int str_contains_ci(const char *hay, const char *needle) {
  if (!needle || !*needle)
    return 1;
  if (!hay)
    return 0;
  size_t nlen = strlen(needle);
  for (const char *p = hay; *p; p++) {
    size_t i = 0;
    while (i < nlen && p[i] &&
           tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i]))
      i++;
    if (i == nlen)
      return 1;
  }
  return 0;
}

static gboolean row_match_fn(gpointer item, gpointer ud) {
  SpyRow *r = SPY_ROW(item);
  SpyDialog *dlg = (SpyDialog *)ud;
  if (gtk_check_button_get_active(GTK_CHECK_BUTTON(dlg->avail_only_check))) {
    if (!r->online || r->streaming || r->verified < 0)
      return FALSE;
  }
  if (gtk_check_button_get_active(GTK_CHECK_BUTTON(dlg->hf_only_check))) {
    if (r->min_freq_hz > 30000000LL)
      return FALSE;
  }
  const char *q = gtk_editable_get_text(GTK_EDITABLE(dlg->search_entry));
  if (q && *q) {
    return str_contains_ci(r->name, q) || str_contains_ci(r->device, q) ||
           str_contains_ci(r->host, q);
  }
  return TRUE;
}

static int cmp_str(gconstpointer a, gconstpointer b, gpointer ud) {
  int col = GPOINTER_TO_INT(ud);
  const SpyRow *ra = SPY_ROW((gpointer)a);
  const SpyRow *rb = SPY_ROW((gpointer)b);
  const char *sa = (col == 0) ? ra->name : (col == 1 ? ra->device : ra->host);
  const char *sb = (col == 0) ? rb->name : (col == 1 ? rb->device : rb->host);
  return g_ascii_strcasecmp(sa ? sa : "", sb ? sb : "");
}

static int cmp_min_freq(gconstpointer a, gconstpointer b, gpointer ud) {
  (void)ud;
  const SpyRow *ra = SPY_ROW((gpointer)a);
  const SpyRow *rb = SPY_ROW((gpointer)b);
  return (ra->min_freq_hz > rb->min_freq_hz) -
         (ra->min_freq_hz < rb->min_freq_hz);
}

static void on_filter_changed(GtkWidget *w, gpointer ud) {
  (void)w;
  SpyDialog *dlg = (SpyDialog *)ud;
  gtk_filter_changed(dlg->filter, GTK_FILTER_CHANGE_DIFFERENT);
}

static void on_refresh_clicked(GtkButton *btn, gpointer ud) {
  (void)btn;
  start_refresh((SpyDialog *)ud, 1);
}

static void on_auto_pick_clicked(GtkButton *btn, gpointer ud) {
  (void)btn;
  SpyDialog *dlg = (SpyDialog *)ud;
  guint n = g_list_model_get_n_items(G_LIST_MODEL(dlg->store));
  for (guint i = 0; i < n; i++) {
    SpyRow *r = SPY_ROW(g_list_model_get_item(G_LIST_MODEL(dlg->store), i));
    if (r) {
      if (r->verified == 1 && r->online && !r->streaming &&
          r->can_control != 0 && r->min_freq_hz <= 14000000LL) {
        if (dlg->on_select)
          dlg->on_select(r->host, r->port, dlg->user_data);
        g_object_unref(r);
        gtk_window_close(dlg->window);
        return;
      }
      g_object_unref(r);
    }
  }
  dlg->auto_pick_pending = 1;
  gtk_widget_set_sensitive(dlg->auto_btn, FALSE);
  gtk_label_set_text(GTK_LABEL(dlg->status_label),
                     "Probing SpyServers for tunable HF receiver...");
  start_tcp_probe(dlg, 96);
}

static void activate_selected(SpyDialog *dlg) {
  gpointer obj = gtk_single_selection_get_selected_item(dlg->selection);
  if (!obj)
    return;
  SpyRow *r = SPY_ROW(obj);
  if (dlg->on_select)
    dlg->on_select(r->host, r->port, dlg->user_data);
  gtk_window_close(dlg->window);
}

static void on_connect_clicked(GtkButton *btn, gpointer ud) {
  (void)btn;
  activate_selected((SpyDialog *)ud);
}

static void on_row_activated(GtkColumnView *view, guint pos, gpointer ud) {
  (void)view;
  SpyDialog *dlg = (SpyDialog *)ud;
  gtk_single_selection_set_selected(dlg->selection, pos);
  activate_selected(dlg);
}

static void setup_label_cell(GtkSignalListItemFactory *f, GtkListItem *item,
                             gpointer ud) {
  (void)f;
  (void)ud;
  GtkWidget *lbl = gtk_label_new("");
  gtk_label_set_xalign(GTK_LABEL(lbl), 0.0f);
  gtk_label_set_ellipsize(GTK_LABEL(lbl), PANGO_ELLIPSIZE_END);
  gtk_list_item_set_child(item, lbl);
}

static void bind_col(GtkSignalListItemFactory *f, GtkListItem *item,
                     gpointer ud) {
  (void)f;
  int col = GPOINTER_TO_INT(ud);
  SpyRow *r = SPY_ROW(gtk_list_item_get_item(item));
  GtkLabel *lbl = GTK_LABEL(gtk_list_item_get_child(item));
  char buf[320];
  switch (col) {
  case 0:
    if (r->verified == 1 && r->can_control == 1) {
      snprintf(buf, sizeof(buf), "[Tunable] %s", r->name ? r->name : "");
      gtk_label_set_text(lbl, buf);
    } else if (r->verified == 1 && r->can_control == 0) {
      if (r->current_iq_hz > 0) {
        snprintf(buf, sizeof(buf), "[Locked %.2f MHz] %s",
                 (double)r->current_iq_hz / 1e6, r->name ? r->name : "");
      } else {
        snprintf(buf, sizeof(buf), "[Locked] %s", r->name ? r->name : "");
      }
      gtk_label_set_text(lbl, buf);
    } else if (r->verified == 1) {
      snprintf(buf, sizeof(buf), "[OK] %s", r->name ? r->name : "");
      gtk_label_set_text(lbl, buf);
    } else if (r->streaming) {
      snprintf(buf, sizeof(buf), "[In Use] %s", r->name ? r->name : "");
      gtk_label_set_text(lbl, buf);
    } else {
      gtk_label_set_text(lbl, r->name ? r->name : "");
    }
    break;
  case 1:
    gtk_label_set_text(lbl, r->device ? r->device : "");
    break;
  case 2:
    if (r->max_freq_hz > 0) {
      snprintf(buf, sizeof(buf), "%.2f - %.1f MHz",
               (double)r->min_freq_hz / 1e6, (double)r->max_freq_hz / 1e6);
    } else {
      snprintf(buf, sizeof(buf), "From %.2f MHz", (double)r->min_freq_hz / 1e6);
    }
    gtk_label_set_text(lbl, buf);
    break;
  case 3:
    if (r->verified == 1 && r->can_control == 1)
      snprintf(buf, sizeof(buf), "Tunable");
    else if (r->verified == 1 && r->can_control == 0)
      snprintf(buf, sizeof(buf), "Locked");
    else
      snprintf(buf, sizeof(buf), "%s", r->streaming ? "In Use" : "Free");
    gtk_label_set_text(lbl, buf);
    break;
  case 4:
    snprintf(buf, sizeof(buf), "%s:%d", r->host ? r->host : "", r->port);
    gtk_label_set_text(lbl, buf);
    break;
  default:
    break;
  }
}
static GtkColumnViewColumn *make_col(const char *title, int id, int width,
                                     GtkSorter *sorter) {
  GtkListItemFactory *factory = gtk_signal_list_item_factory_new();
  g_signal_connect(factory, "setup", G_CALLBACK(setup_label_cell), NULL);
  g_signal_connect(factory, "bind", G_CALLBACK(bind_col), GINT_TO_POINTER(id));
  GtkColumnViewColumn *col = gtk_column_view_column_new(title, factory);
  gtk_column_view_column_set_fixed_width(col, width);
  gtk_column_view_column_set_resizable(col, TRUE);
  if (sorter) {
    gtk_column_view_column_set_sorter(col, sorter);
    g_object_unref(sorter);
  }
  return col;
}
static gboolean on_window_close(GtkWindow *win, gpointer ud) {
  (void)win;
  SpyDialog *dlg = (SpyDialog *)ud;
  dlg->destroyed = 1;
  atomic_fetch_add(&dlg->probe_gen, 1);
  maybe_free_dialog(dlg);
  return FALSE;
}
void ui_spyserver_show_dialog(GtkWindow *parent, SpyServerSelectCb on_select,
                              void *user_data) {
  SpyDialog *dlg = (SpyDialog *)g_malloc0(sizeof(*dlg));
  dlg->on_select = on_select;
  dlg->user_data = user_data;
  atomic_init(&dlg->probe_gen, 1);
  atomic_init(&dlg->active_probes, 0);
  GtkWidget *win = gtk_window_new();
  dlg->window = GTK_WINDOW(win);
  gtk_window_set_title(dlg->window, "Available Airspy SpyServers");
  gtk_window_set_default_size(dlg->window, 920, 480);
  gtk_window_set_modal(dlg->window, TRUE);
  if (parent)
    gtk_window_set_transient_for(dlg->window, parent);
  g_signal_connect(win, "close-request", G_CALLBACK(on_window_close), dlg);
  GtkWidget *root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  gtk_widget_set_margin_top(root, 10);
  gtk_widget_set_margin_bottom(root, 10);
  gtk_widget_set_margin_start(root, 10);
  gtk_widget_set_margin_end(root, 10);
  gtk_window_set_child(dlg->window, root);
  GtkWidget *bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
  dlg->search_entry = gtk_search_entry_new();
  gtk_widget_set_hexpand(dlg->search_entry, TRUE);
  g_signal_connect(dlg->search_entry, "search-changed",
                   G_CALLBACK(on_filter_changed), dlg);
  dlg->avail_only_check = gtk_check_button_new_with_label("Unlocked only");
  gtk_check_button_set_active(GTK_CHECK_BUTTON(dlg->avail_only_check), TRUE);
  g_signal_connect(dlg->avail_only_check, "toggled",
                   G_CALLBACK(on_filter_changed), dlg);
  dlg->hf_only_check = gtk_check_button_new_with_label("HF capable");
  gtk_check_button_set_active(GTK_CHECK_BUTTON(dlg->hf_only_check), TRUE);
  g_signal_connect(dlg->hf_only_check, "toggled", G_CALLBACK(on_filter_changed),
                   dlg);
  dlg->refresh_btn = gtk_button_new_with_label("Refresh");
  g_signal_connect(dlg->refresh_btn, "clicked", G_CALLBACK(on_refresh_clicked),
                   dlg);
  gtk_box_append(GTK_BOX(bar), dlg->search_entry);
  gtk_box_append(GTK_BOX(bar), dlg->avail_only_check);
  gtk_box_append(GTK_BOX(bar), dlg->hf_only_check);
  gtk_box_append(GTK_BOX(bar), dlg->refresh_btn);
  gtk_box_append(GTK_BOX(root), bar);
  dlg->store = g_list_store_new(SPY_TYPE_ROW);
  dlg->filter = GTK_FILTER(gtk_custom_filter_new(row_match_fn, dlg, NULL));
  GtkFilterListModel *fmodel =
      gtk_filter_list_model_new(G_LIST_MODEL(dlg->store), dlg->filter);
  GtkWidget *cv = gtk_column_view_new(NULL);
  GtkSorter *cv_sorter =
      g_object_ref(gtk_column_view_get_sorter(GTK_COLUMN_VIEW(cv)));
  GtkSortListModel *smodel =
      gtk_sort_list_model_new(G_LIST_MODEL(fmodel), cv_sorter);
  dlg->selection = gtk_single_selection_new(G_LIST_MODEL(smodel));
  gtk_column_view_set_model(GTK_COLUMN_VIEW(cv),
                            GTK_SELECTION_MODEL(dlg->selection));
  g_signal_connect(cv, "activate", G_CALLBACK(on_row_activated), dlg);
  GtkColumnViewColumn *freq_col =
      make_col("Range", 2, 160,
               GTK_SORTER(gtk_custom_sorter_new(cmp_min_freq, NULL, NULL)));
  gtk_column_view_append_column(
      GTK_COLUMN_VIEW(cv), make_col("Station", 0, 290,
                                    GTK_SORTER(gtk_custom_sorter_new(
                                        cmp_str, GINT_TO_POINTER(0), NULL))));
  gtk_column_view_append_column(
      GTK_COLUMN_VIEW(cv), make_col("Hardware", 1, 150,
                                    GTK_SORTER(gtk_custom_sorter_new(
                                        cmp_str, GINT_TO_POINTER(1), NULL))));
  gtk_column_view_append_column(GTK_COLUMN_VIEW(cv), freq_col);
  gtk_column_view_append_column(GTK_COLUMN_VIEW(cv),
                                make_col("Status", 3, 90, NULL));
  gtk_column_view_append_column(
      GTK_COLUMN_VIEW(cv), make_col("Host", 4, 200,
                                    GTK_SORTER(gtk_custom_sorter_new(
                                        cmp_str, GINT_TO_POINTER(2), NULL))));
  gtk_column_view_sort_by_column(GTK_COLUMN_VIEW(cv), freq_col,
                                 GTK_SORT_ASCENDING);
  GtkWidget *scroll = gtk_scrolled_window_new();
  gtk_widget_set_vexpand(scroll, TRUE);
  gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scroll), cv);
  gtk_box_append(GTK_BOX(root), scroll);
  GtkWidget *footer = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
  dlg->status_label = gtk_label_new("");
  gtk_label_set_xalign(GTK_LABEL(dlg->status_label), 0.0f);
  gtk_widget_set_hexpand(dlg->status_label, TRUE);
  dlg->auto_btn = gtk_button_new_with_label("Auto-Connect HF");
  g_signal_connect(dlg->auto_btn, "clicked", G_CALLBACK(on_auto_pick_clicked),
                   dlg);
  dlg->connect_btn = gtk_button_new_with_label("Connect");
  gtk_widget_add_css_class(dlg->connect_btn, "suggested-action");
  g_signal_connect(dlg->connect_btn, "clicked", G_CALLBACK(on_connect_clicked),
                   dlg);
  gtk_box_append(GTK_BOX(footer), dlg->status_label);
  gtk_box_append(GTK_BOX(footer), dlg->auto_btn);
  gtk_box_append(GTK_BOX(footer), dlg->connect_btn);
  gtk_box_append(GTK_BOX(root), footer);
  gtk_window_present(dlg->window);
  start_refresh(dlg, 0);
}
typedef struct {
  GtkEditable *host_entry;
  GtkEditable *port_entry;
  SpyServerSelectCb after_select;
  void *user_data;
} BrowseBtnCtx;
static void on_browse_selected(const char *host, int port, void *ud) {
  BrowseBtnCtx *ctx = (BrowseBtnCtx *)ud;
  if (ctx->host_entry) {
    if (ctx->port_entry) {
      char port_str[16];
      snprintf(port_str, sizeof(port_str), "%d", port);
      gtk_editable_set_text(ctx->host_entry, host);
      gtk_editable_set_text(ctx->port_entry, port_str);
    } else {
      char hostport[320];
      snprintf(hostport, sizeof(hostport), "%s:%d", host, port);
      gtk_editable_set_text(ctx->host_entry, hostport);
    }
  }
  if (ctx->after_select)
    ctx->after_select(host, port, ctx->user_data);
}
static void on_browse_clicked(GtkButton *btn, gpointer ud) {
  GtkWindow *parent = GTK_WINDOW(gtk_widget_get_root(GTK_WIDGET(btn)));
  ui_spyserver_show_dialog(parent, on_browse_selected, ud);
}
GtkWidget *ui_spyserver_create_browse_button(GtkEditable *host_entry,
                                             GtkEditable *port_entry,
                                             SpyServerSelectCb after_select,
                                             void *user_data) {
  BrowseBtnCtx *ctx = (BrowseBtnCtx *)g_malloc0(sizeof(*ctx));
  ctx->host_entry = host_entry;
  ctx->port_entry = port_entry;
  ctx->after_select = after_select;
  ctx->user_data = user_data;
  GtkWidget *btn = gtk_button_new_with_label("Browse...");
  g_signal_connect(btn, "clicked", G_CALLBACK(on_browse_clicked), ctx);
  g_signal_connect_swapped(btn, "destroy", G_CALLBACK(g_free), ctx);
  return btn;
}
