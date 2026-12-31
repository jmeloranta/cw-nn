#define _POSIX_C_SOURCE 200809L

#include "ui_kiwisdr.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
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

#define KIWISDR_LIST_URL "https://linkfanel.net"
#define KIWISDR_LIST_URL_FALLBACK "http://linkfanel.net"
#define KIWISDR_CACHE_REL "/.cache/cwskimmer_kiwisdr.js"
#define KIWISDR_BLOCKED_REL "/.cache/cwskimmer_kiwi_blocked.txt"
#define KIWISDR_CACHE_TTL_SEC 1800
#define KIWISDR_MAX_BODY (8u * 1024u * 1024u)
#define PROBE_WORKERS 8

typedef struct {
  char *name;
  char *loc;
  char *host;
  int port;
  int users;
  int users_max;
  int snr;
  int offline;
  int no_api;
  char *bands;
  char *antenna;
} KiwiEntry;

typedef struct {
  KiwiEntry *items;
  size_t count;
  size_t cap;
} KiwiList;

#define KIWI_TYPE_ROW (kiwi_row_get_type())
G_DECLARE_FINAL_TYPE(KiwiRow, kiwi_row, KIWI, ROW, GObject)

struct _KiwiRow {
  GObject parent_instance;
  char *name;
  char *loc;
  char *host;
  int port;
  int users;
  int users_max;
  int snr;
  int offline;
  int no_api;
  int api_verified;
  char *bands;
  char *antenna;
};

G_DEFINE_TYPE(KiwiRow, kiwi_row, G_TYPE_OBJECT)

static void kiwi_row_finalize(GObject *obj) {
  KiwiRow *r = KIWI_ROW(obj);
  g_free(r->name);
  g_free(r->loc);
  g_free(r->host);
  g_free(r->bands);
  g_free(r->antenna);
  G_OBJECT_CLASS(kiwi_row_parent_class)->finalize(obj);
}

static void kiwi_row_class_init(KiwiRowClass *klass) {
  G_OBJECT_CLASS(klass)->finalize = kiwi_row_finalize;
}

static void kiwi_row_init(KiwiRow *self) { (void)self; }

typedef struct {
  char host[128];
  int port;
  int snr;
  guint store_idx;
} ProbeTarget;

typedef struct KiwiDialog {
  GtkWindow *window;
  GtkWidget *search_entry;
  GtkWidget *open_only_check;
  GtkWidget *refresh_btn;
  GtkWidget *auto_btn;
  GtkWidget *connect_btn;
  GtkWidget *status_label;
  GListStore *store;
  GtkFilter *filter;
  GtkSingleSelection *selection;
  KiwiSdrSelectCb on_select;
  void *user_data;
  int busy;
  atomic_int destroyed;
  int auto_pick_pending;
  atomic_int probe_gen;
  atomic_int active_probes;
} KiwiDialog;

typedef struct {
  KiwiDialog *dlg;
  int gen;
  ProbeTarget *targets;
  size_t count;
  atomic_size_t next_idx;
} ProbeBatch;

typedef struct {
  KiwiDialog *dlg;
  int gen;
  guint store_idx;
  char host[128];
  int port;
  int ext_api; /* -1 = unreachable/timeout, 0 = blocked, >0 = allowed */
  int users;
  int users_max;
} ProbeUpdate;

typedef struct {
  KiwiDialog *dlg;
  KiwiList list;
  int from_cache;
  int force_net;
  char err[256];
} FetchResult;
static int blocked_path(char *buf, size_t sz) {
  const char *home = getenv("HOME");
  if (!home || !*home)
    return 0;
  int n = snprintf(buf, sz, "%s%s", home, KIWISDR_BLOCKED_REL);
  return n > 0 && (size_t)n < sz;
}

void ui_kiwisdr_mark_refused(const char *host, const char *port) {
  if (!host || !*host)
    return;
  char path[1024], target[160], line[256];
  if (!blocked_path(path, sizeof(path)))
    return;
  snprintf(target, sizeof(target), "%s:%s", host,
           (port && *port) ? port : "8073");
  FILE *fp = fopen(path, "r");
  if (fp) {
    while (fgets(line, sizeof(line), fp)) {
      line[strcspn(line, "\r\n")] = '\0';
      if (strcmp(line, target) == 0) {
        fclose(fp);
        return;
      }
    }
    fclose(fp);
  }
  fp = fopen(path, "a");
  if (fp) {
    fprintf(fp, "%s\n", target);
    fclose(fp);
  }
}

static int is_host_blocked(const char *host, int port) {
  char path[1024], target[160], line[256];
  if (!blocked_path(path, sizeof(path)))
    return 0;
  snprintf(target, sizeof(target), "%s:%d", host, port);
  FILE *fp = fopen(path, "r");
  if (!fp)
    return 0;
  int found = 0;
  while (fgets(line, sizeof(line), fp)) {
    line[strcspn(line, "\r\n")] = '\0';
    if (strcmp(line, target) == 0) {
      found = 1;
      break;
    }
  }
  fclose(fp);
  return found;
}

/* Lightweight HTTP GET /status probe (~1.5s timeout).
 * Returns ext_api (>= 0) on valid KiwiSDR /status, or -1 on timeout/error. */
static int probe_kiwi_http_status(const char *host, int port, int *out_users,
                                  int *out_max) {
  char port_str[16];
  snprintf(port_str, sizeof(port_str), "%d", port);
  struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM},
                  *res = NULL;
  if (getaddrinfo(host, port_str, &hints, &res) != 0)
    return -1;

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
    return -1;

  struct timeval tv = {.tv_sec = 1, .tv_usec = 500000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  char req[256];
  snprintf(req, sizeof(req),
           "GET /status HTTP/1.0\r\nHost: %s:%d\r\nConnection: close\r\n\r\n",
           host, port);
  if (send(fd, req, strlen(req), 0) <= 0) {
    close(fd);
    return -1;
  }

  char buf[4096];
  size_t got = 0;
  while (got + 1 < sizeof(buf)) {
    ssize_t n = recv(fd, buf + got, sizeof(buf) - 1 - got, 0);
    if (n <= 0)
      break;
    got += (size_t)n;
  }
  close(fd);
  buf[got] = '\0';

  char *body = strstr(buf, "\r\n\r\n");
  if (!body)
    return -1;
  body += 4;
  if (!strstr(body, "status=active"))
    return -1;

  int ext_api = 1; /* Older firmware without ext_api key allows API */
  char *ea = strstr(body, "ext_api=");
  if (ea)
    ext_api = atoi(ea + 8);
  char *us = strstr(body, "users=");
  if (us && out_users)
    *out_users = atoi(us + 6);
  char *um = strstr(body, "users_max=");
  if (um && out_max)
    *out_max = atoi(um + 10);
  if (strstr(body, "offline=yes"))
    return -1;
  return ext_api;
}
static void kiwi_entry_clear(KiwiEntry *e) {
  free(e->name);
  free(e->loc);
  free(e->host);
  free(e->bands);
  free(e->antenna);
  memset(e, 0, sizeof(*e));
}

static void kiwi_list_free(KiwiList *list) {
  for (size_t i = 0; i < list->count; i++) {
    kiwi_entry_clear(&list->items[i]);
  }
  free(list->items);
  list->items = NULL;
  list->count = 0;
  list->cap = 0;
}

static int parse_host_port(const char *url, char **out_host, int *out_port) {
  if (!url || !*url)
    return 0;
  int is_https = (strncmp(url, "https://", 8) == 0 ||
                  strncmp(url, "wss://", 6) == 0);
  const char *p = strstr(url, "://");
  p = p ? (p + 3) : url;
  while (*p && isspace((unsigned char)*p))
    p++;
  const char *end = p;
  while (*end && *end != '/' && *end != '?' && *end != '#' &&
         !isspace((unsigned char)*end))
    end++;
  if (end == p)
    return 0;

  const char *host_start = p;
  const char *host_end = end;
  int port = is_https ? 443 : 8073;

  if (*p == '[') {
    const char *rb = memchr(p + 1, ']', (size_t)(end - (p + 1)));
    if (!rb)
      return 0;
    host_start = p + 1;
    host_end = rb;
    if (rb + 1 < end && rb[1] == ':') {
      long v = strtol(rb + 2, NULL, 10);
      if (v > 0 && v <= 65535)
        port = (int)v;
    }
  } else {
    const char *colon = memchr(p, ':', (size_t)(end - p));
    if (colon) {
      host_end = colon;
      long v = strtol(colon + 1, NULL, 10);
      if (v > 0 && v <= 65535)
        port = (int)v;
    }
  }

  size_t hlen = (size_t)(host_end - host_start);
  if (hlen == 0)
    return 0;
  char *host = (char *)malloc(hlen + 1);
  if (!host)
    return 0;
  memcpy(host, host_start, hlen);
  host[hlen] = '\0';
  *out_host = host;
  *out_port = port;
  return 1;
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

static void parse_kiwisdr_js(const char *text, size_t len, KiwiList *out) {
  const char *end = text + len;
  const char *scan = text;
  const char *start = NULL;
  while (scan < end) {
    const char *br = (const char *)memchr(scan, '[', (size_t)(end - scan));
    if (!br)
      return;
    const char *after = skip_ws(br + 1, end);
    if (after < end && *after == '{') {
      start = br;
      break;
    }
    scan = br + 1;
  }
  if (!start)
    return;
  const char *p = skip_ws(start + 1, end);
  while (p < end && *p != ']') {
    const char *outer_prev = p;
    if (*p != '{') {
      p = skip_json_value(p, end);
      p = skip_ws(p, end);
      if (p < end && *p == ',')
        p++;
      else if (p == outer_prev)
        p++;
      p = skip_ws(p, end);
      continue;
    }
    p++;
    KiwiEntry e;
    memset(&e, 0, sizeof(e));
    e.users_max = 4;
    char *raw_url = NULL;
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
        if (strcmp(key, "name") == 0) {
          free(e.name);
          e.name = sval;
          sval = NULL;
        } else if (strcmp(key, "loc") == 0) {
          free(e.loc);
          e.loc = sval;
          sval = NULL;
        } else if (strcmp(key, "url") == 0) {
          free(raw_url);
          raw_url = sval;
          sval = NULL;
        } else if (strcmp(key, "bands") == 0) {
          free(e.bands);
          e.bands = sval;
          sval = NULL;
        } else if (strcmp(key, "antenna") == 0) {
          free(e.antenna);
          e.antenna = sval;
          sval = NULL;
        } else if (strcmp(key, "users") == 0) {
          e.users = (int)strtol(sval, NULL, 10);
        } else if (strcmp(key, "users_max") == 0) {
          e.users_max = (int)strtol(sval, NULL, 10);
        } else if (strcmp(key, "snr") == 0) {
          e.snr = (int)strtol(sval, NULL, 10);
        } else if (strcmp(key, "offline") == 0) {
          e.offline = (strcmp(sval, "yes") == 0 || strcmp(sval, "true") == 0 ||
                       strcmp(sval, "1") == 0);
        } else if (strcmp(key, "no_api") == 0) {
          e.no_api = (strcmp(sval, "yes") == 0 || strcmp(sval, "true") == 0 ||
                      strcmp(sval, "1") == 0);
        } else if (strcmp(key, "ext_api") == 0) {
          if (strtol(sval, NULL, 10) <= 0)
            e.no_api = 1;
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
    else if (p <= outer_prev)
      p = outer_prev + 1;
    if (raw_url && parse_host_port(raw_url, &e.host, &e.port)) {
      if (!e.no_api && is_host_blocked(e.host, e.port))
        e.no_api = 1;
      if (!e.name)
        e.name = strdup(e.host);
      if (!e.loc)
        e.loc = strdup("");
      if (!e.bands)
        e.bands = strdup("");
      if (!e.antenna)
        e.antenna = strdup("");
      if (out->count == out->cap) {
        size_t ncap = out->cap ? out->cap * 2 : 128;
        KiwiEntry *tmp =
            (KiwiEntry *)realloc(out->items, ncap * sizeof(KiwiEntry));
        if (tmp) {
          out->items = tmp;
          out->cap = ncap;
        }
      }
      if (out->count < out->cap)
        out->items[out->count++] = e;
      else
        kiwi_entry_clear(&e);
    } else {
      kiwi_entry_clear(&e);
    }
    free(raw_url);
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
  int n = snprintf(buf, sz, "%s%s", home, KIWISDR_CACHE_REL);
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
    if (age >= 0 && age < KIWISDR_CACHE_TTL_SEC)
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
  if (sz <= 0 || (size_t)sz > KIWISDR_MAX_BODY) {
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
  if (b->len + add + 1 > KIWISDR_MAX_BODY)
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
static void maybe_free_dialog(KiwiDialog *dlg) {
  if (atomic_load(&dlg->destroyed) && !dlg->busy &&
      atomic_load(&dlg->active_probes) == 0) {
    g_free(dlg);
  }
}
static gboolean on_probe_item_done(gpointer data) {
  ProbeUpdate *u = (ProbeUpdate *)data;
  KiwiDialog *dlg = u->dlg;
  if (atomic_load(&dlg->destroyed) || atomic_load(&dlg->probe_gen) != u->gen) {
    free(u);
    return G_SOURCE_REMOVE;
  }
  if (u->ext_api == 0) {
    char pstr[16];
    snprintf(pstr, sizeof(pstr), "%d", u->port);
    ui_kiwisdr_mark_refused(u->host, pstr);
  }
  guint n = g_list_model_get_n_items(G_LIST_MODEL(dlg->store));
  if (u->store_idx < n) {
    KiwiRow *r =
        KIWI_ROW(g_list_model_get_item(G_LIST_MODEL(dlg->store), u->store_idx));
    if (r) {
      if (u->ext_api == 0) {
        r->no_api = 1;
      } else if (u->ext_api > 0) {
        r->api_verified = 1;
        if (u->users_max > 0) {
          r->users = u->users;
          r->users_max = u->users_max;
        }
      } else {
        r->offline = 1;
      }
      g_object_unref(r);
      gtk_filter_changed(dlg->filter, GTK_FILTER_CHANGE_DIFFERENT);
      if (dlg->auto_pick_pending && u->ext_api > 0 && u->users < u->users_max) {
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
  KiwiDialog *dlg = b->dlg;
  atomic_fetch_sub(&dlg->active_probes, 1);
  if (!atomic_load(&dlg->destroyed) && dlg->auto_pick_pending) {
    dlg->auto_pick_pending = 0;
    gtk_widget_set_sensitive(dlg->auto_btn, TRUE);
    gtk_label_set_text(GTK_LABEL(dlg->status_label),
                       "No responsive open-API KiwiSDR found");
  }
  free(b->targets);
  free(b);
  maybe_free_dialog(dlg);
  return G_SOURCE_REMOVE;
}
static void *probe_worker(void *arg) {
  ProbeBatch *b = (ProbeBatch *)arg;
  KiwiDialog *dlg = b->dlg;
  for (;;) {
    if (atomic_load(&dlg->destroyed) || atomic_load(&dlg->probe_gen) != b->gen)
      break;
    size_t idx = atomic_fetch_add(&b->next_idx, 1);
    if (idx >= b->count)
      break;
    ProbeTarget *t = &b->targets[idx];
    int users = 0, users_max = 0;
    int ext_api = probe_kiwi_http_status(t->host, t->port, &users, &users_max);
    if (atomic_load(&dlg->destroyed) || atomic_load(&dlg->probe_gen) != b->gen)
      break;
    ProbeUpdate *u = (ProbeUpdate *)calloc(1, sizeof(*u));
    if (u) {
      u->dlg = dlg;
      u->gen = b->gen;
      u->store_idx = t->store_idx;
      snprintf(u->host, sizeof(u->host), "%s", t->host);
      u->port = t->port;
      u->ext_api = ext_api;
      u->users = users;
      u->users_max = users_max;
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
static int cmp_probe_snr(const void *a, const void *b) {
  return ((const ProbeTarget *)b)->snr - ((const ProbeTarget *)a)->snr;
}
static void start_api_probe(KiwiDialog *dlg, size_t max_candidates) {
  int gen = atomic_fetch_add(&dlg->probe_gen, 1) + 1;
  guint n = g_list_model_get_n_items(G_LIST_MODEL(dlg->store));
  if (n == 0)
    return;
  ProbeTarget *all = (ProbeTarget *)calloc(n, sizeof(ProbeTarget));
  if (!all)
    return;
  size_t cnt = 0;
  for (guint i = 0; i < n; i++) {
    KiwiRow *r = KIWI_ROW(g_list_model_get_item(G_LIST_MODEL(dlg->store), i));
    if (r) {
      if (!r->offline && !r->no_api && r->users < r->users_max &&
          !r->api_verified) {
        snprintf(all[cnt].host, sizeof(all[cnt].host), "%s", r->host);
        all[cnt].port = r->port;
        all[cnt].snr = r->snr;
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
  qsort(all, cnt, sizeof(ProbeTarget), cmp_probe_snr);
  if (cnt > max_candidates)
    cnt = max_candidates;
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
  KiwiDialog *dlg = res->dlg;
  dlg->busy = 0;
  if (atomic_load(&dlg->destroyed)) {
    kiwi_list_free(&res->list);
    free(res);
    maybe_free_dialog(dlg);
    return G_SOURCE_REMOVE;
  }
  gtk_widget_set_sensitive(dlg->refresh_btn, TRUE);
  gtk_widget_set_sensitive(dlg->auto_btn, TRUE);
  g_list_store_remove_all(dlg->store);
  for (size_t i = 0; i < res->list.count; i++) {
    KiwiEntry *e = &res->list.items[i];
    KiwiRow *row = (KiwiRow *)g_object_new(KIWI_TYPE_ROW, NULL);
    row->name = g_strdup(e->name ? e->name : "");
    row->loc = g_strdup(e->loc ? e->loc : "");
    row->host = g_strdup(e->host ? e->host : "");
    row->port = e->port;
    row->users = e->users;
    row->users_max = e->users_max;
    row->snr = e->snr;
    row->offline = e->offline;
    row->no_api = e->no_api;
    row->bands = g_strdup(e->bands ? e->bands : "");
    row->antenna = g_strdup(e->antenna ? e->antenna : "");
    g_list_store_append(dlg->store, row);
    g_object_unref(row);
  }
  char msg[320];
  if (res->list.count > 0) {
    snprintf(msg, sizeof(msg), "%zu servers loaded%s — probing ext_api...",
             res->list.count, res->from_cache ? " (cached)" : "");
    start_api_probe(dlg, 48);
  } else if (res->err[0] != '\0') {
    snprintf(msg, sizeof(msg), "%s", res->err);
  } else {
    snprintf(msg, sizeof(msg), "No KiwiSDR servers returned");
  }
  gtk_label_set_text(GTK_LABEL(dlg->status_label), msg);
  kiwi_list_free(&res->list);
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
      parse_kiwisdr_js(body, blen, &res->list);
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
    curl_easy_setopt(curl, CURLOPT_URL, KIWISDR_LIST_URL);
    curl_easy_setopt(curl, CURLOPT_IPRESOLVE, CURL_IPRESOLVE_V4);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 8L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 25L);
    curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "CWSkimmer/1.0");
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &cb);
    CURLcode rc = curl_easy_perform(curl);
    long code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    if (rc != CURLE_OK || code < 200 || code >= 300 || !cb.data || cb.len <= 64) {
      free(cb.data);
      memset(&cb, 0, sizeof(cb));
      curl_easy_setopt(curl, CURLOPT_URL, KIWISDR_LIST_URL_FALLBACK);
      rc = curl_easy_perform(curl);
      curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    }
    if (rc == CURLE_OK && code >= 200 && code < 300 && cb.data && cb.len > 64) {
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
    parse_kiwisdr_js(body, blen, &res->list);
    if (res->list.count > 0)
      save_cache(body, blen);
    free(body);
    body = NULL;
  }
  if (res->list.count == 0) {
    body = load_cache(&blen, NULL);
    if (body) {
      parse_kiwisdr_js(body, blen, &res->list);
      if (res->list.count > 0)
        res->from_cache = 1;
      free(body);
    }
  }
  g_idle_add(on_fetch_done, res);
  return NULL;
}

static void start_refresh(KiwiDialog *dlg, int force_net) {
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
                     force_net ? "Refreshing KiwiSDR server list..."
                               : "Loading KiwiSDR server list...");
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
  KiwiRow *r = KIWI_ROW(item);
  KiwiDialog *dlg = (KiwiDialog *)ud;
  if (gtk_check_button_get_active(GTK_CHECK_BUTTON(dlg->open_only_check))) {
    if (r->offline || r->no_api || r->users >= r->users_max)
      return FALSE;
    if (!r->api_verified && r->host &&
        strstr(r->host, ".proxy.kiwisdr.com") != NULL)
      return FALSE;
  }
  const char *q = gtk_editable_get_text(GTK_EDITABLE(dlg->search_entry));
  if (q && *q) {
    return str_contains_ci(r->name, q) || str_contains_ci(r->loc, q) ||
           str_contains_ci(r->host, q) || str_contains_ci(r->antenna, q) ||
           str_contains_ci(r->bands, q);
  }
  return TRUE;
}
static int cmp_str(gconstpointer a, gconstpointer b, gpointer ud) {
  int col = GPOINTER_TO_INT(ud);
  const KiwiRow *ra = KIWI_ROW((gpointer)a);
  const KiwiRow *rb = KIWI_ROW((gpointer)b);
  const char *sa = (col == 0) ? ra->name : (col == 1 ? ra->loc : ra->host);
  const char *sb = (col == 0) ? rb->name : (col == 1 ? rb->loc : rb->host);
  return g_ascii_strcasecmp(sa ? sa : "", sb ? sb : "");
}
static int cmp_snr(gconstpointer a, gconstpointer b, gpointer ud) {
  (void)ud;
  return KIWI_ROW((gpointer)b)->snr - KIWI_ROW((gpointer)a)->snr;
}
static int cmp_free_slots(gconstpointer a, gconstpointer b, gpointer ud) {
  (void)ud;
  const KiwiRow *ra = KIWI_ROW((gpointer)a);
  const KiwiRow *rb = KIWI_ROW((gpointer)b);
  return (rb->users_max - rb->users) - (ra->users_max - ra->users);
}
static void on_filter_changed(GtkWidget *w, gpointer ud) {
  (void)w;
  KiwiDialog *dlg = (KiwiDialog *)ud;
  gtk_filter_changed(dlg->filter, GTK_FILTER_CHANGE_DIFFERENT);
}
static void on_refresh_clicked(GtkButton *btn, gpointer ud) {
  (void)btn;
  start_refresh((KiwiDialog *)ud, 1);
}
static void on_auto_pick_clicked(GtkButton *btn, gpointer ud) {
  (void)btn;
  KiwiDialog *dlg = (KiwiDialog *)ud;
  guint n = g_list_model_get_n_items(G_LIST_MODEL(dlg->store));
  KiwiRow *best = NULL;
  for (guint i = 0; i < n; i++) {
    KiwiRow *r = KIWI_ROW(g_list_model_get_item(G_LIST_MODEL(dlg->store), i));
    if (r) {
      if (r->api_verified && !r->offline && !r->no_api &&
          r->users < r->users_max) {
        if (!best || r->snr > best->snr) {
          if (best)
            g_object_unref(best);
          best = r;
          continue;
        }
      }
      g_object_unref(r);
    }
  }
  if (best) {
    if (dlg->on_select)
      dlg->on_select(best->host, best->port, dlg->user_data);
    g_object_unref(best);
    gtk_window_close(dlg->window);
    return;
  }
  dlg->auto_pick_pending = 1;
  gtk_widget_set_sensitive(dlg->auto_btn, FALSE);
  gtk_label_set_text(GTK_LABEL(dlg->status_label),
                     "Probing servers for open ext_api slot...");
  start_api_probe(dlg, 96);
}
static void activate_selected(KiwiDialog *dlg) {
  gpointer obj = gtk_single_selection_get_selected_item(dlg->selection);
  if (!obj)
    return;
  KiwiRow *r = KIWI_ROW(obj);
  if (dlg->on_select)
    dlg->on_select(r->host, r->port, dlg->user_data);
  gtk_window_close(dlg->window);
}
static void on_connect_clicked(GtkButton *btn, gpointer ud) {
  (void)btn;
  activate_selected((KiwiDialog *)ud);
}
static void on_row_activated(GtkColumnView *view, guint pos, gpointer ud) {
  (void)view;
  KiwiDialog *dlg = (KiwiDialog *)ud;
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
  KiwiRow *r = KIWI_ROW(gtk_list_item_get_item(item));
  GtkLabel *lbl = GTK_LABEL(gtk_list_item_get_child(item));
  char buf[320];
  switch (col) {
  case 0:
    if (r->no_api) {
      snprintf(buf, sizeof(buf), "[no-API] %s", r->name ? r->name : "");
      gtk_label_set_text(lbl, buf);
    } else if (r->api_verified) {
      snprintf(buf, sizeof(buf), "[OK] %s", r->name ? r->name : "");
      gtk_label_set_text(lbl, buf);
    } else {
      gtk_label_set_text(lbl, r->name ? r->name : "");
    }
    break;
  case 1:
    gtk_label_set_text(lbl, r->loc ? r->loc : "");
    break;
  case 2:
    snprintf(buf, sizeof(buf), "%d/%d", r->users, r->users_max);
    gtk_label_set_text(lbl, buf);
    break;
  case 3:
    snprintf(buf, sizeof(buf), "%d dB", r->snr);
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
  KiwiDialog *dlg = (KiwiDialog *)ud;
  atomic_store(&dlg->destroyed, 1);
  atomic_fetch_add(&dlg->probe_gen, 1);
  maybe_free_dialog(dlg);
  return FALSE;
}

void ui_kiwisdr_show_dialog(GtkWindow *parent, KiwiSdrSelectCb on_select,
                            void *user_data) {
  KiwiDialog *dlg = (KiwiDialog *)g_malloc0(sizeof(*dlg));
  dlg->on_select = on_select;
  dlg->user_data = user_data;
  atomic_init(&dlg->destroyed, 0);
  atomic_init(&dlg->probe_gen, 1);
  atomic_init(&dlg->active_probes, 0);
  GtkWidget *win = gtk_window_new();
  dlg->window = GTK_WINDOW(win);
  gtk_window_set_title(dlg->window, "Available KiwiSDR Servers");
  gtk_window_set_default_size(dlg->window, 860, 480);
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
  dlg->open_only_check = gtk_check_button_new_with_label("Open API slots only");
  gtk_check_button_set_active(GTK_CHECK_BUTTON(dlg->open_only_check), TRUE);
  g_signal_connect(dlg->open_only_check, "toggled",
                   G_CALLBACK(on_filter_changed), dlg);
  dlg->refresh_btn = gtk_button_new_with_label("Refresh");
  g_signal_connect(dlg->refresh_btn, "clicked", G_CALLBACK(on_refresh_clicked),
                   dlg);
  gtk_box_append(GTK_BOX(bar), dlg->search_entry);
  gtk_box_append(GTK_BOX(bar), dlg->open_only_check);
  gtk_box_append(GTK_BOX(bar), dlg->refresh_btn);
  gtk_box_append(GTK_BOX(root), bar);
  dlg->store = g_list_store_new(KIWI_TYPE_ROW);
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
  GtkColumnViewColumn *snr_col = make_col(
      "SNR", 3, 80, GTK_SORTER(gtk_custom_sorter_new(cmp_snr, NULL, NULL)));
  gtk_column_view_append_column(
      GTK_COLUMN_VIEW(cv), make_col("Station", 0, 260,
                                    GTK_SORTER(gtk_custom_sorter_new(
                                        cmp_str, GINT_TO_POINTER(0), NULL))));
  gtk_column_view_append_column(
      GTK_COLUMN_VIEW(cv), make_col("Location", 1, 180,
                                    GTK_SORTER(gtk_custom_sorter_new(
                                        cmp_str, GINT_TO_POINTER(1), NULL))));
  gtk_column_view_append_column(
      GTK_COLUMN_VIEW(cv),
      make_col("Users", 2, 80,
               GTK_SORTER(gtk_custom_sorter_new(cmp_free_slots, NULL, NULL))));
  gtk_column_view_append_column(GTK_COLUMN_VIEW(cv), snr_col);
  gtk_column_view_append_column(
      GTK_COLUMN_VIEW(cv), make_col("Host", 4, 210,
                                    GTK_SORTER(gtk_custom_sorter_new(
                                        cmp_str, GINT_TO_POINTER(2), NULL))));
  gtk_column_view_sort_by_column(GTK_COLUMN_VIEW(cv), snr_col,
                                 GTK_SORT_ASCENDING);
  GtkWidget *scroll = gtk_scrolled_window_new();
  gtk_widget_set_vexpand(scroll, TRUE);
  gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(scroll), cv);
  gtk_box_append(GTK_BOX(root), scroll);
  GtkWidget *footer = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
  dlg->status_label = gtk_label_new("");
  gtk_label_set_xalign(GTK_LABEL(dlg->status_label), 0.0f);
  gtk_widget_set_hexpand(dlg->status_label, TRUE);
  dlg->auto_btn = gtk_button_new_with_label("Auto-Connect Open API");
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
  KiwiSdrSelectCb after_select;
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
  ui_kiwisdr_show_dialog(parent, on_browse_selected, ud);
}
GtkWidget *ui_kiwisdr_create_browse_button(GtkEditable *host_entry,
                                           GtkEditable *port_entry,
                                           KiwiSdrSelectCb after_select,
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
