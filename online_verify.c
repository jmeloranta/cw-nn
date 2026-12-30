#define _POSIX_C_SOURCE 200809L
#include "online_verify.h"
#include "lua_post.h"
#include "telnet_spot.h"

#include <ctype.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifdef HAVE_LIBCURL
#include <curl/curl.h>
#endif

#define VERIFY_QUEUE_CAP 64
#define VERIFY_CACHE_CAP 1024
#define CACHE_TTL_SEC (7 * 24 * 3600)
#define ERR_TTL_SEC 3600

enum { CALL_UNKNOWN = 0, CALL_VALID = 1, CALL_INVALID = 2 };

typedef struct {
  DecoderState *state;
  DxSpot spot;
  double dial_khz_snap;
  int decode_hits;
} VerifyJob;

static void broadcast_spot_safe(DecoderState *state, const DxSpot *spot,
                                double dial_khz_snap) {
  if (!state || !spot)
    return;
  ma_mutex_lock(&state->state_mutex);
  double saved_dial = state->dial_khz;
  state->dial_khz = dial_khz_snap;
  telnet_spot_broadcast(state, spot);
  state->dial_khz = saved_dial;
  ma_mutex_unlock(&state->state_mutex);
}

typedef struct {
  char callsign[16];
  int status;
  time_t ts;
} CacheEntry;

static pthread_mutex_t g_q_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_q_cond = PTHREAD_COND_INITIALIZER;
static VerifyJob g_queue[VERIFY_QUEUE_CAP];
static int g_q_head = 0, g_q_tail = 0, g_q_count = 0;
static int g_running = 0, g_stop = 0;
static atomic_int g_enabled = 1;
static pthread_t g_thread;

static CacheEntry g_cache[VERIFY_CACHE_CAP];
static int g_cache_count = 0;
static char g_cache_path[544];

static const char *status_name(int st) {
  if (st == CALL_VALID)
    return "valid";
  if (st == CALL_INVALID)
    return "invalid";
  return "unknown";
}

static int pfx2_in_range(const char p2[2], const char *lo, const char *hi) {
  return memcmp(p2, lo, 2) >= 0 && memcmp(p2, hi, 2) <= 0;
}

static int is_hamdb_supported_call(const char *base) {
  if (!base || !base[0] || !base[1])
    return 0;
  char c1 = (char)toupper((unsigned char)base[0]);
  char c2 = (char)toupper((unsigned char)base[1]);
  char p2[2] = {c1, c2};

  /* United States: K, N, W, AA-AL */
  if (c1 == 'K' || c1 == 'N' || c1 == 'W' || pfx2_in_range(p2, "AA", "AL"))
    return 1;
  /* Canada: CF-CK, CY-CZ, VA-VG, VO, VX-VY, XJ-XO */
  if (pfx2_in_range(p2, "CF", "CK") || pfx2_in_range(p2, "CY", "CZ") ||
      pfx2_in_range(p2, "VA", "VG") || pfx2_in_range(p2, "VO", "VO") ||
      pfx2_in_range(p2, "VX", "VY") || pfx2_in_range(p2, "XJ", "XO"))
    return 1;
  /* Australia: AX, VH-VN, VZ */
  if (pfx2_in_range(p2, "AX", "AX") || pfx2_in_range(p2, "VH", "VN") ||
      pfx2_in_range(p2, "VZ", "VZ"))
    return 1;
  /* Germany: DA-DR */
  if (pfx2_in_range(p2, "DA", "DR"))
    return 1;
  /* Czech Republic: OK, OL */
  if (pfx2_in_range(p2, "OK", "OL"))
    return 1;

  return 0;
}

static void base_call_upper(const char *src, char out[16]) {
  size_t n = 0;
  const char *s1 = strchr(src, '/');
  if (s1) {
    size_t left_len = (size_t)(s1 - src);
    const char *s2 = strchr(s1 + 1, '/');
    size_t mid_len = s2 ? (size_t)(s2 - (s1 + 1)) : strlen(s1 + 1);
    if (left_len <= 3 && mid_len > left_len)
      src = s1 + 1;
  }
  while (src[n] && src[n] != '/' && n < 15) {
    out[n] = (char)toupper((unsigned char)src[n]);
    n++;
  }
  out[n] = '\0';
}

static int cache_lookup_locked(const char *call, time_t now) {
  for (int i = 0; i < g_cache_count; i++) {
    if (strcmp(g_cache[i].callsign, call) != 0)
      continue;
    time_t ttl =
        (g_cache[i].status == CALL_UNKNOWN) ? ERR_TTL_SEC : CACHE_TTL_SEC;
    if ((now - g_cache[i].ts) <= ttl)
      return g_cache[i].status;
  }
  return -1;
}

static void cache_store_locked(const char *call, int status, time_t now,
                               int persist) {
  int slot = -1;
  for (int i = 0; i < g_cache_count; i++) {
    if (strcmp(g_cache[i].callsign, call) == 0) {
      slot = i;
      break;
    }
  }
  if (slot < 0) {
    slot = (g_cache_count < VERIFY_CACHE_CAP) ? g_cache_count++
                                              : (int)(now % VERIFY_CACHE_CAP);
  }
  snprintf(g_cache[slot].callsign, sizeof(g_cache[slot].callsign), "%s", call);
  g_cache[slot].status = status;
  g_cache[slot].ts = now;
  if (persist && g_cache_path[0]) {
    FILE *fp = fopen(g_cache_path, "a");
    if (fp) {
      fprintf(fp, "%s %d %lld\n", call, status, (long long)now);
      fclose(fp);
    }
  }
}

#ifdef HAVE_LIBCURL
typedef struct {
  char buf[2048];
  size_t len;
} RespBuf;

static size_t write_cb(void *ptr, size_t size, size_t nmemb, void *userdata) {
  RespBuf *rb = (RespBuf *)userdata;
  size_t add = size * nmemb;
  size_t avail = sizeof(rb->buf) - 1 - rb->len;
  if (add > avail)
    add = avail;
  if (add > 0) {
    memcpy(rb->buf + rb->len, ptr, add);
    rb->len += add;
    rb->buf[rb->len] = '\0';
  }
  return size * nmemb;
}

static int query_hamdb(const char *call) {
  if (!is_hamdb_supported_call(call))
    return CALL_UNKNOWN;
  CURL *curl = curl_easy_init();
  if (!curl)
    return CALL_UNKNOWN;
  char url[128];
  snprintf(url, sizeof(url), "https://%s.%s/v1/%s/%s/%s", "api", "hamdb.org",
           call, "json", "cwskimmer");
  RespBuf rb = {{0}, 0};
  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &rb);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 3L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, 5L);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  CURLcode rc = curl_easy_perform(curl);
  curl_easy_cleanup(curl);
  if (rc != CURLE_OK || rb.len == 0)
    return CALL_UNKNOWN;
  if (strstr(rb.buf, "\"NOT_FOUND\"") != NULL)
    return CALL_INVALID;
  if (strstr(rb.buf, "\"status\":\"OK\"") != NULL ||
      strstr(rb.buf, "\"status\": \"OK\"") != NULL)
    return CALL_VALID;
  return CALL_UNKNOWN;
}
#else
static int query_hamdb(const char *call) {
  (void)call;
  return CALL_UNKNOWN;
}
#endif

static void *verify_worker(void *arg) {
  (void)arg;
  for (;;) {
    pthread_mutex_lock(&g_q_lock);
    while (g_q_count == 0 && !g_stop)
      pthread_cond_wait(&g_q_cond, &g_q_lock);
    if (g_stop) {
      g_q_head = g_q_tail = g_q_count = 0;
      pthread_mutex_unlock(&g_q_lock);
      break;
    }
    VerifyJob job = g_queue[g_q_head];
    g_q_head = (g_q_head + 1) % VERIFY_QUEUE_CAP;
    g_q_count--;
    pthread_mutex_unlock(&g_q_lock);

    int is_sp = (strcmp(job.spot.mode_tag, "S&P") == 0);
    char base[16];
    base_call_upper(job.spot.callsign, base);
    if (!is_hamdb_supported_call(base) || !cw_lua_should_online_verify(base)) {
      if (job.state && !is_sp)
        broadcast_spot_safe(job.state, &job.spot, job.dial_khz_snap);
      continue;
    }

    pthread_mutex_lock(&g_q_lock);
    int st = cache_lookup_locked(base, time(NULL));
    pthread_mutex_unlock(&g_q_lock);

    if (st < 0) {
      st = query_hamdb(base);
      pthread_mutex_lock(&g_q_lock);
      cache_store_locked(base, st, time(NULL), 1);
      pthread_mutex_unlock(&g_q_lock);
    }
    if (st == CALL_VALID) {
      printf("[HAMDB*] %s%s\n", base, is_sp ? " (S&P)" : "");
      fflush(stdout);
      if (job.state) {
        ma_mutex_lock(&job.state->state_mutex);
        if (!is_sp) {
          int lim = (job.state->spot_count < MAX_SPOTS) ? job.state->spot_count
                                                        : MAX_SPOTS;
          for (int k = 0; k < lim; k++) {
            if (strcmp(job.state->spots[k].callsign, job.spot.callsign) == 0)
              job.state->spots[k].in_db = 1;
          }
        }
        if (job.state->log_file) {
          fprintf(job.state->log_file, "[HAMDB*] %s%s\n", base,
                  is_sp ? " (S&P)" : "");
          fflush(job.state->log_file);
        }
        ma_mutex_unlock(&job.state->state_mutex);
      }
    }
    if (job.state && !is_sp &&
        cw_lua_filter_online_spot(job.spot.callsign, base, status_name(st),
                                  job.spot.snr_db, job.spot.wpm,
                                  job.spot.freq_hz, job.spot.mode_tag,
                                  job.decode_hits)) {
      broadcast_spot_safe(job.state, &job.spot, job.dial_khz_snap);
    }
  }
  return NULL;
}

void online_verify_init(void) {
  const char *dis = getenv("CWSKIMMER_NO_ONLINE_VERIFY");
  if (dis && dis[0] == '1')
    atomic_store(&g_enabled, 0);
  pthread_mutex_lock(&g_q_lock);
  if (g_running) {
    pthread_mutex_unlock(&g_q_lock);
    return;
  }
  const char *home = getenv("HOME");
  if (home && home[0]) {
    char dir[512];
    snprintf(dir, sizeof(dir), "%s/.cache", home);
    mkdir(dir, 0755);
    int pn = snprintf(g_cache_path, sizeof(g_cache_path),
                      "%s/cwskimmer_callcache.txt", dir);
    if (pn < 0 || (size_t)pn >= sizeof(g_cache_path))
      g_cache_path[0] = '\0';
    if (g_cache_path[0]) {
      FILE *fp = fopen(g_cache_path, "r");
      if (fp) {
        char call[16];
        int st = 0;
        long long ts = 0;
        while (fscanf(fp, "%15s %d %lld", call, &st, &ts) == 3) {
          if (is_hamdb_supported_call(call))
            cache_store_locked(call, st, (time_t)ts, 0);
        }
        fclose(fp);
      }
    }
  }
  g_stop = 0;
  if (pthread_create(&g_thread, NULL, verify_worker, NULL) == 0)
    g_running = 1;
  pthread_mutex_unlock(&g_q_lock);
}

void online_verify_enqueue(DecoderState *state, const DxSpot *sp,
                           int decode_hits) {
  if (!state || !sp)
    return;
  ma_mutex_lock(&state->state_mutex);
  double dial_snap = state->dial_khz;
  ma_mutex_unlock(&state->state_mutex);
  if (!atomic_load(&g_enabled)) {
    telnet_spot_broadcast(state, sp);
    return;
  }
  pthread_mutex_lock(&g_q_lock);
  if (!g_running) {
    pthread_mutex_unlock(&g_q_lock);
    telnet_spot_broadcast(state, sp);
    return;
  }
  if (g_q_count < VERIFY_QUEUE_CAP) {
    g_queue[g_q_tail].state = state;
    g_queue[g_q_tail].spot = *sp;
    g_queue[g_q_tail].dial_khz_snap = dial_snap;
    g_queue[g_q_tail].decode_hits = decode_hits;
    g_q_tail = (g_q_tail + 1) % VERIFY_QUEUE_CAP;
    g_q_count++;
    pthread_cond_signal(&g_q_cond);
    pthread_mutex_unlock(&g_q_lock);
  } else {
    pthread_mutex_unlock(&g_q_lock);
    telnet_spot_broadcast(state, sp);
  }
}

void online_verify_shutdown(void) {
  pthread_mutex_lock(&g_q_lock);
  if (!g_running) {
    pthread_mutex_unlock(&g_q_lock);
    return;
  }
  g_stop = 1;
  pthread_cond_broadcast(&g_q_cond);
  pthread_mutex_unlock(&g_q_lock);
  pthread_join(g_thread, NULL);
  pthread_mutex_lock(&g_q_lock);
  g_running = 0;
  pthread_mutex_unlock(&g_q_lock);
}

void online_verify_set_enabled(int enabled) {
  atomic_store(&g_enabled, enabled ? 1 : 0);
}

int online_verify_is_enabled(void) { return atomic_load(&g_enabled) != 0; }

void online_verify_get_stats(int *out_total, int *out_valid, int *out_invalid) {
  int total = 0, valid = 0, invalid = 0;
  pthread_mutex_lock(&g_q_lock);
  total = g_cache_count;
  for (int i = 0; i < g_cache_count; i++) {
    if (g_cache[i].status == CALL_VALID)
      valid++;
    else if (g_cache[i].status == CALL_INVALID)
      invalid++;
  }
  pthread_mutex_unlock(&g_q_lock);
  if (out_total)
    *out_total = total;
  if (out_valid)
    *out_valid = valid;
  if (out_invalid)
    *out_invalid = invalid;
}

void online_verify_clear_cache(void) {
  pthread_mutex_lock(&g_q_lock);
  g_cache_count = 0;
  if (g_cache_path[0])
    remove(g_cache_path);
  pthread_mutex_unlock(&g_q_lock);
}
