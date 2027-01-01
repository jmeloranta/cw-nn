#define _POSIX_C_SOURCE 200809L
#include "calldb.h"
#include <ctype.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_CALL_LEN 16

static int edit_dist_bounded(const char *a, int la, const char *b, int lb,
                             int max_d);

const char *encode_symbol(char c);

static pthread_rwlock_t db_rwlock = PTHREAD_RWLOCK_INITIALIZER;
static char (*db_calls)[MAX_CALL_LEN] = NULL;
static int db_count = 0;
static int db_cap = 0;

static int cmp_calls(const void *a, const void *b) {
  return strcmp((const char *)a, (const char *)b);
}

static int morse_char_dist1(char a, char b) {
  if (a == b)
    return 0;
  const char *ma = encode_symbol(a), *mb = encode_symbol(b);
  if (!ma || !mb)
    return 99;
  int la = (int)strlen(ma), lb = (int)strlen(mb);
  int ldiff = (la > lb) ? (la - lb) : (lb - la);
  int ed = edit_dist_bounded(ma, la, mb, lb, 2);
  if (ed > 2)
    return 99;
  return ed * 2 + ldiff;
}

static void normalize_call(const char *src, char *dst, size_t cap) {
  size_t j = 0;
  for (size_t i = 0; src[i] != '\0' && j + 1 < cap; i++) {
    unsigned char c = (unsigned char)src[i];
    if (isalnum(c) || c == '/')
      dst[j++] = (char)toupper(c);
  }
  dst[j] = '\0';
}

static int lookup_slash_segments(const char *norm) {
  const char *p = norm;
  while (*p != '\0') {
    const char *sl = strchr(p, '/');
    size_t len = sl ? (size_t)(sl - p) : strlen(p);
    if (len >= 3 && len < MAX_CALL_LEN) {
      char seg[MAX_CALL_LEN] = {0};
      memcpy(seg, p, len);
      if (bsearch(seg, db_calls, (size_t)db_count, MAX_CALL_LEN, cmp_calls) !=
          NULL)
        return 1;
    }
    if (!sl)
      break;
    p = sl + 1;
  }
  return 0;
}

static int encode_morse_seq(const char *w, char *out, size_t cap) {
  size_t p = 0;
  for (size_t i = 0; w[i] != '\0'; i++) {
    const char *s = encode_symbol(w[i]);
    if (!s)
      return 0;
    size_t sl = strlen(s);
    if (p + sl >= cap)
      return 0;
    memcpy(out + p, s, sl);
    p += sl;
  }
  out[p] = '\0';
  return (int)p;
}

static int edit_dist_bounded(const char *a, int la, const char *b, int lb,
                             int max_d) {
  if (la - lb > max_d || lb - la > max_d)
    return max_d + 1;
  int dp[48];
  if (lb >= 48)
    return max_d + 1;
  for (int j = 0; j <= lb; j++)
    dp[j] = j;
  for (int i = 1; i <= la; i++) {
    int prev = dp[0], row_min = i;
    dp[0] = i;
    for (int j = 1; j <= lb; j++) {
      int tmp = dp[j];
      int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      int v = prev + cost;
      if (dp[j] + 1 < v)
        v = dp[j] + 1;
      if (dp[j - 1] + 1 < v)
        v = dp[j - 1] + 1;
      dp[j] = v;
      prev = tmp;
      if (v < row_min)
        row_min = v;
    }
    if (row_min > max_d)
      return max_d + 1;
  }
  return dp[lb];
}

int calldb_load(const char *path) {
  if (!path || path[0] == '\0') {
    calldb_free();
    return -1;
  }
  FILE *fp = fopen(path, "r");
  if (!fp && strcmp(path, "MASTER.SCP") == 0) {
    const char *fallbacks[] = {"master.scp", "../MASTER.SCP", "../master.scp",
                               "data/MASTER.SCP"};
    for (size_t k = 0; k < 4 && !fp; k++)
      fp = fopen(fallbacks[k], "r");
  }
  if (!fp) {
    calldb_free();
    return -1;
  }

  int new_cap = 65536, new_count = 0;
  char (*new_calls)[MAX_CALL_LEN] = malloc((size_t)new_cap * MAX_CALL_LEN);
  if (!new_calls) {
    fclose(fp);
    calldb_free();
    return -1;
  }
  char line[128];
  while (fgets(line, sizeof(line), fp)) {
    char *p = line;
    while (*p == ' ' || *p == '\t')
      p++;
    if (*p == '#' || *p == ';' || *p == '\r' || *p == '\n' || *p == '\0')
      continue;
    char norm[MAX_CALL_LEN] = {0};
    normalize_call(p, norm, sizeof(norm));
    if (strlen(norm) < 3)
      continue;
    if (new_count >= new_cap) {
      int next_cap = new_cap * 2;
      char (*tmp)[MAX_CALL_LEN] =
          realloc(new_calls, (size_t)next_cap * MAX_CALL_LEN);
      if (!tmp)
        break;
      new_calls = tmp;
      new_cap = next_cap;
    }
    memcpy(new_calls[new_count++], norm, MAX_CALL_LEN);
  }
  fclose(fp);

  if (new_count > 1) {
    qsort(new_calls, (size_t)new_count, MAX_CALL_LEN, cmp_calls);
    int unique = 1;
    for (int i = 1; i < new_count; i++) {
      if (strcmp(new_calls[i], new_calls[unique - 1]) != 0) {
        if (unique != i)
          memcpy(new_calls[unique], new_calls[i], MAX_CALL_LEN);
        unique++;
      }
    }
    new_count = unique;
  }

  pthread_rwlock_wrlock(&db_rwlock);
  char (*old_calls)[MAX_CALL_LEN] = db_calls;
  db_calls = new_calls;
  db_count = new_count;
  db_cap = new_cap;
  pthread_rwlock_unlock(&db_rwlock);
  free(old_calls);
  return new_count;
}

int calldb_exists(const char *callsign) {
  if (!callsign)
    return 0;
  char norm[MAX_CALL_LEN] = {0};
  normalize_call(callsign, norm, sizeof(norm));
  if (strlen(norm) < 3)
    return 0;
  pthread_rwlock_rdlock(&db_rwlock);
  int found = 0;
  if (db_calls && db_count > 0) {
    if (bsearch(norm, db_calls, (size_t)db_count, MAX_CALL_LEN, cmp_calls) !=
        NULL)
      found = 1;
    else if (strchr(norm, '/') != NULL)
      found = lookup_slash_segments(norm);
  }
  pthread_rwlock_unlock(&db_rwlock);
  return found;
}

int calldb_has_prefix(const char *prefix) {
  if (!prefix)
    return 0;
  char norm[MAX_CALL_LEN] = {0};
  normalize_call(prefix, norm, sizeof(norm));
  size_t plen = strlen(norm);
  if (plen < 2 || plen >= MAX_CALL_LEN)
    return 0;
  pthread_rwlock_rdlock(&db_rwlock);
  int found = 0;
  if (db_calls && db_count > 0) {
    int lo = 0, hi = db_count;
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      if (strncmp(db_calls[mid], norm, plen) < 0)
        lo = mid + 1;
      else
        hi = mid;
    }
    found = (lo < db_count && strncmp(db_calls[lo], norm, plen) == 0) ? 1 : 0;
  }
  pthread_rwlock_unlock(&db_rwlock);
  return found;
}

static int try_split_digit_delete(const char *cand, size_t len, char *out_call,
                                  size_t cap) {
  int hits = 0;
  char best[MAX_CALL_LEN] = {0}, del[MAX_CALL_LEN] = {0};
  for (size_t pos = 1; pos + 1 < len; pos++) {
    if (!isdigit((unsigned char)cand[pos]))
      continue;
    if (!isdigit((unsigned char)cand[pos - 1]) &&
        !isdigit((unsigned char)cand[pos + 1]))
      continue;
    memset(del, 0, sizeof(del));
    memcpy(del, cand, pos);
    memcpy(del + pos, cand + pos + 1, len - pos - 1);
    if (bsearch(del, db_calls, (size_t)db_count, MAX_CALL_LEN, cmp_calls) !=
        NULL) {
      if (++hits == 1)
        memcpy(best, del, MAX_CALL_LEN);
      else if (strcmp(best, del) != 0)
        return 0;
    }
  }
  if (hits == 1) {
    snprintf(out_call, cap, "%s", best);
    return 1;
  }
  if (len >= 6 && isalpha((unsigned char)cand[0]) &&
      isalpha((unsigned char)cand[1]) && isdigit((unsigned char)cand[2]) &&
      isdigit((unsigned char)cand[3])) {
    hits = 0;
    for (size_t pos = 3; pos + 1 < len; pos++) {
      memset(del, 0, sizeof(del));
      memcpy(del, cand, pos);
      memcpy(del + pos, cand + pos + 2, len - pos - 2);
      if (strlen(del) >= 4 && bsearch(del, db_calls, (size_t)db_count,
                                      MAX_CALL_LEN, cmp_calls) != NULL) {
        if (++hits == 1)
          memcpy(best, del, MAX_CALL_LEN);
        else if (strcmp(best, del) != 0)
          return 0;
      }
    }
    if (hits == 1) {
      snprintf(out_call, cap, "%s", best);
      return 1;
    }
  }
  return 0;
}
static int calldb_suggest_1char_locked(const char *call, char *out_call,
                                       size_t cap) {
  if (!db_calls || db_count <= 0 || !call || !out_call || cap < 2)
    return 0;
  char cand[MAX_CALL_LEN] = {0};
  normalize_call(call, cand, sizeof(cand));
  size_t len = strlen(cand);
  if (len < 4 || len > 7 || strchr(cand, '/') != NULL)
    return 0;

  int hits = 0, best_dist = 5, best_pos = -1;
  char best[MAX_CALL_LEN] = {0};
  for (size_t pos = 0; pos < len; pos++) {
    char orig = cand[pos];
    const char *pool = isdigit((unsigned char)orig)
                           ? "0123456789"
                           : "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    for (const char *p = pool; *p != '\0'; p++) {
      int d = morse_char_dist1(orig, *p);
      if (*p == orig || d > best_dist)
        continue;
      cand[pos] = *p;
      if (bsearch(cand, db_calls, (size_t)db_count, MAX_CALL_LEN, cmp_calls) !=
          NULL) {
        if (d < best_dist || (d == best_dist && pos >= 1 && best_pos == 0)) {
          best_dist = d;
          best_pos = (int)pos;
          memcpy(best, cand, MAX_CALL_LEN);
          hits = 1;
        } else if (d == best_dist && ((pos >= 1) == (best_pos >= 1))) {
          hits++;
        }
      }
    }
    cand[pos] = orig;
  }
  if (hits == 1 && best[0] != '\0') {
    snprintf(out_call, cap, "%s", best);
    return 1;
  }
  return try_split_digit_delete(cand, len, out_call, cap);
}

int calldb_suggest_1char(const char *call, char *out_call, size_t cap) {
  pthread_rwlock_rdlock(&db_rwlock);
  int rc = calldb_suggest_1char_locked(call, out_call, cap);
  pthread_rwlock_unlock(&db_rwlock);
  return rc;
}

static int calldb_suggest_morse_locked(const char *call, char *out_call,
                                       size_t cap) {
  if (!db_calls || db_count <= 0 || !call || !out_call || cap < 2)
    return 0;
  char cand[MAX_CALL_LEN] = {0}, m_in[48], m_db[48], best[MAX_CALL_LEN] = {0};
  normalize_call(call, cand, sizeof(cand));
  size_t clen = strlen(cand);
  if (clen < 4 || clen > 8 || strchr(cand, '/') != NULL)
    return 0;
  int l_in = encode_morse_seq(cand, m_in, sizeof(m_in));
  if (l_in < 10)
    return 0;

  int lo = 0, hi = db_count;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (strncmp(db_calls[mid], cand, 1) < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  int best_d = 3, hits = 0;
  for (int i = lo; i < db_count && strncmp(db_calls[i], cand, 1) == 0; i++) {
    size_t dlen = strlen(db_calls[i]);
    if (dlen < 4 || dlen > 7 || strchr(db_calls[i], '/') != NULL)
      continue;
    int l_db = encode_morse_seq(db_calls[i], m_db, sizeof(m_db));
    if (l_db < 10)
      continue;
    int d = edit_dist_bounded(m_in, l_in, m_db, l_db, best_d);
    if (d < best_d) {
      best_d = d;
      memcpy(best, db_calls[i], MAX_CALL_LEN);
      hits = 1;
    } else if (d == best_d)
      hits++;
  }
  if (hits == 1 && best[0] != '\0') {
    snprintf(out_call, cap, "%s", best);
    return 1;
  }
  return 0;
}

int calldb_suggest_morse(const char *call, char *out_call, size_t cap) {
  pthread_rwlock_rdlock(&db_rwlock);
  int rc = calldb_suggest_morse_locked(call, out_call, cap);
  pthread_rwlock_unlock(&db_rwlock);
  return rc;
}

int calldb_count(void) {
  pthread_rwlock_rdlock(&db_rwlock);
  int c = db_count;
  pthread_rwlock_unlock(&db_rwlock);
  return c;
}

void calldb_free(void) {
  pthread_rwlock_wrlock(&db_rwlock);
  char (*old_calls)[MAX_CALL_LEN] = db_calls;
  db_calls = NULL;
  db_count = 0;
  db_cap = 0;
  pthread_rwlock_unlock(&db_rwlock);
  free(old_calls);
}
