#define _POSIX_C_SOURCE 200809L
#include "calldb.h"
#include "spotter_internal.h"
#include "telnet_spot.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define SPOT_EXPIRY_SEC 600
#define RECENT_SPOT_HIST 256

typedef struct {
  char callsign[16];
  double freq_hz;
  time_t ts;
} RecentSpotEntry;

static time_t spot_times[MAX_SPOTS];
static RecentSpotEntry recent_hist[RECENT_SPOT_HIST];
static int recent_hist_head = 0;

static int was_recently_spotted(const char *call, double freq_hz, time_t now) {
  for (int i = 0; i < RECENT_SPOT_HIST; i++) {
    if (recent_hist[i].callsign[0] == '\0')
      continue;
    if ((now - recent_hist[i].ts) > SPOT_EXPIRY_SEC)
      continue;
    if (strcmp(recent_hist[i].callsign, call) == 0 &&
        fabs(recent_hist[i].freq_hz - freq_hz) < 260.0)
      return 1;
  }
  return 0;
}

static void remember_recent_spot(const char *call, double freq_hz, time_t now) {
  for (int i = 0; i < RECENT_SPOT_HIST; i++) {
    if (recent_hist[i].callsign[0] != '\0' &&
        strcmp(recent_hist[i].callsign, call) == 0 &&
        fabs(recent_hist[i].freq_hz - freq_hz) < 260.0) {
      recent_hist[i].ts = now;
      return;
    }
  }
  snprintf(recent_hist[recent_hist_head].callsign,
           sizeof(recent_hist[recent_hist_head].callsign), "%s", call);
  recent_hist[recent_hist_head].freq_hz = freq_hz;
  recent_hist[recent_hist_head].ts = now;
  recent_hist_head = (recent_hist_head + 1) % RECENT_SPOT_HIST;
}

static int is_near_duplicate_call(const char *a, const char *b) {
  size_t la = strlen(a), lb = strlen(b);
  if (la < 4 || lb < 4)
    return 0;
  if (la == lb) {
    if (calldb_count() > 0 && calldb_exists(a) && calldb_exists(b) &&
        strcmp(a, b) != 0)
      return 0;
    if (strcmp(a + la - 3, b + lb - 3) == 0)
      return 1;
    int diffs = 0;
    for (size_t i = 0; i < la; i++)
      if (a[i] != b[i])
        diffs++;
    return diffs == 1;
  }
  if (la == lb + 1)
    return (strcmp(a + 1, b) == 0 || strncmp(a, b, lb) == 0);
  if (lb == la + 1)
    return (strcmp(b + 1, a) == 0 || strncmp(b, a, la) == 0);
  return 0;
}

static int call_in_db_or_base(const char *call) {
  if (calldb_exists(call))
    return 1;
  const char *slash1 = strchr(call, '/');
  if (!slash1)
    return 0;
  const char *slash2 = strchr(slash1 + 1, '/');
  if (!slash2) {
    size_t left_len = (size_t)(slash1 - call);
    const char *right = slash1 + 1;
    size_t right_len = strlen(right);
    if (right_len > left_len && right_len >= 3)
      return calldb_exists(right);
    if (left_len >= 3 && left_len < 16) {
      char base[16];
      memcpy(base, call, left_len);
      base[left_len] = '\0';
      return calldb_exists(base);
    }
    return 0;
  }
  const char *segs[3] = {call, slash1 + 1, slash2 + 1};
  size_t slens[3] = {(size_t)(slash1 - call), (size_t)(slash2 - (slash1 + 1)),
                     strlen(slash2 + 1)};
  for (int i = 0; i < 3; i++) {
    if (slens[i] >= 3 && slens[i] < 16) {
      char base[16];
      memcpy(base, segs[i], slens[i]);
      base[slens[i]] = '\0';
      if (calldb_exists(base))
        return 1;
    }
  }
  return 0;
}

static int has_nearby_spot(const DecoderState *state, double freq_hz,
                           double tol_hz) {
  time_t now = time(NULL);
  int limit = (state->spot_count < MAX_SPOTS) ? state->spot_count : MAX_SPOTS;
  for (int i = 0; i < limit; i++) {
    if (spot_times[i] > 0 && (now - spot_times[i]) > SPOT_EXPIRY_SEC)
      continue;
    if (fabs(state->spots[i].freq_hz - freq_hz) < tol_hz)
      return 1;
  }
  return 0;
}

static int is_prog_tag(const char *t) {
  return (strcmp(t, "SOTA") == 0 || strcmp(t, "POTA") == 0 ||
          strcmp(t, "WWFF") == 0 || strcmp(t, "IOTA") == 0 ||
          strcmp(t, "BOTA") == 0);
}

static int is_cq_end_tok(const char *t) {
  return (strcmp(t, "TEST") == 0 || strcmp(t, "CQ") == 0 ||
          strcmp(t, "K") == 0 || strcmp(t, "Z") == 0 || strcmp(t, "PSE") == 0 ||
          strcmp(t, "AR") == 0);
}

static void parse_contest_exchange(char *const *tokens, int n_tok, int idx,
                                   char out_tag[16]) {
  snprintf(out_tag, 16, "QSO");
  if (idx + 1 >= n_tok)
    return;
  const char *t1 = tokens[idx + 1];
  if (strncmp(t1, "5NN", 3) != 0 && strncmp(t1, "599", 3) != 0)
    return;
  if (strlen(t1) > 3) {
    snprintf(out_tag, 16, "5NN %.6s", t1 + 3);
    return;
  }
  if (idx + 2 < n_tok) {
    const char *t2 = tokens[idx + 2];
    size_t l2 = strlen(t2);
    if (l2 >= 1 && l2 <= 5 && strcmp(t2, "TU") != 0 && strcmp(t2, "R") != 0 &&
        !spot_is_valid_callsign(t2))
      snprintf(out_tag, 16, "5NN %s", t2);
  }
}

static void record_spot(DecoderState *state, const StationTracker *st,
                        const char *call, const char *mode_tag,
                        int strong_ctx) {
  int in_db = call_in_db_or_base(call);
  if (state->strict_db && calldb_count() > 0 && !in_db)
    return;
  if (!in_db && calldb_count() > 0 && !strong_ctx) {
    if (strlen(call) < 4)
      return;
    int seen = 0;
    const char *p = st->rolling_text;
    size_t clen = strlen(call);
    while ((p = strstr(p, call)) != NULL) {
      seen++;
      p += clen;
    }
    if (seen < 2)
      return;
  }

  double freq_hz = st->kf_freq_hz;
  int wpm = (st->est_dot_ms > 1.0) ? (int)(1200.0 / st->est_dot_ms + 0.5) : 20;
  double sig = (st->peak_mag > st->env_high) ? st->peak_mag : st->env_high;
  double nf = (st->env_low > state->avg_noise_floor) ? st->env_low
                                                     : state->avg_noise_floor;
  if (nf < 0.25)
    nf = 0.25;
  double snr_ratio = sig / nf;
  int snr_db =
      (snr_ratio > 1.0) ? (int)(20.0 * log10(snr_ratio) - 12.0 + 0.5) : 1;
  if (snr_db < 1)
    snr_db = 1;
  if (snr_db > 60)
    snr_db = 60;

  time_t now = time(NULL);
  struct tm tm_buf;
  char ts[16];
  strftime(ts, sizeof(ts), "%H:%M:%S", localtime_r(&now, &tm_buf));

  int limit = (state->spot_count < MAX_SPOTS) ? state->spot_count : MAX_SPOTS;
  int upgrade_slot = -1;
  for (int i = 0; i < limit; i++) {
    if (spot_times[i] > 0 && (now - spot_times[i]) > SPOT_EXPIRY_SEC)
      continue;
    double df = fabs(state->spots[i].freq_hz - freq_hz);
    if (strcmp(state->spots[i].callsign, call) == 0 && df < 260.0) {
      state->spots[i].snr_db = snr_db;
      state->spots[i].wpm = wpm;
      snprintf(state->spots[i].time_str, sizeof(state->spots[i].time_str), "%s",
               ts);
      spot_times[i] = now;
      remember_recent_spot(call, freq_hz, now);
      if (strncmp(mode_tag, "5NN ", 4) == 0 || is_prog_tag(mode_tag))
        snprintf(state->spots[i].mode_tag, sizeof(state->spots[i].mode_tag),
                 "%s", mode_tag);
      return;
    }
    if (strcmp(state->spots[i].callsign, call) == 0 && df >= 260.0 &&
        state->spots[i].snr_db >= 25 && snr_db <= 10) {
      return;
    }
    size_t old_l = strlen(state->spots[i].callsign), new_l = strlen(call);
    int same_pfx = (df < 25.0 && old_l >= 4 && new_l >= 4 &&
                    strncmp(state->spots[i].callsign, call, 3) == 0);
    int both_distinct_db = (in_db && state->spots[i].in_db &&
                            strcmp(state->spots[i].callsign, call) != 0);
    if ((!both_distinct_db && df < 45.0 &&
         is_near_duplicate_call(state->spots[i].callsign, call)) ||
        (!both_distinct_db && same_pfx) || (!both_distinct_db && df < 18.0)) {
      if (in_db && new_l > old_l &&
          (!state->spots[i].in_db || (same_pfx && old_l == 4 && new_l >= 5))) {
        upgrade_slot = i;
        break;
      }
      return;
    }
    if (df < 45.0 && !in_db && state->spots[i].in_db)
      return;
  }
  if (upgrade_slot < 0 && was_recently_spotted(call, freq_hz, now)) {
    remember_recent_spot(call, freq_hz, now);
    return;
  }

  int slot =
      (upgrade_slot >= 0) ? upgrade_slot : (state->spot_count++ % MAX_SPOTS);
  DxSpot *sp = &state->spots[slot];
  snprintf(sp->callsign, sizeof(sp->callsign), "%s", call);
  snprintf(sp->mode_tag, sizeof(sp->mode_tag), "%s", mode_tag);
  snprintf(sp->time_str, sizeof(sp->time_str), "%s", ts);
  sp->freq_hz = freq_hz;
  sp->wpm = wpm;
  sp->snr_db = snr_db;
  sp->in_db = in_db;
  spot_times[slot] = now;
  remember_recent_spot(call, freq_hz, now);
  telnet_spot_broadcast(state, sp);

  const char *label = in_db ? "SPOT*" : "SPOT";
  if (state->dial_khz > 0.0) {
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
             "[%s] [%-5s] %-10s @ %8.2f kHz | %2d WPM | %2d dB SNR | %s", ts,
             label, call, state->dial_khz + (freq_hz / 1000.0), wpm, snr_db,
             mode_tag);
  } else {
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
             "[%s] [%-5s] %-10s @ %6.1f Hz | %2d WPM | %2d dB SNR | %s", ts,
             label, call, freq_hz, wpm, snr_db, mode_tag);
  }

  if (state->quiet_mode) {
    printf("%s\n", state->last_spot_banner);
    fflush(stdout);
  }
  if (state->log_file) {
    fprintf(state->log_file, "%s\n", state->last_spot_banner);
    fflush(state->log_file);
  }
  if (state->spot_file) {
    struct stat fst;
    if (fstat(fileno(state->spot_file), &fst) == 0 && fst.st_size == 0)
      fprintf(state->spot_file, "time,callsign,khz,wpm,snr_db,mode,in_db\n");
    double khz = (state->dial_khz > 0.0) ? (state->dial_khz + freq_hz / 1000.0)
                                         : (freq_hz / 1000.0);
    fprintf(state->spot_file, "%s,%s,%.2f,%d,%d,%s,%d\n", ts, call, khz, wpm,
            snr_db, mode_tag, in_db);
    fflush(state->spot_file);
  }
}

void spotter_process_station_text(DecoderState *state, StationTracker *st) {
  if (!state || !st || !st->verified || st->text_len < 6)
    return;

  int tlen_raw =
      (st->text_len > TEXT_VIEW_LEN) ? TEXT_VIEW_LEN : st->text_len;
  char buf[TEXT_VIEW_LEN + 1];
  memcpy(buf, st->rolling_text, (size_t)tlen_raw);
  buf[tlen_raw] = '\0';

  int start_tok = (tlen_raw >= TEXT_VIEW_LEN && buf[0] != ' ') ? 1 : 0;

  char *tokens[64];
  int n_tok = 0;
  char *saveptr = NULL, *p = strtok_r(buf, " ", &saveptr);
  while (p && n_tok < 64) {
    tokens[n_tok++] = p;
    p = strtok_r(NULL, " ", &saveptr);
  }

  int ended_space =
      (tlen_raw > 0 && st->rolling_text[tlen_raw - 1] == ' ');
  for (int i = start_tok; i < n_tok - 1; i++) {
    int next_done = (i + 1 < n_tok - 1) || ended_space;
    if (spot_is_valid_callsign(tokens[i])) {
      int in_db = call_in_db_or_base(tokens[i]);
      int hits = 0;
      for (int k = start_tok; k < n_tok; k++)
        if (strcmp(tokens[k], tokens[i]) == 0)
          hits++;
      if ((strcmp(tokens[i + 1], "TEST") == 0 ||
           strcmp(tokens[i + 1], "QRZ?") == 0) &&
          ((in_db && (strlen(tokens[i]) >= 4 || hits >= 2)) ||
           (!in_db && hits >= 2))) {
        record_spot(state, st, tokens[i], "TEST", 1);
        continue;
      }
      if (in_db && next_done && i <= start_tok + 1 &&
          strcmp(tokens[i + 1], tokens[i]) == 0 &&
          (i == start_tok || strcmp(tokens[i - 1], "DE") != 0) &&
          !has_nearby_spot(state, st->kf_freq_hz, 32.0)) {
        record_spot(state, st, tokens[i], "TEST", 1);
        continue;
      }
      int followed_by_rst = (strncmp(tokens[i + 1], "5NN", 3) == 0 ||
                             strncmp(tokens[i + 1], "599", 3) == 0);
      if (in_db && hits >= 2 && !followed_by_rst &&
          (i == start_tok || strcmp(tokens[i - 1], "DE") != 0) &&
          !has_nearby_spot(state, st->kf_freq_hz, 32.0)) {
        record_spot(state, st, tokens[i], "QSO", 1);
        continue;
      }
    }
    if (next_done && strcmp(tokens[i], "TU") == 0 &&
        spot_is_valid_callsign(tokens[i + 1]) &&
        call_in_db_or_base(tokens[i + 1]) &&
        !has_nearby_spot(state, st->kf_freq_hz, 32.0) &&
        (i + 2 >= n_tok || (strncmp(tokens[i + 2], "5NN", 3) != 0 &&
                            strncmp(tokens[i + 2], "599", 3) != 0))) {
      record_spot(state, st, tokens[i + 1], "TEST", 1);
      continue;
    }
    if (next_done && strcmp(tokens[i], "DE") == 0 &&
        (i == start_tok || spot_is_valid_callsign(tokens[i - 1])) &&
        spot_is_valid_callsign(tokens[i + 1]) &&
        call_in_db_or_base(tokens[i + 1])) {
      char xtag[16];
      parse_contest_exchange(tokens, n_tok, i + 1, xtag);
      record_spot(state, st, tokens[i + 1], xtag, 1);
      continue;
    }
    int is_cq =
        (strcmp(tokens[i], "CQ") == 0 || strcmp(tokens[i], "TEST") == 0 ||
         strcmp(tokens[i], "QRZ?") == 0);
    if (!is_cq)
      continue;
    if (strcmp(tokens[i], "TEST") == 0 && i > start_tok &&
        has_nearby_spot(state, st->kf_freq_hz, 32.0))
      continue;
    int cand_idx = i + 1, skipped = 0, has_de = 0;
    const char *tag = (strcmp(tokens[i], "TEST") == 0) ? "TEST" : "CQ";
    while (cand_idx < n_tok && skipped < 6) {
      size_t tlen = strlen(tokens[cand_idx]);
      if (strcmp(tokens[cand_idx], "DE") == 0 ||
          (!spot_is_valid_callsign(tokens[cand_idx]) && tlen >= 3 &&
           strcmp(tokens[cand_idx] + tlen - 2, "DE") == 0)) {
        has_de = 1;
        cand_idx++;
        break;
      }
      if (strcmp(tokens[cand_idx], "CQ") == 0 ||
          strcmp(tokens[cand_idx], "TEST") == 0 ||
          (!spot_is_valid_callsign(tokens[cand_idx]) &&
           strncmp(tokens[cand_idx], "CQ", 2) == 0) ||
          spot_is_cq_modifier(tokens[cand_idx])) {
        if (is_prog_tag(tokens[cand_idx]))
          tag = tokens[cand_idx];
        cand_idx++;
        skipped++;
      } else
        break;
    }
    if (cand_idx >= n_tok || !spot_is_valid_callsign(tokens[cand_idx]))
      continue;
    const char *cand = tokens[cand_idx];
    if (cand_idx + 1 < n_tok && (strcmp(tokens[cand_idx + 1], "5NN") == 0 ||
                                 strcmp(tokens[cand_idx + 1], "599") == 0))
      continue;
    int confirmed = 0, has_end = 0, prog = is_prog_tag(tag);
    int at_word_end = (cand_idx < n_tok - 1) || ended_space;
    if (cand_idx + 1 < n_tok && is_prog_tag(tokens[cand_idx + 1])) {
      tag = tokens[cand_idx + 1];
      prog = 1;
      confirmed = 1;
      has_end = 1;
    }
    if (cand_idx + 1 < n_tok && strcmp(tokens[cand_idx + 1], cand) == 0)
      confirmed = 1;
    if (cand_idx + 1 < n_tok && is_cq_end_tok(tokens[cand_idx + 1])) {
      confirmed = 1;
      has_end = 1;
    }
    if (cand_idx > start_tok && strcmp(tokens[cand_idx - 1], cand) == 0)
      confirmed = 1;
    if (cand_idx + 2 < n_tok && strcmp(tokens[cand_idx + 1], "CQ") == 0 &&
        strcmp(tokens[cand_idx + 2], "TEST") == 0)
      confirmed = 1;
    if (prog && at_word_end) {
      confirmed = 1;
      has_end = 1;
    }
    if (!confirmed && call_in_db_or_base(cand)) {
      int hits = 0;
      for (int k = start_tok; k < n_tok; k++)
        if (strcmp(tokens[k], cand) == 0)
          hits++;
      if (hits >= 2 || (cand_idx == n_tok - 1 && at_word_end) ||
          (i > start_tok && (strcmp(tokens[i - 1], "TU") == 0 ||
                             strcmp(tokens[i - 1], "R") == 0)))
        confirmed = 1;
    }
    if (confirmed) {
      record_spot(state, st, cand, tag,
                  (has_de && has_end) || (prog && at_word_end));
    } else if (cand_idx + 2 < n_tok &&
               spot_is_valid_callsign(tokens[cand_idx + 1]) &&
               is_cq_end_tok(tokens[cand_idx + 2]) &&
               (call_in_db_or_base(tokens[cand_idx + 1]) ||
                (has_de &&
                 is_near_duplicate_call(cand, tokens[cand_idx + 1])))) {
      record_spot(state, st, tokens[cand_idx + 1], tag, 1);
    }
  }
}
