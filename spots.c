#define _POSIX_C_SOURCE 200809L
#include "calldb.h"
#include "lua_post.h"
#include "online_verify.h"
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
  double rf_khz;
  int snr_db;
  time_t ts;
} RecentSpotEntry;

static inline double spot_rf_khz(const DecoderState *state, double freq_hz) {
  return (state && state->dial_khz > 0.0)
             ? (state->dial_khz + freq_hz / 1000.0)
             : (-freq_hz / 1000.0);
}

static time_t spot_times[MAX_SPOTS];
static RecentSpotEntry recent_hist[RECENT_SPOT_HIST];
static int recent_hist_head = 0;
static RecentSpotEntry recent_sp_hist[RECENT_SPOT_HIST];
static int recent_sp_head = 0;
static time_t wav_epoch_base = 0;

static int call_in_db_or_base(const char *call);

static int was_recently_in(const RecentSpotEntry *arr, const char *call,
                           double rf_khz, time_t now) {
  for (int i = 0; i < RECENT_SPOT_HIST; i++) {
    if (arr[i].callsign[0] == '\0')
      continue;
    if ((now - arr[i].ts) > SPOT_EXPIRY_SEC)
      continue;
    if (strcmp(arr[i].callsign, call) == 0 &&
        fabs(arr[i].rf_khz - rf_khz) < 0.26)
      return 1;
  }
  return 0;
}

static void remember_recent_in(RecentSpotEntry *arr, int *head,
                               const char *call, double rf_khz, time_t now) {
  for (int i = 0; i < RECENT_SPOT_HIST; i++) {
    if (arr[i].callsign[0] != '\0' && strcmp(arr[i].callsign, call) == 0 &&
        fabs(arr[i].rf_khz - rf_khz) < 0.26) {
      arr[i].ts = now;
      return;
    }
  }
  snprintf(arr[*head].callsign, sizeof(arr[*head].callsign), "%s", call);
  arr[*head].rf_khz = rf_khz;
  arr[*head].ts = now;
  *head = (*head + 1) % RECENT_SPOT_HIST;
}

static int was_recently_spotted(const char *call, double rf_khz, int snr_db,
                                time_t now) {
  for (int i = 0; i < RECENT_SPOT_HIST; i++) {
    if (recent_hist[i].callsign[0] == '\0')
      continue;
    if ((now - recent_hist[i].ts) > SPOT_EXPIRY_SEC)
      continue;
    if (strcmp(recent_hist[i].callsign, call) == 0 &&
        fabs(recent_hist[i].rf_khz - rf_khz) < 50.0) {
      if (fabs(recent_hist[i].rf_khz - rf_khz) < 0.26)
        return 1;
      if (recent_hist[i].snr_db >= snr_db)
        return 1;
    }
    size_t hl = strlen(recent_hist[i].callsign), cl = strlen(call);
    if (hl >= 4 && cl >= 4 &&
        strcmp(recent_hist[i].callsign + hl - 3, call + cl - 3) == 0 &&
        strcmp(call + cl - 2, "HQ") == 0 &&
        isdigit((unsigned char)call[cl - 3]) &&
        recent_hist[i].snr_db - snr_db >= 12) {
      return 1;
    }
  }
  return 0;
}

static void remember_recent_spot(const char *call, double rf_khz, int snr_db,
                                 time_t now) {
  for (int i = 0; i < RECENT_SPOT_HIST; i++) {
    if (recent_hist[i].callsign[0] != '\0' &&
        strcmp(recent_hist[i].callsign, call) == 0 &&
        fabs(recent_hist[i].rf_khz - rf_khz) < 0.26) {
      recent_hist[i].ts = now;
      if (snr_db > recent_hist[i].snr_db)
        recent_hist[i].snr_db = snr_db;
      return;
    }
  }
  snprintf(recent_hist[recent_hist_head].callsign,
           sizeof(recent_hist[recent_hist_head].callsign), "%s", call);
  recent_hist[recent_hist_head].rf_khz = rf_khz;
  recent_hist[recent_hist_head].snr_db = snr_db;
  recent_hist[recent_hist_head].ts = now;
  recent_hist_head = (recent_hist_head + 1) % RECENT_SPOT_HIST;
}

static int was_recently_sp(const char *call, double rf_khz, time_t now) {
  return was_recently_in(recent_sp_hist, call, rf_khz, now);
}

static void remember_recent_sp(const char *call, double rf_khz, time_t now) {
  remember_recent_in(recent_sp_hist, &recent_sp_head, call, rf_khz, now);
}

static int is_near_duplicate_call(const char *a, const char *b) {
  size_t la = strlen(a), lb = strlen(b);
  if (la < 4 || lb < 4)
    return 0;
  if (la == lb) {
    if (calldb_count() > 0 && call_in_db_or_base(a) && call_in_db_or_base(b) &&
        strcmp(a, b) != 0)
      return 0;
    if (la >= 5 && strcmp(a + la - 3, b + lb - 3) == 0)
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

void spotter_clear_history(void) {
  memset(spot_times, 0, sizeof(spot_times));
  memset(recent_hist, 0, sizeof(recent_hist));
  recent_hist_head = 0;
  memset(recent_sp_hist, 0, sizeof(recent_sp_hist));
  recent_sp_head = 0;
  wav_epoch_base = 0;
}

static time_t spotter_now(const DecoderState *state) {
  if (state && state->is_wav_mode) {
    if (wav_epoch_base == 0)
      wav_epoch_base = time(NULL);
    return wav_epoch_base + (time_t)(state->frame_count / 200);
  }
  return time(NULL);
}

static int has_nearby_spot(const DecoderState *state, double freq_hz,
                           double tol_hz, int cand_in_db, const char *call) {
  time_t now = spotter_now(state);
  int limit = (state->spot_count < MAX_SPOTS) ? state->spot_count : MAX_SPOTS;
  size_t clen = call ? strlen(call) : 0;
  int cand_is_hq = (clen >= 4 && strcmp(call + clen - 2, "HQ") == 0);
  for (int i = 0; i < limit; i++) {
    if (spot_times[i] > 0 && (now - spot_times[i]) > SPOT_EXPIRY_SEC)
      continue;
    if (cand_is_hq && clen >= 4 && fabs(state->spots[i].freq_hz - freq_hz) <= 3500.0) {
      size_t plen = strlen(state->spots[i].callsign);
      if (plen >= 4 && strcmp(state->spots[i].callsign + plen - 3, call + clen - 3) == 0 &&
          strcmp(state->spots[i].callsign, call) != 0 &&
          state->spots[i].snr_db >= 18)
        return 1;
    }
    if (cand_in_db && !state->spots[i].in_db)
      continue;
    if (fabs(state->spots[i].freq_hz - freq_hz) < tol_hz) {
      size_t plen = strlen(state->spots[i].callsign);
      int prev_is_hq = (plen >= 4 && strcmp(state->spots[i].callsign + plen - 2, "HQ") == 0);
      if (cand_is_hq && !prev_is_hq)
        continue;
      if (cand_in_db && call && state->spots[i].in_db &&
          strcmp(state->spots[i].callsign, call) != 0 &&
          !is_near_duplicate_call(state->spots[i].callsign, call) &&
          strncmp(state->spots[i].callsign, call, 3) != 0)
        continue;
      return 1;
    }
  }
  return 0;
}

static int call_char_dist(const char *a, const char *b) {
  size_t la = strlen(a), lb = strlen(b);
  if (la != lb)
    return 99;
  int d = 0;
  for (size_t i = 0; i < la; i++)
    if (a[i] != b[i])
      d++;
  return d;
}

static void log_sp_spot(DecoderState *state, const char *call, double freq_hz,
                        double rf_khz, int wpm, int snr_db, int in_db,
                        const char *mode_tag, const char *ts, time_t now) {
  if (was_recently_spotted(call, rf_khz, snr_db, now) ||
      was_recently_sp(call, rf_khz, now))
    return;
  remember_recent_sp(call, rf_khz, now);
  const char *sp_tag = in_db ? "[S&P*] " : "[S&P ] ";
  char line[160];
  if (state->dial_khz > 0.0) {
    snprintf(line, sizeof(line),
             "[%s] %s %-10s @ %8.2f kHz | %2d WPM | %2d dB SNR | %s", ts,
             sp_tag, call, state->dial_khz + (freq_hz / 1000.0), wpm, snr_db,
             mode_tag);
  } else {
    snprintf(line, sizeof(line),
             "[%s] %s %-10s @ %6.1f Hz | %2d WPM | %2d dB SNR | %s", ts,
             sp_tag, call, freq_hz, wpm, snr_db, mode_tag);
  }
  if (state->quiet_mode) {
    printf("%s\n", line);
    fflush(stdout);
  }
  if (state->log_file) {
    fprintf(state->log_file, "%s\n", line);
    fflush(state->log_file);
  }
  if (!in_db) {
    DxSpot sp_job = {0};
    snprintf(sp_job.callsign, sizeof(sp_job.callsign), "%s", call);
    snprintf(sp_job.mode_tag, sizeof(sp_job.mode_tag), "S&P");
    snprintf(sp_job.time_str, sizeof(sp_job.time_str), "%s", ts);
    sp_job.freq_hz = freq_hz;
    sp_job.wpm = wpm;
    sp_job.snr_db = snr_db;
    online_verify_enqueue(state, &sp_job, 2);
  }
}

static void record_spot(DecoderState *state, const StationTracker *st,
                        const char *call, const char *mode_tag, int strong_ctx,
                        int near_check) {
  int in_db = call_in_db_or_base(call);
  size_t hq_len = strlen(call);
  int cand_is_hq = (hq_len >= 4 && strcmp(call + hq_len - 2, "HQ") == 0);
  if (state->strict_db && calldb_count() > 0 && !in_db && !cand_is_hq)
    return;
  if (!in_db && !cand_is_hq && calldb_count() > 0 && !strong_ctx) {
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
  double rf_khz = spot_rf_khz(state, freq_hz);
  int wpm = (st->est_dot_ms > 1.0) ? (int)(1200.0 / st->est_dot_ms + 0.5) : 20;
  double sig = (st->peak_mag > st->env_high) ? st->peak_mag : st->env_high;
  double local_nf = (st->tracked_bin >= 0 && st->tracked_bin < NUM_BINS)
                        ? state->local_noise_floor[st->tracked_bin]
                        : state->avg_noise_floor;
  double nf = (st->env_low > local_nf) ? st->env_low : local_nf;
  if (nf < 1e-4)
    nf = 1e-4;
  double snr_ratio = sig / nf;
  int snr_db =
      (snr_ratio > 1.0) ? (int)(20.0 * log10(snr_ratio) - 12.0 + 0.5) : 1;
  if (snr_db < 1)
    snr_db = 1;
  if (snr_db > 60)
    snr_db = 60;

  time_t now = spotter_now(state);
  struct tm tm_buf;
  char ts[16];
  strftime(ts, sizeof(ts), "%H:%M:%S", localtime_r(&now, &tm_buf));
  int is_general_profile = (strstr(state->lua_path, "general") != NULL);
  int limit = (state->spot_count < MAX_SPOTS) ? state->spot_count : MAX_SPOTS;
  int upgrade_slot = -1;
  for (int i = 0; i < limit; i++) {
    if (spot_times[i] > 0 && (now - spot_times[i]) > SPOT_EXPIRY_SEC)
      continue;
    double df = fabs(state->spots[i].freq_hz - freq_hz);
    if (cand_is_hq && hq_len >= 4 && df <= 3500.0) {
      size_t plen = strlen(state->spots[i].callsign);
      int same_hq_num = (plen >= 4 && strcmp(state->spots[i].callsign + plen - 3, call + hq_len - 3) == 0);
      if (same_hq_num && strcmp(state->spots[i].callsign, call) != 0 &&
          state->spots[i].snr_db >= 18)
        return;
    }
    if (strcmp(state->spots[i].callsign, call) == 0 && df < 260.0) {
      if (snr_db > state->spots[i].snr_db)
        state->spots[i].snr_db = snr_db;
      state->spots[i].wpm = wpm;
      if (strchr(mode_tag, ' ') != NULL)
        snprintf(state->spots[i].mode_tag, sizeof(state->spots[i].mode_tag),
                 "%s", mode_tag);
      return;
    }
    if (strcmp(state->spots[i].callsign, call) == 0 && df >= 260.0 &&
        df < 50000.0) {
      if (snr_db > state->spots[i].snr_db) {
        upgrade_slot = i;
        break;
      }
      return;
    }
    size_t old_l = strlen(state->spots[i].callsign), new_l = strlen(call);
    if (df >= 260.0 && old_l >= 4 && new_l >= 4 &&
        strcmp(state->spots[i].callsign + old_l - 3, call + new_l - 3) == 0 &&
        strcmp(call + new_l - 2, "HQ") == 0 &&
        isdigit((unsigned char)call[new_l - 3]) &&
        state->spots[i].snr_db >= 22 && snr_db <= 14) {
      return;
    }
    int base_to_port = (df < 45.0 && new_l > old_l &&
                        strncmp(state->spots[i].callsign, call, old_l) == 0 &&
                        call[old_l] == '/');
    int port_to_base = (df < 45.0 && old_l > new_l &&
                        strncmp(call, state->spots[i].callsign, new_l) == 0 &&
                        state->spots[i].callsign[new_l] == '/');
    if (base_to_port) {
      upgrade_slot = i;
      break;
    }
    if (port_to_base) {
      return;
    }
    int same_pfx = (df < 25.0 && old_l >= 4 && new_l >= 4 &&
                    strncmp(state->spots[i].callsign, call, 3) == 0);
    int near_dup = (is_near_duplicate_call(state->spots[i].callsign, call) ||
                    call_char_dist(state->spots[i].callsign, call) <= 1);
    int is_sp_caller =
        (near_check || strcmp(mode_tag, "S&P") == 0 ||
         strncmp(mode_tag, "QSO", 3) == 0 || strncmp(mode_tag, "5NN", 3) == 0 ||
         strncmp(mode_tag, "599", 3) == 0 || strncmp(mode_tag, "ENN", 3) == 0);
    double sp_radius = is_sp_caller ? 85.0 : 35.0;
    if (!is_general_profile && df < sp_radius && state->spots[i].in_db &&
        strcmp(state->spots[i].callsign, call) != 0 &&
        (now - spot_times[i]) <= 180) {
      int prev_was_sp = (strcmp(state->spots[i].mode_tag, "S&P") == 0);
      int cur_is_runner = (strcmp(mode_tag, "CQ") == 0 || strcmp(mode_tag, "TEST") == 0);
      if ((cand_is_hq && strcmp(mode_tag, "S&P") != 0 && df < 25.0) ||
          (in_db && df < 18.0 && !is_sp_caller && !near_dup &&
           ((prev_was_sp && cur_is_runner) ||
            (state->spots[i].snr_db < 22 &&
             (strcmp(st->runner_callsign, call) == 0 ||
              (now - spot_times[i]) > 60))))) {
        if (!near_dup && strcmp(state->spots[i].callsign, call) != 0) {
          log_sp_spot(state, state->spots[i].callsign, state->spots[i].freq_hz,
                      spot_rf_khz(state, state->spots[i].freq_hz),
                      state->spots[i].wpm, state->spots[i].snr_db,
                      state->spots[i].in_db, "S&P", ts, now);
        }
        upgrade_slot = i;
        break;
      }
      if (!near_dup && !(same_pfx && old_l == new_l))
        log_sp_spot(state, call, freq_hz, rf_khz, wpm, snr_db, in_db, mode_tag,
                    ts, now);
      return;
    }
    int both_distinct_db = (in_db && state->spots[i].in_db &&
                            strcmp(state->spots[i].callsign, call) != 0);
    if (both_distinct_db && df < 8.0 &&
        call_char_dist(state->spots[i].callsign, call) == 1) {
      if (strcmp(st->runner_callsign, call) == 0) {
        upgrade_slot = i;
        break;
      }
      return;
    }
    if ((!both_distinct_db && df < 45.0 && near_dup) ||
        (!both_distinct_db && same_pfx) || (!both_distinct_db && df < 18.0)) {
      if (in_db && ((!state->spots[i].in_db && new_l >= old_l) ||
                    (new_l > old_l && same_pfx && old_l == 4 && new_l >= 5))) {
        upgrade_slot = i;
        break;
      }
      return;
    }
    if (df < 45.0 && !in_db && state->spots[i].in_db) {
      if (cand_is_hq && strcmp(mode_tag, "S&P") != 0 &&
          !was_recently_spotted(call, rf_khz, snr_db, now) &&
          !was_recently_sp(call, rf_khz, now)) {
        log_sp_spot(state, call, freq_hz, rf_khz, wpm, snr_db, in_db, "S&P",
                    ts, now);
      }
      return;
    }
  }
  if (was_recently_spotted(call, rf_khz, snr_db, now)) {
    return;
  }

  if (!is_general_profile && strcmp(mode_tag, "S&P") == 0) {
    log_sp_spot(state, call, freq_hz, rf_khz, wpm, snr_db, in_db, mode_tag, ts,
                now);
    return;
  }
  const char *final_tag = mode_tag;

  int slot =
      (upgrade_slot >= 0) ? upgrade_slot : (state->spot_count++ % MAX_SPOTS);
  DxSpot *sp = &state->spots[slot];
  snprintf(sp->callsign, sizeof(sp->callsign), "%s", call);
  snprintf(sp->mode_tag, sizeof(sp->mode_tag), "%s", final_tag);
  snprintf(sp->time_str, sizeof(sp->time_str), "%s", ts);
  sp->freq_hz = freq_hz;
  sp->wpm = wpm;
  sp->snr_db = snr_db;
  sp->in_db = in_db;
  spot_times[slot] = now;
  remember_recent_spot(call, rf_khz, snr_db, now);
  if (in_db) {
    telnet_spot_broadcast(state, sp);
  } else {
    int decode_hits = 0;
    size_t clen = strlen(call);
    const char *p = st->rolling_text;
    while (clen > 0 && (p = strstr(p, call)) != NULL) {
      decode_hits++;
      p += clen;
    }
    online_verify_enqueue(state, sp, decode_hits);
  }
  const char *label = in_db ? "SPOT*" : "SPOT";
  if (state->dial_khz > 0.0) {
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
             "[%s] [%-5s] %-10s @ %8.2f kHz | %2d WPM | %2d dB SNR | %s", ts,
             label, call, state->dial_khz + (freq_hz / 1000.0), wpm, snr_db,
             final_tag);
  } else {
    snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
             "[%s] [%-5s] %-10s @ %6.1f Hz | %2d WPM | %2d dB SNR | %s", ts,
             label, call, freq_hz, wpm, snr_db, final_tag);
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
      fprintf(state->spot_file, "date,time,callsign,khz,wpm,snr_db,mode,in_db\n");
    char date_str[16];
    strftime(date_str, sizeof(date_str), "%Y-%m-%d", localtime_r(&now, &tm_buf));
    double khz = (state->dial_khz > 0.0) ? (state->dial_khz + freq_hz / 1000.0)
                                         : (freq_hz / 1000.0);
    fprintf(state->spot_file, "%s,%s,%s,%.2f,%d,%d,%s,%d\n", date_str, ts, call,
            khz, wpm, snr_db, final_tag, in_db);
    fflush(state->spot_file);
  }
}

void spotter_process_station_text(DecoderState *state, StationTracker *st) {
  if (!state || !st || !st->verified || st->text_len < 6)
    return;
  int tlen_raw = (st->text_len > TEXT_VIEW_LEN) ? TEXT_VIEW_LEN : st->text_len;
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
  int ended_space = (tlen_raw > 0 && st->rolling_text[tlen_raw - 1] == ' ');
  LuaSpotHit hits[16];
  int n_hits = cw_lua_extract_spots(&st->lua_vm, state, st, tokens, n_tok,
                                    start_tok, ended_space, hits, 16);
  for (int i = 0; i < n_hits; i++) {
    int in_db = call_in_db_or_base(hits[i].callsign);
    double near_tol = in_db ? 4.5 : 32.0;
    int is_runner_upgrade =
        (in_db && strcmp(st->runner_callsign, hits[i].callsign) == 0);
    if (hits[i].near_check && !is_runner_upgrade &&
        has_nearby_spot(state, st->kf_freq_hz, near_tol, in_db,
                        hits[i].callsign))
      continue;
    const char *tag = hits[i].mode_tag;
    if (strcmp(st->runner_callsign, hits[i].callsign) == 0 &&
        strcmp(tag, "S&P") == 0)
      tag = "CQ";
    record_spot(state, st, hits[i].callsign, tag,
                hits[i].strong_ctx, hits[i].near_check);
  }
}

void spotter_process_shadow_viterbi(DecoderState *state, StationTracker *st) {
  if (!state || !state->hybrid_spots || !st || st->vit_log_len < 6)
    return;
  int tlen_raw =
      (st->vit_log_len > TEXT_VIEW_LEN) ? TEXT_VIEW_LEN : st->vit_log_len;
  char buf[TEXT_VIEW_LEN + 1];
  memcpy(buf, st->vit_log_buf, (size_t)tlen_raw);
  buf[tlen_raw] = '\0';
  int start_tok = (tlen_raw >= TEXT_VIEW_LEN && buf[0] != ' ') ? 1 : 0;
  char *tokens[64];
  int n_tok = 0;
  char *saveptr = NULL, *p = strtok_r(buf, " ", &saveptr);
  while (p && n_tok < 64) {
    tokens[n_tok++] = p;
    p = strtok_r(NULL, " ", &saveptr);
  }
  int ended_space = (tlen_raw > 0 && st->vit_log_buf[tlen_raw - 1] == ' ');
  LuaSpotHit hits[16];
  int n_hits = cw_lua_extract_spots(&st->lua_vm, state, st, tokens, n_tok,
                                    start_tok, ended_space, hits, 16);
  for (int i = 0; i < n_hits; i++) {
    int in_db = call_in_db_or_base(hits[i].callsign);
    /* Only rescue MASTER.SCP-verified callsigns in hybrid shadow mode */
    if (!in_db)
      continue;
    const char *tag = hits[i].mode_tag;
    if (strcmp(st->runner_callsign, hits[i].callsign) == 0 &&
        strcmp(tag, "S&P") == 0)
      tag = "CQ";
    record_spot(state, st, hits[i].callsign, tag,
                hits[i].strong_ctx, hits[i].near_check);
  }
}
