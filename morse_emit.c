#define _POSIX_C_SOURCE 200809L
#include "calldb.h"
#include "morse_emit_internal.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

void spotter_process_station_text(DecoderState *state, StationTracker *st);

static int in_calldb_or_base(const char *call) {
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

static int is_strong_verify_abbrev(const char *w) {
  return (strcmp(w, "CQ") == 0 || strcmp(w, "TEST") == 0 ||
          strcmp(w, "CONTEST") == 0 || strcmp(w, "5NN") == 0 ||
          strcmp(w, "599") == 0 || strcmp(w, "579") == 0 ||
          strcmp(w, "QRZ") == 0 || strcmp(w, "QRZ?") == 0 ||
          strcmp(w, "POTA") == 0 || strcmp(w, "SOTA") == 0 ||
          strcmp(w, "IOTA") == 0);
}

void append_char_display(StationTracker *st, char c) {
  if (!st || (st->text_len == 0 && c == ' '))
    return;
  if (st->text_len > 0 && c == ' ' && st->rolling_text[st->text_len - 1] == ' ')
    return;
  if (st->text_len >= TEXT_VIEW_LEN) {
    memmove(st->rolling_text, st->rolling_text + 1, TEXT_VIEW_LEN - 1);
    st->text_len = TEXT_VIEW_LEN - 1;
  }
  st->rolling_text[st->text_len++] = c;
  st->rolling_text[st->text_len] = '\0';
}

void append_char_log(StationTracker *st, char c) {
  if (!st || (st->log_idx == 0 && c == ' '))
    return;
  if (st->log_idx > 0 && c == ' ' && st->log_buf[st->log_idx - 1] == ' ')
    return;
  if (st->log_idx < (int)sizeof(st->log_buf) - 1) {
    st->log_buf[st->log_idx++] = c;
    st->log_buf[st->log_idx] = '\0';
  }
}

void flush_station_log(DecoderState *state, StationTracker *st) {
  if (!st || !st->verified || st->log_idx <= 0)
    return;
  while (st->log_idx > 0 && st->log_buf[st->log_idx - 1] == ' ')
    st->log_buf[--st->log_idx] = '\0';
  if (st->log_idx <= 4 && !has_callsign_shape(st->log_buf) &&
      strcmp(st->log_buf, "CQ") != 0 && strcmp(st->log_buf, "TEST") != 0 &&
      strcmp(st->log_buf, "TU") != 0 && strcmp(st->log_buf, "73") != 0 &&
      strcmp(st->log_buf, "AGN") != 0) {
    st->log_idx = 0;
    st->log_buf[0] = '\0';
    return;
  }
  spotter_process_station_text(state, st);
  time_t now = time(NULL);
  struct tm tm_buf;
  char ts[16];
  strftime(ts, sizeof(ts), "%H:%M:%S", localtime_r(&now, &tm_buf));
  int wpm = (int)(1200.0 / st->est_dot_ms + 0.5);
  if (state->quiet_mode) {
    if (state->dial_khz > 0.0)
      printf("[%s] [TRK %02d @ %8.2f kHz | %2d WPM]: %s\n", ts, st->track_id,
             state->dial_khz + (st->kf_freq_hz / 1000.0), wpm, st->log_buf);
    else
      printf("[%s] [TRK %02d @ %6.1f Hz | %2d WPM]: %s\n", ts, st->track_id,
             st->kf_freq_hz, wpm, st->log_buf);
    fflush(stdout);
  }
  if (state->log_file) {
    if (state->dial_khz > 0.0)
      fprintf(state->log_file, "[%s] [TRK %02d @ %8.2f kHz | %2d WPM]: %s\n",
              ts, st->track_id, state->dial_khz + (st->kf_freq_hz / 1000.0),
              wpm, st->log_buf);
    else
      fprintf(state->log_file, "[%s] [TRK %02d @ %6.1f Hz | %2d WPM]: %s\n", ts,
              st->track_id, st->kf_freq_hz, wpm, st->log_buf);
    fflush(state->log_file);
  }
  st->log_idx = 0;
  st->log_buf[0] = '\0';
}
static int trailing_token_repeats(const StationTracker *st, const char *tok) {
  if (!st || !tok || tok[0] == '\0' || st->log_idx <= 0)
    return 0;
  size_t tlen = strlen(tok);
  int pos = st->log_idx, count = 0;
  while (pos > 0 && st->log_buf[pos - 1] == ' ')
    pos--;
  while (pos >= (int)tlen) {
    int start = pos - (int)tlen;
    if (start > 0 && st->log_buf[start - 1] != ' ')
      break;
    if (strncmp(st->log_buf + start, tok, tlen) != 0)
      break;
    count++;
    pos = start;
    while (pos > 0 && st->log_buf[pos - 1] == ' ')
      pos--;
  }
  return count;
}

static int is_single_noise_letter(const char *s, size_t len) {
  if (len != 1)
    return 0;
  char c = s[0];
  return (c == 'E' || c == 'I' || c == 'T' || c == 'A' || c == 'N' ||
          c == 'S' || c == 'H' || c == 'M' || c == 'O');
}

static int rejoin_split_tokens(StationTracker *st, const char *corrected,
                               int wlen) {
  if (st->log_idx < 2 || st->log_buf[st->log_idx - 1] != ' ')
    return 0;
  int p = st->log_idx - 2;
  while (p > 0 && st->log_buf[p - 1] != ' ')
    p--;
  int prev_len = (st->log_idx - 1) - p;
  if (prev_len <= 0 || prev_len >= 16)
    return 0;
  char prev[16];
  memcpy(prev, st->log_buf + p, (size_t)prev_len);
  prev[prev_len] = '\0';

  int use_scp = (nn_morse_get_beam_mode() != NN_BEAM_MODE_GENERAL) &&
                (calldb_count() > 0);
  int should_join = 0, formed_call = 0;
  if (wlen <= 4 && strchr(corrected, '/') != NULL && has_callsign_shape(prev))
    should_join = 1;
  else if (strcmp(prev, "7") == 0 && strcmp(corrected, "3") == 0)
    should_join = 1;
  else if ((strcmp(prev, "PO") == 0 || strcmp(prev, "SO") == 0 ||
            strcmp(prev, "IO") == 0 || strcmp(prev, "BO") == 0) &&
           strcmp(corrected, "TA") == 0)
    should_join = 1;
  else if (wlen >= 1 && wlen <= 5 && prev_len >= 2 && prev_len <= 5 &&
           (prev_len + wlen) <= 9 && !is_valid_cw_abbrev(prev) &&
           strcmp(corrected, "TEST") != 0 && strcmp(corrected, "RST") != 0) {
    char joined[24];
    snprintf(joined, sizeof(joined), "%.15s%.7s", prev, corrected);
    int scp_hit = (calldb_count() > 0 && calldb_exists(joined));
    int repeat_hit = (st->last_callsign[0] != '\0' &&
                      strcmp(joined, st->last_callsign) == 0);
    int alpha_tail = 1;
    for (int k = 0; k < wlen; k++)
      if (!isalpha((unsigned char)corrected[k]))
        alpha_tail = 0;
    int after_de = (p >= 3 && strncmp(st->log_buf + p - 3, "DE ", 3) == 0);
    int split_prefix_num =
        (prev_len >= 2 && prev_len <= 3 && isdigit((unsigned char)corrected[0]) &&
         (after_de || scp_hit || repeat_hit));
    int stray_alpha_suffix =
        (alpha_tail && prev_len == 4 && wlen <= 3 && has_callsign_shape(prev) &&
         ((wlen == 1 && (after_de || !is_single_noise_letter(corrected, 1))) ||
          (wlen == 2 && after_de && !is_single_noise_letter(corrected, 2))));
    if (has_callsign_shape(joined) &&
        (scp_hit || repeat_hit || split_prefix_num || stray_alpha_suffix)) {
      should_join = 1;
      formed_call = 1;
      snprintf(st->last_callsign, sizeof(st->last_callsign), "%.*s",
               (int)sizeof(st->last_callsign) - 1, joined);
    }
  }
  if (should_join) {
    st->log_buf[--st->log_idx] = '\0';
    if (st->text_len > 0 && st->rolling_text[st->text_len - 1] == ' ')
      st->rolling_text[--st->text_len] = '\0';
    return formed_call;
  } else if (use_scp && p >= 2 && st->log_buf[p - 1] == ' ' && prev_len == 1 &&
             wlen == 1) {
    int p2 = p - 2;
    while (p2 > 0 && st->log_buf[p2 - 1] != ' ')
      p2--;
    char prev2[16] = {0};
    int len2 = (p - 1) - p2;
    if (len2 > 0 && len2 < (int)sizeof(prev2)) {
      memcpy(prev2, st->log_buf + p2, (size_t)len2);
      prev2[len2] = '\0';
    }
    if (strlen(prev2) >= 2 && strlen(prev2) <= 3 && !calldb_exists(prev2)) {
      char joined3[24];
      snprintf(joined3, sizeof(joined3), "%.15s%.3s%.3s", prev2, prev,
               corrected);
      if (has_callsign_shape(joined3) && calldb_exists(joined3)) {
        st->log_buf[p - 1] = prev[0];
        st->log_buf[p] = '\0';
        st->log_idx = p;
        if (st->text_len >= 3 && st->rolling_text[st->text_len - 1] == ' ') {
          st->rolling_text[st->text_len - 3] = prev[0];
          st->rolling_text[st->text_len - 2] = '\0';
          st->text_len -= 2;
        }
        snprintf(st->last_callsign, sizeof(st->last_callsign), "%.*s",
                 (int)sizeof(st->last_callsign) - 1, joined3);
        return 1;
      }
    }
  }
  return 0;
}

static void emit_single_token(DecoderState *state, StationTracker *st,
                              const char *tok, int add_space) {
  char corrected[64];
  correct_callsign_with_db(st, tok, corrected, sizeof(corrected));
  if (strchr(corrected, ' ') != NULL) {
    emit_word_and_space(state, st, corrected, add_space);
    return;
  }
  int wlen = (int)strlen(corrected);
  int glued_prev = (st->log_idx > 0 && st->log_buf[st->log_idx - 1] != ' ');
  int rejoined_call = rejoin_split_tokens(st, corrected, wlen);
  if (!glued_prev && !rejoined_call && has_callsign_shape(corrected) &&
      st->log_idx >= 2 && st->log_buf[st->log_idx - 1] == ' ' &&
      st->log_buf[st->log_idx - 2] == 'B' &&
      (st->log_idx == 2 || st->log_buf[st->log_idx - 3] == ' ')) {
    st->log_buf[st->log_idx - 2] = 'D';
    st->log_buf[st->log_idx - 1] = 'E';
    append_char_log(st, ' ');
    if (st->text_len >= 2 && st->rolling_text[st->text_len - 1] == ' ' &&
        st->rolling_text[st->text_len - 2] == 'B') {
      st->rolling_text[st->text_len - 2] = 'D';
      st->rolling_text[st->text_len - 1] = 'E';
      append_char_display(st, ' ');
    }
  }

  int has_qmark = (strchr(corrected, '?') != NULL), noise_chars = 0;
  for (int k = 0; k < wlen; k++) {
    char ch = corrected[k];
    if (ch == 'E' || ch == 'I' || ch == 'S' || ch == 'H' || ch == '5' ||
        ch == 'T' || ch == '?')
      noise_chars++;
  }
  int in_scp = (!has_qmark && calldb_count() > 0 && in_calldb_or_base(corrected));
  int is_noise = (!rejoined_call && !in_scp && wlen >= 1 &&
                  strcmp(corrected, "TEST") != 0 &&
                  strcmp(corrected, "RST") != 0 &&
                  (noise_chars * 100 >= wlen * 65));
  int is_call = has_callsign_shape(corrected),
      is_abbrev = is_valid_cw_abbrev(corrected);
  int short_non_abbrev = (wlen <= 2 && !is_abbrev && !rejoined_call);

  if (is_noise || has_qmark) {
    if (!st->verified) {
      st->valid_elements = 0;
      st->log_idx = 0;
      st->log_buf[0] = '\0';
      st->text_len = 0;
      st->rolling_text[0] = '\0';
      return;
    }
    st->consec_et++;
    if (st->consec_et >= 8) {
      flush_station_log(state, st);
      st->active = 0;
      return;
    }
    if (is_noise && !is_abbrev && (st->consec_et >= 2 || st->log_idx == 0))
      return;
  } else if (!short_non_abbrev) {
    st->consec_et = 0;
  }

  if (st->verified && st->log_idx == 0 && wlen <= 3 && !is_abbrev && !is_call)
    return;

  if (st->verified && is_call && trailing_token_repeats(st, corrected) >= 3)
    return;

  int realistic_speed = (st->est_dot_ms >= 26.0 && st->est_dot_ms <= 165.0);
  if (rejoined_call && realistic_speed && !is_noise && !has_qmark)
    st->verified = 1;

  int digit_cnt = 0;
  for (int k = 0; k < wlen; k++)
    if (isdigit((unsigned char)corrected[k]))
      digit_cnt++;
  int has_slash = (strchr(corrected, '/') != NULL);
  int len_ok = (!has_slash && wlen >= 5 && wlen <= 6) ||
               (has_slash && wlen >= 5 && wlen <= 9);

  for (size_t i = 0; corrected[i] != '\0'; i++) {
    if (!is_noise && !has_qmark && !short_non_abbrev)
      st->valid_elements++;
    if (!st->verified && realistic_speed && !is_noise && !has_qmark) {
      int call_ok =
          is_call && digit_cnt <= 2 && !glued_prev &&
          (in_calldb_or_base(corrected) || (len_ok && st->valid_elements >= 8));
      int general_mode = (nn_morse_get_beam_mode() == NN_BEAM_MODE_GENERAL);
      int kw_ok = is_strong_verify_abbrev(corrected) &&
                  (st->valid_elements >= 4 ||
                   (st->early_redecoded && strcmp(corrected, "CQ") == 0));
      int ragchew_ok = general_mode && !short_non_abbrev &&
                      (st->valid_elements >= 8 ||
                       (is_abbrev && wlen >= 2 && st->valid_elements >= 4));
      if (call_ok || kw_ok || ragchew_ok)
        st->verified = 1;
    }
    append_char_display(st, corrected[i]);
    append_char_log(st, corrected[i]);
  }
  if (st->verified && st->log_idx > 0)
    spotter_process_station_text(state, st);
  if (add_space) {
    append_char_display(st, ' ');
    append_char_log(st, ' ');
  }
  if (st->verified && st->log_idx >= (int)sizeof(st->log_buf) - 20)
    flush_station_log(state, st);
}

void emit_word_and_space(DecoderState *state, StationTracker *st,
                         const char *word, int add_space) {
  if (!st || !word || word[0] == '\0')
    return;
  if (state && state->debug_elements) {
    const double *d =
        st->early_redecoded ? st->viterbi_durs : st->early_elem_durs;
    const double *g =
        st->early_redecoded ? st->viterbi_gaps : st->early_elem_gaps;
    int n = st->early_redecoded ? st->viterbi_len : st->early_buf_len;
    fprintf(stderr,
            "[DBG TRK %02d @ %6.1f Hz | dot=%.1f dah=%.1f cgap=%.1f "
            "ver=%d redec=%d nn=%d] \"%s\" (n=%d):",
            st->track_id, st->kf_freq_hz, st->est_dot_ms, st->est_dah_ms,
            st->est_char_gap_ms, st->verified, st->early_redecoded,
            st->nn.enabled, word, n);
    for (int i = 0; i < n && i < NN_MAX_SLOTS; i++)
      fprintf(stderr, " %.0f/%.0f", d[i], g[i]);
    fprintf(stderr, "\n");
  }
  int use_scp = (nn_morse_get_beam_mode() != NN_BEAM_MODE_GENERAL) &&
                (calldb_count() > 0);
  char tmp[72];
  snprintf(tmp, sizeof(tmp), "%s", word);
  char *saveptr = NULL, *tok = strtok_r(tmp, " ", &saveptr);
  while (tok && st->active) {
    char *next = strtok_r(NULL, " ", &saveptr);
    if (next && !is_valid_cw_abbrev(tok) && !is_valid_cw_abbrev(next)) {
      size_t l1 = strlen(tok), l2 = strlen(next);
      int alpha2 = (l2 >= 1 && l2 <= 3);
      for (size_t k = 0; k < l2 && alpha2; k++)
        if (!isalpha((unsigned char)next[k]))
          alpha2 = 0;
      int split_pfx = (l1 >= 2 && l1 <= 3 && l2 >= 3 && l2 <= 5 &&
                       isdigit((unsigned char)next[0]));
      if ((alpha2 && l1 >= 3 && l1 <= 5 && l1 + l2 <= 8) ||
          (split_pfx && l1 + l2 <= 8)) {
        char merged[16];
        snprintf(merged, sizeof(merged), "%s%s", tok, next);
        int scp_hit = (use_scp && calldb_exists(merged));
        int repeat_hit = (st->last_callsign[0] != '\0' &&
                          strcmp(merged, st->last_callsign) == 0);
        int split_4plus = (l1 == 4 && l2 <= 2 && has_callsign_shape(tok) &&
                           !is_single_noise_letter(next, l2));
        int after_de_w = (st->log_idx >= 3 &&
                          strncmp(st->log_buf + st->log_idx - 3, "DE ", 3) == 0);
        if (has_callsign_shape(merged) &&
            (scp_hit || repeat_hit || split_4plus || (split_pfx && after_de_w))) {
          char *after = strtok_r(NULL, " ", &saveptr);
          emit_single_token(state, st, merged, (after != NULL) ? 1 : add_space);
          tok = after;
          continue;
        }
      }
    }
    emit_single_token(state, st, tok, (next != NULL) ? 1 : add_space);
    tok = next;
  }
}
