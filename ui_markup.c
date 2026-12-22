#include "ui_markup.h"
#include <ctype.h>
#include <gtk/gtk.h>
#include <stdio.h>
#include <string.h>

int get_sorted_verified_stations(const DecoderState *state, int *sorted_idx) {
  int count = 0;
  for (int i = 0; i < MAX_STATIONS; i++) {
    const StationTracker *st = &state->stations[i];
    if (st->active &&
        (st->verified || st->early_redecoded || st->early_buf_len >= 4)) {
      sorted_idx[count++] = i;
    }
  }
  for (int i = 0; i < count - 1; i++) {
    for (int j = i + 1; j < count; j++) {
      if (state->stations[sorted_idx[j]].kf_freq_hz <
          state->stations[sorted_idx[i]].kf_freq_hz) {
        int tmp = sorted_idx[i];
        sorted_idx[i] = sorted_idx[j];
        sorted_idx[j] = tmp;
      }
    }
  }
  return count;
}

static int is_callsign_token(const char *tok, size_t len) {
  if (len < 3 || len > 12)
    return 0;
  int has_alpha = 0, has_digit = 0;
  for (size_t i = 0; i < len; i++) {
    unsigned char c = (unsigned char)tok[i];
    if (isalpha(c))
      has_alpha = 1;
    else if (isdigit(c))
      has_digit = 1;
    else if (c != '/')
      return 0;
  }
  return has_alpha && has_digit;
}

static int is_rst_token(const char *tok, size_t len) {
  if (len != 3)
    return 0;
  return (tok[0] >= '1' && tok[0] <= '5') && (tok[1] >= '1' && tok[1] <= '9') &&
         (tok[2] >= '1' && tok[2] <= '9');
}

void format_highlighted_markup(const char *text, char *out, size_t out_size) {
  if (!out || out_size == 0)
    return;
  size_t pos = 0;
  out[0] = '\0';
  if (!text)
    return;
  size_t i = 0, n = strlen(text);

  while (i < n && pos + 64 < out_size) {
    if (text[i] == ' ') {
      out[pos++] = ' ';
      out[pos] = '\0';
      i++;
      continue;
    }
    size_t start = i;
    while (i < n && text[i] != ' ')
      i++;
    size_t len = i - start;

    char word[64];
    if (len >= sizeof(word))
      len = sizeof(word) - 1;
    memcpy(word, text + start, len);
    word[len] = '\0';

    char *escaped = g_markup_escape_text(word, -1);
    const char *color = "#e6edf3";
    if ((len == 2 && strcmp(word, "CQ") == 0) ||
        (len == 4 && strcmp(word, "TEST") == 0) ||
        (len == 4 && strcmp(word, "QRZ?") == 0)) {
      color = "#f2cc60";
    } else if (is_callsign_token(word, len)) {
      color = "#56d4dd";
    } else if (is_rst_token(word, len)) {
      color = "#7ee787";
    }

    int written = snprintf(out + pos, out_size - pos,
                           "<span foreground=\"%s\">%s</span>", color, escaped);
    g_free(escaped);
    if (written < 0 || (size_t)written >= out_size - pos) {
      out[pos] = '\0';
      break;
    }
    pos += (size_t)written;
  }
}
