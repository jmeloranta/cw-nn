#include "calldb.h"
#include "morse_emit_internal.h"
#include "viterbi_grid.h"
#include <ctype.h>
#include <string.h>

static const char *KNOWN_TOKENS[] = {
    "CQ",   "DE",  "TEST", "CONTEST", "QRZ", "QRZ?", "AGN",  "PSE",
    "TU",   "TNX", "5NN",  "599",     "579", "559",  "ENN",  "RST",
    "UR",   "73",  "88",   "BK",      "SK",  "AR",   "KN",   "RR",
    "CFM",  "QSL", "QTH",  "QRM",     "QRN", "QSB",  "POTA", "SOTA",
    "IOTA", "WW",  "DX",   "NAME",    "RIG", "ANT",  "WX"};

#define KNOWN_TOKEN_COUNT (sizeof(KNOWN_TOKENS) / sizeof(KNOWN_TOKENS[0]))

int is_known_token(const char *w) {
  if (!w || w[0] == '\0')
    return 0;
  for (size_t i = 0; i < KNOWN_TOKEN_COUNT; i++) {
    if (strcmp(w, KNOWN_TOKENS[i]) == 0)
      return 1;
  }
  size_t len = strlen(w);
  if (len >= 4 && calldb_exists(w)) {
    return 1;
  }
  if (len >= 4 && len <= 6 && strcmp(w + len - 2, "HQ") == 0 &&
      isdigit((unsigned char)w[len - 3]) && has_callsign_shape(w)) {
    return 1;
  }
  return 0;
}

void extract_active_word(const int parent[VITERBI_GRID_ROWS][4],
                         const int parent_cs[VITERBI_GRID_ROWS][4],
                         const char chosen_ch[VITERBI_GRID_ROWS][4],
                         const int insert_space[VITERBI_GRID_ROWS][4], int idx,
                         int cs, char *out_word, size_t cap) {
  char rev[68];
  int rlen = 0;
  int cur = idx;
  int cur_cs = cs;
  while (cur > 0 && parent[cur][cur_cs] >= 0 && rlen < 66) {
    rev[rlen++] = chosen_ch[cur][cur_cs];
    if (insert_space[cur][cur_cs])
      break;
    int prev_i = parent[cur][cur_cs];
    int prev_cs = parent_cs[cur][cur_cs];
    cur = prev_i;
    cur_cs = prev_cs;
  }
  size_t pos = 0;
  for (int i = rlen - 1; i >= 0 && pos + 1 < cap; i--) {
    out_word[pos++] = rev[i];
  }
  out_word[pos] = '\0';
}
