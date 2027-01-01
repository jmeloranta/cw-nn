#ifndef VITERBI_GRID_H
#define VITERBI_GRID_H

#include "nn_morse.h"
#include "viterbi_internal.h"

int viterbi_segment_nbest(const double *durs, const double *gaps, int n,
                          double dot_ms, double dah_ms, double char_gap_ms,
                          double lead_gap_ms, char out_cands[][64],
                          double *out_costs, int max_cands);
#include <stddef.h>

#define VITERBI_GRID_ROWS (NN_MAX_SLOTS + 1)

void extract_active_word(const int parent[VITERBI_GRID_ROWS][4],
                         const int parent_cs[VITERBI_GRID_ROWS][4],
                         const char chosen_ch[VITERBI_GRID_ROWS][4],
                         const int insert_space[VITERBI_GRID_ROWS][4],
                         int end_i, int end_s, char *out, size_t cap);
int is_known_token(const char *w);
double score_viterbi_char(const double *durs, const double *gaps, int start,
                          int len, double dot_ms, double dah_ms,
                          double char_gap_ms, int cs, int slash, int plen,
                          int slen, int apunct, int post_rst, char *out_ch);
double score_viterbi_char_at(const double *durs, const double *gaps, int start,
                             int nn_start, int len, double dot_ms,
                             double dah_ms, double char_gap_ms, int cs,
                             int slash, int plen, int slen, int apunct,
                             int post_rst, char *out_ch);
void advance_callsign_state(char ch, int cs, int slash, int plen, int slen,
                            int *next_cs, int *next_slash, int *next_pre,
                            int *next_suf, int *next_punct);

typedef struct {
  double dp[VITERBI_GRID_ROWS][4];
  int parent[VITERBI_GRID_ROWS][4];
  int parent_cs[VITERBI_GRID_ROWS][4];
  int insert_space[VITERBI_GRID_ROWS][4];
  char chosen_ch[VITERBI_GRID_ROWS][4];
  int slash_state[VITERBI_GRID_ROWS][4];
  int prefix_len[VITERBI_GRID_ROWS][4];
  int suffix_len[VITERBI_GRID_ROWS][4];
  int after_punct[VITERBI_GRID_ROWS][4];
  int post_rst[VITERBI_GRID_ROWS][4];
} ViterbiGrid;

static inline void viterbi_relax(ViterbiGrid *g, int next_i, int next_cs,
                                 int prev_i, int prev_cs, char ch, int sp_mode,
                                 int next_slash, int next_pre, int next_suf,
                                 int next_punct, int eff_rst, double total) {
  if (total < g->dp[next_i][next_cs]) {
    g->dp[next_i][next_cs] = total;
    g->parent[next_i][next_cs] = prev_i;
    g->parent_cs[next_i][next_cs] = prev_cs;
    g->chosen_ch[next_i][next_cs] = ch;
    g->insert_space[next_i][next_cs] = sp_mode;
    g->slash_state[next_i][next_cs] = next_slash;
    g->prefix_len[next_i][next_cs] = next_pre;
    g->suffix_len[next_i][next_cs] = next_suf;
    g->after_punct[next_i][next_cs] = next_punct;
    g->post_rst[next_i][next_cs] = eff_rst;
  }
}

void viterbi_try_repairs(ViterbiGrid *g, const double *durs, const double *gaps,
                         int n, int i, int s, int sp_mode, int eff_cs,
                         int eff_slash, int eff_plen, int eff_slen,
                         int eff_apunct, double dot_ms, double dah_ms,
                         double char_gap_ms, double gap_cost, int eff_rst);

#endif
