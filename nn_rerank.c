#define _POSIX_C_SOURCE 200809L
#include "nn_rerank.h"
#include "calldb.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#if __has_include("nn_rerank_weights.h")
#include "nn_rerank_weights.h"
#if !defined(NNR_WEIGHTS_VERSION) || NNR_WEIGHTS_VERSION != 1
#warning                                                                       \
    "nn_rerank_weights.h out of date — disabling rerank NN (run 'make train')"
#define NNR_DISABLE_STALE_WEIGHTS 1
#endif
#else
#define NNR_DISABLE_STALE_WEIGHTS 1
#endif

#ifdef NNR_DISABLE_STALE_WEIGHTS
static const int NNR_HAS_WEIGHTS = 0;
static const float E_CHAR[NNR_VOCAB][NNR_EMB] = {{0}};
static const float W_CONV[NNR_HID][3][NNR_EMB] = {{{0}}};
static const float B_CONV[NNR_HID] = {0};
static const float W_OUT[NNR_VOCAB][NNR_HID] = {{0}};
static const float B_OUT[NNR_VOCAB] = {0};
#endif

static inline float lrelu(float x) { return (x > 0.0f) ? x : (0.05f * x); }

static int tok_id(char ch) {
  if (ch >= 'A' && ch <= 'Z')
    return 1 + (ch - 'A');
  if (ch >= '0' && ch <= '9')
    return 27 + (ch - '0');
  if (ch == '/')
    return 37;
  if (ch == '?')
    return 38;
  if (ch == ' ')
    return 39;
  return 0;
}

int nn_rerank_weights_loaded(void) { return NNR_HAS_WEIGHTS; }

double nn_rerank_score_seq(const char *seq) {
  if (!NNR_HAS_WEIGHTS || !seq || !seq[0])
    return 0.0;
  int ids[76], len = 0;
  ids[len++] = 0;
  for (int i = 0; seq[i] && len < 74; i++)
    ids[len++] = tok_id(seq[i]);
  ids[len++] = 40;

  double nll = 0.0;
  for (int t = 0; t + 1 < len; t++) {
    int i0 = (t >= 2) ? ids[t - 2] : 0;
    int i1 = (t >= 1) ? ids[t - 1] : 0;
    int i2 = ids[t];
    float h[NNR_HID];
    for (int o = 0; o < NNR_HID; o++) {
      float a = B_CONV[o];
      for (int c = 0; c < NNR_EMB; c++) {
        a += W_CONV[o][0][c] * E_CHAR[i0][c] + W_CONV[o][1][c] * E_CHAR[i1][c] +
             W_CONV[o][2][c] * E_CHAR[i2][c];
      }
      h[o] = lrelu(a);
    }
    float logits[NNR_VOCAB], mx = -1e9f, se = 0.0f;
    for (int v = 0; v < NNR_VOCAB; v++) {
      float a = B_OUT[v];
      for (int o = 0; o < NNR_HID; o++)
        a += W_OUT[v][o] * h[o];
      logits[v] = a;
      if (a > mx)
        mx = a;
    }
    for (int v = 0; v < NNR_VOCAB; v++)
      se += expf(logits[v] - mx);
    int tgt = ids[t + 1];
    nll += (double)((mx + logf(se + 1e-12f)) - logits[tgt]);
  }
  return nll / (double)(len - 1);
}

static int calldb_tok_match(const char *tok) {
  if (calldb_exists(tok))
    return 1;
  const char *slash = strchr(tok, '/');
  if (!slash)
    return 0;
  int blen = (int)(slash - tok);
  if (blen < 3 || blen >= 16)
    return 0;
  char base[16];
  memcpy(base, tok, (size_t)blen);
  base[blen] = '\0';
  return calldb_exists(base);
}

static int looks_like_call(const char *tok) {
  int len = (int)strlen(tok), letters = 0, digits = 0;
  if (len < 3 || len > 10 || strcmp(tok, "5NN") == 0 ||
      strcmp(tok, "599") == 0 || strcmp(tok, "579") == 0)
    return 0;
  for (int i = 0; i < len; i++) {
    if (tok[i] >= 'A' && tok[i] <= 'Z')
      letters++;
    else if (tok[i] >= '0' && tok[i] <= '9')
      digits++;
  }
  return (letters >= 2 && digits >= 1 && digits <= 2);
}

static double calldb_and_repeat_bonus(const char *seq) {
  if (!seq || !seq[0])
    return 0.0;
  char buf[72], toks[16][24];
  int ntok = 0, has_db = (calldb_count() > 0);
  snprintf(buf, sizeof(buf), "%s", seq);
  double bonus = 0.0;
  char *saveptr = NULL, *tok = strtok_r(buf, " ", &saveptr);
  while (tok && ntok < 16) {
    if (has_db && strlen(tok) >= 4 && calldb_tok_match(tok))
      bonus -= 0.85;
    snprintf(toks[ntok++], 24, "%s", tok);
    tok = strtok_r(NULL, " ", &saveptr);
  }
  for (int i = 0; i + 1 < ntok; i++) {
    if (!looks_like_call(toks[i]))
      continue;
    for (int j = i + 1; j < ntok; j++) {
      if (strcmp(toks[i], toks[j]) == 0) {
        bonus -= 0.55;
        break;
      }
    }
  }
  return bonus;
}

int nn_rerank_pick_best(const char cands[4][72], const double *costs,
                        int n_cands) {
  if (!NNR_HAS_WEIGHTS || n_cands <= 1)
    return 0;
  int best = 0;
  double best_tot = costs[0] + 0.42 * nn_rerank_score_seq(cands[0]) +
                    calldb_and_repeat_bonus(cands[0]);
  for (int k = 1; k < n_cands; k++) {
    double tot = costs[k] + 0.42 * nn_rerank_score_seq(cands[k]) +
                 calldb_and_repeat_bonus(cands[k]);
    if (tot < best_tot) {
      best_tot = tot;
      best = k;
    }
  }
  return best;
}
