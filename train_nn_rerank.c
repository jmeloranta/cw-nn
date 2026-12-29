#define _DEFAULT_SOURCE
#include "nn_rerank.h"
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D_EMB (NNR_VOCAB * NNR_EMB)
#define D_CONV (NNR_HID * 3 * NNR_EMB)
#define D_OUT (NNR_VOCAB * NNR_HID)
#define N_PARAMS (D_EMB + D_CONV + NNR_HID + D_OUT + NNR_VOCAB)

typedef struct {
  float emb[NNR_VOCAB][NNR_EMB];
  float wconv[NNR_HID][3][NNR_EMB], bconv[NNR_HID];
  float wout[NNR_VOCAB][NNR_HID], bout[NNR_VOCAB];
} Net;
_Static_assert(sizeof(Net) == N_PARAMS * sizeof(float), "Net padding");

static char (*g_scp_calls)[16] = NULL;
static int g_scp_count = 0;

static const char *PRE[] = {
    "K",  "W",  "N",  "AA", "AB", "AC", "AD", "DL", "DK", "DJ", "DF", "DM",
    "G",  "M",  "GM", "GW", "F",  "TM", "I",  "IK", "IZ", "IU", "EA", "EB",
    "EC", "CR", "CT", "OK", "OL", "OM", "SP", "SN", "SQ", "HA", "HG", "YO",
    "YP", "LZ", "YU", "YT", "9A", "S5", "OE", "HB", "PA", "PD", "PE", "ON",
    "OR", "OZ", "OU", "SM", "SK", "LA", "LB", "OH", "OG", "YL", "ES", "LY",
    "UR", "UT", "UW", "UX", "UA", "RA", "RK", "RU", "RW", "JA", "JH", "JR",
    "VK", "ZL", "VE", "VA", "PY", "LU", "CE", "EI"};
static const char *EXCH[] = {
    "CQ",   "TEST",  "DE",   "TU",   "5NN",  "599",  "579", "QRZ?", "AGN",
    "NR",   "73",    "R",    "QSL",  "K",    "BK",   "SRI", "FB",   "OM",
    "5NNA", "5NN28", "RSGB", "DARC", "SRAL", "ARRL", "CRC", "VERON",
    "RST",  "NAME",  "QTH",  "RIG",  "ANT",  "WX",   "ES",  "FER",  "UR",
    "HR",   "TNX",   "VY",   "GL",   "HW?",  "PSE"};

static inline uint32_t rng_next(uint32_t *s) {
  uint32_t x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  return (*s = x);
}
static inline float rand_u(uint32_t *s) {
  return (float)(rng_next(s) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
static inline float rand_n(uint32_t *s) {
  return (rand_u(s) + rand_u(s) + rand_u(s) - 1.5f) * 2.0f;
}
static inline float lrelu(float x) { return x > 0.0f ? x : 0.05f * x; }
static inline float dlrelu(float y) { return y > 0.0f ? 1.0f : 0.05f; }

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

static void load_scp_vocab(const char *path) {
  FILE *fp = fopen(path, "r");
  if (!fp)
    return;
  int cap = 65536;
  g_scp_calls = malloc((size_t)cap * 16);
  if (!g_scp_calls) {
    fclose(fp);
    return;
  }
  char line[64];
  while (fgets(line, sizeof(line), fp)) {
    char *p = line;
    while (*p == ' ' || *p == '\t')
      p++;
    if (*p == '#' || *p == ';' || *p == '\r' || *p == '\n' || *p == '\0')
      continue;
    char norm[16] = {0};
    size_t j = 0;
    for (size_t i = 0; p[i] && j < 10; i++) {
      unsigned char c = (unsigned char)p[i];
      if (isalnum(c) || c == '/')
        norm[j++] = (char)toupper(c);
    }
    if (j >= 3 && j <= 10) {
      if (g_scp_count >= cap) {
        cap *= 2;
        char (*tmp)[16] = realloc(g_scp_calls, (size_t)cap * 16);
        if (!tmp)
          break;
        g_scp_calls = tmp;
      }
      memcpy(g_scp_calls[g_scp_count++], norm, 16);
    }
  }
  fclose(fp);
  if (g_scp_count > 0)
    printf("[TRAIN-RERANK] Loaded %d callsigns from %s\n", g_scp_count, path);
  else
    fprintf(stderr, "[TRAIN-RERANK] Warning: %s missing/empty, using synthetic calls only\n", path);
}

static int g_scp_train_count = 0;

static void gen_call_range(uint32_t *rng, char out[24], int lo, int hi) {
  if (hi > lo && rand_u(rng) < 0.80f) {
    const char *base =
        g_scp_calls[lo + (int)(rng_next(rng) % (uint32_t)(hi - lo))];
    if (strchr(base, '/') == NULL && strlen(base) <= 6 && rand_u(rng) < 0.10f) {
      const char *port =
          (rand_u(rng) < 0.45f) ? "/P" : ((rand_u(rng) < 0.6f) ? "/QRP" : "/M");
      snprintf(out, 24, "%s%s", base, port);
    } else {
      snprintf(out, 24, "%s", base);
    }
    return;
  }
  const char *p = PRE[rng_next(rng) % (sizeof(PRE) / sizeof(PRE[0]))];
  char area = (char)('0' + (rng_next(rng) % 10u));
  int slen = 1 + (int)(rng_next(rng) % 3u);
  if (rand_u(rng) < 0.25f)
    snprintf(out, 24, "%s%cHQ", p, area);
  else {
    char suf[5] = {0};
    for (int i = 0; i < slen; i++)
      suf[i] = (char)('A' + (rng_next(rng) % 26u));
    const char *port =
        (rand_u(rng) < 0.12f)
            ? ((rand_u(rng) < 0.45f) ? "/P"
                                     : ((rand_u(rng) < 0.6f) ? "/QRP" : "/M"))
            : "";
    snprintf(out, 24, "%s%c%s%s", p, area, suf, port);
  }
}

static void gen_utterance_range(uint32_t *rng, char out[72], int lo, int hi) {
  char c1[24], c2[24];
  gen_call_range(rng, c1, lo, hi);
  gen_call_range(rng, c2, lo, hi);
  char c1_base[24];
  snprintf(c1_base, sizeof(c1_base), "%s", c1);
  char *sl = strchr(c1_base, '/');
  if (sl)
    *sl = '\0';
  int m = (int)(rng_next(rng) % 12u);
  if (m == 0)
    snprintf(out, 72, "CQ %s %s TEST", c1, c1);
  else if (m == 1)
    snprintf(out, 72, "TEST %s %s", c1, c1);
  else if (m == 2)
    snprintf(out, 72, "%s 5NN %02u", c1, 1 + (rng_next(rng) % 40u));
  else if (m == 3)
    snprintf(out, 72, "TU %s %s TEST", c1, c1);
  else if (m == 4)
    snprintf(out, 72, "%s DE %s 5NN %s", c1, c2,
             EXCH[rng_next(rng) % (sizeof(EXCH) / sizeof(EXCH[0]))]);
  else if (m == 5)
    snprintf(out, 72, "R %s TU 73", c1);
  else if (m == 6)
    snprintf(out, 72, "CQ DX DE %s %s K", c1, c1);
  else if (m == 7)
    snprintf(out, 72, "CQ POTA DE %s/P K", c1_base);
  else if (m == 8)
    snprintf(out, 72, "CQ SOTA DE %s/P K", c1_base);
  else if (m == 9)
    snprintf(out, 72, "%s 599 %03u TU", c1, 1 + (rng_next(rng) % 999u));
  else if (m == 10)
    snprintf(out, 72, "UR RST 599 ES QTH HR IS %s",
             EXCH[rng_next(rng) % (sizeof(EXCH) / sizeof(EXCH[0]))]);
  else
    snprintf(out, 72, "TNX FER QSO %s 73 DE %s", c1, c2);

  /* Crop 45% of utterances to 1-2 token sub-spans matching Viterbi windows */
  if (rand_u(rng) < 0.45f) {
    char *words[12];
    int nw = 0;
    char *p = out;
    while (*p && nw < 12) {
      while (*p == ' ')
        p++;
      if (!*p)
        break;
      words[nw++] = p;
      while (*p && *p != ' ')
        p++;
      if (*p)
        *p++ = '\0';
    }
    if (nw > 0) {
      int span = (nw >= 2 && rand_u(rng) < 0.45f) ? 2 : 1;
      int s0 = (int)(rng_next(rng) % (uint32_t)(nw - span + 1));
      char sub[72] = {0};
      if (span == 2)
        snprintf(sub, sizeof(sub), "%s %s", words[s0], words[s0 + 1]);
      else
        snprintf(sub, sizeof(sub), "%s", words[s0]);
      snprintf(out, 72, "%s", sub);
    }
  }
}

static float train_seq(const Net *m, Net *g, const char *seq, float inv_bs) {
  int ids[76], len = 0;
  ids[len++] = 0;
  for (int i = 0; seq[i] && len < 74; i++)
    ids[len++] = tok_id(seq[i]);
  ids[len++] = 40;
  float loss = 0.0f;
  for (int t = 0; t + 1 < len; t++) {
    int i0 = (t >= 2) ? ids[t - 2] : 0, i1 = (t >= 1) ? ids[t - 1] : 0,
        i2 = ids[t], tgt = ids[t + 1];
    float h[NNR_HID], logits[NNR_VOCAB], probs[NNR_VOCAB], mx = -1e9f,
                                                           se = 0.0f;
    for (int o = 0; o < NNR_HID; o++) {
      float a = m->bconv[o];
      for (int c = 0; c < NNR_EMB; c++)
        a += m->wconv[o][0][c] * m->emb[i0][c] +
             m->wconv[o][1][c] * m->emb[i1][c] +
             m->wconv[o][2][c] * m->emb[i2][c];
      h[o] = lrelu(a);
    }
    for (int v = 0; v < NNR_VOCAB; v++) {
      float a = m->bout[v];
      for (int o = 0; o < NNR_HID; o++)
        a += m->wout[v][o] * h[o];
      logits[v] = a;
      if (a > mx)
        mx = a;
    }
    for (int v = 0; v < NNR_VOCAB; v++)
      se += (probs[v] = expf(logits[v] - mx));
    float inv_se = 1.0f / (se + 1e-12f);
    for (int v = 0; v < NNR_VOCAB; v++)
      probs[v] *= inv_se;
    loss -= logf(probs[tgt] + 1e-12f);
    float dh[NNR_HID] = {0};
    for (int v = 0; v < NNR_VOCAB; v++) {
      float dl = (probs[v] - (v == tgt ? 1.0f : 0.0f)) * inv_bs;
      g->bout[v] += dl;
      for (int o = 0; o < NNR_HID; o++) {
        g->wout[v][o] += dl * h[o];
        dh[o] += dl * m->wout[v][o];
      }
    }
    for (int o = 0; o < NNR_HID; o++) {
      float da = dh[o] * dlrelu(h[o]);
      g->bconv[o] += da;
      for (int c = 0; c < NNR_EMB; c++) {
        g->wconv[o][0][c] += da * m->emb[i0][c];
        g->wconv[o][1][c] += da * m->emb[i1][c];
        g->wconv[o][2][c] += da * m->emb[i2][c];
        g->emb[i0][c] += da * m->wconv[o][0][c];
        g->emb[i1][c] += da * m->wconv[o][1][c];
        g->emb[i2][c] += da * m->wconv[o][2][c];
      }
    }
  }
  return loss / (float)(len - 1);
}

static void export_arr(FILE *fp, const char *decl, const float *a, int n) {
  fprintf(fp, "%s = {", decl);
  for (int i = 0; i < n; i++)
    fprintf(fp, "%.8ef%s", a[i], i + 1 < n ? "," : "");
  fprintf(fp, "};\n");
}

int main(void) {
  load_scp_vocab("MASTER.SCP");
  g_scp_train_count = (g_scp_count > 100) ? (g_scp_count * 19) / 20 : g_scp_count;
  Net net, grad;
  memset(&net, 0, sizeof(net));
  uint32_t rng = 0x20261210u;
  for (int i = 0; i < D_EMB; i++)
    ((float *)net.emb)[i] = rand_n(&rng) * 0.15f;
  for (int i = 0; i < D_CONV; i++)
    ((float *)net.wconv)[i] = rand_n(&rng) * sqrtf(2.0f / (3 * NNR_EMB));
  for (int i = 0; i < D_OUT; i++)
    ((float *)net.wout)[i] = rand_n(&rng) * sqrtf(1.0f / NNR_HID);
  float *w = (float *)&net, *g = (float *)&grad,
        *m1 = calloc(N_PARAMS, sizeof(float)),
        *m2 = calloc(N_PARAMS, sizeof(float));
  int steps = 2000, bs = 128;
  for (int step = 1; step <= steps; step++) {
    memset(&grad, 0, sizeof(grad));
    double b_loss = 0.0;
#pragma omp parallel reduction(+ : b_loss)
    {
      Net lg;
      memset(&lg, 0, sizeof(lg));
#pragma omp for schedule(static)
      for (int i = 0; i < bs; i++) {
        uint32_t lrng = (uint32_t)(step * bs + i + 1) * 2654435761u;
        rng_next(&lrng);
        char seq[72];
        gen_utterance_range(&lrng, seq, 0, g_scp_train_count);
        b_loss += train_seq(&net, &lg, seq, 1.0f / bs);
      }
#pragma omp critical
      for (int p = 0; p < N_PARAMS; p++)
        g[p] += ((float *)&lg)[p];
    }
    float lr = 3e-3f * (1.0f - 0.85f * (float)step / (float)steps);
    float bc1 = 1.0f - powf(0.9f, (float)step),
          bc2 = 1.0f - powf(0.999f, (float)step);
    for (int p = 0; p < N_PARAMS; p++) {
      w[p] *= (1.0f - lr * 1e-4f);
      m1[p] = 0.9f * m1[p] + 0.1f * g[p];
      m2[p] = 0.999f * m2[p] + 0.001f * g[p] * g[p];
      w[p] -= lr * (m1[p] / bc1) / (sqrtf(m2[p] / bc2) + 1e-8f);
    }
    if (step % 400 == 0) {
      double v_loss = 0.0;
      Net dummy_g;
      memset(&dummy_g, 0, sizeof(dummy_g));
      for (int vi = 0; vi < 256; vi++) {
        uint32_t vrng = 0x55AA1234u ^ (uint32_t)(vi * 2654435761u);
        char vseq[72];
        gen_utterance_range(&vrng, vseq, g_scp_train_count, g_scp_count);
        v_loss += train_seq(&net, &dummy_g, vseq, 0.0f);
      }
      printf("Step %4d/%d | train_nll = %.4f | val_nll = %.4f\n", step, steps,
             b_loss / bs, v_loss / 256.0);
    }
  }
  FILE *fp = fopen("nn_rerank_weights.h", "w");
  if (fp) {
    char d[128];
    fprintf(fp,
            "// Trained on %d utterances (%d steps x %d batch)\n"
            "#ifndef NN_RERANK_WEIGHTS_H\n#define NN_RERANK_WEIGHTS_H\n"
            "#define NNR_WEIGHTS_VERSION 1\n#pragma GCC diagnostic push\n"
            "#pragma GCC diagnostic ignored %c-Wmissing-braces%c\n\n"
            "static const int NNR_HAS_WEIGHTS = 1;\n",
            steps * bs, steps, bs, '"', '"');
    snprintf(d, sizeof(d), "static const float E_CHAR[%d][%d]", NNR_VOCAB,
             NNR_EMB);
    export_arr(fp, d, (const float *)net.emb, D_EMB);
    snprintf(d, sizeof(d), "static const float W_CONV[%d][3][%d]", NNR_HID,
             NNR_EMB);
    export_arr(fp, d, (const float *)net.wconv, D_CONV);
    snprintf(d, sizeof(d), "static const float B_CONV[%d]", NNR_HID);
    export_arr(fp, d, net.bconv, NNR_HID);
    snprintf(d, sizeof(d), "static const float W_OUT[%d][%d]", NNR_VOCAB,
             NNR_HID);
    export_arr(fp, d, (const float *)net.wout, D_OUT);
    snprintf(d, sizeof(d), "static const float B_OUT[%d]", NNR_VOCAB);
    export_arr(fp, d, net.bout, NNR_VOCAB);
    fprintf(fp, "\n#pragma GCC diagnostic pop\n#endif\n");
    fclose(fp);
    printf("[TRAIN-RERANK] Exported nn_rerank_weights.h\n");
  }
  free(g_scp_calls);
  free(m1);
  free(m2);
  return 0;
}
