#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define FS 48000
#define DUR_SEC 18
#define NSAMP (FS * DUR_SEC)

typedef struct {
  double freq_hz, drift_hz_s, amp, weight, jitter;
  double qsb_hz, qsb_depth, qsk_clip_ms, rise_ms;
  double start_s;
  const char *msg;
} SpeedJumpTx;

static uint32_t g_rng = 0x5EED7777u;
static double rand_u(void) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return (double)(g_rng & 0xFFFFFFu) / 16777216.0;
}
static double rand_gauss(void) {
  double s = 0.0;
  for (int i = 0; i < 6; i++)
    s += rand_u();
  return (s - 3.0) * 1.41421356;
}

static const char *morse_pat(char c) {
  static const struct {
    char ch;
    const char *p;
  } tbl[] = {{'A', ".-"},    {'B', "-..."},  {'C', "-.-."},  {'D', "-.."},
             {'E', "."},     {'F', "..-."},  {'G', "--."},   {'H', "...."},
             {'I', ".."},    {'J', ".---"},  {'K', "-.-"},   {'L', ".-.."},
             {'M', "--"},    {'N', "-."},    {'O', "---"},   {'P', ".--."},
             {'Q', "--.-"},  {'R', ".-."},   {'S', "..."},   {'T', "-"},
             {'U', "..-"},   {'V', "...-"},  {'W', ".--"},   {'X', "-..-"},
             {'Y', "-.--"},  {'Z', "--.."},  {'0', "-----"}, {'1', ".----"},
             {'2', "..---"}, {'3', "...--"}, {'4', "....-"}, {'5', "....."},
             {'6', "-...."}, {'7', "--..."}, {'8', "---.."}, {'9', "----."},
             {'/', "-..-."}, {'?', "..--.."}};
  for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++)
    if (tbl[i].ch == c)
      return tbl[i].p;
  return NULL;
}

static void add_tone(float *buf, int s0, int len, const SpeedJumpTx *tx,
                     double *phase, int clip_first) {
  int ramp = (int)(tx->rise_ms * 0.001 * FS);
  if (ramp < 12)
    ramp = 12;
  int skip = clip_first ? (int)(tx->qsk_clip_ms * 0.001 * FS) : 0;
  for (int i = skip; i < len && (s0 + i) < NSAMP; i++) {
    int idx = s0 + i;
    double t = (double)idx / FS;
    double f = tx->freq_hz + tx->drift_hz_s * (t - tx->start_s);
    *phase += (2.0 * M_PI * f) / FS;
    double env = 1.0;
    if (i - skip < ramp)
      env = 0.5 * (1.0 - cos(M_PI * (i - skip) / (double)ramp));
    else if (len - i < ramp)
      env = 0.5 * (1.0 - cos(M_PI * (len - i) / (double)ramp));
    double qsb =
        1.0 - tx->qsb_depth * 0.5 * (1.0 - cos(2.0 * M_PI * tx->qsb_hz * t));
    buf[idx] += (float)(tx->amp * qsb * env * sin(*phase));
  }
}

/* Message syntax supports inline "@<wpm> " tokens to switch WPM mid-tx */
static void render_tx(float *buf, const SpeedJumpTx *tx) {
  double wpm = 24.0, phase = rand_u() * 6.28;
  int pos = (int)(tx->start_s * FS), first_elem = 1;
  const char *p = tx->msg;
  while (*p && pos < NSAMP) {
    if (*p == '@') {
      char *endp = NULL;
      double next_wpm = strtod(p + 1, &endp);
      if (endp && endp > p + 1 && next_wpm >= 10.0 && next_wpm <= 60.0) {
        wpm = next_wpm;
        p = endp;
        while (*p == ' ')
          p++;
        continue;
      }
    }
    double dot_s = 1.2 / wpm, dah_s = dot_s * tx->weight;
    double elem_gap = dot_s * (2.0 - (tx->weight / 3.0));
    if (elem_gap < dot_s * 0.65)
      elem_gap = dot_s * 0.65;
    if (*p == ' ') {
      pos += (int)((dot_s * 7.2 - dot_s * 3.1) * FS);
      first_elem = 1;
      p++;
      continue;
    }
    const char *pat = morse_pat(*p++);
    if (!pat)
      continue;
    for (int k = 0; pat[k] && pos < NSAMP; k++) {
      double jit = 1.0 + tx->jitter * (rand_u() * 2.0 - 1.0);
      double dur = (pat[k] == '-' ? dah_s : dot_s) * jit;
      int len = (int)(dur * FS);
      add_tone(buf, pos, len, tx, &phase, first_elem);
      first_elem = 0;
      pos += len + (int)((pat[k + 1] ? elem_gap : (dot_s * 3.1)) * FS);
    }
  }
}

static void write_wav(const char *path, const float *buf) {
  FILE *fp = fopen(path, "wb");
  if (!fp)
    return;
  uint32_t data_bytes = NSAMP * 2, riff_size = 36 + data_bytes;
  uint16_t fmt = 1, ch = 1, align = 2, bits = 16;
  uint32_t sr = FS, br = FS * 2, sub1 = 16;
  fwrite("RIFF", 1, 4, fp);
  fwrite(&riff_size, 4, 1, fp);
  fwrite("WAVEfmt ", 1, 8, fp);
  fwrite(&sub1, 4, 1, fp);
  fwrite(&fmt, 2, 1, fp);
  fwrite(&ch, 2, 1, fp);
  fwrite(&sr, 4, 1, fp);
  fwrite(&br, 4, 1, fp);
  fwrite(&align, 2, 1, fp);
  fwrite(&bits, 2, 1, fp);
  fwrite("data", 1, 4, fp);
  fwrite(&data_bytes, 4, 1, fp);
  for (int i = 0; i < NSAMP; i++) {
    float v = buf[i] > 0.98f ? 0.98f : (buf[i] < -0.98f ? -0.98f : buf[i]);
    int16_t s = (int16_t)(v * 32000.0f);
    fwrite(&s, 2, 1, fp);
  }
  fclose(fp);
}

int main(void) {
  float *buf = calloc(NSAMP, sizeof(float));
  if (!buf)
    return 1;
  static const SpeedJumpTx txs[] = {
      {900.0, 0.0, 0.42, 3.0, 0.04, 0.0, 0.0, 0.0, 2.0, 0.5,
       "@20 K1TTT @35 TEST @20 K1TTT @35 TEST"},
      {1350.0, 0.0, 0.36, 3.05, 0.05, 0.0, 0.0, 0.0, 2.0, 1.2,
       "@22 DL1ABC @36 5NN 14 TU"},
      {1800.0, 0.0, 0.38, 3.0, 0.04, 0.0, 0.0, 0.0, 2.0, 0.8,
       "@19 VE3XYZ @34 TEST @19 VE3XYZ @34 K"},
      {2250.0, 0.4, 0.28, 3.1, 0.06, 0.25, 0.25, 0.0, 2.0, 2.0,
       "@21 JA1XYZ @34 TEST @21 JA1XYZ @34 TU"},
  };
  for (size_t i = 0; i < sizeof(txs) / sizeof(txs[0]); i++)
    render_tx(buf, &txs[i]);
  for (int i = 0; i < NSAMP; i++)
    buf[i] += (float)(0.045 * rand_gauss());
  write_wav("test_track7.wav", buf);
  free(buf);
  printf("Wrote test_track7.wav (18s, 48kHz, 4 slow-call + fast-macro txs)\n");
  return 0;
}
