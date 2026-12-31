#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define SAMPLE_RATE 48000

typedef struct {
  char ch;
  const char *pat;
} MorseMap;

static const MorseMap TABLE[] = {
    {'A', ".-"},    {'B', "-..."},   {'C', "-.-."},  {'D', "-.."},
    {'E', "."},     {'F', "..-."},   {'G', "--."},   {'H', "...."},
    {'I', ".."},    {'J', ".---"},   {'K', "-.-"},   {'L', ".-.."},
    {'M', "--"},    {'N', "-."},     {'O', "---"},   {'P', ".--."},
    {'Q', "--.-"},  {'R', ".-."},    {'S', "..."},   {'T', "-"},
    {'U', "..-"},   {'V', "...-"},   {'W', ".--"},   {'X', "-..-"},
    {'Y', "-.--"},  {'Z', "--.."},   {'0', "-----"}, {'1', ".----"},
    {'2', "..---"}, {'3', "...--"},  {'4', "....-"}, {'5', "....."},
    {'6', "-...."}, {'7', "--..."},  {'8', "---.."}, {'9', "----."},
    {'/', "-..-."}, {'?', "..--.."}, {'=', "-...-"}, {'+', ".-.-."}};

static const char *lookup_morse(char c) {
  c = (char)toupper((unsigned char)c);
  for (size_t i = 0; i < sizeof(TABLE) / sizeof(TABLE[0]); i++)
    if (TABLE[i].ch == c)
      return TABLE[i].pat;
  return NULL;
}

static double rand_uniform(void) { return (rand() + 1.0) / (RAND_MAX + 2.0); }

static double rand_gaussian(void) {
  double u1 = rand_uniform(), u2 = rand_uniform();
  return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void write_wav_header(FILE *f, uint32_t num_samples) {
  uint32_t byte_rate = SAMPLE_RATE * 2, riff_size = 36 + num_samples * 2;
  uint32_t data_bytes = num_samples * 2, fmt_size = 16, sr = SAMPLE_RATE;
  uint16_t block_align = 2, bits = 16, audio_fmt = 1, ch = 1;
  fwrite("RIFF", 1, 4, f);
  fwrite(&riff_size, 4, 1, f);
  fwrite("WAVEfmt ", 1, 8, f);
  fwrite(&fmt_size, 4, 1, f);
  fwrite(&audio_fmt, 2, 1, f);
  fwrite(&ch, 2, 1, f);
  fwrite(&sr, 4, 1, f);
  fwrite(&byte_rate, 4, 1, f);
  fwrite(&block_align, 2, 1, f);
  fwrite(&bits, 2, 1, f);
  fwrite("data", 1, 4, f);
  fwrite(&data_bytes, 4, 1, f);
}

static void mix_dx_station(float *buf, size_t total, double start_s,
                           const char *msg, double freq_hz, double wpm,
                           double amp, double qsb_hz, double qsb_d,
                           double flt_hz, double flt_d) {
  double dot_ms = 1200.0 / wpm, phase = 0.0;
  size_t idx = (size_t)(start_s * SAMPLE_RATE);
  size_t ramp = (size_t)(0.004 * SAMPLE_RATE);
  for (size_t m = 0; msg[m] != '\0' && idx < total; m++) {
    if (msg[m] == ' ') {
      idx += (size_t)((dot_ms * 5.5 / 1000.0) * SAMPLE_RATE);
      continue;
    }
    const char *pat = lookup_morse(msg[m]);
    if (!pat)
      continue;
    for (size_t k = 0; pat[k] != '\0' && idx < total; k++) {
      double elem_ms = (pat[k] == '-') ? (dot_ms * 3.0) : dot_ms;
      size_t n = (size_t)((elem_ms / 1000.0) * SAMPLE_RATE + 0.5);
      size_t r = (ramp * 2 > n) ? (n / 2) : ramp;
      for (size_t i = 0; i < n && idx < total; i++, idx++) {
        double env = 1.0;
        if (i < r)
          env = 0.5 * (1.0 - cos(M_PI * (double)i / (double)r));
        else if (i >= n - r)
          env = 0.5 * (1.0 - cos(M_PI * (double)(n - 1 - i) / (double)r));
        double t = (double)idx / SAMPLE_RATE;
        double qsb = 1.0 - qsb_d * 0.5 * (1.0 - cos(2.0 * M_PI * qsb_hz * t));
        double flt = (flt_d > 0.0)
                         ? (1.0 - flt_d * 0.5 * (1.0 - sin(2.0 * M_PI * flt_hz * t)))
                         : 1.0;
        phase += (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
        buf[idx] += (float)(amp * qsb * flt * env * sin(phase));
      }
      if (pat[k + 1] != '\0')
        idx += (size_t)((dot_ms / 1000.0) * SAMPLE_RATE);
    }
    idx += (size_t)((dot_ms * 3.0 / 1000.0) * SAMPLE_RATE);
  }
}

int main(void) {
  srand(7388);
  const size_t total = (size_t)(28.0 * SAMPLE_RATE);
  float *mix = calloc(total, sizeof(float));
  if (!mix)
    return 1;

  mix_dx_station(mix, total, 1.2, "CQ DX DE 3D2AG 3D2AG K", 620.0, 16.0,
                 0.070, 0.45, 0.45, 0.0, 0.0);
  mix_dx_station(mix, total, 2.0, "CQ DX DE T32AZ T32AZ UP 2", 1180.0, 19.0,
                 0.074, 0.35, 0.35, 3.8, 0.30);
  mix_dx_station(mix, total, 1.5, "CQ DX DE FK8GM FK8GM K", 1740.0, 15.0,
                 0.070, 0.50, 0.40, 0.0, 0.0);
  mix_dx_station(mix, total, 2.4, "CQ IOTA DE VK9XY VK9XY K", 2290.0, 21.0,
                 0.068, 0.35, 0.38, 0.0, 0.0);

  const double noise_std = 0.14;
  for (size_t i = 0; i < total; i++) {
    double s = (double)mix[i] + noise_std * rand_gaussian();
    if ((i % 288000) < 32)
      s += 0.35 * rand_gaussian();
    if (s > 0.99)
      s = 0.99;
    if (s < -0.99)
      s = -0.99;
    mix[i] = (float)s;
  }

  FILE *out = fopen("test_dx.wav", "wb");
  if (!out) {
    free(mix);
    return 1;
  }
  write_wav_header(out, (uint32_t)total);
  for (size_t i = 0; i < total; i++) {
    int16_t pcm = (int16_t)(mix[i] * 32767.0f);
    fwrite(&pcm, sizeof(int16_t), 1, out);
  }
  fclose(out);
  free(mix);
  printf("Generated test_dx.wav (4 weak QSB/polar-flutter DX stations)\n");
  return 0;
}
