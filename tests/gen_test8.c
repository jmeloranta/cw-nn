#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
  for (size_t i = 0; i < sizeof(TABLE) / sizeof(TABLE[0]); i++) {
    if (TABLE[i].ch == c)
      return TABLE[i].pat;
  }
  return NULL;
}

static double rand_uniform(void) { return (rand() + 1.0) / (RAND_MAX + 2.0); }

static double rand_gaussian(void) {
  double u1 = rand_uniform();
  double u2 = rand_uniform();
  return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void write_wav_header(FILE *f, uint32_t num_samples) {
  uint32_t byte_rate = SAMPLE_RATE * 2;
  uint16_t block_align = 2;
  uint16_t bits_per_sample = 16;
  uint32_t data_bytes = num_samples * 2;
  uint32_t riff_size = 36 + data_bytes;

  fwrite("RIFF", 1, 4, f);
  fwrite(&riff_size, 4, 1, f);
  fwrite("WAVE", 1, 4, f);
  fwrite("fmt ", 1, 4, f);

  uint32_t fmt_size = 16;
  uint16_t audio_fmt = 1;
  uint16_t num_channels = 1;
  uint32_t sr = SAMPLE_RATE;

  fwrite(&fmt_size, 4, 1, f);
  fwrite(&audio_fmt, 2, 1, f);
  fwrite(&num_channels, 2, 1, f);
  fwrite(&sr, 4, 1, f);
  fwrite(&byte_rate, 4, 1, f);
  fwrite(&block_align, 2, 1, f);
  fwrite(&bits_per_sample, 2, 1, f);

  fwrite("data", 1, 4, f);
  fwrite(&data_bytes, 4, 1, f);
}

static void mix_station_farn(float *mix_buf, size_t total_samples,
                             double start_sec, const char *msg, double freq_hz,
                             double char_wpm, double space_wpm, double amp) {
  double char_dot_ms = 1200.0 / char_wpm;
  double space_dot_ms = 1200.0 / space_wpm;
  size_t idx = (size_t)(start_sec * SAMPLE_RATE);
  double phase = 0.0;
  size_t ramp = (size_t)(0.005 * SAMPLE_RATE);

  for (size_t m = 0; msg[m] != '\0' && idx < total_samples; m++) {
    char c = msg[m];
    if (c == ' ') {
      idx += (size_t)((space_dot_ms * 4.0 / 1000.0) * SAMPLE_RATE);
      continue;
    }
    const char *pat = lookup_morse(c);
    if (!pat)
      continue;

    for (size_t k = 0; pat[k] != '\0' && idx < total_samples; k++) {
      double elem_ms = (pat[k] == '-') ? (char_dot_ms * 3.0) : char_dot_ms;
      size_t n = (size_t)((elem_ms / 1000.0) * SAMPLE_RATE + 0.5);
      size_t r = (ramp * 2 > n) ? (n / 2) : ramp;

      for (size_t i = 0; i < n && idx < total_samples; i++, idx++) {
        double env = 1.0;
        if (i < r)
          env = 0.5 * (1.0 - cos(M_PI * (double)i / (double)r));
        else if (i >= n - r)
          env = 0.5 * (1.0 - cos(M_PI * (double)(n - 1 - i) / (double)r));
        phase += (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
        mix_buf[idx] += (float)(amp * env * sin(phase));
      }
      if (pat[k + 1] != '\0')
        idx += (size_t)((char_dot_ms / 1000.0) * SAMPLE_RATE);
    }
    idx += (size_t)((space_dot_ms * 3.0 / 1000.0) * SAMPLE_RATE);
  }
}

int main(void) {
  srand(8080);
  const double duration_sec = 38.0;
  const size_t total_samples = (size_t)(duration_sec * SAMPLE_RATE);
  float *mix = calloc(total_samples, sizeof(float));
  if (!mix)
    return 1;

  // 1. Slow 9 WPM beginner/ragchew CQ at 620 Hz (tests NN_CFG_CTC_MAX_STRIDE=12)
  mix_station_farn(mix, total_samples, 0.8, "CQ CQ DE K7QRS K7QRS K", 620.0,
                   9.0, 9.0, 0.34);

  // 2. Farnsworth 18 WPM chars / 10 WPM spacing ragchew at 1140 Hz
  mix_station_farn(mix, total_samples, 1.2,
                   "W1AW DE VE3FNS UR RST 579 579 NAME IS BOB K", 1140.0, 18.0,
                   10.0, 0.30);

  // 3. Slow 11 WPM portable SOTA call at 1680 Hz
  mix_station_farn(mix, total_samples, 1.5, "CQ SOTA DE VK6QRS/P VK6QRS/P K",
                   1680.0, 11.0, 11.0, 0.28);

  const double noise_std = 0.065;
  for (size_t i = 0; i < total_samples; i++) {
    double s = (double)mix[i] + noise_std * rand_gaussian();
    if (s > 0.99)
      s = 0.99;
    if (s < -0.99)
      s = -0.99;
    mix[i] = (float)s;
  }

  FILE *out = fopen("test_track8.wav", "wb");
  if (!out) {
    free(mix);
    return 1;
  }
  write_wav_header(out, (uint32_t)total_samples);
  for (size_t i = 0; i < total_samples; i++) {
    int16_t pcm = (int16_t)(mix[i] * 32767.0f);
    fwrite(&pcm, sizeof(int16_t), 1, out);
  }
  fclose(out);
  free(mix);
  printf("Generated test_track8.wav (3 stations: 9 WPM, 18/10 Farnsworth, 11 "
         "WPM SOTA)\n");
  return 0;
}
