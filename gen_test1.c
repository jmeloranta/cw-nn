#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <ctype.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define SAMPLE_RATE 48000

typedef struct {
    char ch;
    const char *pat;
} MorseMap;

static const MorseMap TABLE[] = {
    {'A', ".-"},    {'B', "-..."},  {'C', "-.-."},  {'D', "-.."},
    {'E', "."},     {'F', "..-."},  {'G', "--."},   {'H', "...."},
    {'I', ".."},    {'J', ".---"},  {'K', "-.-"},   {'L', ".-.."},
    {'M', "--"},    {'N', "-."},    {'O', "---"},   {'P', ".--."},
    {'Q', "--.-"},  {'R', ".-."},   {'S', "..."},   {'T', "-"},
    {'U', "..-"},   {'V', "...-"},  {'W', ".--"},   {'X', "-..-"},
    {'Y', "-.--"},  {'Z', "--.."},
    {'0', "-----"}, {'1', ".----"}, {'2', "..---"}, {'3', "...--"},
    {'4', "....-"}, {'5', "....."}, {'6', "-...."}, {'7', "--..."},
    {'8', "---.."}, {'9', "----."},
    {'/', "-..-."}, {'?', "..--.."}, {'=', "-...-"}, {'+', ".-.-."}
};

static const char *lookup_morse(char c) {
    c = (char)toupper((unsigned char)c);
    for (size_t i = 0; i < sizeof(TABLE) / sizeof(TABLE[0]); i++) {
        if (TABLE[i].ch == c) return TABLE[i].pat;
    }
    return NULL;
}

static double rand_uniform(void) {
    return (rand() + 1.0) / (RAND_MAX + 2.0);
}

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
    uint16_t audio_fmt = 1; // PCM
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

static void append_tone(float **buf, size_t *len, size_t *cap,
                        double freq_hz, double dur_ms, double amp, double *phase) {
    size_t n = (size_t)((dur_ms / 1000.0) * SAMPLE_RATE + 0.5);
    size_t ramp = (size_t)(0.005 * SAMPLE_RATE); // 5 ms raised-cosine edge
    if (ramp * 2 > n) ramp = n / 2;

    if (*len + n > *cap) {
        *cap = (*len + n) * 2 + 4096;
        *buf = realloc(*buf, (*cap) * sizeof(float));
    }

    double dphi = (2.0 * M_PI * freq_hz) / SAMPLE_RATE;
    for (size_t i = 0; i < n; i++) {
        double env = 1.0;
        if (i < ramp) {
            env = 0.5 * (1.0 - cos(M_PI * (double)i / (double)ramp));
        } else if (i >= n - ramp) {
            env = 0.5 * (1.0 - cos(M_PI * (double)(n - 1 - i) / (double)ramp));
        }
        (*buf)[(*len)++] = (float)(amp * env * sin(*phase));
        *phase += dphi;
    }
}

static void append_silence(float **buf, size_t *len, size_t *cap, double dur_ms) {
    size_t n = (size_t)((dur_ms / 1000.0) * SAMPLE_RATE + 0.5);
    if (*len + n > *cap) {
        *cap = (*len + n) * 2 + 4096;
        *buf = realloc(*buf, (*cap) * sizeof(float));
    }
    memset(*buf + *len, 0, n * sizeof(float));
    *len += n;
}

int main(void) {
    srand(42);

    const char *message = "CQ CQ DE W1AW/4 W1AW/4 K";
    const double freq_hz = 700.0;
    const double wpm = 20.0;
    const double dot_ms = 1200.0 / wpm; // 60 ms
    const double tone_amp = 0.35;
    const double noise_std = 0.08;

    float *samples = NULL;
    size_t len = 0, cap = 0;
    double phase = 0.0;

    append_silence(&samples, &len, &cap, 1000.0);

    for (size_t i = 0; message[i] != '\0'; i++) {
        char c = message[i];
        if (c == ' ') {
            append_silence(&samples, &len, &cap, dot_ms * 4.0);
            continue;
        }
        const char *pat = lookup_morse(c);
        if (!pat) continue;

        for (size_t k = 0; pat[k] != '\0'; k++) {
            double elem_dur = (pat[k] == '-') ? (dot_ms * 3.0) : dot_ms;
            append_tone(&samples, &len, &cap, freq_hz, elem_dur, tone_amp, &phase);
            if (pat[k + 1] != '\0') {
                append_silence(&samples, &len, &cap, dot_ms);
            }
        }
        append_silence(&samples, &len, &cap, dot_ms * 3.0);
    }

    append_silence(&samples, &len, &cap, 2000.0);

    for (size_t i = 0; i < len; i++) {
        double noisy = (double)samples[i] + noise_std * rand_gaussian();
        if (noisy > 0.99) noisy = 0.99;
        if (noisy < -0.99) noisy = -0.99;
        samples[i] = (float)noisy;
    }

    FILE *out = fopen("test_track1.wav", "wb");
    if (!out) {
        fprintf(stderr, "Failed to open test_track1.wav\n");
        free(samples);
        return 1;
    }

    write_wav_header(out, (uint32_t)len);
    for (size_t i = 0; i < len; i++) {
        int16_t pcm = (int16_t)(samples[i] * 32767.0f);
        fwrite(&pcm, sizeof(int16_t), 1, out);
    }

    fclose(out);
    free(samples);
    printf("Generated test_track1.wav (700.0 Hz, 20 WPM): \"%s\"\n", message);
    return 0;
}
