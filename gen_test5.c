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

static void mix_station(float *mix_buf, size_t total_samples,
                        double start_sec, const char *msg,
                        double base_freq_hz, double drift_hz_per_sec,
                        double wpm, double amp,
                        double qsb_rate_hz, double qsb_depth,
                        double fist_jitter) {
    double dot_ms = 1200.0 / wpm;
    size_t idx = (size_t)(start_sec * SAMPLE_RATE);
    double phase = 0.0;
    size_t ramp = (size_t)(0.004 * SAMPLE_RATE);

    for (size_t m = 0; msg[m] != '\0' && idx < total_samples; m++) {
        char c = msg[m];
        if (c == ' ') {
            double j = 1.0 + fist_jitter * (rand_uniform() * 2.0 - 1.0);
            idx += (size_t)((dot_ms * 4.0 * j / 1000.0) * SAMPLE_RATE);
            continue;
        }
        const char *pat = lookup_morse(c);
        if (!pat) continue;

        for (size_t k = 0; pat[k] != '\0' && idx < total_samples; k++) {
            double j_elem = 1.0 + fist_jitter * (rand_uniform() * 2.0 - 1.0);
            double elem_ms = ((pat[k] == '-') ? (dot_ms * 3.0) : dot_ms) * j_elem;
            size_t n = (size_t)((elem_ms / 1000.0) * SAMPLE_RATE + 0.5);
            size_t r = (ramp * 2 > n) ? (n / 2) : ramp;

            for (size_t i = 0; i < n && idx < total_samples; i++, idx++) {
                double t = (double)idx / SAMPLE_RATE;
                double env = 1.0;
                if (i < r) env = 0.5 * (1.0 - cos(M_PI * (double)i / (double)r));
                else if (i >= n - r) env = 0.5 * (1.0 - cos(M_PI * (double)(n - 1 - i) / (double)r));

                double qsb = 1.0 - qsb_depth * 0.5 * (1.0 - cos(2.0 * M_PI * qsb_rate_hz * t));
                double inst_freq = base_freq_hz + drift_hz_per_sec * (t - start_sec);
                phase += (2.0 * M_PI * inst_freq) / SAMPLE_RATE;
                mix_buf[idx] += (float)(amp * qsb * env * sin(phase));
            }
            if (pat[k + 1] != '\0') {
                double j_gap = 1.0 + fist_jitter * (rand_uniform() * 2.0 - 1.0);
                idx += (size_t)((dot_ms * j_gap / 1000.0) * SAMPLE_RATE);
            }
        }
        double j_cgap = 1.0 + fist_jitter * (rand_uniform() * 2.0 - 1.0);
        idx += (size_t)((dot_ms * 3.0 * j_cgap / 1000.0) * SAMPLE_RATE);
    }
}

int main(void) {
    srand(8888);

    const double duration_sec = 25.0;
    const size_t total_samples = (size_t)(duration_sec * SAMPLE_RATE);
    float *mix = calloc(total_samples, sizeof(float));
    if (!mix) return 1;

    // 8 simultaneous stations spread across the full 50 - 5000 Hz passband
    mix_station(mix, total_samples, 0.5, "CQ DX DE ZL1AA ZL1AA K",       240.0,  0.0, 16.0, 0.19, 0.00, 0.00, 0.00);
    mix_station(mix, total_samples, 0.8, "CQ TEST DE K3LR K3LR TEST",   620.0,  0.0, 35.0, 0.25, 0.00, 0.00, 0.00);
    mix_station(mix, total_samples, 1.1, "K3LR DE W9XYZ 599 IL",       1090.0,  0.0, 22.0, 0.23, 0.00, 0.00, 0.00);
    mix_station(mix, total_samples, 1.3, "CQ POTA DE N4BAMA/P K",      1580.0,  0.0, 18.0, 0.24, 0.25, 0.55, 0.00);
    mix_station(mix, total_samples, 0.7, "CQ WW DE OH2BH OH2BH",       2150.0,  3.0, 28.0, 0.22, 0.00, 0.00, 0.00);
    mix_station(mix, total_samples, 1.5, "R TU 73 DE G4JKL SK",        2780.0,  0.0, 14.0, 0.21, 0.00, 0.00, 0.00);
    mix_station(mix, total_samples, 1.0, "CQ SOTA DE W0MNA/P K",       3450.0,  0.0, 25.0, 0.23, 0.00, 0.00, 0.10);
    mix_station(mix, total_samples, 1.7, "QRZ? DE JA3ABC JA3ABC",      4520.0, -1.5, 30.0, 0.22, 0.00, 0.00, 0.00);

    // AWGN + sparse QRN static crashes (scaled for 48 kHz)
    const double noise_std = 0.075;
    for (size_t i = 0; i < total_samples; i++) {
        double s = (double)mix[i] + noise_std * rand_gaussian();
        if ((i % 240000) < 60) {
            s += 0.75 * rand_gaussian();
        }
        if (s > 0.99) s = 0.99;
        if (s < -0.99) s = -0.99;
        mix[i] = (float)s;
    }

    FILE *out = fopen("test_track5.wav", "wb");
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
    printf("Generated test_track5.wav (all 8 simultaneous channels active across 50-5000 Hz)\n");
    return 0;
}
