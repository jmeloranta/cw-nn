#include "dsp_internal.h"
#include "nn_morse.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

const char *encode_symbol(char c);

int compare_doubles(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static const char ALPHABET[NN_NUM_CLASSES] = {
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    '0','1','2','3','4','5','6','7','8','9',
    '/','?'
};

static inline double rand_u(uint32_t *rng) {
    uint32_t x = *rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *rng = x;
    return (double)(x & 0xFFFFFF) / (double)0x1000000;
}
static inline double rand_range(uint32_t *rng, double lo, double hi) { return lo + rand_u(rng) * (hi - lo); }
static inline double rand_gauss(uint32_t *rng) {
    double u1 = rand_u(rng) + 1e-9, u2 = rand_u(rng);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static void eval_5bins_dft(const float *ring, const double *win, int b0, double bins5[5]) {
    for (int k = 0; k < 5; k++) {
        double dphi = (2.0 * M_PI * (MIN_BIN + b0 + k)) / FFT_SIZE;
        double coeff = 2.0 * cos(dphi), s1 = 0.0, s2 = 0.0;
        for (int n = 0; n < WIN_SIZE; n++) {
            double s0 = (double)ring[n] * win[n] + coeff * s1 - s2;
            s2 = s1; s1 = s0;
        }
        double re = s1 - s2 * cos(dphi), im = s2 * sin(dphi);
        bins5[k] = sqrt(re * re + im * im);
    }
}

static void feed_audio_segment(DecoderState *st_dec, StationTracker *st, uint32_t *rng,
                               double freq_hz, double drift_hz_s, double qrm_hz,
                               double sig_amp, double noise_sigma,
                               double qsb_rate, double qsb_depth,
                               double flutter_hz, double flutter_depth,
                               double *phase, double *qrm_phase, double *t_sec,
                               int key_down, int qrm_down, int num_samples) {
    const double step_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE;
    const double dt_s = step_ms / 1000.0;

    for (int i = 0; i < num_samples; i++) {
        double t = *t_sec;
        *phase += (2.0 * M_PI * (freq_hz + drift_hz_s * t)) / SAMPLE_RATE;
        *qrm_phase += (2.0 * M_PI * qrm_hz) / SAMPLE_RATE;

        double qsb = 1.0 - qsb_depth * 0.5 * (1.0 - cos(2.0 * M_PI * qsb_rate * t));
        double flt = 1.0 - flutter_depth * 0.5 * (1.0 - cos(2.0 * M_PI * flutter_hz * t));
        double env = key_down ? (sig_amp * qsb * flt) : 0.0;
        double qrm = qrm_down ? (sig_amp * 0.90 * sin(*qrm_phase)) : 0.0;
        float sample = (float)(env * sin(*phase) + qrm + noise_sigma * rand_gauss(rng));

        st_dec->corr_ring[st_dec->corr_head] = sample;
        if (++st_dec->corr_head >= PRETRIG_RING_SIZE) st_dec->corr_head = 0;
        st_dec->sample_ring[st_dec->ring_fill++] = sample;

        if (st_dec->ring_fill == WIN_SIZE) {
            int b0 = st->tracked_bin - 2;
            if (b0 < 0) b0 = 0;
            if (b0 > NUM_BINS - 5) b0 = NUM_BINS - 5;
            double bins5[5];
            eval_5bins_dft(st_dec->sample_ring, st_dec->hann_window, b0, bins5);

            eval_station_correlator_snr(st_dec, st, dt_s);
            nn_morse_push_frame(&st->nn, st->last_corr_mag, st->env_low, st->env_high,
                                bins5, step_ms, st->est_dot_ms);
            memmove(st_dec->sample_ring, st_dec->sample_ring + HOP_SIZE, (WIN_SIZE - HOP_SIZE) * sizeof(float));
            st_dec->ring_fill = WIN_SIZE - HOP_SIZE;
        }
        *t_sec += 1.0 / SAMPLE_RATE;
    }
}

static void emit_morse_char(DecoderState *dec, StationTracker *st, uint32_t *rng,
                            const char *pat, double dot_ms, double key_wt, double jitter,
                            double freq_hz, double drift, double qrm_hz, double sig_amp,
                            double qsb_rate, double qsb_depth, double flt_hz, double flt_depth,
                            int has_qrm, double *phase, double *qrm_phase, double *t_sec) {
    for (int k = 0; pat[k] != '\0'; k++) {
        double dur_ms = (pat[k] == '-' ? dot_ms * 3.0 : dot_ms) * key_wt * rand_range(rng, 1.0 - jitter, 1.0 + jitter);
        feed_audio_segment(dec, st, rng, freq_hz, drift, qrm_hz, sig_amp, 0.04, qsb_rate, qsb_depth,
                           flt_hz, flt_depth, phase, qrm_phase, t_sec, 1, has_qrm && (k & 1), (int)((dur_ms / 1000.0) * SAMPLE_RATE));
        if (pat[k + 1] != '\0') {
            double gap_ms = dot_ms * (2.0 - key_wt) * rand_range(rng, 1.0 - jitter, 1.0 + jitter);
            feed_audio_segment(dec, st, rng, freq_hz, drift, qrm_hz, sig_amp, 0.04, qsb_rate, qsb_depth,
                               flt_hz, flt_depth, phase, qrm_phase, t_sec, 0, has_qrm && !(k & 1), (int)((gap_ms / 1000.0) * SAMPLE_RATE));
        }
    }
}

typedef struct {
    int32_t y;
    float x[NN_WIN_TICKS][NN_FEAT_DIM];
} TrainRec;

int main(int argc, char **argv) {
    int total_samples = (argc > 1) ? atoi(argv[1]) : 48000;
    const char *out_path = (argc > 2) ? argv[2] : "nn_train_data.bin";

    TrainRec *recs = malloc((size_t)total_samples * sizeof(TrainRec));
    FILE *fp = fopen(out_path, "wb");
    if (!recs || !fp) return 1;

    double dummy_mags[NUM_BINS];
    for (int b = 0; b < NUM_BINS; b++) dummy_mags[b] = 2.5;

    #pragma omp parallel
    {
        DecoderState *dec = calloc(1, sizeof(DecoderState));
        for (int i = 0; i < WIN_SIZE; i++) dec->hann_window[i] = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (WIN_SIZE - 1)));
        for (int i = 0; i < CORR_WIN_SIZE; i++) dec->corr_hann_window[i] = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (CORR_WIN_SIZE - 1)));
        dec->avg_noise_floor = 2.5;
        for (int b = 0; b < NUM_BINS; b++) dec->local_noise_floor[b] = 2.5;

        #pragma omp for schedule(dynamic, 32)
        for (int n = 0; n < total_samples; n++) {
            uint32_t rng = 0x9E3779B9u ^ (uint32_t)(n * 2654435761u);
            int cls = n % NN_NUM_CLASSES;
            double wpm = rand_range(&rng, 13.0, 44.0);
            double dot_ms = 1200.0 / wpm;
            double key_wt = rand_range(&rng, 0.82, 1.22);
            double jitter = rand_range(&rng, 0.0, 0.14);
            double freq_hz = rand_range(&rng, 240.0, 4600.0);
            double drift = (rand_u(&rng) < 0.35) ? rand_range(&rng, -4.0, 4.0) : 0.0;
            double snr_db = rand_range(&rng, 9.0, 32.0);
            double sig_amp = 0.04 * pow(10.0, snr_db / 20.0) * 0.25;
            double qsb_rate = rand_range(&rng, 0.25, 2.5);
            double qsb_depth = rand_range(&rng, 0.0, 0.82);
            double flt_hz = (rand_u(&rng) < 0.25) ? rand_range(&rng, 2.5, 7.0) : 0.0;
            double flt_depth = (flt_hz > 0.0) ? rand_range(&rng, 0.25, 0.65) : 0.0;
            double qrm_hz = freq_hz + ((rand_u(&rng) < 0.5) ? -1.0 : 1.0) * rand_range(&rng, 28.0, 185.0);
            int has_qrm = (rand_u(&rng) < 0.38);

            int bin = (int)llround((freq_hz / BIN_HZ) - MIN_BIN);
            if (bin < 5) bin = 5;
            if (bin >= NUM_BINS - 5) bin = NUM_BINS - 6;

            dec->ring_fill = WIN_SIZE / 2;
            memset(dec->sample_ring, 0, sizeof(dec->sample_ring));

            StationTracker st;
            init_tracker(&st, 1, bin, dummy_mags);
            st.kf_freq_hz = freq_hz + ((rand_u(&rng) < 0.45) ? rand_range(&rng, -14.0, 14.0) : 0.0);
            st.early_redecoded = 1;
            st.est_dot_ms = dot_ms * rand_range(&rng, 0.88, 1.12);
            st.nn.enabled = 1;

            double phase = rand_range(&rng, 0.0, 2.0 * M_PI), qrm_phase = rand_range(&rng, 0.0, 2.0 * M_PI), t_sec = 0.0;
            feed_audio_segment(dec, &st, &rng, freq_hz, drift, qrm_hz, sig_amp, 0.04, qsb_rate, qsb_depth,
                               flt_hz, flt_depth, &phase, &qrm_phase, &t_sec, 0, 0, (int)((dot_ms * 3.0 / 1000.0) * SAMPLE_RATE));

            int n_prev = (int)(rand_u(&rng) * 4.0);
            for (int p = 0; p < n_prev; p++) {
                int p_cls = (int)(rand_u(&rng) * NN_NUM_CLASSES) % NN_NUM_CLASSES;
                emit_morse_char(dec, &st, &rng, encode_symbol(ALPHABET[p_cls]), dot_ms, key_wt, jitter,
                                freq_hz, drift, qrm_hz, sig_amp, qsb_rate, qsb_depth, flt_hz, flt_depth,
                                has_qrm, &phase, &qrm_phase, &t_sec);
                double cgap = (p == n_prev - 1 && rand_u(&rng) < 0.35)
                            ? (dot_ms * rand_range(&rng, 5.5, 8.0))
                            : (dot_ms * rand_range(&rng, 2.6, 4.3));
                feed_audio_segment(dec, &st, &rng, freq_hz, drift, qrm_hz, sig_amp, 0.04, qsb_rate, qsb_depth,
                                   flt_hz, flt_depth, &phase, &qrm_phase, &t_sec, 0, 0, (int)((cgap / 1000.0) * SAMPLE_RATE));
            }

            emit_morse_char(dec, &st, &rng, encode_symbol(ALPHABET[cls]), dot_ms, key_wt, jitter,
                            freq_hz, drift, qrm_hz, sig_amp, qsb_rate, qsb_depth, flt_hz, flt_depth,
                            has_qrm, &phase, &qrm_phase, &t_sec);

            feed_audio_segment(dec, &st, &rng, freq_hz, drift, qrm_hz, sig_amp, 0.04, qsb_rate, qsb_depth,
                               flt_hz, flt_depth, &phase, &qrm_phase, &t_sec, 0, 0, HOP_SIZE);

            recs[n].y = cls;
            nn_morse_export_window(&st.nn, recs[n].x);
        }
        free(dec);
    }

    uint32_t hdr[3] = { (uint32_t)total_samples, NN_WIN_TICKS, NN_FEAT_DIM };
    fwrite(hdr, sizeof(uint32_t), 3, fp);
    fwrite(recs, sizeof(TrainRec), (size_t)total_samples, fp);
    fclose(fp);
    free(recs);
    printf("[GEN-NN] Wrote %d multi-bin (8-feat) C-correlator windows to %s\n", total_samples, out_path);
    return 0;
}
