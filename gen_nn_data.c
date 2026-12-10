#define MINIAUDIO_IMPLEMENTATION
#include "dsp_internal.h"
#include "miniaudio.h"
#include "nn_morse.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *encode_symbol(char c);
int compare_doubles(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static const char ALPHABET[NN_NUM_CLASSES] = {'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
                                              'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
                                              '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '/', '?'};
static const char *CW_PROSIGNS[] = {"CQ", "TEST", "5NN", "599", "TU", "DE", "73", "QRZ?", "AGN", "NR", "RST", "QSL"};
#define SIM_STRIDE 4
#define NOISE_TBL_SIZE 16384
#define NOISE_TBL_MASK (NOISE_TBL_SIZE - 1)
#define MAX_REAL_SAMPLES (SAMPLE_RATE * 24)

static double g_gz_coeff[NUM_BINS], g_gz_cos[NUM_BINS], g_gz_sin[NUM_BINS];
static float *g_real_buf = NULL;
static size_t g_real_len = 0;

static inline uint32_t xorshift32(uint32_t *rng) {
    uint32_t x = *rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return (*rng = x);
}

static inline double rand_u(uint32_t *rng) {
    return (double)(xorshift32(rng) & 0xFFFFFFu) * (1.0 / 16777216.0);
}

static inline double rand_range(uint32_t *rng, double lo, double hi) {
    return lo + rand_u(rng) * (hi - lo);
}

static void load_real_noise_wav(const char *path) {
    if (!path || !path[0]) return;
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 0, SAMPLE_RATE);
    ma_decoder dec;
    if (ma_decoder_init_file(path, &cfg, &dec) != MA_SUCCESS) {
        fprintf(stderr, "[GEN-NN] Warning: could not open noise WAV %s\n", path);
        return;
    }
    int ch = (dec.outputChannels >= 2) ? 2 : 1;
    ma_decoder_uninit(&dec);
    cfg = ma_decoder_config_init(ma_format_f32, (ma_uint32)ch, SAMPLE_RATE);
    if (ma_decoder_init_file(path, &cfg, &dec) != MA_SUCCESS) return;
    g_real_buf = malloc((size_t)MAX_REAL_SAMPLES * sizeof(float));
    float raw[4096];
    double dphi = (2.0 * M_PI * 1500.0) / SAMPLE_RATE, sr = cos(dphi), si = sin(dphi), wr = 1.0, wi = 0.0, sum_sq = 0.0;
    while (g_real_len < MAX_REAL_SAMPLES) {
        ma_uint64 got = 0;
        if (ma_decoder_read_pcm_frames(&dec, raw, 2048, &got) != MA_SUCCESS || got == 0) break;
        for (ma_uint64 i = 0; i < got && g_real_len < MAX_REAL_SAMPLES; i++) {
            double y = (ch == 2) ? ((double)raw[2 * i] * wr - (double)raw[2 * i + 1] * wi) : (double)raw[i];
            g_real_buf[g_real_len++] = (float)y;
            sum_sq += y * y;
            double nwr = wr * sr - wi * si;
            wi = wr * si + wi * sr;
            wr = nwr;
        }
    }
    ma_decoder_uninit(&dec);
    if (g_real_len > SAMPLE_RATE) {
        float scale = (float)(0.04 / (sqrt(sum_sq / (double)g_real_len) + 1e-9));
        for (size_t i = 0; i < g_real_len; i++)
            g_real_buf[i] *= scale;
        printf("[GEN-NN] Loaded %.1fs real off-air %s noise from %s\n", (double)g_real_len / SAMPLE_RATE,
               ch == 2 ? "I/Q" : "audio", path);
    } else {
        free(g_real_buf);
        g_real_buf = NULL;
        g_real_len = 0;
    }
}

static int gen_random_cw_word(uint32_t *rng, char out[10]) {
    if (rand_u(rng) < 0.45) {
        const char *w = CW_PROSIGNS[(int)(rand_u(rng) * 12) % 12];
        snprintf(out, 10, "%s", w);
        return (int)strlen(out);
    }
    int p = 0, n_pre = (rand_u(rng) < 0.65) ? 2 : 1, n_suf = 1 + (int)(rand_u(rng) * 3.0);
    for (int i = 0; i < n_pre; i++)
        out[p++] = (char)('A' + (xorshift32(rng) % 26u));
    out[p++] = (char)('0' + (xorshift32(rng) % 10u));
    for (int i = 0; i < n_suf; i++)
        out[p++] = (char)('A' + (xorshift32(rng) % 26u));
    if (rand_u(rng) < 0.12) {
        out[p++] = '/';
        out[p++] = (rand_u(rng) < 0.7) ? 'P' : 'M';
    }
    out[p] = '\0';
    return p;
}

static double fast_corr_probe(const float *ring, const double *win, int len, int start, double phase, double dphi,
                              double *oi, double *oq) {
    double sp = dphi * SIM_STRIDE, wsr = cos(sp), wsi = -sin(sp), wr = cos(phase), wi = sin(phase), si = 0.0, sq = 0.0;
    int pos = start, cnt = 0;
    for (int n = 0; n < len; n += SIM_STRIDE) {
        double x = (double)ring[pos] * win[n];
        si += x * wr;
        sq += x * wi;
        double nr = wr * wsr - wi * wsi;
        wi = wr * wsi + wi * wsr;
        wr = nr;
        if ((++cnt & 63) == 0) {
            double inv = 1.5 - 0.5 * (wr * wr + wi * wi);
            wr *= inv;
            wi *= inv;
        }
        pos += SIM_STRIDE;
        if (pos >= PRETRIG_RING_SIZE) pos -= PRETRIG_RING_SIZE;
    }
    *oi = si * SIM_STRIDE;
    *oq = sq * SIM_STRIDE;
    return hypot(*oi, *oq);
}

static void step_sim_frame(DecoderState *dec, StationTracker *st, double step_ms) {
    int ws = (dec->corr_head + PRETRIG_RING_SIZE - WIN_SIZE) % PRETRIG_RING_SIZE, b0 = st->tracked_bin - 2;
    b0 = (b0 < 0) ? 0 : ((b0 > NUM_BINS - 5) ? NUM_BINS - 5 : b0);
    double bins5[5], dphi = (2.0 * M_PI * st->kf_freq_hz) / SAMPLE_RATE, ci = 0.0, cq = 0.0;
    for (int k = 0; k < 5; k++) {
        int idx = b0 + k, pos = ws;
        double coeff = g_gz_coeff[idx], s1 = 0.0, s2 = 0.0;
        for (int n = 0; n < WIN_SIZE; n += SIM_STRIDE) {
            double s0 = (double)dec->corr_ring[pos] * dec->hann_window[n] + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
            pos += SIM_STRIDE;
            if (pos >= PRETRIG_RING_SIZE) pos -= PRETRIG_RING_SIZE;
        }
        bins5[k] = hypot(s1 - s2 * g_gz_cos[idx], s2 * g_gz_sin[idx]) * SIM_STRIDE;
    }
    st->iq_phase = fmod(st->iq_phase + dphi * HOP_SIZE, 2.0 * M_PI);
    double mag = fast_corr_probe(dec->corr_ring, dec->hann_window, WIN_SIZE, ws, st->iq_phase, dphi, &ci, &cq),
           nf = 2.5;
    if (st->env_low <= 1e-6) st->env_low = nf;
    if (!st->is_tone_active && mag < nf * 1.6) st->env_low = 0.94 * st->env_low + 0.06 * mag;
    st->env_low = (st->env_low < nf * 0.92) ? nf * 0.92 : ((st->env_low > nf * 2.35) ? nf * 2.35 : st->env_low);
    if (st->env_high <= 1e-6 || mag > st->env_high)
        st->env_high = (st->env_high <= 1e-6) ? mag : (0.45 * st->env_high + 0.55 * mag);
    else if (st->is_tone_active && mag > st->env_low * 2.1)
        st->env_high = 0.90 * st->env_high + 0.10 * mag;
    else
        st->env_high *= 0.996;
    if (st->env_high < st->env_low * 2.45) st->env_high = st->env_low * 2.45;
    double coh = (st->has_prev_iq && mag > 1e-6)
                     ? ((ci * st->prev_iq_i + cq * st->prev_iq_q) / (mag * hypot(st->prev_iq_i, st->prev_iq_q) + 1e-9))
                     : 0.0;
    st->prev_iq_i = ci;
    st->prev_iq_q = cq;
    st->has_prev_iq = (mag / st->env_low > 2.4);
    nn_morse_set_phase_coh(&st->nn, coh);
    nn_morse_push_frame(&st->nn, mag, st->env_low, st->env_high, bins5, step_ms, st->est_dot_ms);
}

typedef struct {
    double freq_hz, drift_hz_s, qrm_hz, qrm_ratio, sig_amp, noise_sigma, qsb_rate, qsb_depth, ramp_sec, phase,
        qrm_phase, t_sec, real_gain;
    int has_qrm, qrm_state, qrm_rem, use_real;
    size_t real_pos;
} SimChan;

static void feed_audio_segment(DecoderState *st_dec, StationTracker *st, uint32_t *rng, const float *noise_tbl,
                               SimChan *sc, int key_down, int num_samples) {
    const double step_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE, dt_step = (double)SIM_STRIDE / SAMPLE_RATE;
    double qp_r = cos(sc->qrm_phase), qp_i = sin(sc->qrm_phase), qd = 2.0 * M_PI * sc->qrm_hz * dt_step, qs_r = cos(qd),
           qs_i = sin(qd);
    double qsb_p = 2.0 * M_PI * sc->qsb_rate * sc->t_sec, qsb_r = cos(qsb_p), qsb_i = sin(qsb_p),
           qsb_d = 2.0 * M_PI * sc->qsb_rate * dt_step, qsb_sr = cos(qsb_d), qsb_si = sin(qsb_d);
    double ph = sc->phase, t = sc->t_sec, dph0 = 2.0 * M_PI * sc->freq_hz * dt_step,
           ddph = 2.0 * M_PI * sc->drift_hz_s * dt_step;
    double sp_r = cos(ph), sp_i = sin(ph), ss_r = cos(dph0 + ddph * t), ss_i = sin(dph0 + ddph * t),
           ds_r = cos(ddph * dt_step), ds_i = sin(ddph * dt_step);
    int ramp = (int)(sc->ramp_sec * SAMPLE_RATE), click_rem = 0;
    double click_amp = 0.0, q1_amp = sc->sig_amp * sc->qrm_ratio;
    uint32_t n_idx = xorshift32(rng) & NOISE_TBL_MASK;
    st->is_tone_active = key_down;

    for (int i = 0; i < num_samples; i += SIM_STRIDE) {
        double sig = 0.0, qrm = 0.0;
        if (key_down) {
            double edge = (ramp > 0 && i < ramp)
                              ? (0.5 * (1.0 - cos(M_PI * i / (double)ramp)))
                              : ((ramp > 0 && i >= num_samples - ramp)
                                     ? (0.5 * (1.0 - cos(M_PI * (num_samples - 1 - i) / (double)ramp)))
                                     : 1.0);
            sig = sc->sig_amp * edge * (1.0 - sc->qsb_depth * 0.5 * (1.0 - qsb_r)) * sp_i;
            double qnr = qsb_r * qsb_sr - qsb_i * qsb_si;
            qsb_i = qsb_r * qsb_si + qsb_i * qsb_sr;
            qsb_r = qnr;
            double snr = sp_r * ss_r - sp_i * ss_i;
            sp_i = sp_r * ss_i + sp_i * ss_r;
            sp_r = snr;
            snr = ss_r * ds_r - ss_i * ds_i;
            ss_i = ss_r * ds_i + ss_i * ds_r;
            ss_r = snr;
        }
        if (sc->has_qrm) {
            sc->qrm_rem -= SIM_STRIDE;
            if (sc->qrm_rem <= 0) {
                sc->qrm_state = !sc->qrm_state;
                sc->qrm_rem = (int)(rand_range(rng, 0.025, 0.145) * SAMPLE_RATE);
            }
            if (sc->qrm_state) {
                qrm = q1_amp * qp_i;
                double nr = qp_r * qs_r - qp_i * qs_i;
                qp_i = qp_r * qs_i + qp_i * qs_r;
                qp_r = nr;
            }
        }
        if (click_rem <= 0 && !sc->use_real && rand_u(rng) < 1.2e-5 * SIM_STRIDE) {
            click_rem = (int)rand_range(rng, 384.0, 1600.0);
            click_amp = sc->sig_amp * rand_range(rng, 0.4, 1.2);
        }
        double bg =
            (sc->use_real && g_real_buf)
                ? (sc->real_gain * (double)g_real_buf[sc->real_pos])
                : (sc->noise_sigma * (double)noise_tbl[n_idx] +
                   (click_rem > 0 ? (click_rem -= SIM_STRIDE, click_amp * noise_tbl[(n_idx + 733u) & NOISE_TBL_MASK])
                                  : 0.0));
        if (sc->use_real && g_real_len > 0) {
            sc->real_pos += SIM_STRIDE;
            if (sc->real_pos >= g_real_len) sc->real_pos -= g_real_len;
        }
        st_dec->corr_ring[st_dec->corr_head] = (float)(sig + qrm + bg);
        n_idx = (n_idx + 1u) & NOISE_TBL_MASK;
        st_dec->corr_head += SIM_STRIDE;
        if (st_dec->corr_head >= PRETRIG_RING_SIZE) st_dec->corr_head -= PRETRIG_RING_SIZE;
        if ((st_dec->ring_fill += SIM_STRIDE) >= HOP_SIZE) {
            st_dec->ring_fill -= HOP_SIZE;
            step_sim_frame(st_dec, st, step_ms);
        }
        t += dt_step;
    }
    sc->phase = key_down
                    ? atan2(sp_i, sp_r)
                    : fmod(ph + (2.0 * M_PI * (sc->freq_hz + sc->drift_hz_s * sc->t_sec) / SAMPLE_RATE) * num_samples,
                           2.0 * M_PI);
    sc->qrm_phase = atan2(qp_i, qp_r);
    sc->t_sec = t;
}

typedef struct {
    int32_t y, key_state;
    float tfeat[NN_TIMING_DIM], x[NN_WIN_TICKS][NN_FEAT_DIM], x_key[NN_WIN_TICKS][NN_FEAT_DIM];
} TrainRec;
int main(int argc, char **argv) {
    int total_samples = (argc > 1) ? atoi(argv[1]) : 96000;
    const char *out_path = (argc > 2) ? argv[2] : "nn_train_data.bin";
    if (argc > 3) load_real_noise_wav(argv[3]);
    TrainRec *recs = malloc((size_t)total_samples * sizeof(TrainRec));
    FILE *fp = fopen(out_path, "wb");
    if (!recs || !fp) return 1;
    double dummy_mags[NUM_BINS];
    for (int b = 0; b < NUM_BINS; b++) {
        dummy_mags[b] = 2.5;
        double dphi = (2.0 * M_PI * (MIN_BIN + b) * SIM_STRIDE) / FFT_SIZE;
        g_gz_cos[b] = cos(dphi);
        g_gz_sin[b] = sin(dphi);
        g_gz_coeff[b] = 2.0 * g_gz_cos[b];
    }
#pragma omp parallel
    {
        DecoderState *dec = calloc(1, sizeof(DecoderState));
        float *noise_tbl = malloc(NOISE_TBL_SIZE * sizeof(float));
        uint32_t init_rng = 0x517CC1B7u ^ (uint32_t)(uintptr_t)&dec;
        for (int i = 0; i < NOISE_TBL_SIZE; i++)
            noise_tbl[i] = (float)(rand_u(&init_rng) + rand_u(&init_rng) + rand_u(&init_rng) - 1.5) * 2.0f;
        for (int i = 0; i < WIN_SIZE; i++)
            dec->hann_window[i] = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (WIN_SIZE - 1)));
#pragma omp for schedule(static, 64)
        for (int n = 0; n < total_samples; n++) {
            uint32_t rng = 0x9E3779B9u ^ (uint32_t)(n * 2654435761u);
            int cls = n % NN_NUM_CLASSES, mode = n % NN_KEY_CLASSES, is_contest = (rand_u(&rng) < 0.65);
            if (mode == 1 && (ALPHABET[cls] == 'E' || ALPHABET[cls] == 'T')) cls = (cls + 1) % NN_NUM_CLASSES;
            double wpm = is_contest ? rand_range(&rng, 25.0, 44.0) : rand_range(&rng, 12.0, 42.0),
                   dot_ms = 1200.0 / wpm;
            double key_wt = rand_range(&rng, 0.80, 1.38), jitter = rand_range(&rng, 0.0, 0.18),
                   freq_hz = rand_range(&rng, 240.0, 4600.0);
            double snr_db = (rand_u(&rng) < 0.45) ? rand_range(&rng, 2.0, 13.0) : rand_range(&rng, 13.0, 36.0);
            int use_real = (g_real_buf != NULL && rand_u(&rng) < 0.65);
            SimChan sc = {.freq_hz = freq_hz,
                          .drift_hz_s = (rand_u(&rng) < 0.4) ? rand_range(&rng, -4.0, 4.0) : 0.0,
                          .qrm_hz = freq_hz + ((rand_u(&rng) < 0.5) ? -1.0 : 1.0) * rand_range(&rng, 15.0, 110.0),
                          .qrm_ratio = rand_range(&rng, 0.4, 1.5),
                          .sig_amp = 0.04 * pow(10.0, snr_db / 20.0) * 0.25,
                          .noise_sigma = 0.04,
                          .qsb_rate = rand_range(&rng, 0.3, 5.0),
                          .qsb_depth = rand_range(&rng, 0.15, 0.90),
                          .ramp_sec = 0.004,
                          .phase = rand_range(&rng, 0.0, 2.0 * M_PI),
                          .qrm_phase = rand_range(&rng, 0.0, 2.0 * M_PI),
                          .real_gain = rand_range(&rng, 0.6, 1.5),
                          .has_qrm = (!use_real && (is_contest || rand_u(&rng) < 0.5)),
                          .qrm_state = (rand_u(&rng) < 0.5),
                          .qrm_rem = (int)(0.05 * SAMPLE_RATE),
                          .use_real = use_real,
                          .real_pos = use_real ? ((size_t)(rand_u(&rng) * (double)(g_real_len - 1)) & ~3u) : 0};
            int bin = (int)llround((freq_hz / BIN_HZ) - MIN_BIN), snap_st = -1;
            bin = (bin < 5) ? 5 : ((bin >= NUM_BINS - 5) ? NUM_BINS - 6 : bin);
            dec->ring_fill = 0;
            dec->corr_head = 0;
            memset(dec->corr_ring, 0, sizeof(dec->corr_ring));
            StationTracker st;
            init_tracker(&st, 1, bin, dummy_mags);
            st.kf_freq_hz = freq_hz + ((rand_u(&rng) < 0.5) ? rand_range(&rng, -14.0, 14.0) : 0.0);
            st.verified = 1;
            st.early_redecoded = 1;
            st.est_dot_ms = dot_ms * rand_range(&rng, 0.82, 1.20);
            st.nn.enabled = 1;
            feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0, ((int)((dot_ms * 3.0 / 1000.0) * SAMPLE_RATE)) & ~3);
            char cw[10];
            int cw_len = gen_random_cw_word(&rng, cw), use_cw = (rand_u(&rng) < 0.55),
                n_prev = use_cw ? (cw_len - 1) : (1 + (int)(rand_u(&rng) * 3.0));
            for (int p = 0; p < n_prev; p++) {
                char pch = use_cw ? cw[p] : ALPHABET[(int)(rand_u(&rng) * NN_NUM_CLASSES) % NN_NUM_CLASSES];
                const char *pat = encode_symbol(pch);
                for (int k = 0; pat[k]; k++) {
                    double d =
                        (pat[k] == '-' ? dot_ms * 3.0 : dot_ms) * key_wt * rand_range(&rng, 1.0 - jitter, 1.0 + jitter);
                    feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 1, ((int)((d / 1000.0) * SAMPLE_RATE)) & ~3);
                    if (pat[k + 1])
                        feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                                           ((int)((dot_ms / 1000.0) * SAMPLE_RATE)) & ~3);
                }
                double cg =
                    (p == n_prev - 1 && rand_u(&rng) < 0.35) ? rand_range(&rng, 5.0, 8.0) : rand_range(&rng, 2.4, 3.8);
                feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                                   ((int)((dot_ms * cg / 1000.0) * SAMPLE_RATE)) & ~3);
            }
            if (use_cw)
                cls = (cw[cw_len - 1] >= 'A' && cw[cw_len - 1] <= 'Z')
                          ? (cw[cw_len - 1] - 'A')
                          : (cw[cw_len - 1] >= '0' && cw[cw_len - 1] <= '9' ? 26 + cw[cw_len - 1] - '0'
                                                                            : (cw[cw_len - 1] == '/' ? 36 : 37));
            const char *tpat = encode_symbol(ALPHABET[cls]);
            int tlen = (int)strlen(tpat), pick_k = (int)(rand_u(&rng) * tlen) % tlen;
            double cur_gap = dot_ms * 3.0;
            for (int k = 0; tpat[k]; k++) {
                double d =
                    (tpat[k] == '-' ? dot_ms * 3.0 : dot_ms) * key_wt * rand_range(&rng, 1.0 - jitter, 1.0 + jitter);
                int ts = ((int)((d / 1000.0) * SAMPLE_RATE)) & ~3;
                if (mode == 0 && k == pick_k && ts > HOP_SIZE) {
                    int cut = ((int)(rand_range(&rng, 0.35, 0.90) * ts)) & ~3;
                    feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 1, cut);
                    nn_morse_export_window(&st.nn, recs[n].x_key);
                    snap_st = 0;
                    feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 1, ts - cut);
                } else {
                    feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 1, ts);
                    if (mode == 0 && !tpat[k + 1]) {
                        nn_morse_export_window(&st.nn, recs[n].x_key);
                        snap_st = 0;
                    }
                }
                if (st.viterbi_len < 32) {
                    st.viterbi_durs[st.viterbi_len] = d;
                    st.viterbi_gaps[st.viterbi_len++] = cur_gap;
                }
                if (tpat[k + 1]) {
                    cur_gap = dot_ms * (2.0 - key_wt) * rand_range(&rng, 1.0 - jitter, 1.0 + jitter);
                    feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                                       ((int)((cur_gap / 1000.0) * SAMPLE_RATE)) & ~3);
                    if (mode == 1) {
                        nn_morse_export_window(&st.nn, recs[n].x_key);
                        snap_st = 1;
                    }
                }
            }
            feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0, (HOP_SIZE + (int)(rand_u(&rng) * HOP_SIZE)) & ~3);
            recs[n].y = cls;
            nn_morse_export_window(&st.nn, recs[n].x);
            memset(recs[n].tfeat, 0, sizeof(recs[n].tfeat));
            if (rand_u(&rng) < 0.50) {
                float inv_d = 1.0f / (float)st.est_dot_ms;
                for (int k = 0; k < 6 && st.viterbi_len - 1 - k >= 0; k++) {
                    int idx = st.viterbi_len - 1 - k;
                    recs[n].tfeat[2 * k] = fminf(1.5f, (float)st.viterbi_durs[idx] * inv_d * 0.33f);
                    recs[n].tfeat[2 * k + 1] = fminf(1.5f, (float)st.viterbi_gaps[idx] * inv_d * 0.20f);
                }
            }
            if (snap_st < 0) {
                double gm = (mode == 3) ? rand_range(&rng, 4.6, 8.0) : rand_range(&rng, 2.2, 3.6);
                feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                                   ((int)((dot_ms * gm / 1000.0) * SAMPLE_RATE)) & ~3);
                nn_morse_export_window(&st.nn, recs[n].x_key);
                snap_st = (mode == 3) ? 3 : 2;
            }
            recs[n].key_state = snap_st;
        }
        free(noise_tbl);
        free(dec);
    }
    uint32_t hdr[3] = {(uint32_t)total_samples, NN_WIN_TICKS, NN_FEAT_DIM};
    fwrite(hdr, sizeof(uint32_t), 3, fp);
    fwrite(recs, sizeof(TrainRec), (size_t)total_samples, fp);
    fclose(fp);
    free(recs);
    free(g_real_buf);
    printf("[GEN-NN] Wrote %d windows to %s\n", total_samples, out_path);
    return 0;
}
