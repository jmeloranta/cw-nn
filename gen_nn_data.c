#include "dsp_internal.h"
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
#define NUM_CW_PROSIGNS (int)(sizeof(CW_PROSIGNS) / sizeof(CW_PROSIGNS[0]))

#define SIM_STRIDE 4
#define NOISE_TBL_SIZE 16384
#define NOISE_TBL_MASK (NOISE_TBL_SIZE - 1)

static double g_gz_coeff[NUM_BINS], g_gz_cos[NUM_BINS], g_gz_sin[NUM_BINS];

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

static inline double rand_gauss_fast(uint32_t *rng) {
    uint32_t a = xorshift32(rng), b = xorshift32(rng), c = xorshift32(rng);
    int32_t s = (int32_t)((a & 0xFFFFu) + (a >> 16) + (b & 0xFFFFu) + (b >> 16) + (c & 0xFFFFu) + (c >> 16));
    return ((double)s - 196605.0) * 2.15791864e-5;
}

static int gen_random_cw_word(uint32_t *rng, char out[10]) {
    if (rand_u(rng) < 0.45) {
        const char *w = CW_PROSIGNS[(int)(rand_u(rng) * NUM_CW_PROSIGNS) % NUM_CW_PROSIGNS];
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
    int win_start = (dec->corr_head + PRETRIG_RING_SIZE - WIN_SIZE) % PRETRIG_RING_SIZE, b0 = st->tracked_bin - 2;
    if (b0 < 0)
        b0 = 0;
    else if (b0 > NUM_BINS - 5)
        b0 = NUM_BINS - 5;
    double bins5[5];
    for (int k = 0; k < 5; k++) {
        int idx = b0 + k, pos = win_start;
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
    double dphi = (2.0 * M_PI * st->kf_freq_hz) / SAMPLE_RATE;
    st->iq_phase = fmod(st->iq_phase + dphi * HOP_SIZE, 2.0 * M_PI);
    double contrast = (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
    int use_long = (st->est_dot_ms >= 75.0 || (contrast < 4.5 && st->est_dot_ms >= 58.0));
    double ci = 0.0, cq = 0.0, mag;
    if (use_long) {
        int cstart = (dec->corr_head + PRETRIG_RING_SIZE - CORR_WIN_SIZE) % PRETRIG_RING_SIZE;
        mag = fast_corr_probe(dec->corr_ring, dec->corr_hann_window, CORR_WIN_SIZE, cstart,
                              st->iq_phase - dphi * (CORR_WIN_SIZE - WIN_SIZE), dphi, &ci, &cq);
        double sc = (double)WIN_SIZE / (double)CORR_WIN_SIZE;
        ci *= sc;
        cq *= sc;
        mag *= sc;
    } else {
        mag = fast_corr_probe(dec->corr_ring, dec->hann_window, WIN_SIZE, win_start, st->iq_phase, dphi, &ci, &cq);
    }
    double nf = 2.5;
    if (st->env_low <= 1e-6) st->env_low = nf;
    if (!st->is_tone_active && mag < nf * 1.6) st->env_low = 0.94 * st->env_low + 0.06 * mag;
    if (st->env_low < nf * 0.92) st->env_low = nf * 0.92;
    if (st->env_low > nf * 2.35) st->env_low = nf * 2.35;
    int hold = (int)(st->est_dot_ms * 10.0 / step_ms);
    if (hold < 48) hold = 48;
    if (st->env_high <= 1e-6 || mag > st->env_high) {
        st->env_high = (st->env_high <= 1e-6) ? mag : (0.45 * st->env_high + 0.55 * mag);
        st->env_hold_frames = hold;
    } else if (st->is_tone_active && mag > st->env_low * 2.1) {
        st->env_high = 0.90 * st->env_high + 0.10 * mag;
        st->env_hold_frames = hold;
    } else if (st->env_hold_frames > 0) {
        st->env_hold_frames--;
        st->env_high *= 0.9975;
    } else
        st->env_high *= 0.990;
    if (st->env_high < st->env_low * 2.45) st->env_high = st->env_low * 2.45;
    double coh = 0.0;
    if (st->has_prev_iq && mag > 1e-6 && st->prev_long_win == use_long) {
        double pm = hypot(st->prev_iq_i, st->prev_iq_q);
        if (pm > 1e-6) coh = (ci * st->prev_iq_i + cq * st->prev_iq_q) / (mag * pm);
    }
    st->prev_iq_i = ci;
    st->prev_iq_q = cq;
    st->has_prev_iq = (mag / st->env_low > 2.4);
    st->prev_long_win = use_long;
    nn_morse_set_phase_coh(&st->nn, coh);
    nn_morse_push_frame(&st->nn, mag, st->env_low, st->env_high, bins5, step_ms, st->est_dot_ms);
}

typedef struct {
    double freq_hz, drift_hz_s, qrm_hz, qrm_ratio, qrm2_hz, qrm2_ratio, sig_amp, noise_sigma, qrn_prob, click_prob;
    double qsb_rate, qsb_depth, flutter_hz, flutter_depth, ramp_sec, phase, qrm_phase, qrm2_phase, t_sec;
    int has_qrm, qrm_state, qrm_rem, has_qrm2, qrm2_state, qrm2_rem;
} SimChan;

static void feed_audio_segment(DecoderState *st_dec, StationTracker *st, uint32_t *rng, const float *noise_tbl,
                               SimChan *sc, int key_down, int num_samples) {
    const double step_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE, dt_step = (double)SIM_STRIDE / SAMPLE_RATE;
    double qp_r = cos(sc->qrm_phase), qp_i = sin(sc->qrm_phase), qd = 2.0 * M_PI * sc->qrm_hz * dt_step, qs_r = cos(qd),
           qs_i = sin(qd);
    double q2_r = cos(sc->qrm2_phase), q2_i = sin(sc->qrm2_phase), q2d = 2.0 * M_PI * sc->qrm2_hz * dt_step,
           q2s_r = cos(q2d), q2s_i = sin(q2d);
    double qsb_p = 2.0 * M_PI * sc->qsb_rate * sc->t_sec, qsb_r = cos(qsb_p), qsb_i = sin(qsb_p),
           qsb_d = 2.0 * M_PI * sc->qsb_rate * dt_step, qsb_sr = cos(qsb_d), qsb_si = sin(qsb_d);
    double flt_p = 2.0 * M_PI * sc->flutter_hz * sc->t_sec, flt_r = cos(flt_p), flt_i = sin(flt_p),
           flt_d = 2.0 * M_PI * sc->flutter_hz * dt_step, flt_sr = cos(flt_d), flt_si = sin(flt_d);
    double ph = sc->phase, t = sc->t_sec, dph0 = 2.0 * M_PI * sc->freq_hz * dt_step,
           ddph = 2.0 * M_PI * sc->drift_hz_s * dt_step;
    double sp_r = cos(ph), sp_i = sin(ph), ss_r = cos(dph0 + ddph * t), ss_i = sin(dph0 + ddph * t),
           ds_r = cos(ddph * dt_step), ds_i = sin(ddph * dt_step);
    int ramp = (int)(sc->ramp_sec * SAMPLE_RATE), qrn_rem = 0, click_rem = 0, has_flt = (sc->flutter_depth > 0.0),
        has_drift = (sc->drift_hz_s != 0.0);
    double qrn_amp = 0.0, click_amp = 0.0, q1_amp = sc->sig_amp * sc->qrm_ratio, q2_amp = sc->sig_amp * sc->qrm2_ratio;
    uint32_t n_idx = xorshift32(rng) & NOISE_TBL_MASK;
    float n_scale = (float)((xorshift32(rng) & 1u) ? sc->noise_sigma : -sc->noise_sigma);
    st->is_tone_active = key_down;

    for (int i = 0; i < num_samples; i += SIM_STRIDE) {
        double sig = 0.0;
        if (key_down) {
            double edge = 1.0;
            if (ramp > 0) {
                if (i < ramp)
                    edge = 0.5 * (1.0 - cos(M_PI * (double)i / (double)ramp));
                else if (i >= num_samples - ramp)
                    edge = 0.5 * (1.0 - cos(M_PI * (double)(num_samples - 1 - i) / (double)ramp));
            }
            double env = sc->sig_amp * edge * (1.0 - sc->qsb_depth * 0.5 * (1.0 - qsb_r));
            if (has_flt) {
                env *= (1.0 - sc->flutter_depth * 0.5 * (1.0 - flt_r));
                double fnr = flt_r * flt_sr - flt_i * flt_si;
                flt_i = flt_r * flt_si + flt_i * flt_sr;
                flt_r = fnr;
            }
            double qnr = qsb_r * qsb_sr - qsb_i * qsb_si;
            qsb_i = qsb_r * qsb_si + qsb_i * qsb_sr;
            qsb_r = qnr;
            sig = env * sp_i;
            double snr = sp_r * ss_r - sp_i * ss_i;
            sp_i = sp_r * ss_i + sp_i * ss_r;
            sp_r = snr;
            if (has_drift) {
                snr = ss_r * ds_r - ss_i * ds_i;
                ss_i = ss_r * ds_i + ss_i * ds_r;
                ss_r = snr;
            }
        }
        double qrm = 0.0;
        if (sc->has_qrm) {
            sc->qrm_rem -= SIM_STRIDE;
            if (sc->qrm_rem <= 0) {
                sc->qrm_state = !sc->qrm_state;
                sc->qrm_rem = (int)(rand_range(rng, 0.025, 0.145) * SAMPLE_RATE);
            }
            if (sc->qrm_state) {
                qrm += q1_amp * qp_i;
                double nr = qp_r * qs_r - qp_i * qs_i;
                qp_i = qp_r * qs_i + qp_i * qs_r;
                qp_r = nr;
            }
        }
        if (sc->has_qrm2) {
            sc->qrm2_rem -= SIM_STRIDE;
            if (sc->qrm2_rem <= 0) {
                sc->qrm2_state = !sc->qrm2_state;
                sc->qrm2_rem = (int)(rand_range(rng, 0.020, 0.130) * SAMPLE_RATE);
            }
            if (sc->qrm2_state) {
                qrm += q2_amp * q2_i;
                double nr = q2_r * q2s_r - q2_i * q2s_i;
                q2_i = q2_r * q2s_i + q2_i * q2s_r;
                q2_r = nr;
            }
        }
        if (qrn_rem <= 0 && sc->qrn_prob > 0.0 && rand_u(rng) < sc->qrn_prob * SIM_STRIDE) {
            qrn_rem = (int)rand_range(rng, 300.0, 4800.0);
            qrn_amp = sc->noise_sigma * rand_range(rng, 3.0, 10.5);
        }
        if (click_rem <= 0 && sc->click_prob > 0.0 && rand_u(rng) < sc->click_prob * SIM_STRIDE) {
            click_rem = (int)rand_range(rng, 384.0, 1920.0);
            click_amp = sc->sig_amp * rand_range(rng, 0.45, 1.35);
        }
        double qrn =
            (qrn_rem > 0) ? (qrn_rem -= SIM_STRIDE, qrn_amp * noise_tbl[(n_idx + 137u) & NOISE_TBL_MASK]) : 0.0;
        double clk =
            (click_rem > 0) ? (click_rem -= SIM_STRIDE, click_amp * noise_tbl[(n_idx + 733u) & NOISE_TBL_MASK]) : 0.0;
        st_dec->corr_ring[st_dec->corr_head] = (float)(sig + qrm + qrn + clk) + n_scale * noise_tbl[n_idx];
        n_idx = (n_idx + 1u) & NOISE_TBL_MASK;
        st_dec->corr_head += SIM_STRIDE;
        if (st_dec->corr_head >= PRETRIG_RING_SIZE) st_dec->corr_head -= PRETRIG_RING_SIZE;
        st_dec->ring_fill += SIM_STRIDE;
        if (st_dec->ring_fill >= HOP_SIZE) {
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
    sc->qrm2_phase = atan2(q2_i, q2_r);
    sc->t_sec = t;
}

static void push_sim_elem(StationTracker *st, double dur_ms, double gap_ms) {
    if (st->viterbi_len >= 32) {
        memmove(st->viterbi_durs, st->viterbi_durs + 1, 31 * sizeof(double));
        memmove(st->viterbi_gaps, st->viterbi_gaps + 1, 31 * sizeof(double));
        st->viterbi_len = 31;
    }
    st->viterbi_durs[st->viterbi_len] = dur_ms;
    st->viterbi_gaps[st->viterbi_len] = gap_ms;
    st->viterbi_len++;
}

static void emit_morse_char(DecoderState *dec, StationTracker *st, uint32_t *rng, const float *noise_tbl,
                            const char *pat, double dot_ms, double key_wt, double jitter, SimChan *sc, double *io_gap,
                            float snap_key[NN_WIN_TICKS][NN_FEAT_DIM], int *snap_state, int want_mode) {
    int plen = (int)strlen(pat), pick_k = (plen > 0) ? (int)(rand_u(rng) * plen) % plen : 0;
    for (int k = 0; pat[k] != '\0'; k++) {
        double dur_ms = (pat[k] == '-' ? dot_ms * 3.0 : dot_ms) * key_wt * rand_range(rng, 1.0 - jitter, 1.0 + jitter);
        int total_s = ((int)((dur_ms / 1000.0) * SAMPLE_RATE)) & ~(SIM_STRIDE - 1);
        if (snap_key && want_mode == 0 && k == pick_k && total_s > HOP_SIZE) {
            int cut = ((int)(rand_range(rng, 0.35, 0.95) * total_s)) & ~(SIM_STRIDE - 1);
            feed_audio_segment(dec, st, rng, noise_tbl, sc, 1, cut);
            nn_morse_export_window(&st->nn, snap_key);
            *snap_state = 0;
            feed_audio_segment(dec, st, rng, noise_tbl, sc, 1, total_s - cut);
        } else {
            feed_audio_segment(dec, st, rng, noise_tbl, sc, 1, total_s);
            if (snap_key && want_mode == 0 && pat[k + 1] == '\0') {
                nn_morse_export_window(&st->nn, snap_key);
                *snap_state = 0;
            }
        }
        push_sim_elem(st, dur_ms, *io_gap);
        if (pat[k + 1] != '\0') {
            double gap_ms = dot_ms * (2.0 - key_wt) * rand_range(rng, 1.0 - jitter, 1.0 + jitter);
            feed_audio_segment(dec, st, rng, noise_tbl, sc, 0,
                               ((int)((gap_ms / 1000.0) * SAMPLE_RATE)) & ~(SIM_STRIDE - 1));
            *io_gap = gap_ms;
            if (snap_key && want_mode == 1) {
                nn_morse_export_window(&st->nn, snap_key);
                *snap_state = 1;
            }
        }
    }
}

typedef struct {
    int32_t y, key_state;
    float tfeat[NN_TIMING_DIM], x[NN_WIN_TICKS][NN_FEAT_DIM], x_key[NN_WIN_TICKS][NN_FEAT_DIM];
} TrainRec;
int main(int argc, char **argv) {
    int total_samples = (argc > 1) ? atoi(argv[1]) : 96000;
    const char *out_path = (argc > 2) ? argv[2] : "nn_train_data.bin";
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
            noise_tbl[i] = (float)rand_gauss_fast(&init_rng);
        for (int i = 0; i < WIN_SIZE; i++)
            dec->hann_window[i] = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (WIN_SIZE - 1)));
        for (int i = 0; i < CORR_WIN_SIZE; i++)
            dec->corr_hann_window[i] = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (CORR_WIN_SIZE - 1)));
#pragma omp for schedule(static, 64)
        for (int n = 0; n < total_samples; n++) {
            uint32_t rng = 0x9E3779B9u ^ (uint32_t)(n * 2654435761u);
            int cls = n % NN_NUM_CLASSES, mode = n % NN_KEY_CLASSES, is_contest = (rand_u(&rng) < 0.65);
            if (mode == 1 && (ALPHABET[cls] == 'E' || ALPHABET[cls] == 'T')) cls = (cls + 1) % NN_NUM_CLASSES;
            double wpm = is_contest ? rand_range(&rng, 26.0, 44.0) : rand_range(&rng, 12.0, 42.0);
            double dot_ms = 1200.0 / wpm,
                   key_wt = is_contest ? rand_range(&rng, 0.85, 1.42) : rand_range(&rng, 0.68, 1.42);
            double jitter = rand_range(&rng, 0.0, 0.20), freq_hz = rand_range(&rng, 240.0, 4600.0);
            double snr_db = (rand_u(&rng) < 0.45) ? rand_range(&rng, 1.0, 12.0) : rand_range(&rng, 12.0, 38.0);
            double flt_hz = (rand_u(&rng) < 0.35) ? rand_range(&rng, 2.5, 8.5) : 0.0;
            int co_chan = (is_contest && rand_u(&rng) < 0.30);
            double qrm_df = co_chan ? rand_range(&rng, 0.0, 18.0)
                                    : (is_contest ? rand_range(&rng, 22.0, 115.0) : rand_range(&rng, 45.0, 185.0));
            SimChan sc = {.freq_hz = freq_hz,
                          .drift_hz_s = (rand_u(&rng) < 0.45) ? rand_range(&rng, -4.5, 4.5) : 0.0,
                          .qrm_hz = freq_hz + ((rand_u(&rng) < 0.5) ? -1.0 : 1.0) * qrm_df,
                          .qrm_ratio = co_chan ? rand_range(&rng, 0.30, 0.80) : rand_range(&rng, 0.45, 1.65),
                          .qrm2_hz = freq_hz + ((rand_u(&rng) < 0.5) ? -1.0 : 1.0) * rand_range(&rng, 35.0, 160.0),
                          .qrm2_ratio = rand_range(&rng, 0.25, 0.90),
                          .sig_amp = 0.04 * pow(10.0, snr_db / 20.0) * 0.25,
                          .noise_sigma = 0.04,
                          .qrn_prob = (rand_u(&rng) < 0.45) ? rand_range(&rng, 3e-6, 1.8e-5) : 0.0,
                          .click_prob = is_contest ? rand_range(&rng, 4e-6, 2.2e-5) : 0.0,
                          .qsb_rate = rand_range(&rng, 0.25, 5.5),
                          .qsb_depth = rand_range(&rng, 0.15, 0.94),
                          .flutter_hz = flt_hz,
                          .flutter_depth = (flt_hz > 0.0) ? rand_range(&rng, 0.25, 0.75) : 0.0,
                          .ramp_sec = (is_contest && rand_u(&rng) < 0.35) ? 0.001 : 0.005,
                          .phase = rand_range(&rng, 0.0, 2.0 * M_PI),
                          .qrm_phase = rand_range(&rng, 0.0, 2.0 * M_PI),
                          .qrm2_phase = rand_range(&rng, 0.0, 2.0 * M_PI),
                          .has_qrm = (is_contest || rand_u(&rng) < 0.48),
                          .qrm_state = (rand_u(&rng) < 0.5),
                          .qrm_rem = (int)(rand_range(&rng, 0.015, 0.140) * SAMPLE_RATE),
                          .has_qrm2 = (is_contest && rand_u(&rng) < 0.60),
                          .qrm2_state = (rand_u(&rng) < 0.5),
                          .qrm2_rem = (int)(rand_range(&rng, 0.020, 0.150) * SAMPLE_RATE)};
            int bin = (int)llround((freq_hz / BIN_HZ) - MIN_BIN), snap_st = -1;
            if (bin < 5)
                bin = 5;
            else if (bin >= NUM_BINS - 5)
                bin = NUM_BINS - 6;
            dec->ring_fill = 0;
            dec->corr_head = 0;
            memset(dec->corr_ring, 0, sizeof(dec->corr_ring));
            StationTracker st;
            init_tracker(&st, 1, bin, dummy_mags);
            st.kf_freq_hz = freq_hz + ((rand_u(&rng) < 0.50) ? rand_range(&rng, -16.0, 16.0) : 0.0);
            st.verified = 1;
            st.early_redecoded = 1;
            st.est_dot_ms = dot_ms * rand_range(&rng, 0.80, 1.22);
            st.nn.enabled = 1;
            double cur_gap = dot_ms * 3.0;
            feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                               ((int)((cur_gap / 1000.0) * SAMPLE_RATE)) & ~(SIM_STRIDE - 1));
            char cw[10];
            int cw_len = gen_random_cw_word(&rng, cw), use_cw = (rand_u(&rng) < 0.55),
                n_prev = use_cw ? (cw_len - 1) : ((rand_u(&rng) < 0.15) ? 0 : (1 + (int)(rand_u(&rng) * 4.0)));
            int turnover = (is_contest && n_prev >= 2 && rand_u(&rng) < 0.25);
            double orig_amp = sc.sig_amp;
            if (turnover) sc.sig_amp *= rand_range(&rng, 2.2, 4.5);
            for (int p = 0; p < n_prev; p++) {
                char pch = use_cw ? cw[p] : ALPHABET[(int)(rand_u(&rng) * NN_NUM_CLASSES) % NN_NUM_CLASSES];
                emit_morse_char(dec, &st, &rng, noise_tbl, encode_symbol(pch), dot_ms, key_wt, jitter, &sc, &cur_gap,
                                NULL, NULL, -1);
                if (turnover && p == n_prev - 1) {
                    sc.sig_amp = orig_amp;
                    cur_gap = rand_range(&rng, 650.0, 1050.0);
                    feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                                       ((int)((cur_gap / 1000.0) * SAMPLE_RATE)) & ~(SIM_STRIDE - 1));
                    st.env_high *= 0.45;
                    st.nn.prev_f0 = 0.0f;
                } else {
                    double cg = (p == n_prev - 1 && rand_u(&rng) < 0.35)
                                    ? rand_range(&rng, 4.8, 8.5)
                                    : rand_range(&rng, is_contest ? 2.2 : 2.5, is_contest ? 3.2 : 4.5);
                    cur_gap = dot_ms * cg;
                    feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                                       ((int)((cur_gap / 1000.0) * SAMPLE_RATE)) & ~(SIM_STRIDE - 1));
                }
            }
            if (use_cw)
                cls = (cw[cw_len - 1] >= 'A' && cw[cw_len - 1] <= 'Z')
                          ? (cw[cw_len - 1] - 'A')
                          : (cw[cw_len - 1] >= '0' && cw[cw_len - 1] <= '9' ? 26 + cw[cw_len - 1] - '0'
                                                                            : (cw[cw_len - 1] == '/' ? 36 : 37));
            emit_morse_char(dec, &st, &rng, noise_tbl, encode_symbol(ALPHABET[cls]), dot_ms, key_wt, jitter, &sc,
                            &cur_gap, recs[n].x_key, &snap_st, mode);
            feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                               (HOP_SIZE + (int)(rand_u(&rng) * (double)HOP_SIZE)) & ~(SIM_STRIDE - 1));
            recs[n].y = cls;
            nn_morse_export_window(&st.nn, recs[n].x);
            memset(recs[n].tfeat, 0, sizeof(recs[n].tfeat));
            if (rand_u(&rng) < 0.50) {
                float inv_d = 1.0f / (float)st.est_dot_ms;
                for (int k = 0; k < 6; k++) {
                    int idx = st.viterbi_len - 1 - k;
                    if (idx >= 0) {
                        float td = (float)st.viterbi_durs[idx] * inv_d * 0.33f;
                        float tg = (float)st.viterbi_gaps[idx] * inv_d * 0.20f;
                        recs[n].tfeat[2 * k] = (td < 0.0f) ? 0.0f : ((td > 1.5f) ? 1.5f : td);
                        recs[n].tfeat[2 * k + 1] = (tg < 0.0f) ? 0.0f : ((tg > 1.5f) ? 1.5f : tg);
                    }
                }
            }
            if (snap_st < 0) {
                double gm = (mode == 3) ? rand_range(&rng, 4.6, 8.0) : rand_range(&rng, 2.2, 3.6);
                feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                                   ((int)((dot_ms * gm / 1000.0) * SAMPLE_RATE)) & ~(SIM_STRIDE - 1));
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
    printf("[GEN-NN] Wrote %d co-channel & pileup windows to %s\n", total_samples, out_path);
    return 0;
}
