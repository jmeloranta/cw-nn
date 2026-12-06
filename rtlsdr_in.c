#define _DEFAULT_SOURCE
#include "rtlsdr_in.h"
#include "audio_internal.h"
#include "morse.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <math.h>

static const uint32_t k_rtl_rates[] = { 240000, 960000, 1440000, 1920000 };
static const char *k_rtl_labels[] = {
    "RTL-SDR 240 kSPS (5x)", "RTL-SDR 960 kSPS (20x)",
    "RTL-SDR 1440 kSPS (30x)", "RTL-SDR 1920 kSPS (40x)"
};
#define DEFAULT_RATE_IDX 1

int rtlsdr_in_get_rate_count(void) { return 4; }
const char *rtlsdr_in_get_rate_label(int rate_index, int *is_default) {
    if (rate_index < 0 || rate_index >= 4) return NULL;
    if (is_default) *is_default = (rate_index == DEFAULT_RATE_IDX);
    return k_rtl_labels[rate_index];
}
uint32_t rtlsdr_in_get_rate_hz(int rate_index) {
    return k_rtl_rates[(rate_index < 0 || rate_index >= 4) ? DEFAULT_RATE_IDX : rate_index];
}

#ifdef HAVE_RTLSDR
#include <rtl-sdr.h>

struct RtlSdrSession {
    DecoderState *state;
    rtlsdr_dev_t *dev;
    pthread_t thread;
    int thread_running, decim;
    double dc_i, dc_q, stg1_i, stg1_q, iq_phase, agc_peak;
};

static int snap_tuner_gain(rtlsdr_dev_t *dev, int target_tenths) {
    int n = rtlsdr_get_tuner_gains(dev, NULL);
    if (n <= 0 || n > 64) return target_tenths;
    int gains[64];
    rtlsdr_get_tuner_gains(dev, gains);
    int best = gains[0], best_diff = abs(gains[0] - target_tenths);
    for (int i = 1; i < n; i++) {
        int d = abs(gains[i] - target_tenths);
        if (d < best_diff) { best = gains[i]; best_diff = d; }
    }
    return best;
}

void rtlsdr_in_set_freq_khz(RtlSdrSession *rtl, double user_khz) {
    if (!rtl || !rtl->dev || !rtl->state) return;
    if (user_khz < 10.0) user_khz = 10.0;
    ma_mutex_lock(&rtl->state->state_mutex);
    for (int i = 0; i < MAX_STATIONS; i++) {
        if (rtl->state->stations[i].active) {
            flush_station_log(rtl->state, &rtl->state->stations[i]);
            rtl->state->stations[i].active = 0;
        }
    }
    memset(rtl->state->acq_accum, 0, sizeof(rtl->state->acq_accum));
    rtl->state->spot_count = 0;
    rtl->state->dial_khz = user_khz + rtl->state->iq_offset_khz - 1.5;
    double up_khz = rtl->state->upconverter_khz;
    ma_mutex_unlock(&rtl->state->state_mutex);
    rtlsdr_set_center_freq(rtl->dev, (uint32_t)llround((user_khz + up_khz) * 1000.0));
}

void rtlsdr_in_set_gain_db(RtlSdrSession *rtl, double gain_db) {
    if (!rtl || !rtl->dev || !rtl->state) return;
    if (gain_db < 0.0) {
        rtl->state->rtlsdr_gain_tenths = -1;
        rtlsdr_set_tuner_gain_mode(rtl->dev, 0);
    } else {
        int snapped = snap_tuner_gain(rtl->dev, (int)llround(gain_db * 10.0));
        rtl->state->rtlsdr_gain_tenths = snapped;
        rtlsdr_set_tuner_gain_mode(rtl->dev, 1);
        rtlsdr_set_tuner_gain(rtl->dev, snapped);
    }
}

static void rtlsdr_rx_cb(unsigned char *buf, uint32_t len, void *ctx) {
    RtlSdrSession *rtl = (RtlSdrSession *)ctx;
    if (!rtl || !rtl->dev || !rtl->state) return;
    uint32_t total_iq = len / 2, out_n = 0;
    int decim = rtl->decim;
    float iq_dec[2048], mono[1024];
    double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0, inv_d = 1.0 / (double)decim;

    for (uint32_t n = 0; n + (uint32_t)decim <= total_iq; n += (uint32_t)decim) {
        double acc_i = 0.0, acc_q = 0.0;
        for (int k = 0; k < decim; k++) {
            double vi = ((double)buf[2 * (n + k)] - 127.5) * (1.0 / 127.5);
            double vq = ((double)buf[2 * (n + k) + 1] - 127.5) * (1.0 / 127.5);
            rtl->dc_i += 0.0005 * (vi - rtl->dc_i);
            rtl->dc_q += 0.0005 * (vq - rtl->dc_q);
            acc_i += (vi - rtl->dc_i); acc_q += (vq - rtl->dc_q);
        }
        double d1_i = acc_i * inv_d, d1_q = acc_q * inv_d;
        iq_dec[2 * out_n] = (float)(0.5 * (d1_i + rtl->stg1_i));
        iq_dec[2 * out_n + 1] = (float)(0.5 * (d1_q + rtl->stg1_q));
        rtl->stg1_i = d1_i; rtl->stg1_q = d1_q;
        if (++out_n == 1024) {
            mix_iq_to_if(iq_dec, mono, out_n, rtl->state->iq_offset_khz, &rtl->iq_phase, &rtl->agc_peak);
            audio_process_chunk(rtl->state, mono, out_n, step_ms);
            out_n = 0;
        }
    }
    if (out_n > 0) {
        mix_iq_to_if(iq_dec, mono, out_n, rtl->state->iq_offset_khz, &rtl->iq_phase, &rtl->agc_peak);
        audio_process_chunk(rtl->state, mono, out_n, step_ms);
    }
}

static void *rtlsdr_worker(void *p) {
    RtlSdrSession *rtl = (RtlSdrSession *)p;
    rtlsdr_read_async(rtl->dev, rtlsdr_rx_cb, rtl, 0, 16384);
    return NULL;
}

RtlSdrSession *rtlsdr_in_start(DecoderState *state, int rate_index) {
    if (!state) return NULL;
    uint32_t dev_count = rtlsdr_get_device_count();
    if (dev_count == 0 || (uint32_t)state->rtlsdr_dev_index >= dev_count) {
        fprintf(stderr, "[RTL-SDR] No device at index %d (found %u).\n", state->rtlsdr_dev_index, dev_count);
        return NULL;
    }
    RtlSdrSession *rtl = calloc(1, sizeof(RtlSdrSession));
    if (!rtl) return NULL;
    rtl->state = state;
    rtl->agc_peak = 1e-4;
    if (rtlsdr_open(&rtl->dev, (uint32_t)state->rtlsdr_dev_index) < 0) { free(rtl); return NULL; }

    uint32_t fs_hz = rtlsdr_in_get_rate_hz(rate_index);
    rtl->decim = (int)(fs_hz / SAMPLE_RATE);
    if (state->rtlsdr_ppm != 0) rtlsdr_set_freq_correction(rtl->dev, state->rtlsdr_ppm);
    if (state->rtlsdr_direct > 0) rtlsdr_set_direct_sampling(rtl->dev, state->rtlsdr_direct);
    rtlsdr_set_sample_rate(rtl->dev, fs_hz);

    double user_khz = (state->dial_khz > 0.0) ? (state->dial_khz - state->iq_offset_khz + 1.5) : 7020.0;
    rtlsdr_in_set_freq_khz(rtl, user_khz);
    rtlsdr_in_set_gain_db(rtl, (state->rtlsdr_gain_tenths >= 0) ? (state->rtlsdr_gain_tenths / 10.0) : -1.0);
    rtlsdr_reset_buffer(rtl->dev);

    snprintf(state->source_name, sizeof(state->source_name), "RTL-SDR #%d (%.0f kSPS)", state->rtlsdr_dev_index, fs_hz / 1000.0);
    if (pthread_create(&rtl->thread, NULL, rtlsdr_worker, rtl) != 0) { rtlsdr_close(rtl->dev); free(rtl); return NULL; }
    rtl->thread_running = 1;
    return rtl;
}

void rtlsdr_in_stop(RtlSdrSession *rtl) {
    if (!rtl) return;
    if (rtl->dev) rtlsdr_cancel_async(rtl->dev);
    if (rtl->thread_running) { pthread_join(rtl->thread, NULL); rtl->thread_running = 0; }
    if (rtl->dev) { rtlsdr_close(rtl->dev); rtl->dev = NULL; }
    free(rtl);
}

int run_rtlsdr_quiet(DecoderState *state, volatile sig_atomic_t *keep_running) {
    RtlSdrSession *rtl = rtlsdr_in_start(state, DEFAULT_RATE_IDX);
    if (!rtl) return 0;
    while (*keep_running) usleep(65000);
    rtlsdr_in_stop(rtl);
    return 1;
}
#else
void rtlsdr_in_set_freq_khz(RtlSdrSession *rtl, double user_khz) { (void)rtl; (void)user_khz; }
void rtlsdr_in_set_gain_db(RtlSdrSession *rtl, double gain_db) { (void)rtl; (void)gain_db; }
RtlSdrSession *rtlsdr_in_start(DecoderState *state, int rate_index) { (void)state; (void)rate_index; return NULL; }
void rtlsdr_in_stop(RtlSdrSession *rtl) { (void)rtl; }
int run_rtlsdr_quiet(DecoderState *state, volatile sig_atomic_t *keep_running) { (void)state; (void)keep_running; return 0; }
#endif
