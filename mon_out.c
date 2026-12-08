#include "mon_out.h"
#include <string.h>
#include <math.h>

#define MON_RATE 48000
#define MON_DECIM (SAMPLE_RATE / MON_RATE)
#define MON_RING 131072u
#define MON_MASK (MON_RING - 1u)
#define MON_TARGET 16384u

static ma_device g_dev;
static int g_open, g_primed;
static float g_ring[MON_RING];
static atomic_uint g_head, g_tail;
static float g_aa1, g_aa2, g_i1, g_i2, g_q1, g_q2, g_last;
static double g_pos, g_err_int, g_ph_lo, g_ph_tone;
static int g_cnt;

static void mon_cb(ma_device *dev, void *out, const void *in, ma_uint32 frames) {
    (void)dev; (void)in;
    float *dst = (float *)out;
    unsigned int h = atomic_load_explicit(&g_head, memory_order_acquire);
    unsigned int t = atomic_load_explicit(&g_tail, memory_order_relaxed);
    unsigned int avail = h - t;
    if (!g_primed) {
        if (avail < MON_TARGET) { memset(dst, 0, frames * sizeof(float)); return; }
        g_primed = 1; g_pos = 0.0;
    }
    double err = (double)((int)avail - (int)MON_TARGET);
    g_err_int += err * 2e-9;
    if (g_err_int < -0.01) g_err_int = -0.01; else if (g_err_int > 0.01) g_err_int = 0.01;
    double step = 1.0 + err * 2e-6 + g_err_int;
    if (step < 0.985) step = 0.985; else if (step > 1.015) step = 1.015;
    for (ma_uint32 i = 0; i < frames; i++) {
        unsigned int off = (unsigned int)g_pos;
        if (off + 1u < avail) {
            float a = g_ring[(t + off) & MON_MASK], b = g_ring[(t + off + 1u) & MON_MASK];
            float f = (float)(g_pos - (double)off);
            g_last = tanhf((a + (b - a) * f) * 0.90f);
            g_pos += step;
        } else {
            g_last *= 0.995f;
        }
        dst[i] = g_last;
    }
    unsigned int adv = (unsigned int)g_pos;
    if (adv > avail) adv = avail;
    g_pos -= (double)adv;
    atomic_store_explicit(&g_tail, t + adv, memory_order_release);
}

void mon_out_start(DecoderState *state) {
    if (g_open || !state || !state->monitor_audio || state->quiet_mode) return;
    atomic_store(&g_head, 0); atomic_store(&g_tail, 0);
    g_aa1 = g_aa2 = g_i1 = g_i2 = g_q1 = g_q2 = g_last = 0.0f;
    g_pos = 0.0; g_err_int = 0.0; g_ph_lo = 0.0; g_ph_tone = 0.0; g_cnt = 0; g_primed = 0;
    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_f32; cfg.playback.channels = 1;
    cfg.sampleRate = MON_RATE; cfg.dataCallback = mon_cb;
    if (ma_device_init(NULL, &cfg, &g_dev) != MA_SUCCESS) return;
    if (ma_device_start(&g_dev) != MA_SUCCESS) { ma_device_uninit(&g_dev); return; }
    g_open = 1;
}

void mon_out_stop(void) { if (g_open) { ma_device_uninit(&g_dev); g_open = 0; } }

void mon_out_push(const DecoderState *state, const float *samples, ma_uint32 frame_count) {
    if (!g_open) return;
    double hz = (state && state->monitor_hz >= 200.0) ? state->monitor_hz : 1500.0;
    if (hz > 20000.0) hz = 20000.0;
    double d_lo = 2.0 * M_PI * hz / (double)MON_RATE;
    double d_tone = 2.0 * M_PI * 650.0 / (double)MON_RATE;
    const float alpha = 0.022f;
    unsigned int h = atomic_load_explicit(&g_head, memory_order_relaxed), t = atomic_load_explicit(&g_tail, memory_order_acquire);
    for (ma_uint32 i = 0; i < frame_count; i++) {
        g_aa1 += 0.30f * (samples[i] - g_aa1);
        g_aa2 += 0.30f * (g_aa1 - g_aa2);
        if (++g_cnt == MON_DECIM) {
            float x = g_aa2;
            float bi = x * (float)cos(g_ph_lo);
            float bq = -x * (float)sin(g_ph_lo);
            g_ph_lo += d_lo; if (g_ph_lo > 2.0 * M_PI) g_ph_lo -= 2.0 * M_PI;
            g_i1 += alpha * (bi - g_i1); g_i2 += alpha * (g_i1 - g_i2);
            g_q1 += alpha * (bq - g_q1); g_q2 += alpha * (g_q1 - g_q2);
            float out = 2.0f * (g_i2 * (float)cos(g_ph_tone) - g_q2 * (float)sin(g_ph_tone));
            g_ph_tone += d_tone; if (g_ph_tone > 2.0 * M_PI) g_ph_tone -= 2.0 * M_PI;
            if ((h - t) < MON_RING) { g_ring[h & MON_MASK] = out; h++; }
            g_cnt = 0;
        }
    }
    atomic_store_explicit(&g_head, h, memory_order_release);
}
