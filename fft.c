#include "dsp.h"
#include <stdlib.h>
#include <math.h>

static double select_kth(double *arr, int n, int k) {
    for (int i = 0; i <= k; i++) {
        int min_idx = i;
        for (int j = i + 1; j < n; j++) {
            if (arr[j] < arr[min_idx]) min_idx = j;
        }
        double tmp = arr[i];
        arr[i] = arr[min_idx];
        arr[min_idx] = tmp;
    }
    return arr[k];
}

void fft_radix2(double *real, double *imag, int n) {
    int j = 0;
    for (int i = 0; i < n; i++) {
        if (i < j) {
            double tr = real[i]; real[i] = real[j]; real[j] = tr;
            double ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
        }
        int m = n >> 1;
        while (m >= 1 && j >= m) {
            j -= m;
            m >>= 1;
        }
        j += m;
    }

    for (int step = 1; step < n; step <<= 1) {
        int half_step = step;
        double theta = -M_PI / half_step;
        double w_step_r = cos(theta);
        double w_step_i = sin(theta);

        for (int k = 0; k < n; k += (step << 1)) {
            double w_r = 1.0;
            double w_i = 0.0;
            for (int m = 0; m < half_step; m++) {
                int i1 = k + m;
                int i2 = i1 + half_step;
                double tr = w_r * real[i2] - w_i * imag[i2];
                double ti = w_r * imag[i2] + w_i * real[i2];
                real[i2] = real[i1] - tr;
                imag[i2] = imag[i1] - ti;
                real[i1] += tr;
                imag[i1] += ti;

                double next_w_r = w_r * w_step_r - w_i * w_step_i;
                w_i = w_r * w_step_i + w_i * w_step_r;
                w_r = next_w_r;
            }
        }
    }
}

double bin_to_hz(int bin_idx) {
    return (MIN_BIN + bin_idx) * BIN_HZ;
}

double interpolate_subbin_hz(const double *mags, int bin_idx) {
    if (bin_idx <= 0 || bin_idx >= NUM_BINS - 1) {
        return bin_to_hz(bin_idx);
    }
    double y0 = mags[bin_idx - 1];
    double y1 = mags[bin_idx];
    double y2 = mags[bin_idx + 1];
    double denom = (y0 - 2.0 * y1 + y2);
    double delta = 0.0;
    if (fabs(denom) > 1e-9) {
        delta = 0.5 * (y0 - y2) / denom;
        if (delta > 0.5) delta = 0.5;
        if (delta < -0.5) delta = -0.5;
    }
    return bin_to_hz(bin_idx) + delta * BIN_HZ;
}

double estimate_band_noise(const double *mags, double *out_p75) {
    double sorted[NUM_BINS];
    int count = 0;
    for (int i = 0; i < NUM_BINS; i++) {
        if (mags[i] > 1e-6) {
            sorted[count++] = mags[i];
        }
    }
    if (count == 0) {
        if (out_p75) *out_p75 = 1e-4;
        return 1e-4;
    }
    qsort(sorted, count, sizeof(double), compare_doubles);
    double med = sorted[count / 2];
    if (out_p75) {
        *out_p75 = sorted[(count * 3) / 4];
    }
    return (med > 1e-4) ? med : 1e-4;
}

void estimate_local_band_noise(const double *mags, double *out_local, double global_fallback) {
    const int half_win = 16;
    double win[36];

    for (int b = 0; b < NUM_BINS; b++) {
        int lo = (b > half_win) ? (b - half_win) : 0;
        int hi = (b + half_win < NUM_BINS) ? (b + half_win) : (NUM_BINS - 1);

        int n = 0;
        for (int k = lo; k <= hi; k++) {
            if (mags[k] > 1e-6) win[n++] = mags[k];
        }

        if (n >= 5) {
            double est = select_kth(win, n, (n * 38) / 100);
            out_local[b] = (est > 1e-4) ? est : 1e-4;
        } else {
            out_local[b] = (global_fallback > 1e-4) ? global_fallback : 1e-4;
        }
    }
}
