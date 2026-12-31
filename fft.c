#include "dsp.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>

static double g_tw_r[FFT_SIZE], g_tw_i[FFT_SIZE];
static pthread_once_t g_tw_once = PTHREAD_ONCE_INIT;

static void init_twiddles(void) {
  for (int step = 1; step < FFT_SIZE; step <<= 1) {
    for (int m = 0; m < step; m++) {
      double th = -M_PI * (double)m / (double)step;
      g_tw_r[step + m] = cos(th);
      g_tw_i[step + m] = sin(th);
    }
  }
}

static double select_kth(double *arr, int n, int k) {
  for (int i = 1; i < n; i++) {
    double key = arr[i];
    int j = i - 1;
    while (j >= 0 && arr[j] > key) {
      arr[j + 1] = arr[j];
      j--;
    }
    arr[j + 1] = key;
  }
  return arr[k];
}

void fft_radix2(double *real, double *imag, int n) {
  int use_table = (n == FFT_SIZE);
  if (use_table)
    pthread_once(&g_tw_once, init_twiddles);

  int j = 0;
  for (int i = 0; i < n; i++) {
    if (i < j) {
      double tr = real[i];
      real[i] = real[j];
      real[j] = tr;
      double ti = imag[i];
      imag[i] = imag[j];
      imag[j] = ti;
    }
    int m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (int step = 1; step < n; step <<= 1) {
    if (use_table) {
      for (int k = 0; k < n; k += (step << 1)) {
        for (int m = 0; m < step; m++) {
          double wr = g_tw_r[step + m], wi = g_tw_i[step + m];
          int i1 = k + m, i2 = i1 + step;
          double tr = wr * real[i2] - wi * imag[i2];
          double ti = wr * imag[i2] + wi * real[i2];
          real[i2] = real[i1] - tr;
          imag[i2] = imag[i1] - ti;
          real[i1] += tr;
          imag[i1] += ti;
        }
      }
    } else {
      for (int m = 0; m < step; m++) {
        double wr = cos(-M_PI * m / step), wi = sin(-M_PI * m / step);
        for (int k = 0; k < n; k += (step << 1)) {
          int i1 = k + m, i2 = i1 + step;
          double tr = wr * real[i2] - wi * imag[i2];
          double ti = wr * imag[i2] + wi * real[i2];
          real[i2] = real[i1] - tr;
          imag[i2] = imag[i1] - ti;
          real[i1] += tr;
          imag[i1] += ti;
        }
      }
    }
  }
}

double bin_to_hz(int bin_idx) { return (MIN_BIN + bin_idx) * BIN_HZ; }

double interpolate_subbin_hz(const double *mags, int bin_idx) {
  if (bin_idx <= 0 || bin_idx >= NUM_BINS - 1)
    return bin_to_hz(bin_idx);
  double m0 = mags[bin_idx - 1], m1 = mags[bin_idx], m2 = mags[bin_idx + 1];
  if (m0 <= 1e-6 || m1 <= 1e-6 || m2 <= 1e-6)
    return bin_to_hz(bin_idx);
  double y0 = log(m0), y1 = log(m1), y2 = log(m2);
  double denom = (y0 - 2.0 * y1 + y2), delta = 0.0;
  if (denom < -1e-9) {
    delta = 0.5 * (y0 - y2) / denom;
    if (delta > 0.5)
      delta = 0.5;
    if (delta < -0.5)
      delta = -0.5;
  }
  return bin_to_hz(bin_idx) + delta * BIN_HZ;
}

double estimate_band_noise(const double *mags, int nbins, double *out_p75) {
  if (!mags || nbins <= 0) {
    if (out_p75)
      *out_p75 = 1e-4;
    return 1e-4;
  }
  if (nbins > NUM_BINS)
    nbins = NUM_BINS;
  int step = 2;
  double sorted[NUM_BINS];
  int count = 0;
  for (int i = 0; i < nbins; i += step) {
    if (mags[i] > 1e-6)
      sorted[count++] = mags[i];
  }
  if (count == 0) {
    if (out_p75)
      *out_p75 = 1e-4;
    return 1e-4;
  }
  qsort(sorted, count, sizeof(double), compare_doubles);
  double med = sorted[count / 2];
  if (out_p75)
    *out_p75 = sorted[(count * 3) / 4];
  return (med > 1e-4) ? med : 1e-4;
}

void estimate_local_band_noise(const double *mags, double *out_local, int nbins,
                               double global_fallback) {
  if (nbins <= 0 || nbins > NUM_BINS)
    nbins = NUM_BINS;
  double safe_fb = (global_fallback > 1e-4) ? global_fallback : 1e-4;
  const int half_win = 28;
#pragma omp parallel for schedule(static) if (nbins > 1024)
  for (int b = 0; b < nbins; b++) {
    double win[60];
    int lo = (b > half_win) ? (b - half_win) : 0;
    int hi = (b + half_win < nbins) ? (b + half_win) : (nbins - 1);
    int n = 0;
    for (int k = lo; k <= hi; k++) {
      if (mags[k] > 1e-6)
        win[n++] = mags[k];
    }
    if (n >= 5) {
      double est = select_kth(win, n, (n * 28) / 100);
      out_local[b] = (est > 1e-4) ? est : 1e-4;
    } else {
      out_local[b] = safe_fb;
    }
  }
  for (int b = nbins; b < NUM_BINS; b++)
    out_local[b] = safe_fb;
}
