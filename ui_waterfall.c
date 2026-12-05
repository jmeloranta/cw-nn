#include "ui_spectrum_internal.h"
#include <string.h>
#include <math.h>

static uint32_t waterfall_pixel(double norm) {
    if (!isfinite(norm) || norm < 0.0) norm = 0.0;
    if (norm > 1.0) norm = 1.0;
    double r, g, b;
    if (norm < 0.25) {
        double t = norm / 0.25;
        r = 0.03; g = 0.06 + t * 0.18; b = 0.14 + t * 0.36;
    } else if (norm < 0.55) {
        double t = (norm - 0.25) / 0.30;
        r = 0.03 + t * 0.12; g = 0.24 + t * 0.56; b = 0.50 + t * 0.35;
    } else if (norm < 0.85) {
        double t = (norm - 0.55) / 0.30;
        r = 0.15 + t * 0.82; g = 0.80 + t * 0.15; b = 0.85 * (1.0 - t);
    } else {
        double t = (norm - 0.85) / 0.15;
        r = 0.97 + t * 0.03; g = 0.95 * (1.0 - t * 0.65); b = t * 0.2;
    }
    uint32_t ir = (uint32_t)(r * 255.0);
    uint32_t ig = (uint32_t)(g * 255.0);
    uint32_t ib = (uint32_t)(b * 255.0);
    return (0xFFu << 24) | (ir << 16) | (ig << 8) | ib;
}

cairo_surface_t *waterfall_surface_create(int width, int rows) {
    cairo_surface_t *surface = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, width, rows);
    cairo_surface_flush(surface);
    unsigned char *buf = cairo_image_surface_get_data(surface);
    int stride = cairo_image_surface_get_stride(surface);
    uint32_t bg = waterfall_pixel(0.0);
    for (int r = 0; r < rows; r++) {
        uint32_t *row = (uint32_t *)(buf + r * stride);
        for (int b = 0; b < width; b++) row[b] = bg;
    }
    cairo_surface_mark_dirty(surface);
    return surface;
}

void waterfall_push_row(cairo_surface_t *surface, const double *raw_spec,
                        const double *smooth_spec, int num_bins, double peak) {
    if (!surface) return;
    cairo_surface_flush(surface);
    unsigned char *buf = cairo_image_surface_get_data(surface);
    int stride = cairo_image_surface_get_stride(surface);

    memmove(buf + stride, buf, (size_t)(WF_ROWS - 1) * (size_t)stride);
    uint32_t *top_row = (uint32_t *)buf;
    for (int b = 0; b < num_bins; b++) {
        double val = 0.70 * raw_spec[b] + 0.30 * smooth_spec[b];
        top_row[b] = waterfall_pixel(val / peak);
    }
    cairo_surface_mark_dirty(surface);
}
