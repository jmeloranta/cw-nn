#include "ui_spectrum_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char call[16];
  double x;
  int in_db;
} SpotLabel;

static int cmp_spot_label_x(const void *a, const void *b) {
  double xa = ((const SpotLabel *)a)->x, xb = ((const SpotLabel *)b)->x;
  return (xa > xb) - (xa < xb);
}

static uint32_t waterfall_pixel(double norm) {
  if (!isfinite(norm) || norm < 0.0)
    norm = 0.0;
  if (norm > 1.0)
    norm = 1.0;
  double r, g, b;
  if (norm < 0.25) {
    double t = norm / 0.25;
    r = 0.03;
    g = 0.06 + t * 0.18;
    b = 0.14 + t * 0.36;
  } else if (norm < 0.55) {
    double t = (norm - 0.25) / 0.30;
    r = 0.03 + t * 0.12;
    g = 0.24 + t * 0.56;
    b = 0.50 + t * 0.35;
  } else if (norm < 0.85) {
    double t = (norm - 0.55) / 0.30;
    r = 0.15 + t * 0.82;
    g = 0.80 + t * 0.15;
    b = 0.85 * (1.0 - t);
  } else {
    double t = (norm - 0.85) / 0.15;
    r = 0.97 + t * 0.03;
    g = 0.95 * (1.0 - t * 0.65);
    b = t * 0.2;
  }
  uint32_t ir = (uint32_t)(r * 255.0);
  uint32_t ig = (uint32_t)(g * 255.0);
  uint32_t ib = (uint32_t)(b * 255.0);
  return (0xFFu << 24) | (ir << 16) | (ig << 8) | ib;
}

cairo_surface_t *waterfall_surface_create(int width, int rows) {
  cairo_surface_t *surface =
      cairo_image_surface_create(CAIRO_FORMAT_ARGB32, width, rows);
  if (cairo_surface_status(surface) != CAIRO_STATUS_SUCCESS) {
    cairo_surface_destroy(surface);
    return NULL;
  }
  cairo_surface_flush(surface);
  unsigned char *buf = cairo_image_surface_get_data(surface);
  int stride = cairo_image_surface_get_stride(surface);
  if (!buf || stride <= 0) {
    cairo_surface_destroy(surface);
    return NULL;
  }
  uint32_t bg = waterfall_pixel(0.0);
  for (int r = 0; r < rows; r++) {
    uint32_t *row = (uint32_t *)(buf + r * stride);
    for (int b = 0; b < width; b++)
      row[b] = bg;
  }
  cairo_surface_mark_dirty(surface);
  return surface;
}

void waterfall_push_row(cairo_surface_t *surface, const double *raw_spec,
                        const double *smooth_spec, int num_bins, double peak) {
  if (!surface || cairo_surface_status(surface) != CAIRO_STATUS_SUCCESS)
    return;
  cairo_surface_flush(surface);
  unsigned char *buf = cairo_image_surface_get_data(surface);
  int stride = cairo_image_surface_get_stride(surface);
  int w = cairo_image_surface_get_width(surface);
  int h = cairo_image_surface_get_height(surface);
  if (!buf || stride <= 0 || h <= 0)
    return;
  if (num_bins > w)
    num_bins = w;

  if (h > 1)
    memmove(buf + stride, buf, (size_t)(h - 1) * (size_t)stride);
  uint32_t *top_row = (uint32_t *)buf;
  for (int b = 0; b < num_bins; b++) {
    double val = 0.70 * raw_spec[b] + 0.30 * smooth_spec[b];
    top_row[b] = waterfall_pixel(val / peak);
  }
  cairo_surface_mark_dirty(surface);
}

void draw_spot_callsigns(cairo_t *cr, const DxSpot *spots, int spot_count,
                         int width, int spec_h, double min_hz, double span_hz) {
  SpotLabel lbls[MAX_SPOTS];
  int n_lbl = 0;
  for (int i = 0; i < spot_count; i++) {
    int dup = 0;
    for (int j = i + 1; j < spot_count; j++) {
      if (strcmp(spots[i].callsign, spots[j].callsign) == 0) {
        dup = 1;
        break;
      }
    }
    if (dup || spots[i].freq_hz < min_hz || spots[i].freq_hz > min_hz + span_hz)
      continue;
    snprintf(lbls[n_lbl].call, sizeof(lbls[n_lbl].call), "%s",
             spots[i].callsign);
    lbls[n_lbl].x = ((spots[i].freq_hz - min_hz) / span_hz) * width;
    lbls[n_lbl].in_db = spots[i].in_db;
    n_lbl++;
  }
  qsort(lbls, (size_t)n_lbl, sizeof(SpotLabel), cmp_spot_label_x);

  double lane_end[5] = {-100.0, -100.0, -100.0, -100.0, -100.0};
  cairo_select_font_face(cr, "Monospace", CAIRO_FONT_SLANT_NORMAL,
                         CAIRO_FONT_WEIGHT_BOLD);
  cairo_set_font_size(cr, 9.5);
  for (int i = 0; i < n_lbl; i++) {
    double w = (double)strlen(lbls[i].call) * 5.9 + 5.0;
    double lx = lbls[i].x - w * 0.5;
    if (lx < 2.0)
      lx = 2.0;
    if (lx + w > width - 2.0)
      lx = width - w - 2.0;

    int lane = 0;
    for (int r = 0; r < 5; r++) {
      if (lx >= lane_end[r] + 4.0) {
        lane = r;
        break;
      }
      if (lane_end[r] < lane_end[lane])
        lane = r;
    }
    double ly = 10.0 + lane * 10.5;
    lane_end[lane] = lx + w;

    cairo_set_source_rgba(cr, lbls[i].in_db ? 0.27 : 1.0,
                          lbls[i].in_db ? 0.94 : 0.82,
                          lbls[i].in_db ? 0.65 : 0.40, 0.70);
    cairo_set_line_width(cr, 1.0);
    cairo_move_to(cr, lbls[i].x, ly + 2.0);
    cairo_line_to(cr, lbls[i].x, spec_h);
    cairo_stroke(cr);

    cairo_set_source_rgba(cr, 0.05, 0.08, 0.12, 0.86);
    cairo_rectangle(cr, lx - 1.0, ly - 8.0, w, 10.0);
    cairo_fill(cr);
    cairo_set_source_rgb(cr, lbls[i].in_db ? 0.35 : 1.0,
                         lbls[i].in_db ? 0.98 : 0.85,
                         lbls[i].in_db ? 0.70 : 0.45);
    cairo_move_to(cr, lx + 1.5, ly);
    cairo_show_text(cr, lbls[i].call);
  }
}

void draw_monitor_cursor(cairo_t *cr, double mon_hz, double mon_bw_hz,
                         double dial_khz, int width, int height, int spec_h,
                         double min_hz, double span_hz) {
  if (mon_hz < min_hz || mon_hz > min_hz + span_hz)
    return;
  double bw = (mon_bw_hz >= 40.0 && mon_bw_hz <= 1000.0) ? mon_bw_hz : 150.0;
  double x = ((mon_hz - min_hz) / span_hz) * width;
  double bw_px = (bw / span_hz) * width;
  cairo_set_source_rgba(cr, 1.0, 0.55, 0.15, 0.14);
  cairo_rectangle(cr, x - bw_px * 0.5, 0, bw_px, height);
  cairo_fill(cr);

  cairo_set_source_rgba(cr, 1.0, 0.62, 0.18, 0.90);
  cairo_set_line_width(cr, 1.5);
  double dash[2] = {4.0, 3.0};
  cairo_set_dash(cr, dash, 2, 0.0);
  cairo_move_to(cr, x, 0);
  cairo_line_to(cr, x, height);
  cairo_stroke(cr);
  cairo_set_dash(cr, NULL, 0, 0.0);

  char lbl[32];
  if (dial_khz > 0.0)
    snprintf(lbl, sizeof(lbl), "MON %.2f", dial_khz + mon_hz / 1000.0);
  else
    snprintf(lbl, sizeof(lbl), "MON %dHz", (int)llround(mon_hz));
  double lx = (x + 68.0 > width) ? (x - 66.0) : (x + 4.0);
  cairo_set_source_rgb(cr, 1.0, 0.72, 0.25);
  cairo_select_font_face(cr, "Monospace", CAIRO_FONT_SLANT_NORMAL,
                         CAIRO_FONT_WEIGHT_BOLD);
  cairo_set_font_size(cr, 9.5);
  cairo_move_to(cr, lx, spec_h - 6.0);
  cairo_show_text(cr, lbl);
}
