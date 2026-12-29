#include "dsp.h"
#include "ui_markup.h"
#include "ui_spectrum_internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

struct UiSpectrum {
  DecoderState *state;
  GtkWidget *area;
  cairo_surface_t *wf_surface;
  int nbins;
  double raw_spec[NUM_BINS];
  double smooth_spec[NUM_BINS];
  double smooth_peak;
  int initialized;
};

static void on_destroy_spectrum(gpointer data) {
  UiSpectrum *sp = (UiSpectrum *)data;
  if (sp->wf_surface) {
    cairo_surface_destroy(sp->wf_surface);
    sp->wf_surface = NULL;
  }
  g_free(sp);
}

void ui_spectrum_tick(UiSpectrum *sp) {
  if (!sp || !sp->state || !sp->wf_surface)
    return;

  double noise_floor = 1e-4;
  ma_mutex_lock(&sp->state->state_mutex);
  int target_nb = sp->state->active_bins;
  if (target_nb < 160)
    target_nb = 160;
  if (target_nb > NUM_BINS)
    target_nb = NUM_BINS;
  if (target_nb != sp->nbins) {
    cairo_surface_destroy(sp->wf_surface);
    sp->wf_surface = waterfall_surface_create(target_nb, WF_ROWS);
    memset(sp->raw_spec, 0, sizeof(sp->raw_spec));
    memset(sp->smooth_spec, 0, sizeof(sp->smooth_spec));
    sp->nbins = target_nb;
    sp->initialized = 0;
  }
  int nb = sp->nbins;
  memcpy(sp->raw_spec, sp->state->display_spectrum,
         sizeof(double) * (size_t)nb);
  noise_floor = sp->state->avg_noise_floor;
  ma_mutex_unlock(&sp->state->state_mutex);

  if (!isfinite(noise_floor) || noise_floor < 1e-5)
    noise_floor = 1e-5;
  for (int b = 0; b < nb; b++) {
    if (!isfinite(sp->raw_spec[b]) || sp->raw_spec[b] < 0.0)
      sp->raw_spec[b] = 0.0;
  }
  for (int b = 0; b < nb; b++) {
    double left = (b > 0) ? sp->raw_spec[b - 1] : sp->raw_spec[b];
    double right = (b < nb - 1) ? sp->raw_spec[b + 1] : sp->raw_spec[b];
    double spatial = 0.20 * left + 0.60 * sp->raw_spec[b] + 0.20 * right;
    if (!sp->initialized || !isfinite(sp->smooth_spec[b]))
      sp->smooth_spec[b] = spatial;
    else {
      double alpha = (spatial > sp->smooth_spec[b]) ? 0.45 : 0.25;
      sp->smooth_spec[b] = (1.0 - alpha) * sp->smooth_spec[b] + alpha * spatial;
    }
  }

  double target_peak = noise_floor * 7.0;
  for (int b = 0; b < nb; b++)
    if (sp->smooth_spec[b] > target_peak)
      target_peak = sp->smooth_spec[b];
  if (!isfinite(target_peak) || target_peak < 1e-4)
    target_peak = 1e-4;
  if (!sp->initialized || !isfinite(sp->smooth_peak) ||
      sp->smooth_peak < 1e-4) {
    sp->smooth_peak = target_peak;
    sp->initialized = 1;
  } else {
    double p_alpha = (target_peak > sp->smooth_peak) ? 0.20 : 0.04;
    sp->smooth_peak = (1.0 - p_alpha) * sp->smooth_peak + p_alpha * target_peak;
  }

  waterfall_push_row(sp->wf_surface, sp->raw_spec, sp->smooth_spec, nb,
                     sp->smooth_peak);
  gtk_widget_queue_draw(sp->area);
}

static void draw_grid_and_curve(UiSpectrum *sp, cairo_t *cr, int width,
                                int spec_h, double min_hz, double span_hz,
                                double dial_khz, double peak) {
  int nb = sp->nbins;
  double step_hz = (span_hz > 45000.0)
                       ? 10000.0
                       : ((span_hz > 22000.0)
                              ? 5000.0
                              : ((span_hz > 14000.0)
                                     ? 2000.0
                                     : ((span_hz > 7500.0) ? 1000.0 : 500.0)));
  double base_hz = (dial_khz > 0.0) ? (dial_khz * 1000.0) : 0.0;
  double first_rf = ceil((base_hz + min_hz) / step_hz) * step_hz;

  cairo_set_line_width(cr, 1.0);
  cairo_select_font_face(cr, "Monospace", CAIRO_FONT_SLANT_NORMAL,
                         CAIRO_FONT_WEIGHT_NORMAL);
  cairo_set_font_size(cr, 10.5);
  for (double rf = first_rf; rf <= base_hz + min_hz + span_hz; rf += step_hz) {
    double x = (((rf - base_hz) - min_hz) / span_hz) * width;
    cairo_set_source_rgba(cr, 0.25, 0.32, 0.40, 0.45);
    cairo_move_to(cr, x, 0);
    cairo_line_to(cr, x, spec_h);
    cairo_stroke(cr);

    char lbl[24];
    if (dial_khz > 0.0)
      snprintf(lbl, sizeof(lbl), (step_hz < 1000.0) ? "%.1f" : "%.0f",
               rf / 1000.0);
    else
      snprintf(lbl, sizeof(lbl), "%d", (int)llround(rf));
    double lbl_x =
        (x - 18 + 46 > width) ? (width - 48) : ((x < 18) ? 2 : (x - 18));
    cairo_set_source_rgb(cr, 0.65, 0.72, 0.80);
    cairo_move_to(cr, lbl_x, spec_h + 14);
    cairo_show_text(cr, lbl);
  }

  cairo_set_source_rgba(cr, 0.30, 0.40, 0.50, 0.6);
  cairo_move_to(cr, 0, spec_h);
  cairo_line_to(cr, width, spec_h);
  cairo_stroke(cr);

  int max_pts = width * 2;
  if (max_pts < 2)
    max_pts = 2;
  int step = (nb > max_pts) ? (nb / max_pts) : 1;

  cairo_new_path(cr);
  cairo_move_to(cr, 0, spec_h);
  for (int b = 0; b < nb; b += step) {
    int end = b + step;
    if (end > nb)
      end = nb;
    double val = sp->smooth_spec[b];
    int peak_b = b;
    for (int k = b + 1; k < end; k++) {
      if (sp->smooth_spec[k] > val) {
        val = sp->smooth_spec[k];
        peak_b = k;
      }
    }
    double x = ((double)peak_b / (nb - 1)) * width;
    double norm = val / peak;
    if (!isfinite(norm) || norm < 0.0)
      norm = 0.0;
    if (norm > 1.0)
      norm = 1.0;
    cairo_line_to(cr, x, spec_h - (norm * (spec_h - 54)));
  }
  cairo_line_to(cr, width, spec_h);
  cairo_close_path(cr);
  cairo_set_source_rgba(cr, 0.20, 0.75, 0.90, 0.30);
  cairo_fill_preserve(cr);
  cairo_set_source_rgb(cr, 0.35, 0.88, 1.0);
  cairo_set_line_width(cr, 1.8);
  cairo_stroke(cr);
}

static void on_draw_spectrum(GtkDrawingArea *area, cairo_t *cr, int width,
                             int height, gpointer user_data) {
  (void)area;
  UiSpectrum *sp = (UiSpectrum *)user_data;
  if (!sp || !sp->state || width <= 0 || height <= 0)
    return;

  int sorted_idx[MAX_STATIONS], track_tx[MAX_STATIONS], track_ver[MAX_STATIONS],
      spot_count = 0;
  double track_hz[MAX_STATIONS], dial_khz = 0.0, mon_hz = 1500.0,
                                 mon_bw_hz = 150.0;
  DxSpot spots_copy[MAX_SPOTS];

  ma_mutex_lock(&sp->state->state_mutex);
  dial_khz = sp->state->dial_khz;
  mon_hz = sp->state->monitor_hz;
  mon_bw_hz = sp->state->monitor_bw_hz;
  int active_count = get_sorted_verified_stations(sp->state, sorted_idx);
  for (int i = 0; i < active_count; i++) {
    const StationTracker *st = &sp->state->stations[sorted_idx[i]];
    track_hz[i] = st->kf_freq_hz;
    track_tx[i] = st->is_tone_active;
    track_ver[i] = st->verified;
  }
  spot_count =
      (sp->state->spot_count < MAX_SPOTS) ? sp->state->spot_count : MAX_SPOTS;
  if (spot_count < 0)
    spot_count = 0;
  if (spot_count > 0)
    memcpy(spots_copy, sp->state->spots, sizeof(DxSpot) * (size_t)spot_count);
  ma_mutex_unlock(&sp->state->state_mutex);

  double peak = (isfinite(sp->smooth_peak) && sp->smooth_peak > 1e-4)
                    ? sp->smooth_peak
                    : 1e-4;
  int spec_h = (int)(height * 0.50);
  if (spec_h < 68)
    spec_h = 68;
  int wf_y = spec_h + 20, wf_h = height - wf_y;

  cairo_set_source_rgb(cr, 0.05, 0.07, 0.10);
  cairo_rectangle(cr, 0, 0, width, height);
  cairo_fill(cr);

  double min_hz = bin_to_hz(0), span_hz = bin_to_hz(sp->nbins - 1) - min_hz;
  draw_grid_and_curve(sp, cr, width, spec_h, min_hz, span_hz, dial_khz, peak);
  draw_spot_callsigns(cr, spots_copy, spot_count, width, spec_h, min_hz,
                      span_hz);

  if (wf_h > 4 && sp->wf_surface) {
    cairo_save(cr);
    cairo_rectangle(cr, 0, wf_y, width, wf_h);
    cairo_clip(cr);
    cairo_translate(cr, 0, wf_y);
    cairo_scale(cr, (double)width / sp->nbins, (double)wf_h / WF_ROWS);
    cairo_set_source_surface(cr, sp->wf_surface, 0, 0);
    cairo_pattern_set_extend(cairo_get_source(cr), CAIRO_EXTEND_PAD);
    cairo_pattern_set_filter(cairo_get_source(cr), CAIRO_FILTER_FAST);
    cairo_paint(cr);
    cairo_restore(cr);
  }

  draw_monitor_cursor(cr, mon_hz, mon_bw_hz, dial_khz, width, height, spec_h,
                      min_hz, span_hz);

  {
    char hud[128];
    double lo_hz = min_hz, hi_hz = min_hz + span_hz;
    if (dial_khz > 0.0) {
      snprintf(hud, sizeof(hud),
               "RX %.2f kHz  |  Passband %.1f-%.1f kHz (%.1f kHz)",
               dial_khz + (mon_hz / 1000.0), dial_khz + (lo_hz / 1000.0),
               dial_khz + (hi_hz / 1000.0), span_hz / 1000.0);
    } else {
      snprintf(hud, sizeof(hud),
               "RX %.0f Hz  |  Passband %.0f-%.0f Hz (%.1f kHz)",
               mon_hz, lo_hz, hi_hz, span_hz / 1000.0);
    }
    cairo_select_font_face(cr, "Monospace", CAIRO_FONT_SLANT_NORMAL,
                           CAIRO_FONT_WEIGHT_BOLD);
    cairo_set_font_size(cr, 11.0);
    cairo_text_extents_t ext;
    cairo_text_extents(cr, hud, &ext);
    double pad_x = 7.0, box_h = 19.0;
    cairo_set_source_rgba(cr, 0.04, 0.06, 0.09, 0.78);
    cairo_rectangle(cr, 6.0, 5.0, ext.width + pad_x * 2.0, box_h);
    cairo_fill(cr);
    cairo_set_source_rgba(cr, 0.35, 0.88, 1.0, 0.45);
    cairo_set_line_width(cr, 1.0);
    cairo_rectangle(cr, 6.0, 5.0, ext.width + pad_x * 2.0, box_h);
    cairo_stroke(cr);
    cairo_set_source_rgb(cr, 0.90, 0.96, 1.0);
    cairo_move_to(cr, 6.0 + pad_x, 18.0);
    cairo_show_text(cr, hud);
  }
  cairo_set_font_size(cr, 10.5);
  for (int i = 0; i < active_count; i++) {
    if (!isfinite(track_hz[i]))
      continue;
    double x = ((track_hz[i] - min_hz) / span_hz) * width;
    if (track_ver[i])
      cairo_set_source_rgba(cr, 0.25, track_tx[i] ? 0.95 : 0.78, 0.45,
                            track_tx[i] ? 0.85 : 0.45);
    else
      cairo_set_source_rgba(cr, 0.95, 0.65, 0.25, track_tx[i] ? 0.70 : 0.35);
    cairo_set_line_width(cr, 1.3);
    cairo_move_to(cr, x, spec_h);
    cairo_line_to(cr, x, height);
    cairo_stroke(cr);

    char tag[16];
    snprintf(tag, sizeof(tag), "[%d]", i + 1);
    if (track_ver[i])
      cairo_set_source_rgb(cr, 0.95, 0.85, 0.35);
    else
      cairo_set_source_rgba(cr, 0.95, 0.65, 0.25, 0.85);
    cairo_move_to(cr, x + 3, wf_y + 12);
    cairo_show_text(cr, tag);
  }
}

static void on_click_spectrum(GtkGestureClick *g, int n_press, double x,
                              double y, gpointer user_data) {
  (void)g;
  (void)y;
  UiSpectrum *sp = (UiSpectrum *)user_data;
  int w = gtk_widget_get_width(sp->area);
  if (!sp || !sp->state || w <= 0)
    return;
  double min_hz = bin_to_hz(0), span_hz = bin_to_hz(sp->nbins - 1) - min_hz;
  double hz = min_hz + (x / (double)w) * span_hz;
  if (hz < 200.0)
    hz = 200.0;
  ma_mutex_lock(&sp->state->state_mutex);
  sp->state->monitor_hz = hz;
  if (n_press >= 2)
    dsp_lock_station_hz(sp->state, hz);
  ma_mutex_unlock(&sp->state->state_mutex);
  gtk_widget_queue_draw(sp->area);
}

UiSpectrum *ui_spectrum_create(GtkWidget *parent, DecoderState *state) {
  UiSpectrum *sp = g_new0(UiSpectrum, 1);
  sp->state = state;
  sp->nbins =
      (state && state->active_bins >= 160 && state->active_bins <= NUM_BINS)
          ? state->active_bins
          : 413;
  sp->smooth_peak = 1e-4;
  sp->wf_surface = waterfall_surface_create(sp->nbins, WF_ROWS);

  sp->area = gtk_drawing_area_new();
  gtk_drawing_area_set_content_height(GTK_DRAWING_AREA(sp->area), 255);
  gtk_widget_set_size_request(sp->area, -1, 235);
  gtk_widget_set_vexpand(sp->area, TRUE);
  gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(sp->area), on_draw_spectrum,
                                 sp, on_destroy_spectrum);
  GtkGesture *click = gtk_gesture_click_new();
  g_signal_connect(click, "pressed", G_CALLBACK(on_click_spectrum), sp);
  gtk_widget_add_controller(sp->area, GTK_EVENT_CONTROLLER(click));
  gtk_box_append(GTK_BOX(parent), sp->area);
  return sp;
}
