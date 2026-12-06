#include "ui_spectrum_internal.h"
#include "ui_markup.h"
#include "dsp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

typedef struct {
    char call[16];
    double x;
    int in_db;
} SpotLabel;

static int cmp_spot_label_x(const void *a, const void *b) {
    double xa = ((const SpotLabel *)a)->x, xb = ((const SpotLabel *)b)->x;
    return (xa > xb) - (xa < xb);
}

static void on_destroy_spectrum(gpointer data) {
    UiSpectrum *sp = (UiSpectrum *)data;
    if (sp->wf_surface) {
        cairo_surface_destroy(sp->wf_surface);
        sp->wf_surface = NULL;
    }
    g_free(sp);
}

void ui_spectrum_tick(UiSpectrum *sp) {
    if (!sp || !sp->state || !sp->wf_surface) return;
    int nb = sp->nbins;

    double noise_floor = 1e-4;
    ma_mutex_lock(&sp->state->state_mutex);
    memcpy(sp->raw_spec, sp->state->display_spectrum, sizeof(double) * (size_t)nb);
    noise_floor = sp->state->avg_noise_floor;
    ma_mutex_unlock(&sp->state->state_mutex);

    if (!isfinite(noise_floor) || noise_floor < 1e-5) noise_floor = 1e-5;
    for (int b = 0; b < nb; b++) {
        if (!isfinite(sp->raw_spec[b]) || sp->raw_spec[b] < 0.0) sp->raw_spec[b] = 0.0;
    }
    for (int b = 0; b < nb; b++) {
        double left  = (b > 0) ? sp->raw_spec[b - 1] : sp->raw_spec[b];
        double right = (b < nb - 1) ? sp->raw_spec[b + 1] : sp->raw_spec[b];
        double spatial = 0.20 * left + 0.60 * sp->raw_spec[b] + 0.20 * right;
        if (!sp->initialized || !isfinite(sp->smooth_spec[b])) sp->smooth_spec[b] = spatial;
        else {
            double alpha = (spatial > sp->smooth_spec[b]) ? 0.45 : 0.25;
            sp->smooth_spec[b] = (1.0 - alpha) * sp->smooth_spec[b] + alpha * spatial;
        }
    }

    double target_peak = noise_floor * 7.0;
    for (int b = 0; b < nb; b++) {
        if (sp->smooth_spec[b] > target_peak) target_peak = sp->smooth_spec[b];
    }
    if (!isfinite(target_peak) || target_peak < 1e-4) target_peak = 1e-4;
    if (!sp->initialized || !isfinite(sp->smooth_peak) || sp->smooth_peak < 1e-4) {
        sp->smooth_peak = target_peak;
        sp->initialized = 1;
    } else {
        double p_alpha = (target_peak > sp->smooth_peak) ? 0.20 : 0.04;
        sp->smooth_peak = (1.0 - p_alpha) * sp->smooth_peak + p_alpha * target_peak;
    }

    waterfall_push_row(sp->wf_surface, sp->raw_spec, sp->smooth_spec, nb, sp->smooth_peak);
    gtk_widget_queue_draw(sp->area);
}

static void draw_grid_and_curve(UiSpectrum *sp, cairo_t *cr, int width, int spec_h,
                                double min_hz, double span_hz, double peak) {
    int nb = sp->nbins, max_hz = (int)(min_hz + span_hz);
    int step_hz = (span_hz > 14000.0) ? 2000 : ((span_hz > 7500.0) ? 1000 : 500);

    cairo_set_line_width(cr, 1.0);
    cairo_select_font_face(cr, "Monospace", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_NORMAL);
    cairo_set_font_size(cr, 10.5);
    for (int hz = step_hz; hz <= max_hz; hz += step_hz) {
        if (hz < min_hz) continue;
        double x = ((hz - min_hz) / span_hz) * width;
        cairo_set_source_rgba(cr, 0.25, 0.32, 0.40, 0.45);
        cairo_move_to(cr, x, 0);
        cairo_line_to(cr, x, spec_h);
        cairo_stroke(cr);

        char lbl[16];
        snprintf(lbl, sizeof(lbl), "%d", hz);
        double lbl_x = (x - 14 + 36 > width) ? (width - 38) : (x - 14);
        cairo_set_source_rgb(cr, 0.65, 0.72, 0.80);
        cairo_move_to(cr, lbl_x, spec_h + 14);
        cairo_show_text(cr, lbl);
    }

    cairo_set_source_rgba(cr, 0.30, 0.40, 0.50, 0.6);
    cairo_move_to(cr, 0, spec_h);
    cairo_line_to(cr, width, spec_h);
    cairo_stroke(cr);

    cairo_new_path(cr);
    cairo_move_to(cr, 0, spec_h);
    for (int b = 0; b < nb; b++) {
        double x = ((double)b / (nb - 1)) * width;
        double norm = sp->smooth_spec[b] / peak;
        if (!isfinite(norm) || norm < 0.0) norm = 0.0;
        if (norm > 1.0) norm = 1.0;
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

static void draw_spot_callsigns(cairo_t *cr, const DxSpot *spots, int spot_count,
                                int width, int spec_h, double min_hz, double span_hz) {
    SpotLabel lbls[MAX_SPOTS];
    int n_lbl = 0;
    for (int i = 0; i < spot_count; i++) {
        int dup = 0;
        for (int j = i + 1; j < spot_count; j++) {
            if (strcmp(spots[i].callsign, spots[j].callsign) == 0) { dup = 1; break; }
        }
        if (dup || spots[i].freq_hz < min_hz || spots[i].freq_hz > min_hz + span_hz) continue;
        snprintf(lbls[n_lbl].call, sizeof(lbls[n_lbl].call), "%s", spots[i].callsign);
        lbls[n_lbl].x = ((spots[i].freq_hz - min_hz) / span_hz) * width;
        lbls[n_lbl].in_db = spots[i].in_db;
        n_lbl++;
    }
    qsort(lbls, (size_t)n_lbl, sizeof(SpotLabel), cmp_spot_label_x);

    double lane_end[5] = { -100.0, -100.0, -100.0, -100.0, -100.0 };
    cairo_select_font_face(cr, "Monospace", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
    cairo_set_font_size(cr, 9.5);
    for (int i = 0; i < n_lbl; i++) {
        double w = (double)strlen(lbls[i].call) * 5.9 + 5.0;
        double lx = lbls[i].x - w * 0.5;
        if (lx < 2.0) lx = 2.0;
        if (lx + w > width - 2.0) lx = width - w - 2.0;

        int lane = 0;
        for (int r = 0; r < 5; r++) {
            if (lx >= lane_end[r] + 4.0) { lane = r; break; }
            if (lane_end[r] < lane_end[lane]) lane = r;
        }
        double ly = 10.0 + lane * 10.5;
        lane_end[lane] = lx + w;

        cairo_set_source_rgba(cr, lbls[i].in_db ? 0.27 : 1.0, lbls[i].in_db ? 0.94 : 0.82, lbls[i].in_db ? 0.65 : 0.40, 0.70);
        cairo_set_line_width(cr, 1.0);
        cairo_move_to(cr, lbls[i].x, ly + 2.0);
        cairo_line_to(cr, lbls[i].x, spec_h);
        cairo_stroke(cr);

        cairo_set_source_rgba(cr, 0.05, 0.08, 0.12, 0.86);
        cairo_rectangle(cr, lx - 1.0, ly - 8.0, w, 10.0);
        cairo_fill(cr);
        cairo_set_source_rgb(cr, lbls[i].in_db ? 0.35 : 1.0, lbls[i].in_db ? 0.98 : 0.85, lbls[i].in_db ? 0.70 : 0.45);
        cairo_move_to(cr, lx + 1.5, ly);
        cairo_show_text(cr, lbls[i].call);
    }
}

static void on_draw_spectrum(GtkDrawingArea *area, cairo_t *cr, int width, int height, gpointer user_data) {
    (void)area;
    UiSpectrum *sp = (UiSpectrum *)user_data;
    if (!sp || !sp->state || width <= 0 || height <= 0) return;

    int sorted_idx[MAX_STATIONS], track_tx[MAX_STATIONS], spot_count = 0;
    double track_hz[MAX_STATIONS];
    DxSpot spots_copy[MAX_SPOTS];

    ma_mutex_lock(&sp->state->state_mutex);
    int active_count = get_sorted_verified_stations(sp->state, sorted_idx);
    for (int i = 0; i < active_count; i++) {
        track_hz[i] = sp->state->stations[sorted_idx[i]].kf_freq_hz;
        track_tx[i] = sp->state->stations[sorted_idx[i]].is_tone_active;
    }
    spot_count = (sp->state->spot_count < MAX_SPOTS) ? sp->state->spot_count : MAX_SPOTS;
    if (spot_count > 0) memcpy(spots_copy, sp->state->spots, sizeof(DxSpot) * (size_t)spot_count);
    ma_mutex_unlock(&sp->state->state_mutex);

    double peak = (isfinite(sp->smooth_peak) && sp->smooth_peak > 1e-4) ? sp->smooth_peak : 1e-4;
    int spec_h = (int)(height * 0.50);
    if (spec_h < 68) spec_h = 68;
    int wf_y = spec_h + 20, wf_h = height - wf_y;

    cairo_set_source_rgb(cr, 0.05, 0.07, 0.10);
    cairo_rectangle(cr, 0, 0, width, height);
    cairo_fill(cr);

    double min_hz = bin_to_hz(0), span_hz = bin_to_hz(sp->nbins - 1) - min_hz;
    draw_grid_and_curve(sp, cr, width, spec_h, min_hz, span_hz, peak);
    draw_spot_callsigns(cr, spots_copy, spot_count, width, spec_h, min_hz, span_hz);

    if (wf_h > 4 && sp->wf_surface) {
        cairo_save(cr);
        cairo_rectangle(cr, 0, wf_y, width, wf_h);
        cairo_clip(cr);
        cairo_translate(cr, 0, wf_y);
        cairo_scale(cr, (double)width / sp->nbins, (double)wf_h / WF_ROWS);
        cairo_set_source_surface(cr, sp->wf_surface, 0, 0);
        cairo_pattern_set_extend(cairo_get_source(cr), CAIRO_EXTEND_PAD);
        cairo_pattern_set_filter(cairo_get_source(cr), CAIRO_FILTER_BILINEAR);
        cairo_paint(cr);
        cairo_restore(cr);
    }

    cairo_set_font_size(cr, 10.5);
    for (int i = 0; i < active_count; i++) {
        if (!isfinite(track_hz[i])) continue;
        double x = ((track_hz[i] - min_hz) / span_hz) * width;
        cairo_set_source_rgba(cr, 0.25, track_tx[i] ? 0.95 : 0.78, 0.45, track_tx[i] ? 0.85 : 0.45);
        cairo_set_line_width(cr, 1.3);
        cairo_move_to(cr, x, spec_h);
        cairo_line_to(cr, x, height);
        cairo_stroke(cr);

        char tag[16];
        snprintf(tag, sizeof(tag), "[%d]", i + 1);
        cairo_set_source_rgb(cr, 0.95, 0.85, 0.35);
        cairo_move_to(cr, x + 3, wf_y + 12);
        cairo_show_text(cr, tag);
    }
}

UiSpectrum *ui_spectrum_create(GtkWidget *parent, DecoderState *state) {
    UiSpectrum *sp = g_new0(UiSpectrum, 1);
    sp->state = state;
    sp->nbins = (state && state->active_bins >= 160 && state->active_bins <= NUM_BINS) ? state->active_bins : 413;
    sp->smooth_peak = 1e-4;
    sp->wf_surface = waterfall_surface_create(sp->nbins, WF_ROWS);

    sp->area = gtk_drawing_area_new();
    gtk_drawing_area_set_content_height(GTK_DRAWING_AREA(sp->area), 255);
    gtk_widget_set_size_request(sp->area, -1, 235);
    gtk_widget_set_vexpand(sp->area, TRUE);
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(sp->area), on_draw_spectrum, sp, on_destroy_spectrum);
    gtk_box_append(GTK_BOX(parent), sp->area);
    return sp;
}
