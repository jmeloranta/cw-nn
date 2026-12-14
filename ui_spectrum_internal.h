#ifndef UI_SPECTRUM_INTERNAL_H
#define UI_SPECTRUM_INTERNAL_H

#include "ui_spectrum.h"

#define WF_ROWS 120

cairo_surface_t *waterfall_surface_create(int width, int rows);
void waterfall_push_row(cairo_surface_t *surface, const double *raw_spec,
                        const double *smooth_spec, int num_bins, double peak);
void draw_spot_callsigns(cairo_t *cr, const DxSpot *spots, int spot_count,
                         int width, int spec_h, double min_hz, double span_hz);
void draw_monitor_cursor(cairo_t *cr, double mon_hz, double mon_bw_hz,
                         double dial_khz, int width, int height, int spec_h,
                         double min_hz, double span_hz);

#endif
