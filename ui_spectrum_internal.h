#ifndef UI_SPECTRUM_INTERNAL_H
#define UI_SPECTRUM_INTERNAL_H

#include "ui_spectrum.h"

#define WF_ROWS 120

cairo_surface_t *waterfall_surface_create(int width, int rows);
void waterfall_push_row(cairo_surface_t *surface, const double *raw_spec,
                        const double *smooth_spec, int num_bins, double peak);

#endif
