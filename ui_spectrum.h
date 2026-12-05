#ifndef UI_SPECTRUM_H
#define UI_SPECTRUM_H

#include <gtk/gtk.h>
#include "skimmer.h"

typedef struct UiSpectrum UiSpectrum;

UiSpectrum *ui_spectrum_create(GtkWidget *parent, DecoderState *state);
void ui_spectrum_tick(UiSpectrum *spec);

#endif // UI_SPECTRUM_H
