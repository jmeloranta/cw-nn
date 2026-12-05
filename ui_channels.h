#ifndef UI_CHANNELS_H
#define UI_CHANNELS_H

#include <gtk/gtk.h>
#include "skimmer.h"

typedef struct UiChannels UiChannels;

UiChannels *ui_channels_create(GtkWidget *parent, DecoderState *state);
void ui_channels_update(UiChannels *ch);

#endif // UI_CHANNELS_H
