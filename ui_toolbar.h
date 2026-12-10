#ifndef UI_TOOLBAR_H
#define UI_TOOLBAR_H

#include "audio.h"
#include "skimmer.h"
#include <gtk/gtk.h>

typedef struct UiToolbar UiToolbar;

UiToolbar *ui_toolbar_create(GtkWidget *parent, DecoderState *state,
                             AudioSession *session, int *out_default_dev);
void ui_toolbar_update(UiToolbar *tb);

#endif // UI_TOOLBAR_H
