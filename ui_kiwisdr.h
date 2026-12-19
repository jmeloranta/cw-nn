#ifndef UI_KIWISDR_H
#define UI_KIWISDR_H

#include <gtk/gtk.h>

typedef void (*KiwiSdrSelectCb)(const char *host, int port, void *user_data);

void ui_kiwisdr_show_dialog(GtkWindow *parent, KiwiSdrSelectCb on_select,
                            void *user_data);

GtkWidget *ui_kiwisdr_create_browse_button(GtkEditable *host_entry,
                                           GtkEditable *port_entry,
                                           KiwiSdrSelectCb after_select,
                                           void *user_data);

void ui_kiwisdr_mark_refused(const char *host, const char *port);

#endif // UI_KIWISDR_H
