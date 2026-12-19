#ifndef UI_SPYSERVER_H
#define UI_SPYSERVER_H

#include <gtk/gtk.h>

typedef void (*SpyServerSelectCb)(const char *host, int port, void *user_data);

void ui_spyserver_show_dialog(GtkWindow *parent, SpyServerSelectCb on_select,
                              void *user_data);

GtkWidget *ui_spyserver_create_browse_button(GtkEditable *host_entry,
                                             GtkEditable *port_entry,
                                             SpyServerSelectCb after_select,
                                             void *user_data);

#endif
