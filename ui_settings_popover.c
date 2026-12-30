#include "calldb.h"
#include "config.h"
#include "lua_post.h"
#include "mon_out.h"
#include "online_verify.h"
#include "telnet_spot.h"
#include "ui_toolbar_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *k_mon_bw_names[] = {"100 Hz", "150 Hz", "250 Hz", "400 Hz",
                                       "500 Hz", "700 Hz", NULL};
static const double k_mon_bw_hz[] = {100.0, 150.0, 250.0, 400.0, 500.0, 700.0};

static void save_ui_config(UiToolbar *tb) {
  if (!tb || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_mon_toggled(GtkCheckButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int on = gtk_check_button_get_active(btn) ? 1 : 0;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->monitor_audio = on;
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
  if (on)
    mon_out_start(tb->state);
  else
    mon_out_stop();
}

static void on_mon_bw_changed(GObject *obj, GParamSpec *pspec,
                              gpointer user_data) {
  (void)pspec;
  UiToolbar *tb = (UiToolbar *)user_data;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (tb && !tb->updating && tb->state && sel < G_N_ELEMENTS(k_mon_bw_hz)) {
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->monitor_bw_hz = k_mon_bw_hz[sel];
    config_save(tb->state);
    ma_mutex_unlock(&tb->state->state_mutex);
  }
}

static void on_mon_hz_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->monitor_hz = gtk_spin_button_get_value(spin);
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_strict_toggled(GtkCheckButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int on = gtk_check_button_get_active(btn) ? 1 : 0;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->strict_db = on;
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_nb_level_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->nb_thresh = gtk_spin_button_get_value(spin);
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_vfo_spin_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  double khz = gtk_spin_button_get_value(spin);
  if (tb->state->rtlsdr_mode && tb->session) {
    audio_session_set_freq_khz(tb->session, khz);
  } else {
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->dial_khz = khz;
    ma_mutex_unlock(&tb->state->state_mutex);
  }
  save_ui_config(tb);
}

static void on_width_spin_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  ui_toolbar_apply_width_khz(tb->state, gtk_spin_button_get_value(spin));
  save_ui_config(tb);
}

static void on_iq_offset_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->iq_offset_khz = gtk_spin_button_get_value(spin);
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_telnet_port_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int port = gtk_spin_button_get_value_as_int(spin);
  int running = (tb->telnet_toggle &&
                 gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(tb->telnet_toggle)));
  if (running && telnet_spot_start(port) != 0)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->telnet_port = port;
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
}
static void on_telnet_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int on = gtk_toggle_button_get_active(btn) ? 1 : 0;
  if (on) {
    int port =
        gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(tb->telnet_port_spin));
    if (telnet_spot_start(port) == 0) {
      ma_mutex_lock(&tb->state->state_mutex);
      tb->state->telnet_port = port;
      config_save(tb->state);
      ma_mutex_unlock(&tb->state->state_mutex);
      gtk_button_set_label(GTK_BUTTON(btn), "Running");
      gtk_widget_set_sensitive(tb->telnet_port_spin, FALSE);
    } else {
      tb->updating = 1;
      gtk_toggle_button_set_active(btn, FALSE);
      tb->updating = 0;
      gtk_button_set_label(GTK_BUTTON(btn), "Port Busy");
    }
  } else {
    telnet_spot_stop();
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->telnet_port = 0;
    config_save(tb->state);
    ma_mutex_unlock(&tb->state->state_mutex);
    gtk_button_set_label(GTK_BUTTON(btn), "Start");
    gtk_widget_set_sensitive(tb->telnet_port_spin, TRUE);
  }
}

static void on_db_reload_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || !tb->db_entry)
    return;
  const char *path = gtk_editable_get_text(GTK_EDITABLE(tb->db_entry));
  if (!path || path[0] == '\0')
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  snprintf(tb->state->db_path, sizeof(tb->state->db_path), "%s", path);
  int n = calldb_load(tb->state->db_path);
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
  char sbuf[48];
  if (n > 0)
    snprintf(sbuf, sizeof(sbuf), "Loaded: %d callsigns", n);
  else
    snprintf(sbuf, sizeof(sbuf), "Not found");
  gtk_label_set_text(GTK_LABEL(tb->db_status), sbuf);
}

static void show_lua_error_popup(GtkWidget *anchor, const char *title,
                                 const char *detail) {
  GtkRoot *r = anchor ? gtk_widget_get_root(anchor) : NULL;
  GtkAlertDialog *dlg = gtk_alert_dialog_new("%s", title);
  gtk_alert_dialog_set_detail(dlg, detail);
  gtk_alert_dialog_show(dlg, GTK_IS_WINDOW(r) ? GTK_WINDOW(r) : NULL);
  g_object_unref(dlg);
}

static const char *lua_basename(const char *path) {
  if (!path)
    return "";
  const char *slash = strrchr(path, '/');
  const char *bslash = strrchr(path, '\\');
  if (bslash && (!slash || bslash > slash))
    slash = bslash;
  return slash ? (slash + 1) : path;
}

static void set_lua_entry_display(UiToolbar *tb, const char *full_path) {
  if (!tb || !tb->lua_entry)
    return;
  const char *name = lua_basename(full_path);
  gtk_editable_set_text(GTK_EDITABLE(tb->lua_entry), name);
  gtk_widget_set_tooltip_text(tb->lua_entry,
                              (full_path && full_path[0]) ? full_path : NULL);
}

static void apply_lua_script_path(UiToolbar *tb, const char *path) {
  if (!tb || !tb->state || !tb->lua_status || !path || path[0] == '\0')
    return;
  char resolved[sizeof(tb->state->lua_path)];
  if (!strchr(path, '/') && !strchr(path, '\\')) {
    if (strcmp(path, lua_basename(tb->state->lua_path)) == 0 &&
        tb->state->lua_path[0] != '\0')
      snprintf(resolved, sizeof(resolved), "%s", tb->state->lua_path);
    else
      snprintf(resolved, sizeof(resolved), "scripts/%s", path);
    path = resolved;
  }
  const char *base = lua_basename(path);
  if (strcmp(base, "common.lua") == 0) {
    gtk_label_set_text(GTK_LABEL(tb->lua_status),
                       "Helper module (not a rule set)");
    set_lua_entry_display(tb, tb->state->lua_path);
    show_lua_error_popup(
        tb->lua_entry, "Cannot Select common.lua",
        "scripts/common.lua is a shared helper module and not a standalone "
        "rule set. Please select a profile such as contest.lua, general.lua, "
        "iaru.lua, cqww.lua, or cq_only.lua.");
    return;
  }
  if (cw_lua_switch_script(path) == 0) {
    ma_mutex_lock(&tb->state->state_mutex);
    snprintf(tb->state->lua_path, sizeof(tb->state->lua_path), "%s", path);
    config_save(tb->state);
    ma_mutex_unlock(&tb->state->state_mutex);
    set_lua_entry_display(tb, path);
    gtk_label_set_text(GTK_LABEL(tb->lua_status), "Loaded");
  } else {
    gtk_label_set_text(GTK_LABEL(tb->lua_status), "Invalid Lua script");
    show_lua_error_popup(
        tb->lua_entry, "Invalid Lua Script",
        "The selected Lua file failed syntax validation or does not define "
        "extract_spots / pick_token.");
  }
}

static void on_lua_reload_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->lua_entry)
    return;
  apply_lua_script_path(tb, gtk_editable_get_text(GTK_EDITABLE(tb->lua_entry)));
}

static void on_lua_file_selected(GObject *src, GAsyncResult *res,
                                 gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  GFile *file = gtk_file_dialog_open_finish(GTK_FILE_DIALOG(src), res, NULL);
  if (file) {
    char *path = g_file_get_path(file);
    if (path && tb && tb->lua_entry) {
      apply_lua_script_path(tb, path);
    }
    g_free(path);
    g_object_unref(file);
  }
}

static void on_lua_browse_clicked(GtkButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  GtkFileDialog *dlg = gtk_file_dialog_new();
  gtk_file_dialog_set_title(dlg, "Select Lua Post-Processing Script");
  GtkFileFilter *flt = gtk_file_filter_new();
  gtk_file_filter_set_name(flt, "Lua Scripts (*.lua)");
  gtk_file_filter_add_pattern(flt, "*.lua");
  GListStore *filters = g_list_store_new(GTK_TYPE_FILE_FILTER);
  g_list_store_append(filters, flt);
  gtk_file_dialog_set_filters(dlg, G_LIST_MODEL(filters));
  g_object_unref(flt);
  g_object_unref(filters);
  GtkRoot *r = gtk_widget_get_root(GTK_WIDGET(btn));
  gtk_file_dialog_open(dlg, GTK_IS_WINDOW(r) ? GTK_WINDOW(r) : NULL, NULL,
                       on_lua_file_selected, tb);
  g_object_unref(dlg);
}
static void update_hamdb_status(UiToolbar *tb) {
  if (!tb || !tb->hamdb_status)
    return;
  int total = 0, valid = 0, invalid = 0;
  online_verify_get_stats(&total, &valid, &invalid);
  char buf[64];
  snprintf(buf, sizeof(buf), "Cache: %d (%d ok, %d not found)", total, valid,
           invalid);
  gtk_label_set_text(GTK_LABEL(tb->hamdb_status), buf);
}

static void on_hamdb_toggled(GtkCheckButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating)
    return;
  online_verify_set_enabled(gtk_check_button_get_active(btn) ? 1 : 0);
  save_ui_config(tb);
}

static void on_hamdb_clear_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  online_verify_clear_cache();
  update_hamdb_status(tb);
}

static void on_call_changed(GtkEditable *ed, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  const char *txt = gtk_editable_get_text(ed);
  ma_mutex_lock(&tb->state->state_mutex);
  size_t j = 0;
  while (txt && txt[j] && j + 1 < sizeof(tb->state->my_call)) {
    unsigned char ch = (unsigned char)txt[j];
    tb->state->my_call[j++] =
        (char)((ch >= 'a' && ch <= 'z') ? (ch - 'a' + 'A') : ch);
  }
  tb->state->my_call[j] = '\0';
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void sync_settings_popover(UiToolbar *tb) {
  if (!tb || !tb->state)
    return;
  DecoderState *st = tb->state;
  tb->updating = 1;
  ma_mutex_lock(&st->state_mutex);
  int mon = st->monitor_audio;
  double mon_hz = st->monitor_hz;
  double mon_bw = st->monitor_bw_hz;
  int strict = st->strict_db;
  double nb_thr =
      (st->nb_thresh >= 2.0 && st->nb_thresh <= 8.0) ? st->nb_thresh : 3.5;
  double dial = st->dial_khz;
  int bins = st->active_bins;
  double iq_off = st->iq_offset_khz;
  int tport = st->telnet_port;
  char call_copy[sizeof(st->my_call)];
  snprintf(call_copy, sizeof(call_copy), "%s", st->my_call);
  char lua_copy[sizeof(st->lua_path)];
  snprintf(lua_copy, sizeof(lua_copy), "%s", st->lua_path);
  ma_mutex_unlock(&st->state_mutex);

  if (tb->call_entry)
    gtk_editable_set_text(GTK_EDITABLE(tb->call_entry), call_copy);
  gtk_check_button_set_active(GTK_CHECK_BUTTON(tb->mon_check), mon != 0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->mon_hz_spin), mon_hz);
  if (tb->mon_bw_dd) {
    guint bw_sel = 0;
    double best_diff = 1e9;
    for (guint i = 0; i < G_N_ELEMENTS(k_mon_bw_hz); i++) {
      double d = fabs(mon_bw - k_mon_bw_hz[i]);
      if (d < best_diff) {
        best_diff = d;
        bw_sel = i;
      }
    }
    g_signal_handlers_block_by_func(tb->mon_bw_dd,
                                    G_CALLBACK(on_mon_bw_changed), tb);
    gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->mon_bw_dd), bw_sel);
    g_signal_handlers_unblock_by_func(tb->mon_bw_dd,
                                      G_CALLBACK(on_mon_bw_changed), tb);
  }
  gtk_check_button_set_active(GTK_CHECK_BUTTON(tb->strict_check), strict != 0);
  if (tb->nb_level_spin)
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->nb_level_spin), nb_thr);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->vfo_spin), dial);
  if (bins > 0)
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->width_spin),
                              ((bins + MIN_BIN - 1) * BIN_HZ) / 1000.0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->iq_off_spin), iq_off);
  gtk_widget_set_sensitive(tb->iq_off_spin, st->iq_mode != 0);
  if (tport > 0)
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->telnet_port_spin), tport);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->telnet_toggle), tport > 0);
  gtk_button_set_label(GTK_BUTTON(tb->telnet_toggle),
                       (tport > 0) ? "Running" : "Start");
  gtk_widget_set_sensitive(tb->telnet_port_spin, tport <= 0);
  if (tb->lua_entry && lua_copy[0] != '\0')
    set_lua_entry_display(tb, lua_copy);
  if (tb->hamdb_check)
    gtk_check_button_set_active(GTK_CHECK_BUTTON(tb->hamdb_check),
                                online_verify_is_enabled());
  update_hamdb_status(tb);
  tb->updating = 0;
}

static void on_settings_popover_shown(GtkWidget *popover, gpointer user_data) {
  (void)popover;
  sync_settings_popover((UiToolbar *)user_data);
}

GtkWidget *ui_toolbar_build_settings_button(UiToolbar *tb) {
  GtkWidget *menu_btn = gtk_menu_button_new();
  gtk_menu_button_set_label(GTK_MENU_BUTTON(menu_btn), "Settings");
  GtkWidget *popover = gtk_popover_new();
  g_signal_connect(popover, "show", G_CALLBACK(on_settings_popover_shown), tb);
  gtk_menu_button_set_popover(GTK_MENU_BUTTON(menu_btn), popover);
  GtkWidget *grid = gtk_grid_new();
  gtk_grid_set_row_spacing(GTK_GRID(grid), 8);
  gtk_grid_set_column_spacing(GTK_GRID(grid), 10);
  gtk_widget_set_margin_start(grid, 10);
  gtk_widget_set_margin_end(grid, 10);
  gtk_widget_set_margin_top(grid, 10);
  gtk_widget_set_margin_bottom(grid, 10);
  gtk_popover_set_child(GTK_POPOVER(popover), grid);
  int row = 0;

  GtkWidget *call_lbl = gtk_label_new("Station Callsign:");
  gtk_label_set_xalign(GTK_LABEL(call_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), call_lbl, 0, row, 1, 1);
  tb->call_entry = gtk_entry_new();
  gtk_entry_set_placeholder_text(GTK_ENTRY(tb->call_entry), "e.g. W5ABC");
  gtk_editable_set_text(GTK_EDITABLE(tb->call_entry), tb->state->my_call);
  g_signal_connect(tb->call_entry, "changed", G_CALLBACK(on_call_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->call_entry, 1, row++, 2, 1);

  tb->mon_check = gtk_check_button_new_with_label("Monitor Audio");
  g_signal_connect(tb->mon_check, "toggled", G_CALLBACK(on_mon_toggled), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->mon_check, 0, row, 1, 1);

  tb->mon_hz_spin = gtk_spin_button_new_with_range(150.0, 85000.0, 50.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->mon_hz_spin), 0);
  g_signal_connect(tb->mon_hz_spin, "value-changed",
                   G_CALLBACK(on_mon_hz_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->mon_hz_spin, 1, row, 1, 1);

  tb->mon_bw_dd = gtk_drop_down_new_from_strings(k_mon_bw_names);
  g_signal_connect(tb->mon_bw_dd, "notify::selected",
                   G_CALLBACK(on_mon_bw_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->mon_bw_dd, 2, row++, 1, 1);

  tb->strict_check = gtk_check_button_new_with_label("Strict MASTER.SCP Only");
  g_signal_connect(tb->strict_check, "toggled", G_CALLBACK(on_strict_toggled),
                   tb);
  gtk_grid_attach(GTK_GRID(grid), tb->strict_check, 0, row++, 3, 1);

  GtkWidget *nb_lbl = gtk_label_new("NB Level (SNR):");
  gtk_label_set_xalign(GTK_LABEL(nb_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), nb_lbl, 0, row, 1, 1);
  tb->nb_level_spin = gtk_spin_button_new_with_range(2.0, 8.0, 0.2);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->nb_level_spin), 1);
  gtk_widget_set_tooltip_text(
      tb->nb_level_spin,
      "Lower = more sensitive blanking; higher = fewer false blanks");
  g_signal_connect(tb->nb_level_spin, "value-changed",
                   G_CALLBACK(on_nb_level_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->nb_level_spin, 1, row++, 2, 1);

  GtkWidget *vfo_lbl = gtk_label_new("VFO Freq (kHz):");
  gtk_label_set_xalign(GTK_LABEL(vfo_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), vfo_lbl, 0, row, 1, 1);
  tb->vfo_spin = gtk_spin_button_new_with_range(0.0, 1700000.0, 1.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->vfo_spin), 2);
  g_signal_connect(tb->vfo_spin, "value-changed",
                   G_CALLBACK(on_vfo_spin_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->vfo_spin, 1, row++, 2, 1);

  GtkWidget *w_lbl = gtk_label_new("Passband Width (kHz):");
  gtk_label_set_xalign(GTK_LABEL(w_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), w_lbl, 0, row, 1, 1);
  tb->width_spin = gtk_spin_button_new_with_range(2.0, 85.0, 1.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->width_spin), 1);
  g_signal_connect(tb->width_spin, "value-changed",
                   G_CALLBACK(on_width_spin_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->width_spin, 1, row++, 2, 1);

  GtkWidget *iq_lbl = gtk_label_new("I/Q Offset (kHz):");
  gtk_label_set_xalign(GTK_LABEL(iq_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), iq_lbl, 0, row, 1, 1);
  tb->iq_off_spin = gtk_spin_button_new_with_range(-85.0, 85.0, 0.5);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->iq_off_spin), 1);
  g_signal_connect(tb->iq_off_spin, "value-changed",
                   G_CALLBACK(on_iq_offset_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->iq_off_spin, 1, row++, 2, 1);

  GtkWidget *tel_lbl = gtk_label_new("Telnet Port:");
  gtk_label_set_xalign(GTK_LABEL(tel_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), tel_lbl, 0, row, 1, 1);
  tb->telnet_port_spin = gtk_spin_button_new_with_range(1024.0, 65535.0, 1.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->telnet_port_spin), 0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->telnet_port_spin), 7300.0);
  g_signal_connect(tb->telnet_port_spin, "value-changed",
                   G_CALLBACK(on_telnet_port_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->telnet_port_spin, 1, row, 1, 1);
  tb->telnet_toggle = gtk_toggle_button_new_with_label("Start");
  g_signal_connect(tb->telnet_toggle, "toggled", G_CALLBACK(on_telnet_toggled),
                   tb);
  gtk_grid_attach(GTK_GRID(grid), tb->telnet_toggle, 2, row++, 1, 1);

  GtkWidget *db_lbl = gtk_label_new("Callsign DB:");
  gtk_label_set_xalign(GTK_LABEL(db_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), db_lbl, 0, row, 1, 1);
  tb->db_entry = gtk_entry_new();
  gtk_editable_set_text(GTK_EDITABLE(tb->db_entry), tb->state->db_path);
  gtk_widget_set_size_request(tb->db_entry, 120, -1);
  gtk_grid_attach(GTK_GRID(grid), tb->db_entry, 1, row, 1, 1);
  GtkWidget *reload_btn = gtk_button_new_with_label("Reload");
  g_signal_connect(reload_btn, "clicked", G_CALLBACK(on_db_reload_clicked), tb);
  gtk_grid_attach(GTK_GRID(grid), reload_btn, 2, row++, 1, 1);
  char db_buf[48];
  int cnt = calldb_count();
  snprintf(db_buf, sizeof(db_buf),
           cnt > 0 ? "Loaded: %d callsigns" : "No DB loaded", cnt);
  tb->db_status = gtk_label_new(db_buf);
  gtk_label_set_xalign(GTK_LABEL(tb->db_status), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), tb->db_status, 1, row++, 2, 1);

  GtkWidget *lua_lbl = gtk_label_new("Lua Script:");
  gtk_label_set_xalign(GTK_LABEL(lua_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), lua_lbl, 0, row, 1, 1);
  tb->lua_entry = gtk_entry_new();
  set_lua_entry_display(tb, tb->state->lua_path);
  gtk_widget_set_size_request(tb->lua_entry, 120, -1);
  gtk_grid_attach(GTK_GRID(grid), tb->lua_entry, 1, row, 1, 1);
  GtkWidget *lua_btns = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
  GtkWidget *lua_browse = gtk_button_new_with_label("Browse...");
  g_signal_connect(lua_browse, "clicked", G_CALLBACK(on_lua_browse_clicked),
                   tb);
  GtkWidget *lua_load = gtk_button_new_with_label("Load");
  g_signal_connect(lua_load, "clicked", G_CALLBACK(on_lua_reload_clicked), tb);
  gtk_box_append(GTK_BOX(lua_btns), lua_browse);
  gtk_box_append(GTK_BOX(lua_btns), lua_load);
  gtk_grid_attach(GTK_GRID(grid), lua_btns, 2, row++, 1, 1);
  tb->lua_status = gtk_label_new(tb->state->lua_path[0] ? "Active" : "None");
  gtk_label_set_xalign(GTK_LABEL(tb->lua_status), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), tb->lua_status, 1, row++, 2, 1);
  tb->hamdb_check =
      gtk_check_button_new_with_label("Verify non-SCP spots via HamDB");
  g_signal_connect(tb->hamdb_check, "toggled", G_CALLBACK(on_hamdb_toggled),
                   tb);
  gtk_grid_attach(GTK_GRID(grid), tb->hamdb_check, 0, row, 2, 1);
  GtkWidget *hamdb_clr = gtk_button_new_with_label("Clear Cache");
  g_signal_connect(hamdb_clr, "clicked", G_CALLBACK(on_hamdb_clear_clicked),
                   tb);
  gtk_grid_attach(GTK_GRID(grid), hamdb_clr, 2, row++, 1, 1);
  tb->hamdb_status = gtk_label_new("");
  gtk_label_set_xalign(GTK_LABEL(tb->hamdb_status), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), tb->hamdb_status, 1, row++, 2, 1);
  sync_settings_popover(tb);
  return menu_btn;
}
