#include "ui_toolbar.h"
#include "calldb.h"
#include "mon_out.h"
#include "morse.h"
#include "nn_wpm.h"
#include "telnet_spot.h"
#include "ui_export.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const char *k_band_names[] = {"160m", "80m", "40m", "30m", "20m",
                                     "17m",  "15m", "12m", "10m", NULL};
static const double k_band_khz[] = {1825.0,  3520.0,  7020.0,  10115.0, 14020.0,
                                    18080.0, 21020.0, 24900.0, 28020.0};
static const char *k_width_names[] = {"5k", "10k", "20k", "40k", "60k", "80k"};
static const double k_width_khz[] = {5.0, 10.0, 20.0, 40.0, 60.0, 80.0};

struct UiToolbar {
  DecoderState *state;
  AudioSession *session;
  GtkWidget *device_dropdown, *band_dropdown, *freq_spin, *gain_dropdown,
      *width_dropdown;
  GtkWidget *level_bar, *level_label, *sql_scale, *sql_value_label,
      *auto_toggle, *nn_toggle, *wpm_toggle;
  /* Settings popover widgets */
  GtkWidget *mon_check, *mon_hz_spin, *strict_check, *vfo_spin, *width_spin,
      *iq_off_spin, *telnet_port_spin, *telnet_toggle, *db_entry, *db_status;
  int updating, gains_synced;
};

static void apply_width_khz(DecoderState *state, double w_khz) {
  int bins = (int)llround((w_khz * 1000.0) / BIN_HZ) - MIN_BIN + 1;
  if (bins < 160)
    bins = 160;
  if (bins > NUM_BINS)
    bins = NUM_BINS;
  ma_mutex_lock(&state->state_mutex);
  state->active_bins = bins;
  ma_mutex_unlock(&state->state_mutex);
}

static void sync_gain_options(UiToolbar *tb) {
  if (!tb || !tb->gain_dropdown || !tb->session)
    return;
  int cnt = audio_session_get_gain_count(tb->session), sel = 0;
  GtkStringList *list = gtk_string_list_new(NULL);
  for (int i = 0; i < cnt; i++) {
    char buf[32];
    int is_sel = 0;
    gtk_string_list_append(list,
                           audio_session_get_gain_label(tb->session, i, buf,
                                                        sizeof(buf), &is_sel));
    if (is_sel)
      sel = i;
  }
  tb->updating = 1;
  gtk_drop_down_set_model(GTK_DROP_DOWN(tb->gain_dropdown), G_LIST_MODEL(list));
  g_object_unref(list);
  gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->gain_dropdown), (guint)sel);
  tb->updating = 0;
  if (cnt > 1)
    tb->gains_synced = 1;
}

static void sync_width_options(UiToolbar *tb, int rate_idx) {
  if (!tb || !tb->width_dropdown || !tb->state)
    return;
  guint max_opts = (rate_idx == 0) ? 4 : 6;
  ma_mutex_lock(&tb->state->state_mutex);
  int active_bins = tb->state->active_bins;
  ma_mutex_unlock(&tb->state->state_mutex);
  double cur_w = ((active_bins + MIN_BIN - 1) * BIN_HZ) / 1000.0;
  guint sel = 0;
  for (guint w = 0; w < max_opts; w++)
    if (cur_w >= k_width_khz[w] - 2.5)
      sel = w;
  GtkStringList *list = gtk_string_list_new(NULL);
  for (guint w = 0; w < max_opts; w++)
    gtk_string_list_append(list, k_width_names[w]);
  tb->updating = 1;
  gtk_drop_down_set_model(GTK_DROP_DOWN(tb->width_dropdown),
                          G_LIST_MODEL(list));
  g_object_unref(list);
  gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->width_dropdown), sel);
  tb->updating = 0;
  apply_width_khz(tb->state, k_width_khz[sel]);
}

static void on_export_clicked(GtkButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (tb && tb->state) {
    GtkRoot *r = gtk_widget_get_root(GTK_WIDGET(btn));
    ui_export_prompt(GTK_IS_WINDOW(r) ? GTK_WINDOW(r) : NULL, tb->state);
  }
}

static void on_device_changed(GObject *obj, GParamSpec *pspec,
                              gpointer user_data) {
  (void)pspec;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->session || !tb->state ||
      tb->state->is_wav_mode)
    return;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (sel != GTK_INVALID_LIST_POSITION) {
    audio_session_start(tb->session, (int)sel);
    if (tb->state->rtlsdr_mode) {
      sync_width_options(tb, (int)sel);
      sync_gain_options(tb);
    }
  }
}

static void on_band_changed(GObject *obj, GParamSpec *pspec,
                            gpointer user_data) {
  (void)pspec;
  UiToolbar *tb = (UiToolbar *)user_data;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (tb && !tb->updating && tb->freq_spin && sel < G_N_ELEMENTS(k_band_khz))
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->freq_spin), k_band_khz[sel]);
}

static void on_freq_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (tb && !tb->updating && tb->session)
    audio_session_set_freq_khz(tb->session, gtk_spin_button_get_value(spin));
}

static void on_gain_changed(GObject *obj, GParamSpec *pspec,
                            gpointer user_data) {
  (void)pspec;
  UiToolbar *tb = (UiToolbar *)user_data;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (tb && !tb->updating && tb->session && sel != GTK_INVALID_LIST_POSITION)
    audio_session_set_gain_index(tb->session, (int)sel);
}

static void on_width_changed(GObject *obj, GParamSpec *pspec,
                             gpointer user_data) {
  (void)pspec;
  UiToolbar *tb = (UiToolbar *)user_data;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (tb && !tb->updating && tb->state && sel < G_N_ELEMENTS(k_width_khz))
    apply_width_khz(tb->state, k_width_khz[sel]);
}

static void on_squelch_changed(GtkRange *range, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (tb && !tb->updating && tb->state) {
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->squelch_snr = gtk_range_get_value(range);
    ma_mutex_unlock(&tb->state->state_mutex);
  }
}

static void on_auto_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (tb && !tb->updating && tb->state) {
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->auto_squelch = gtk_toggle_button_get_active(btn) ? 1 : 0;
    ma_mutex_unlock(&tb->state->state_mutex);
  }
}

static void on_nn_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int on = gtk_toggle_button_get_active(btn) ? 1 : 0;
  gtk_button_set_label(GTK_BUTTON(btn), on ? "vit+nn" : "vit");
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->use_nn_decoder = on;
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (!tb->state->stations[i].active)
      continue;
    if (on)
      nn_morse_init(&tb->state->stations[i].nn);
    else
      tb->state->stations[i].nn.enabled = 0;
  }
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_wpm_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int on = gtk_toggle_button_get_active(btn) ? 1 : 0;
  gtk_button_set_label(GTK_BUTTON(btn), on ? "wpm+nn" : "wpm");
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->use_nn_wpm = on;
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_clear_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  for (int i = 0; i < MAX_STATIONS; i++)
    if (tb->state->stations[i].active) {
      flush_station_log(tb->state, &tb->state->stations[i]);
      tb->state->stations[i].text_len = 0;
      tb->state->stations[i].rolling_text[0] = '\0';
    }
  ma_mutex_unlock(&tb->state->state_mutex);
}

/* --- Settings Popover Callbacks --- */

static void on_mon_toggled(GtkCheckButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int on = gtk_check_button_get_active(btn) ? 1 : 0;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->monitor_audio = on;
  ma_mutex_unlock(&tb->state->state_mutex);
  if (on)
    mon_out_start(tb->state);
  else
    mon_out_stop();
}

static void on_mon_hz_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->monitor_hz = gtk_spin_button_get_value(spin);
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_strict_toggled(GtkCheckButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int on = gtk_check_button_get_active(btn) ? 1 : 0;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->strict_db = on;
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
}

static void on_width_spin_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  apply_width_khz(tb->state, gtk_spin_button_get_value(spin));
}

static void on_iq_offset_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->iq_offset_khz = gtk_spin_button_get_value(spin);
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
      tb->state->telnet_port = port;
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
    tb->state->telnet_port = 0;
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
  ma_mutex_unlock(&tb->state->state_mutex);
  char sbuf[48];
  if (n > 0)
    snprintf(sbuf, sizeof(sbuf), "%d calls", n);
  else
    snprintf(sbuf, sizeof(sbuf), "Not found");
  gtk_label_set_text(GTK_LABEL(tb->db_status), sbuf);
}
static void sync_settings_popover(UiToolbar *tb) {
  if (!tb || !tb->state)
    return;
  DecoderState *st = tb->state;
  tb->updating = 1;
  ma_mutex_lock(&st->state_mutex);
  int mon = st->monitor_audio;
  double mon_hz = st->monitor_hz;
  int strict = st->strict_db;
  double dial = st->dial_khz;
  int bins = st->active_bins;
  double iq_off = st->iq_offset_khz;
  int tport = st->telnet_port;
  ma_mutex_unlock(&st->state_mutex);
  gtk_check_button_set_active(GTK_CHECK_BUTTON(tb->mon_check), mon != 0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->mon_hz_spin), mon_hz);
  gtk_check_button_set_active(GTK_CHECK_BUTTON(tb->strict_check), strict != 0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->vfo_spin), dial);
  if (bins > 0) {
    double w_khz = ((bins + MIN_BIN - 1) * BIN_HZ) / 1000.0;
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->width_spin), w_khz);
  }
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->iq_off_spin), iq_off);
  gtk_widget_set_sensitive(tb->iq_off_spin, st->iq_mode != 0);
  if (tport > 0)
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->telnet_port_spin), tport);
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->telnet_toggle), tport > 0);
  gtk_button_set_label(GTK_BUTTON(tb->telnet_toggle),
                       (tport > 0) ? "Running" : "Start");
  gtk_widget_set_sensitive(tb->telnet_port_spin, tport <= 0);
  tb->updating = 0;
}
static void on_settings_popover_shown(GtkWidget *popover, gpointer user_data) {
  (void)popover;
  sync_settings_popover((UiToolbar *)user_data);
}
static GtkWidget *build_settings_button(UiToolbar *tb) {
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
  /* Row 0: Monitor Audio + Pitch/IF Hz */
  tb->mon_check = gtk_check_button_new_with_label("Monitor Audio");
  g_signal_connect(tb->mon_check, "toggled", G_CALLBACK(on_mon_toggled), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->mon_check, 0, row, 1, 1);
  tb->mon_hz_spin = gtk_spin_button_new_with_range(150.0, 85000.0, 50.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->mon_hz_spin), 0);
  gtk_widget_set_tooltip_text(tb->mon_hz_spin, "Monitor tune frequency (Hz)");
  g_signal_connect(tb->mon_hz_spin, "value-changed",
                   G_CALLBACK(on_mon_hz_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->mon_hz_spin, 1, row++, 2, 1);
  /* Row 1: Strict MASTER.SCP Only */
  tb->strict_check = gtk_check_button_new_with_label("Strict MASTER.SCP Only");
  g_signal_connect(tb->strict_check, "toggled", G_CALLBACK(on_strict_toggled),
                   tb);
  gtk_grid_attach(GTK_GRID(grid), tb->strict_check, 0, row++, 3, 1);
  /* Row 2: VFO Frequency (kHz) */
  GtkWidget *vfo_lbl = gtk_label_new("VFO Freq (kHz):");
  gtk_label_set_xalign(GTK_LABEL(vfo_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), vfo_lbl, 0, row, 1, 1);
  tb->vfo_spin = gtk_spin_button_new_with_range(0.0, 1700000.0, 1.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->vfo_spin), 2);
  g_signal_connect(tb->vfo_spin, "value-changed",
                   G_CALLBACK(on_vfo_spin_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->vfo_spin, 1, row++, 2, 1);
  /* Row 3: Passband Width (kHz) */
  GtkWidget *w_lbl = gtk_label_new("Passband Width (kHz):");
  gtk_label_set_xalign(GTK_LABEL(w_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), w_lbl, 0, row, 1, 1);
  tb->width_spin = gtk_spin_button_new_with_range(2.0, 85.0, 1.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->width_spin), 1);
  g_signal_connect(tb->width_spin, "value-changed",
                   G_CALLBACK(on_width_spin_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->width_spin, 1, row++, 2, 1);
  /* Row 4: I/Q Offset (kHz) */
  GtkWidget *iq_lbl = gtk_label_new("I/Q Offset (kHz):");
  gtk_label_set_xalign(GTK_LABEL(iq_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), iq_lbl, 0, row, 1, 1);
  tb->iq_off_spin = gtk_spin_button_new_with_range(-85.0, 85.0, 0.5);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->iq_off_spin), 1);
  g_signal_connect(tb->iq_off_spin, "value-changed",
                   G_CALLBACK(on_iq_offset_changed), tb);
  gtk_grid_attach(GTK_GRID(grid), tb->iq_off_spin, 1, row++, 2, 1);
  /* Row 5: Telnet DX Cluster Port + Start/Stop */
  GtkWidget *tel_lbl = gtk_label_new("Telnet Port:");
  gtk_label_set_xalign(GTK_LABEL(tel_lbl), 0.0f);
  gtk_grid_attach(GTK_GRID(grid), tel_lbl, 0, row, 1, 1);
  tb->telnet_port_spin = gtk_spin_button_new_with_range(1024.0, 65535.0, 1.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->telnet_port_spin), 0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->telnet_port_spin), 7300.0);
  gtk_grid_attach(GTK_GRID(grid), tb->telnet_port_spin, 1, row, 1, 1);
  tb->telnet_toggle = gtk_toggle_button_new_with_label("Start");
  g_signal_connect(tb->telnet_toggle, "toggled", G_CALLBACK(on_telnet_toggled),
                   tb);
  gtk_grid_attach(GTK_GRID(grid), tb->telnet_toggle, 2, row++, 1, 1);
  /* Row 6: Callsign DB Path + Reload */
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
  sync_settings_popover(tb);
  return menu_btn;
}
UiToolbar *ui_toolbar_create(GtkWidget *parent, DecoderState *state,
                             AudioSession *session, int *out_default_dev) {
  UiToolbar *tb = g_new0(UiToolbar, 1);
  tb->state = state;
  tb->session = session;
  GtkWidget *bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 5);
  gtk_widget_add_css_class(bar, "toolbar");
  g_object_set_data_full(G_OBJECT(bar), "tb-data", tb, g_free);
  gtk_box_append(GTK_BOX(parent), bar);
  GtkStringList *dev_list = gtk_string_list_new(NULL);
  int default_dev = 0;
  if (state->is_wav_mode)
    gtk_string_list_append(dev_list, state->source_name);
  else {
    int count = audio_session_get_device_count(session);
    for (int i = 0; i < count; i++) {
      int d = 0;
      const char *n = audio_session_get_device_name(session, i, &d);
      char it[160];
      snprintf(it, sizeof(it), "%s%s", n ? n : "Unknown",
               d ? " (Default)" : "");
      gtk_string_list_append(dev_list, it);
      if (d)
        default_dev = i;
    }
    if (count == 0)
      gtk_string_list_append(dev_list, "No Capture Devices");
  }
  if (out_default_dev)
    *out_default_dev = default_dev;
  tb->device_dropdown = gtk_drop_down_new(G_LIST_MODEL(dev_list), NULL);
  gtk_widget_set_size_request(tb->device_dropdown, 175, -1);
  tb->updating = 1;
  gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->device_dropdown),
                             (guint)default_dev);
  tb->updating = 0;
  if (state->is_wav_mode)
    gtk_widget_set_sensitive(tb->device_dropdown, FALSE);
  g_signal_connect(tb->device_dropdown, "notify::selected",
                   G_CALLBACK(on_device_changed), tb);
  gtk_box_append(GTK_BOX(bar), tb->device_dropdown);
  if (state->rtlsdr_mode) {
    double init_khz = (state->dial_khz > 0.0)
                          ? (state->dial_khz - state->iq_offset_khz + 1.5)
                          : 7020.0;
    guint init_band = 2;
    for (guint b = 0; b < G_N_ELEMENTS(k_band_khz); b++)
      if (init_khz >= k_band_khz[b] - 200.0 &&
          init_khz <= k_band_khz[b] + 500.0)
        init_band = b;
    tb->band_dropdown = gtk_drop_down_new_from_strings(k_band_names);
    tb->updating = 1;
    gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->band_dropdown), init_band);
    tb->updating = 0;
    g_signal_connect(tb->band_dropdown, "notify::selected",
                     G_CALLBACK(on_band_changed), tb);
    gtk_box_append(GTK_BOX(bar), tb->band_dropdown);
    tb->freq_spin = gtk_spin_button_new_with_range(100.0, 1700000.0, 1.0);
    gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->freq_spin), 1);
    gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->freq_spin), init_khz);
    g_signal_connect(tb->freq_spin, "value-changed",
                     G_CALLBACK(on_freq_changed), tb);
    gtk_box_append(GTK_BOX(bar), tb->freq_spin);
    tb->gain_dropdown = gtk_drop_down_new(NULL, NULL);
    sync_gain_options(tb);
    g_signal_connect(tb->gain_dropdown, "notify::selected",
                     G_CALLBACK(on_gain_changed), tb);
    gtk_box_append(GTK_BOX(bar), tb->gain_dropdown);
    tb->width_dropdown = gtk_drop_down_new(NULL, NULL);
    sync_width_options(tb, default_dev);
    g_signal_connect(tb->width_dropdown, "notify::selected",
                     G_CALLBACK(on_width_changed), tb);
    gtk_box_append(GTK_BOX(bar), tb->width_dropdown);
  }
  tb->level_bar = gtk_level_bar_new_for_interval(0.0, 1.0);
  gtk_widget_set_size_request(tb->level_bar, 80, 14);
  gtk_widget_set_valign(tb->level_bar, GTK_ALIGN_CENTER);
  gtk_box_append(GTK_BOX(bar), tb->level_bar);
  tb->level_label = gtk_label_new("-60 dBFS");
  gtk_widget_set_size_request(tb->level_label, 78, -1);
  gtk_box_append(GTK_BOX(bar), tb->level_label);
  tb->sql_scale =
      gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 2.0, 15.0, 0.2);
  gtk_widget_set_size_request(tb->sql_scale, 95, -1);
  tb->updating = 1;
  gtk_range_set_value(GTK_RANGE(tb->sql_scale), state->squelch_snr);
  tb->updating = 0;
  g_signal_connect(tb->sql_scale, "value-changed",
                   G_CALLBACK(on_squelch_changed), tb);
  gtk_box_append(GTK_BOX(bar), tb->sql_scale);
  tb->sql_value_label = gtk_label_new("3.8 (AUTO)");
  gtk_widget_set_size_request(tb->sql_value_label, 82, -1);
  gtk_box_append(GTK_BOX(bar), tb->sql_value_label);
  tb->auto_toggle = gtk_toggle_button_new_with_label("Auto SQL");
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->auto_toggle),
                               state->auto_squelch != 0);
  tb->updating = 0;
  g_signal_connect(tb->auto_toggle, "toggled", G_CALLBACK(on_auto_toggled), tb);
  gtk_box_append(GTK_BOX(bar), tb->auto_toggle);
  int has_nn = nn_morse_weights_loaded(),
      nn_on = (has_nn && state->use_nn_decoder != 0);
  tb->nn_toggle = gtk_toggle_button_new_with_label(nn_on ? "vit+nn" : "vit");
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->nn_toggle), nn_on);
  tb->updating = 0;
  gtk_widget_set_sensitive(tb->nn_toggle, has_nn != 0);
  g_signal_connect(tb->nn_toggle, "toggled", G_CALLBACK(on_nn_toggled), tb);
  gtk_box_append(GTK_BOX(bar), tb->nn_toggle);
  int has_wpm = nn_wpm_weights_loaded(),
      wpm_on = (has_wpm && state->use_nn_wpm != 0);
  tb->wpm_toggle = gtk_toggle_button_new_with_label(wpm_on ? "wpm+nn" : "wpm");
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->wpm_toggle), wpm_on);
  tb->updating = 0;
  gtk_widget_set_sensitive(tb->wpm_toggle, has_wpm != 0);
  g_signal_connect(tb->wpm_toggle, "toggled", G_CALLBACK(on_wpm_toggled), tb);
  gtk_box_append(GTK_BOX(bar), tb->wpm_toggle);
  GtkWidget *clear_btn = gtk_button_new_with_label("Clear");
  g_signal_connect(clear_btn, "clicked", G_CALLBACK(on_clear_clicked), tb);
  gtk_box_append(GTK_BOX(bar), clear_btn);
  GtkWidget *export_btn = gtk_button_new_with_label("Export Info");
  g_signal_connect(export_btn, "clicked", G_CALLBACK(on_export_clicked), tb);
  gtk_box_append(GTK_BOX(bar), export_btn);
  gtk_box_append(GTK_BOX(bar), build_settings_button(tb));
  return tb;
}
void ui_toolbar_update(UiToolbar *tb) {
  if (!tb || !tb->state)
    return;
  if (tb->state->rtlsdr_mode && !tb->gains_synced &&
      audio_session_get_gain_count(tb->session) > 1)
    sync_gain_options(tb);
  DecoderState *state = tb->state;
  double disp_sql = state->squelch_snr +
                    (state->auto_squelch ? state->dyn_squelch_offset : 0.0);
  if (disp_sql > 15.0)
    disp_sql = 15.0;
  char sql_buf[32];
  snprintf(sql_buf, sizeof(sql_buf), "%.1f (%s)", disp_sql,
           state->auto_squelch ? "AUTO" : "MAN");
  gtk_label_set_text(GTK_LABEL(tb->sql_value_label), sql_buf);
  double lvl_db = state->peak_dbfs;
  if (lvl_db < -60.0)
    lvl_db = -60.0;
  if (lvl_db > 0.0)
    lvl_db = 0.0;
  gtk_level_bar_set_value(GTK_LEVEL_BAR(tb->level_bar), (lvl_db + 60.0) / 60.0);
  char db_buf[64];
  if (state->clip_hold_frames > 0 || lvl_db >= -1.0)
    snprintf(db_buf, sizeof(db_buf), "CLIP (%.0f dB)", lvl_db);
  else if (lvl_db < -48.0)
    snprintf(db_buf, sizeof(db_buf), "LOW (%.0f dB)", lvl_db);
  else
    snprintf(db_buf, sizeof(db_buf), "%.0f dBFS", lvl_db);
  gtk_label_set_text(GTK_LABEL(tb->level_label), db_buf);
}
