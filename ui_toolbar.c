#include "ui_toolbar.h"
#include "calldb.h"
#include "lua_post.h"
#include "mon_out.h"
#include "morse.h"
#include "nn_wpm.h"
#include "online_verify.h"
#include "telnet_spot.h"
#include "ui_export.h"
#include "ui_kiwisdr.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static const char *k_band_names[] = {"160m", "80m", "40m", "30m", "20m",
                                     "17m",  "15m", "12m", "10m", NULL};
static const double k_band_khz[] = {1825.0,  3520.0,  7020.0,  10115.0, 14020.0,
                                    18080.0, 21020.0, 24900.0, 28020.0};
static const char *k_width_names[] = {"5k", "10k", "20k", "40k", "60k", "80k"};
static const double k_width_khz[] = {5.0, 10.0, 20.0, 40.0, 60.0, 80.0};
static const char *k_direct_names[] = {"Off (Quadrature)", "Direct I",
                                       "Direct Q", NULL};
static const char *k_mon_bw_names[] = {"100 Hz", "150 Hz", "250 Hz", "400 Hz",
                                       "500 Hz", "700 Hz", NULL};
static const double k_mon_bw_hz[] = {100.0, 150.0, 250.0, 400.0, 500.0, 700.0};

struct UiToolbar {
  DecoderState *state;
  AudioSession *session;
  GtkWidget *source_btn, *device_dropdown, *band_dropdown, *freq_spin,
      *gain_dropdown, *width_dropdown;
  GtkWidget *level_bar, *level_label, *sql_scale, *sql_value_label,
      *auto_toggle, *nb_toggle, *nn_toggle, *wpm_toggle;
  /* Source popover widgets */
  GtkWidget *source_popover, *wav_path_entry, *wav_iq_check, *rtl_idx_spin,
      *rtl_direct_dd, *rtl_ppm_spin, *rtltcp_entry, *kiwi_host_entry,
      *kiwi_pwd_entry;
  /* Settings popover widgets */
  GtkWidget *mon_check, *mon_hz_spin, *mon_bw_dd, *strict_check, *vfo_spin,
      *width_spin, *iq_off_spin, *telnet_port_spin, *telnet_toggle, *db_entry,
      *db_status, *lua_entry, *lua_status, *hamdb_check, *hamdb_status;
  int updating, gains_synced;
  GtkWidget *call_entry;
};

static void on_device_changed(GObject *obj, GParamSpec *pspec,
                              gpointer user_data);
static void on_gain_changed(GObject *obj, GParamSpec *pspec,
                            gpointer user_data);
static void on_width_changed(GObject *obj, GParamSpec *pspec,
                             gpointer user_data);

static void save_call_config_ui(const char *call, int telnet_port);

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

static void set_status_banner(DecoderState *state, const char *msg) {
  if (!state || !msg)
    return;
  ma_mutex_lock(&state->state_mutex);
  snprintf(state->last_spot_banner, sizeof(state->last_spot_banner), "%s", msg);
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
  g_signal_handlers_block_by_func(tb->gain_dropdown,
                                  G_CALLBACK(on_gain_changed), tb);
  gtk_drop_down_set_model(GTK_DROP_DOWN(tb->gain_dropdown), G_LIST_MODEL(list));
  g_object_unref(list);
  gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->gain_dropdown), (guint)sel);
  g_signal_handlers_unblock_by_func(tb->gain_dropdown,
                                    G_CALLBACK(on_gain_changed), tb);
  if (cnt > 1)
    tb->gains_synced = 1;
}
static void sync_width_options(UiToolbar *tb, int rate_idx) {
  if (!tb || !tb->width_dropdown || !tb->state)
    return;
  guint max_opts = (tb->state->kiwisdr_mode) ? 2 : ((rate_idx == 0) ? 4 : 6);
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
  g_signal_handlers_block_by_func(tb->width_dropdown,
                                  G_CALLBACK(on_width_changed), tb);
  gtk_drop_down_set_model(GTK_DROP_DOWN(tb->width_dropdown),
                          G_LIST_MODEL(list));
  g_object_unref(list);
  gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->width_dropdown), sel);
  g_signal_handlers_unblock_by_func(tb->width_dropdown,
                                    G_CALLBACK(on_width_changed), tb);
  apply_width_khz(tb->state, k_width_khz[sel]);
}

static void refresh_source_bar(UiToolbar *tb, int default_dev) {
  if (!tb || !tb->state || !tb->session)
    return;
  DecoderState *state = tb->state;
  const char *src_tag = "Audio";
  if (state->kiwisdr_mode)
    src_tag = "KiwiSDR";
  else if (state->rtltcp_mode)
    src_tag = "rtl_tcp";
  else if (state->rtlsdr_mode)
    src_tag = "RTL-SDR";
  else if (state->is_wav_mode)
    src_tag = state->iq_mode ? "I/Q WAV" : "WAV";
  if (tb->source_btn)
    gtk_menu_button_set_label(GTK_MENU_BUTTON(tb->source_btn), src_tag);
  GtkStringList *dev_list = gtk_string_list_new(NULL);
  int sel_dev = (default_dev >= 0) ? default_dev : 0;
  if (state->is_wav_mode) {
    gtk_string_list_append(dev_list, state->source_name);
    sel_dev = 0;
  } else {
    int count = audio_session_get_device_count(tb->session);
    for (int i = 0; i < count; i++) {
      int d = 0;
      const char *n = audio_session_get_device_name(tb->session, i, &d);
      char it[160];
      snprintf(it, sizeof(it), "%s%s", n ? n : "Unknown",
               d ? " (Default)" : "");
      gtk_string_list_append(dev_list, it);
      if (default_dev < 0 && d)
        sel_dev = i;
    }
    if (count == 0)
      gtk_string_list_append(dev_list, "No Capture Devices");
  }

  g_signal_handlers_block_by_func(tb->device_dropdown,
                                  G_CALLBACK(on_device_changed), tb);
  gtk_drop_down_set_model(GTK_DROP_DOWN(tb->device_dropdown),
                          G_LIST_MODEL(dev_list));
  g_object_unref(dev_list);
  gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->device_dropdown),
                             (guint)sel_dev);
  gtk_widget_set_sensitive(tb->device_dropdown,
                           !state->is_wav_mode && !state->kiwisdr_mode);
  g_signal_handlers_unblock_by_func(tb->device_dropdown,
                                    G_CALLBACK(on_device_changed), tb);

  int sdr = state->rtlsdr_mode != 0;
  gtk_widget_set_visible(tb->band_dropdown, sdr);
  gtk_widget_set_visible(tb->freq_spin, sdr);
  gtk_widget_set_visible(tb->gain_dropdown, sdr);
  gtk_widget_set_visible(tb->width_dropdown, sdr);

  if (sdr) {
    tb->gains_synced = 0;
    sync_gain_options(tb);
    sync_width_options(tb, sel_dev);
  }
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
      tb->state->is_wav_mode || tb->state->kiwisdr_mode)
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

static void on_nb_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (tb && !tb->updating && tb->state) {
    int on = gtk_toggle_button_get_active(btn) ? 1 : 0;
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->noise_blanker = on;
    if (!on) {
      tb->state->consecutive_blanked = 0;
      tb->state->qrn_hold_frames = 0;
    }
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

/* --- Source Switcher Popover Callbacks --- */
static void on_src_soundcard_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || !tb->session)
    return;
  audio_session_stop(tb->session);
  DecoderState *st = tb->state;
  st->rtlsdr_mode = 0;
  st->rtltcp_mode = 0;
  st->kiwisdr_mode = 0;
  st->iq_mode = 0;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = 0.0;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  apply_width_khz(st, 5.0);
  if (!audio_session_switch_source(tb->session, NULL, -1))
    set_status_banner(st, "Failed to open audio capture device.");
  else
    set_status_banner(st, "Listening on Soundcard (5 kHz)...");
  refresh_source_bar(tb, -1);
  gtk_popover_popdown(GTK_POPOVER(tb->source_popover));
}

static void on_src_wav_open_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || !tb->session || !tb->wav_path_entry)
    return;
  const char *path = gtk_editable_get_text(GTK_EDITABLE(tb->wav_path_entry));
  if (!path || path[0] == '\0')
    return;
  audio_session_stop(tb->session);
  DecoderState *st = tb->state;
  int iq =
      gtk_check_button_get_active(GTK_CHECK_BUTTON(tb->wav_iq_check)) ? 1 : 0;
  st->rtlsdr_mode = 0;
  st->rtltcp_mode = 0;
  st->kiwisdr_mode = 0;
  st->iq_mode = iq;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = 0.0;
  st->spot_count = 0;
  if (iq) {
    st->active_bins = 0;
    st->monitor_audio = 1;
  }
  ma_mutex_unlock(&st->state_mutex);
  if (!iq)
    apply_width_khz(st, 5.0);
  if (!audio_session_switch_source(tb->session, path, -1))
    set_status_banner(st, "Failed to open WAV file.");
  else
    set_status_banner(st, "Playing WAV file...");
  refresh_source_bar(tb, 0);
  gtk_popover_popdown(GTK_POPOVER(tb->source_popover));
}

static void on_wav_file_selected(GObject *src, GAsyncResult *res,
                                 gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  GFile *file = gtk_file_dialog_open_finish(GTK_FILE_DIALOG(src), res, NULL);
  if (file) {
    char *path = g_file_get_path(file);
    if (path && tb && tb->wav_path_entry) {
      gtk_editable_set_text(GTK_EDITABLE(tb->wav_path_entry), path);
      if (strstr(path, "Winrad") || strstr(path, "iq") || strstr(path, "IQ"))
        gtk_check_button_set_active(GTK_CHECK_BUTTON(tb->wav_iq_check), TRUE);
      on_src_wav_open_clicked(NULL, tb);
    }
    g_free(path);
    g_object_unref(file);
  }
}
static void on_wav_browse_clicked(GtkButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  GtkFileDialog *dlg = gtk_file_dialog_new();
  gtk_file_dialog_set_title(dlg, "Select CW / I/Q WAV File");
  GtkFileFilter *flt = gtk_file_filter_new();
  gtk_file_filter_set_name(flt, "WAV Audio (*.wav)");
  gtk_file_filter_add_pattern(flt, "*.wav");
  gtk_file_filter_add_pattern(flt, "*.WAV");
  GListStore *filters = g_list_store_new(GTK_TYPE_FILE_FILTER);
  g_list_store_append(filters, flt);
  gtk_file_dialog_set_filters(dlg, G_LIST_MODEL(filters));
  g_object_unref(flt);
  g_object_unref(filters);
  GtkRoot *r = gtk_widget_get_root(GTK_WIDGET(btn));
  gtk_file_dialog_open(dlg, GTK_IS_WINDOW(r) ? GTK_WINDOW(r) : NULL, NULL,
                       on_wav_file_selected, tb);
  g_object_unref(dlg);
}

static void on_src_rtlsdr_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || !tb->session)
    return;
  audio_session_stop(tb->session);
  DecoderState *st = tb->state;
  st->rtlsdr_mode = 1;
  st->rtltcp_mode = 0;
  st->kiwisdr_mode = 0;
  st->iq_mode = 1;
  st->rtlsdr_dev_index =
      gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(tb->rtl_idx_spin));
  guint dir_sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(tb->rtl_direct_dd));
  st->rtlsdr_direct = (dir_sel != GTK_INVALID_LIST_POSITION) ? (int)dir_sel : 0;
  st->rtlsdr_ppm =
      gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(tb->rtl_ppm_spin));
  double tune_khz =
      tb->freq_spin ? gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin))
                    : 7020.0;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = tune_khz + st->iq_offset_khz - 1.5;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  apply_width_khz(st, 80.0);
  if (!audio_session_switch_source(tb->session, NULL, 1))
    set_status_banner(st, "Failed to open RTL-SDR (check USB/librtlsdr).");
  else
    set_status_banner(st, "Connected to RTL-SDR...");
  refresh_source_bar(tb, 1);
  gtk_popover_popdown(GTK_POPOVER(tb->source_popover));
}

static void on_src_rtltcp_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || !tb->session || !tb->rtltcp_entry)
    return;
  const char *host = gtk_editable_get_text(GTK_EDITABLE(tb->rtltcp_entry));
  if (!host || host[0] == '\0')
    return;
  audio_session_stop(tb->session);
  DecoderState *st = tb->state;
  st->rtlsdr_mode = 1;
  st->rtltcp_mode = 1;
  st->kiwisdr_mode = 0;
  st->iq_mode = 1;
  snprintf(st->rtltcp_host, sizeof(st->rtltcp_host), "%s", host);
  double tune_khz =
      tb->freq_spin ? gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin))
                    : 7020.0;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = tune_khz + st->iq_offset_khz - 1.5;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  apply_width_khz(st, 80.0);
  if (!audio_session_switch_source(tb->session, NULL, 1))
    set_status_banner(st, "Failed to connect to rtl_tcp server.");
  else
    set_status_banner(st, "Connected to rtl_tcp...");
  refresh_source_bar(tb, 1);
  gtk_popover_popdown(GTK_POPOVER(tb->source_popover));
}

static void on_src_kiwisdr_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || !tb->session || !tb->kiwi_host_entry)
    return;
  const char *host = gtk_editable_get_text(GTK_EDITABLE(tb->kiwi_host_entry));
  if (!host || host[0] == '\0')
    return;
  const char *pwd =
      tb->kiwi_pwd_entry
          ? gtk_editable_get_text(GTK_EDITABLE(tb->kiwi_pwd_entry))
          : "";
  audio_session_stop(tb->session);
  DecoderState *st = tb->state;
  st->rtlsdr_mode = 1;
  st->rtltcp_mode = 0;
  st->kiwisdr_mode = 1;
  st->iq_mode = 1;
  st->monitor_audio = 1;
  snprintf(st->kiwisdr_host, sizeof(st->kiwisdr_host), "%s", host);
  snprintf(st->kiwisdr_pwd, sizeof(st->kiwisdr_pwd), "%s", pwd ? pwd : "");
  double tune_khz =
      tb->freq_spin ? gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin))
                    : 7020.0;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = tune_khz + st->iq_offset_khz - 1.5;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  apply_width_khz(st, 10.0);
  if (!audio_session_switch_source(tb->session, NULL, 0))
    set_status_banner(st, "Failed to start KiwiSDR session.");
  else
    set_status_banner(st, "Connecting to KiwiSDR...");
  refresh_source_bar(tb, 0);
  gtk_popover_popdown(GTK_POPOVER(tb->source_popover));
}
static void on_kiwisdr_picked(const char *host, int port, void *user_data) {
  (void)host;
  (void)port;
  on_src_kiwisdr_clicked(NULL, user_data);
}

static GtkWidget *build_source_button(UiToolbar *tb) {
  GtkWidget *btn = gtk_menu_button_new();
  tb->source_btn = btn;
  tb->source_popover = gtk_popover_new();
  gtk_menu_button_set_popover(GTK_MENU_BUTTON(btn), tb->source_popover);
  GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  gtk_widget_set_margin_start(box, 10);
  gtk_widget_set_margin_end(box, 10);
  gtk_widget_set_margin_top(box, 10);
  gtk_widget_set_margin_bottom(box, 10);
  gtk_popover_set_child(GTK_POPOVER(tb->source_popover), box);
  GtkWidget *stack = gtk_stack_new();
  gtk_stack_set_transition_type(GTK_STACK(stack),
                                GTK_STACK_TRANSITION_TYPE_SLIDE_LEFT_RIGHT);
  GtkWidget *switcher = gtk_stack_switcher_new();
  gtk_stack_switcher_set_stack(GTK_STACK_SWITCHER(switcher), GTK_STACK(stack));
  gtk_box_append(GTK_BOX(box), switcher);
  gtk_box_append(GTK_BOX(box), stack);
  /* Page 1: Soundcard */
  GtkWidget *p_snd = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  GtkWidget *snd_lbl = gtk_label_new("Capture CW audio from system soundcard:");
  gtk_label_set_xalign(GTK_LABEL(snd_lbl), 0.0f);
  gtk_box_append(GTK_BOX(p_snd), snd_lbl);
  GtkWidget *snd_btn = gtk_button_new_with_label("Switch to Soundcard");
  g_signal_connect(snd_btn, "clicked", G_CALLBACK(on_src_soundcard_clicked),
                   tb);
  gtk_box_append(GTK_BOX(p_snd), snd_btn);
  gtk_stack_add_titled(GTK_STACK(stack), p_snd, "snd", "Audio");
  /* Page 2: WAV File */
  GtkWidget *p_wav = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  GtkWidget *wav_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
  tb->wav_path_entry = gtk_entry_new();
  gtk_entry_set_placeholder_text(GTK_ENTRY(tb->wav_path_entry),
                                 "path/to/recording.wav");
  gtk_widget_set_hexpand(tb->wav_path_entry, TRUE);
  gtk_box_append(GTK_BOX(wav_row), tb->wav_path_entry);
  GtkWidget *browse_btn = gtk_button_new_with_label("Browse...");
  g_signal_connect(browse_btn, "clicked", G_CALLBACK(on_wav_browse_clicked),
                   tb);
  gtk_box_append(GTK_BOX(wav_row), browse_btn);
  gtk_box_append(GTK_BOX(p_wav), wav_row);
  tb->wav_iq_check =
      gtk_check_button_new_with_label("Stereo Complex I/Q WAV (--iq)");
  gtk_check_button_set_active(GTK_CHECK_BUTTON(tb->wav_iq_check),
                              tb->state->iq_mode != 0);
  gtk_box_append(GTK_BOX(p_wav), tb->wav_iq_check);
  GtkWidget *open_wav_btn = gtk_button_new_with_label("Play WAV");
  g_signal_connect(open_wav_btn, "clicked", G_CALLBACK(on_src_wav_open_clicked),
                   tb);
  gtk_box_append(GTK_BOX(p_wav), open_wav_btn);
  gtk_stack_add_titled(GTK_STACK(stack), p_wav, "wav", "WAV");
  /* Page 3: RTL-SDR USB */
  GtkWidget *p_rtl = gtk_grid_new();
  gtk_grid_set_row_spacing(GTK_GRID(p_rtl), 6);
  gtk_grid_set_column_spacing(GTK_GRID(p_rtl), 8);
  gtk_grid_attach(GTK_GRID(p_rtl), gtk_label_new("Device Index:"), 0, 0, 1, 1);
  tb->rtl_idx_spin = gtk_spin_button_new_with_range(0.0, 15.0, 1.0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->rtl_idx_spin),
                            tb->state->rtlsdr_dev_index);
  gtk_grid_attach(GTK_GRID(p_rtl), tb->rtl_idx_spin, 1, 0, 1, 1);
  gtk_grid_attach(GTK_GRID(p_rtl), gtk_label_new("Sampling:"), 0, 1, 1, 1);
  tb->rtl_direct_dd = gtk_drop_down_new_from_strings(k_direct_names);
  gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->rtl_direct_dd),
                             (guint)tb->state->rtlsdr_direct);
  gtk_grid_attach(GTK_GRID(p_rtl), tb->rtl_direct_dd, 1, 1, 1, 1);
  gtk_grid_attach(GTK_GRID(p_rtl), gtk_label_new("Crystal PPM:"), 0, 2, 1, 1);
  tb->rtl_ppm_spin = gtk_spin_button_new_with_range(-200.0, 200.0, 1.0);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->rtl_ppm_spin),
                            tb->state->rtlsdr_ppm);
  gtk_grid_attach(GTK_GRID(p_rtl), tb->rtl_ppm_spin, 1, 2, 1, 1);
  GtkWidget *rtl_btn = gtk_button_new_with_label("Start RTL-SDR");
  g_signal_connect(rtl_btn, "clicked", G_CALLBACK(on_src_rtlsdr_clicked), tb);
  gtk_grid_attach(GTK_GRID(p_rtl), rtl_btn, 0, 3, 2, 1);
  gtk_stack_add_titled(GTK_STACK(stack), p_rtl, "rtl", "RTL-SDR");
  /* Page 4: rtl_tcp */
  GtkWidget *p_tcp = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  tb->rtltcp_entry = gtk_entry_new();
  gtk_entry_set_placeholder_text(GTK_ENTRY(tb->rtltcp_entry), "127.0.0.1:1234");
  gtk_editable_set_text(GTK_EDITABLE(tb->rtltcp_entry),
                        tb->state->rtltcp_host[0] ? tb->state->rtltcp_host
                                                  : "127.0.0.1:1234");
  gtk_box_append(GTK_BOX(p_tcp), tb->rtltcp_entry);
  GtkWidget *tcp_btn = gtk_button_new_with_label("Connect rtl_tcp");
  g_signal_connect(tcp_btn, "clicked", G_CALLBACK(on_src_rtltcp_clicked), tb);
  gtk_box_append(GTK_BOX(p_tcp), tcp_btn);
  gtk_stack_add_titled(GTK_STACK(stack), p_tcp, "tcp", "rtl_tcp");
  /* Page 5: KiwiSDR */
  GtkWidget *p_kiwi = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  GtkWidget *kiwi_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
  tb->kiwi_host_entry = gtk_entry_new();
  gtk_entry_set_placeholder_text(GTK_ENTRY(tb->kiwi_host_entry),
                                 "example.com:8073");
  gtk_widget_set_hexpand(tb->kiwi_host_entry, TRUE);
  if (tb->state->kiwisdr_host[0])
    gtk_editable_set_text(GTK_EDITABLE(tb->kiwi_host_entry),
                          tb->state->kiwisdr_host);
  gtk_box_append(GTK_BOX(kiwi_row), tb->kiwi_host_entry);
  GtkWidget *kiwi_browse = ui_kiwisdr_create_browse_button(
      GTK_EDITABLE(tb->kiwi_host_entry), NULL, on_kiwisdr_picked, tb);
  gtk_box_append(GTK_BOX(kiwi_row), kiwi_browse);
  gtk_box_append(GTK_BOX(p_kiwi), kiwi_row);
  tb->kiwi_pwd_entry = gtk_entry_new();
  gtk_entry_set_placeholder_text(GTK_ENTRY(tb->kiwi_pwd_entry),
                                 "Password (optional)");
  if (tb->state->kiwisdr_pwd[0])
    gtk_editable_set_text(GTK_EDITABLE(tb->kiwi_pwd_entry),
                          tb->state->kiwisdr_pwd);
  gtk_box_append(GTK_BOX(p_kiwi), tb->kiwi_pwd_entry);
  GtkWidget *kiwi_btn = gtk_button_new_with_label("Connect KiwiSDR");
  g_signal_connect(kiwi_btn, "clicked", G_CALLBACK(on_src_kiwisdr_clicked), tb);
  gtk_box_append(GTK_BOX(p_kiwi), kiwi_btn);
  gtk_stack_add_titled(GTK_STACK(stack), p_kiwi, "kiwi", "KiwiSDR");
  if (tb->state->kiwisdr_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "kiwi");
  else if (tb->state->rtltcp_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "tcp");
  else if (tb->state->rtlsdr_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "rtl");
  else if (tb->state->is_wav_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "wav");
  return btn;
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

static void on_mon_bw_changed(GObject *obj, GParamSpec *pspec,
                              gpointer user_data) {
  (void)pspec;
  UiToolbar *tb = (UiToolbar *)user_data;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (tb && !tb->updating && tb->state && sel < G_N_ELEMENTS(k_mon_bw_hz)) {
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->monitor_bw_hz = k_mon_bw_hz[sel];
    ma_mutex_unlock(&tb->state->state_mutex);
  }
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

static void on_telnet_port_changed(GtkSpinButton *spin, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int port = gtk_spin_button_get_value_as_int(spin);
  char call_copy[sizeof(tb->state->my_call)];
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->telnet_port = port;
  snprintf(call_copy, sizeof(call_copy), "%s", tb->state->my_call);
  ma_mutex_unlock(&tb->state->state_mutex);
  save_call_config_ui(call_copy, port);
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
      save_call_config_ui(tb->state->my_call, port);
      gtk_button_set_label(GTK_BUTTON(btn), "Running");
      gtk_widget_set_sensitive(tb->telnet_port_spin, FALSE);
    } else {
      tb->updating = 1;
      gtk_toggle_button_set_active(btn, FALSE);
      tb->updating = 0;
      gtk_button_set_label(GTK_BUTTON(btn), "Port Busy");
    }
  } else {
    int port =
        gtk_spin_button_get_value_as_int(GTK_SPIN_BUTTON(tb->telnet_port_spin));
    telnet_spot_stop();
    tb->state->telnet_port = 0;
    save_call_config_ui(tb->state->my_call, port);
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
    snprintf(sbuf, sizeof(sbuf), "Loaded: %d callsigns", n);
  else
    snprintf(sbuf, sizeof(sbuf), "Not found");
  gtk_label_set_text(GTK_LABEL(tb->db_status), sbuf);
}

static void apply_lua_script_path(UiToolbar *tb, const char *path) {
  if (!tb || !tb->state || !tb->lua_status || !path || path[0] == '\0')
    return;
  if (cw_lua_switch_script(path) == 0) {
    ma_mutex_lock(&tb->state->state_mutex);
    snprintf(tb->state->lua_path, sizeof(tb->state->lua_path), "%s", path);
    ma_mutex_unlock(&tb->state->state_mutex);
    gtk_label_set_text(GTK_LABEL(tb->lua_status), "Loaded");
  } else {
    gtk_label_set_text(GTK_LABEL(tb->lua_status), "Invalid Lua script");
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
      gtk_editable_set_text(GTK_EDITABLE(tb->lua_entry), path);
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
}

static void on_hamdb_clear_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  online_verify_clear_cache();
  update_hamdb_status(tb);
}

static void save_call_config_ui(const char *call, int telnet_port) {
  const char *home = getenv("HOME");
  if (!home || !home[0])
    return;
  char dir[512], path[512];
  snprintf(dir, sizeof(dir), "%s/.config", home);
  (void)mkdir(dir, 0755);
  snprintf(path, sizeof(path), "%s/.config/cwskimmer.conf", home);
  FILE *fp = fopen(path, "w");
  if (!fp)
    return;
  fprintf(fp, "call=%s\n", call ? call : "");
  fprintf(fp, "telnet_port=%d\n", telnet_port);
  fclose(fp);
}

static void on_call_changed(GtkEditable *ed, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  const char *txt = gtk_editable_get_text(ed);
  char copy[sizeof(tb->state->my_call)];
  int tport = 0;
  ma_mutex_lock(&tb->state->state_mutex);
  size_t j = 0;
  while (txt && txt[j] && j + 1 < sizeof(tb->state->my_call)) {
    unsigned char ch = (unsigned char)txt[j];
    tb->state->my_call[j++] =
        (char)((ch >= 'a' && ch <= 'z') ? (ch - 'a' + 'A') : ch);
  }
  tb->state->my_call[j] = '\0';
  snprintf(copy, sizeof(copy), "%s", tb->state->my_call);
  tport = tb->state->telnet_port;
  ma_mutex_unlock(&tb->state->state_mutex);
  save_call_config_ui(copy, tport);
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
    gtk_editable_set_text(GTK_EDITABLE(tb->lua_entry), lua_copy);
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
  gtk_editable_set_text(GTK_EDITABLE(tb->lua_entry), tb->state->lua_path);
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

UiToolbar *ui_toolbar_create(GtkWidget *parent, DecoderState *state,
                             AudioSession *session, int *out_default_dev) {
  UiToolbar *tb = g_new0(UiToolbar, 1);
  tb->state = state;
  tb->session = session;
  GtkWidget *bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 5);
  gtk_widget_add_css_class(bar, "toolbar");
  g_object_set_data_full(G_OBJECT(bar), "tb-data", tb, g_free);
  gtk_box_append(GTK_BOX(parent), bar);
  gtk_box_append(GTK_BOX(bar), build_source_button(tb));
  int default_dev = 0;
  if (!state->is_wav_mode) {
    int count = audio_session_get_device_count(session);
    for (int i = 0; i < count; i++) {
      int d = 0;
      audio_session_get_device_name(session, i, &d);
      if (d) {
        default_dev = i;
        break;
      }
    }
  }
  if (out_default_dev)
    *out_default_dev = default_dev;
  tb->device_dropdown = gtk_drop_down_new(NULL, NULL);
  gtk_widget_set_size_request(tb->device_dropdown, 165, -1);
  g_signal_connect(tb->device_dropdown, "notify::selected",
                   G_CALLBACK(on_device_changed), tb);
  gtk_box_append(GTK_BOX(bar), tb->device_dropdown);
  double init_khz = (state->dial_khz > 0.0)
                        ? (state->dial_khz - state->iq_offset_khz + 1.5)
                        : 7020.0;
  guint init_band = 2;
  for (guint b = 0; b < G_N_ELEMENTS(k_band_khz); b++)
    if (init_khz >= k_band_khz[b] - 200.0 && init_khz <= k_band_khz[b] + 500.0)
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
  g_signal_connect(tb->freq_spin, "value-changed", G_CALLBACK(on_freq_changed),
                   tb);
  gtk_box_append(GTK_BOX(bar), tb->freq_spin);
  tb->gain_dropdown = gtk_drop_down_new(NULL, NULL);
  g_signal_connect(tb->gain_dropdown, "notify::selected",
                   G_CALLBACK(on_gain_changed), tb);
  gtk_box_append(GTK_BOX(bar), tb->gain_dropdown);
  tb->width_dropdown = gtk_drop_down_new(NULL, NULL);
  g_signal_connect(tb->width_dropdown, "notify::selected",
                   G_CALLBACK(on_width_changed), tb);
  gtk_box_append(GTK_BOX(bar), tb->width_dropdown);
  refresh_source_bar(tb, default_dev);
  tb->level_bar = gtk_level_bar_new_for_interval(0.0, 1.0);
  gtk_widget_set_size_request(tb->level_bar, 80, 14);
  gtk_widget_set_valign(tb->level_bar, GTK_ALIGN_CENTER);
  gtk_box_append(GTK_BOX(bar), tb->level_bar);
  tb->level_label = gtk_label_new("-60 dBFS");
  gtk_label_set_width_chars(GTK_LABEL(tb->level_label), 13);
  gtk_label_set_max_width_chars(GTK_LABEL(tb->level_label), 13);
  gtk_label_set_ellipsize(GTK_LABEL(tb->level_label), PANGO_ELLIPSIZE_END);
  gtk_label_set_xalign(GTK_LABEL(tb->level_label), 0.5f);
  gtk_widget_set_size_request(tb->level_label, 115, -1);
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
  gtk_label_set_width_chars(GTK_LABEL(tb->sql_value_label), 12);
  gtk_label_set_max_width_chars(GTK_LABEL(tb->sql_value_label), 12);
  gtk_label_set_ellipsize(GTK_LABEL(tb->sql_value_label), PANGO_ELLIPSIZE_END);
  gtk_label_set_xalign(GTK_LABEL(tb->sql_value_label), 0.5f);
  gtk_widget_set_size_request(tb->sql_value_label, 105, -1);
  gtk_box_append(GTK_BOX(bar), tb->sql_value_label);
  tb->auto_toggle = gtk_toggle_button_new_with_label("Auto SQL");
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->auto_toggle),
                               state->auto_squelch != 0);
  tb->updating = 0;
  g_signal_connect(tb->auto_toggle, "toggled", G_CALLBACK(on_auto_toggled), tb);
  gtk_box_append(GTK_BOX(bar), tb->auto_toggle);
  tb->nb_toggle = gtk_toggle_button_new_with_label("NB");
  gtk_widget_set_tooltip_text(tb->nb_toggle,
                              "Broadband QRN impulse noise blanker");
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->nb_toggle),
                               state->noise_blanker != 0);
  tb->updating = 0;
  g_signal_connect(tb->nb_toggle, "toggled", G_CALLBACK(on_nb_toggled), tb);
  gtk_box_append(GTK_BOX(bar), tb->nb_toggle);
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
