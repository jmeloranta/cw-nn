#include "config.h"
#include "dsp.h"
#include "morse.h"
#include "nn_wpm.h"
#include "ui_export.h"
#include "ui_toolbar_internal.h"
#include "wav_rec.h"
#include <math.h>
#include <stdio.h>

static const char *k_band_names[] = {"160m", "80m", "40m", "30m", "20m",
                                     "17m",  "15m", "12m", "10m", NULL};
static const double k_band_khz[] = {1825.0,  3520.0,  7020.0,  10115.0, 14020.0,
                                    18080.0, 21020.0, 24900.0, 28020.0};
static const char *k_width_names[] = {"5k", "10k", "20k", "40k", "60k", "80k"};
static const double k_width_khz[] = {5.0, 10.0, 20.0, 40.0, 60.0, 80.0};

static void on_device_changed(GObject *obj, GParamSpec *pspec,
                              gpointer user_data);
static void on_gain_changed(GObject *obj, GParamSpec *pspec,
                            gpointer user_data);
static void on_width_changed(GObject *obj, GParamSpec *pspec,
                             gpointer user_data);

static void save_toolbar_config(UiToolbar *tb) {
  if (!tb || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_rec_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int want_on = gtk_toggle_button_get_active(btn) ? 1 : 0;
  if (want_on) {
    char path[512];
    if (wav_rec_start(tb->state, NULL, path, sizeof(path))) {
      gtk_button_set_label(GTK_BUTTON(btn), "Stop Rec");
      gtk_widget_add_css_class(GTK_WIDGET(btn), "destructive-action");
      if (tb->ann_box)
        gtk_widget_set_visible(tb->ann_box, TRUE);
      if (tb->ann_entry)
        gtk_widget_grab_focus(tb->ann_entry);
    } else {
      tb->updating = 1;
      gtk_toggle_button_set_active(btn, FALSE);
      tb->updating = 0;
    }
  } else {
    wav_rec_stop(tb->state);
    gtk_button_set_label(GTK_BUTTON(btn), "Rec");
    gtk_widget_remove_css_class(GTK_WIDGET(btn), "destructive-action");
    if (tb->ann_box)
      gtk_widget_set_visible(tb->ann_box, FALSE);
  }
}

static void submit_rec_annotation(UiToolbar *tb) {
  if (!tb || !tb->state || !tb->ann_entry)
    return;
  const char *txt = gtk_editable_get_text(GTK_EDITABLE(tb->ann_entry));
  if (wav_rec_log_annotation(tb->state, txt))
    gtk_editable_set_text(GTK_EDITABLE(tb->ann_entry), "");
}

static void on_ann_entry_activate(GtkEntry *entry, gpointer user_data) {
  (void)entry;
  submit_rec_annotation((UiToolbar *)user_data);
}

static void on_ann_log_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  submit_rec_annotation((UiToolbar *)user_data);
}

void ui_toolbar_apply_width_khz(DecoderState *state, double w_khz) {
  int bins = (int)llround((w_khz * 1000.0) / BIN_HZ) - MIN_BIN + 1;
  if (bins < 160)
    bins = 160;
  if (bins > NUM_BINS)
    bins = NUM_BINS;
  ma_mutex_lock(&state->state_mutex);
  state->active_bins = bins;
  ma_mutex_unlock(&state->state_mutex);
}

void ui_toolbar_set_status_banner(DecoderState *state, const char *msg) {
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
  guint max_opts =
      (tb->state->kiwisdr_mode)
          ? 2
          : ((!tb->state->spyserver_mode && rate_idx == 0) ? 4 : 6);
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
  ui_toolbar_apply_width_khz(tb->state, k_width_khz[sel]);
  if (tb->session && tb->freq_spin)
    audio_session_set_freq_khz(
        tb->session, gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin)));
}

void ui_toolbar_refresh_source_bar(UiToolbar *tb, int default_dev) {
  if (!tb || !tb->state || !tb->session)
    return;
  DecoderState *state = tb->state;
  const char *src_tag = "Audio";
  if (state->spyserver_mode)
    src_tag = "SpyServer";
  else if (state->kiwisdr_mode)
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
  int show_dev =
      !state->is_wav_mode && !state->kiwisdr_mode && !state->spyserver_mode;
  gtk_widget_set_visible(tb->device_dropdown, show_dev);
  gtk_widget_set_sensitive(tb->device_dropdown, show_dev);
  g_signal_handlers_unblock_by_func(tb->device_dropdown,
                                    G_CALLBACK(on_device_changed), tb);

  int sdr = (state->rtlsdr_mode != 0 || state->rtltcp_mode != 0 ||
             state->kiwisdr_mode != 0 || state->spyserver_mode != 0);
  gtk_widget_set_visible(tb->band_dropdown, sdr);
  gtk_widget_set_visible(tb->freq_spin, sdr);
  gtk_widget_set_visible(tb->gain_dropdown, sdr);
  gtk_widget_set_visible(tb->width_dropdown, sdr);

  if (sdr) {
    tb->gains_synced = 0;
    sync_gain_options(tb);
    sync_width_options(tb, sel_dev);
  }
  if (tb->rec_toggle) {
    int rec = wav_rec_is_active(state);
    tb->updating = 1;
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->rec_toggle), rec != 0);
    tb->updating = 0;
    gtk_button_set_label(GTK_BUTTON(tb->rec_toggle), rec ? "Stop Rec" : "Rec");
    if (rec)
      gtk_widget_add_css_class(tb->rec_toggle, "destructive-action");
    else
      gtk_widget_remove_css_class(tb->rec_toggle, "destructive-action");
    gtk_widget_set_sensitive(tb->rec_toggle, !state->is_wav_mode);
    if (tb->ann_box)
      gtk_widget_set_visible(tb->ann_box, rec != 0);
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
      tb->state->is_wav_mode || tb->state->kiwisdr_mode ||
      tb->state->spyserver_mode)
    return;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (sel != GTK_INVALID_LIST_POSITION) {
    if (!tb->state->rtlsdr_mode) {
      ma_mutex_lock(&tb->state->state_mutex);
      tb->state->audio_dev_index = (int)sel;
      ma_mutex_unlock(&tb->state->state_mutex);
    }
    audio_session_start(tb->session, (int)sel);
    if (tb->state->rtlsdr_mode) {
      sync_width_options(tb, (int)sel);
      sync_gain_options(tb);
    }
    save_toolbar_config(tb);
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
  if (tb && !tb->updating && tb->session) {
    audio_session_set_freq_khz(tb->session, gtk_spin_button_get_value(spin));
    save_toolbar_config(tb);
  }
}

static gboolean on_freq_spin_scroll(GtkEventControllerScroll *ctrl, double dx,
                                    double dy, gpointer user_data) {
  (void)dx;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->freq_spin || dy == 0.0)
    return FALSE;
  GdkModifierType mods =
      gtk_event_controller_get_current_event_state(GTK_EVENT_CONTROLLER(ctrl));
  double step = (mods & (GDK_SHIFT_MASK | GDK_CONTROL_MASK)) ? 0.1 : 0.5;
  double val = gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin));
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->freq_spin),
                            val + ((dy < 0.0) ? step : -step));
  return TRUE;
}

static gboolean on_rx_label_scroll(GtkEventControllerScroll *ctrl, double dx,
                                   double dy, gpointer user_data) {
  (void)dx;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || dy == 0.0)
    return FALSE;
  GdkModifierType mods =
      gtk_event_controller_get_current_event_state(GTK_EVENT_CONTROLLER(ctrl));
  double step = (mods & (GDK_SHIFT_MASK | GDK_CONTROL_MASK)) ? 10.0 : 50.0;
  ma_mutex_lock(&tb->state->state_mutex);
  int abins = tb->state->active_bins;
  if (abins < 160)
    abins = 160;
  if (abins > NUM_BINS)
    abins = NUM_BINS;
  double min_hz = bin_to_hz(0);
  double max_hz = bin_to_hz(abins - 1);
  double hz = tb->state->monitor_hz + ((dy < 0.0) ? step : -step);
  if (hz < min_hz)
    hz = min_hz;
  if (hz > max_hz)
    hz = max_hz;
  tb->state->monitor_hz = hz;
  ma_mutex_unlock(&tb->state->state_mutex);
  return TRUE;
}

static gboolean on_rx_bw_scroll(GtkEventControllerScroll *ctrl, double dx,
                                double dy, gpointer user_data) {
  (void)dx;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || dy == 0.0)
    return FALSE;
  GdkModifierType mods =
      gtk_event_controller_get_current_event_state(GTK_EVENT_CONTROLLER(ctrl));
  double step = (mods & (GDK_SHIFT_MASK | GDK_CONTROL_MASK)) ? 10.0 : 25.0;
  ma_mutex_lock(&tb->state->state_mutex);
  double bw = tb->state->monitor_bw_hz;
  if (bw < 40.0 || bw > 1000.0)
    bw = 150.0;
  bw += (dy < 0.0) ? step : -step;
  if (bw < 40.0)
    bw = 40.0;
  if (bw > 1000.0)
    bw = 1000.0;
  tb->state->monitor_bw_hz = bw;
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
  return TRUE;
}

static void on_gain_changed(GObject *obj, GParamSpec *pspec,
                            gpointer user_data) {
  (void)pspec;
  UiToolbar *tb = (UiToolbar *)user_data;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (tb && !tb->updating && tb->session && sel != GTK_INVALID_LIST_POSITION) {
    audio_session_set_gain_index(tb->session, (int)sel);
    save_toolbar_config(tb);
  }
}

static void on_width_changed(GObject *obj, GParamSpec *pspec,
                             gpointer user_data) {
  (void)pspec;
  UiToolbar *tb = (UiToolbar *)user_data;
  guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
  if (tb && !tb->updating && tb->state && sel < G_N_ELEMENTS(k_width_khz)) {
    ui_toolbar_apply_width_khz(tb->state, k_width_khz[sel]);
    if (tb->session && tb->freq_spin)
      audio_session_set_freq_khz(tb->session,
                                 gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin)));
    save_toolbar_config(tb);
  }
}
static void on_squelch_changed(GtkRange *range, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (tb && !tb->updating && tb->state) {
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->squelch_snr = gtk_range_get_value(range);
    config_save(tb->state);
    ma_mutex_unlock(&tb->state->state_mutex);
  }
}
static void on_auto_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (tb && !tb->updating && tb->state) {
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->auto_squelch = gtk_toggle_button_get_active(btn) ? 1 : 0;
    config_save(tb->state);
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
    config_save(tb->state);
    ma_mutex_unlock(&tb->state->state_mutex);
  }
}
static void on_nn_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  ma_mutex_lock(&tb->state->state_mutex);
  int nn_on = tb->state->use_nn_decoder ? 1 : 0;
  int hyb_on = tb->state->hybrid_spots ? 1 : 0;
  if (!nn_on) {
    nn_on = 1;
    hyb_on = 0;
  } else if (!hyb_on) {
    nn_on = 1;
    hyb_on = 1;
  } else {
    nn_on = 0;
    hyb_on = 0;
  }
  tb->state->use_nn_decoder = nn_on;
  tb->state->hybrid_spots = hyb_on;
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (!tb->state->stations[i].active)
      continue;
    if (nn_on)
      nn_morse_init(&tb->state->stations[i].nn);
    else
      tb->state->stations[i].nn.enabled = 0;
  }
  config_save(tb->state);
  ma_mutex_unlock(&tb->state->state_mutex);
  tb->updating = 1;
  gtk_toggle_button_set_active(btn, nn_on != 0);
  gtk_button_set_label(GTK_BUTTON(btn), !nn_on ? "vit" : (hyb_on ? "hybrid" : "vit+nn"));
  tb->updating = 0;
}
static void on_wpm_toggled(GtkToggleButton *btn, gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || tb->updating || !tb->state)
    return;
  int on = gtk_toggle_button_get_active(btn) ? 1 : 0;
  gtk_button_set_label(GTK_BUTTON(btn), on ? "wpm+nn" : "wpm");
  ma_mutex_lock(&tb->state->state_mutex);
  tb->state->use_nn_wpm = on;
  config_save(tb->state);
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

UiToolbar *ui_toolbar_create(GtkWidget *parent, DecoderState *state,
                             AudioSession *session, int *out_default_dev) {
  UiToolbar *tb = g_new0(UiToolbar, 1);
  tb->state = state;
  tb->session = session;

  GtkWidget *bar_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
  gtk_widget_add_css_class(bar_box, "toolbar");
  g_object_set_data_full(G_OBJECT(bar_box), "tb-data", tb, g_free);
  gtk_box_append(GTK_BOX(parent), bar_box);

  GtkWidget *bar_top = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 5);
  GtkWidget *bar_bot = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 5);
  gtk_box_append(GTK_BOX(bar_box), bar_top);
  gtk_box_append(GTK_BOX(bar_box), bar_bot);

  /* --- Row 1: Source, Tuning, Gain, Span, Level Meter --- */
  gtk_box_append(GTK_BOX(bar_top), ui_toolbar_build_source_button(tb));
  int default_dev = 0;
  if (!state->is_wav_mode) {
    int count = audio_session_get_device_count(session);
    if (!state->rtlsdr_mode && state->audio_dev_index >= 0 &&
        state->audio_dev_index < count) {
      default_dev = state->audio_dev_index;
    } else {
      for (int i = 0; i < count; i++) {
        int d = 0;
        audio_session_get_device_name(session, i, &d);
        if (d) {
          default_dev = i;
          break;
        }
      }
    }
  }
  if (out_default_dev)
    *out_default_dev = default_dev;
  tb->device_dropdown = gtk_drop_down_new(NULL, NULL);
  gtk_widget_set_size_request(tb->device_dropdown, 150, -1);
  g_signal_connect(tb->device_dropdown, "notify::selected",
                   G_CALLBACK(on_device_changed), tb);
  gtk_box_append(GTK_BOX(bar_top), tb->device_dropdown);

  int init_ab = (state->active_bins >= 160 && state->active_bins <= NUM_BINS)
                    ? state->active_bins
                    : 413;
  double init_center = 0.5 * (bin_to_hz(0) + bin_to_hz(init_ab - 1)) / 1000.0;
  double init_khz = (state->dial_khz > 1.5)
                        ? (state->dial_khz - state->iq_offset_khz + (state->kiwisdr_mode ? 0.0 : IF_CENTER_KHZ) + init_center)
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
  gtk_box_append(GTK_BOX(bar_top), tb->band_dropdown);

  tb->freq_spin = gtk_spin_button_new_with_range(100.0, 1700000.0, 1.0);
  gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->freq_spin), 1);
  gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->freq_spin), init_khz);
  gtk_widget_set_tooltip_text(
      tb->freq_spin,
      "VFO frequency in kHz (scroll wheel: ±0.5 kHz, Shift/Ctrl+scroll: ±0.1 kHz)");
  g_signal_connect(tb->freq_spin, "value-changed", G_CALLBACK(on_freq_changed),
                   tb);
  GtkEventController *fscroll =
      gtk_event_controller_scroll_new(GTK_EVENT_CONTROLLER_SCROLL_VERTICAL);
  g_signal_connect(fscroll, "scroll", G_CALLBACK(on_freq_spin_scroll), tb);
  gtk_widget_add_controller(tb->freq_spin, fscroll);
  gtk_box_append(GTK_BOX(bar_top), tb->freq_spin);

  tb->gain_dropdown = gtk_drop_down_new(NULL, NULL);
  g_signal_connect(tb->gain_dropdown, "notify::selected",
                   G_CALLBACK(on_gain_changed), tb);
  gtk_box_append(GTK_BOX(bar_top), tb->gain_dropdown);

  tb->width_dropdown = gtk_drop_down_new(NULL, NULL);
  g_signal_connect(tb->width_dropdown, "notify::selected",
                   G_CALLBACK(on_width_changed), tb);
  gtk_box_append(GTK_BOX(bar_top), tb->width_dropdown);

  ui_toolbar_refresh_source_bar(tb, default_dev);

  tb->level_bar = gtk_level_bar_new_for_interval(0.0, 1.0);
  gtk_level_bar_add_offset_value(GTK_LEVEL_BAR(tb->level_bar),
                                 GTK_LEVEL_BAR_OFFSET_LOW, 0.20);
  gtk_level_bar_add_offset_value(GTK_LEVEL_BAR(tb->level_bar),
                                 GTK_LEVEL_BAR_OFFSET_HIGH, 0.85);
  gtk_level_bar_add_offset_value(GTK_LEVEL_BAR(tb->level_bar),
                                 GTK_LEVEL_BAR_OFFSET_FULL, 0.98);
  gtk_widget_set_size_request(tb->level_bar, 75, 14);
  gtk_widget_set_valign(tb->level_bar, GTK_ALIGN_CENTER);
  gtk_box_append(GTK_BOX(bar_top), tb->level_bar);

  tb->level_label = gtk_label_new("-60 dBFS");
  gtk_label_set_width_chars(GTK_LABEL(tb->level_label), 12);
  gtk_label_set_max_width_chars(GTK_LABEL(tb->level_label), 12);
  gtk_label_set_ellipsize(GTK_LABEL(tb->level_label), PANGO_ELLIPSIZE_END);
  gtk_label_set_xalign(GTK_LABEL(tb->level_label), 0.5f);
  gtk_box_append(GTK_BOX(bar_top), tb->level_label);

  GtkWidget *rx_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
  gtk_widget_set_hexpand(rx_box, TRUE);
  gtk_widget_set_halign(rx_box, GTK_ALIGN_END);

  tb->rx_label = gtk_label_new("RX 7020.00 kHz");
  gtk_widget_set_tooltip_text(
      tb->rx_label,
      "RX frequency (scroll wheel: scan monitor ±50 Hz, Shift/Ctrl+scroll: ±10 Hz)");
  GtkEventController *rxscroll =
      gtk_event_controller_scroll_new(GTK_EVENT_CONTROLLER_SCROLL_VERTICAL);
  g_signal_connect(rxscroll, "scroll", G_CALLBACK(on_rx_label_scroll), tb);
  gtk_widget_add_controller(tb->rx_label, rxscroll);
  gtk_box_append(GTK_BOX(rx_box), tb->rx_label);

  tb->rx_bw_label = gtk_label_new("| BW 150 Hz");
  gtk_widget_set_tooltip_text(
      tb->rx_bw_label,
      "RX CW passband width (scroll wheel: ±25 Hz, Shift/Ctrl+scroll: ±10 Hz)");
  GtkEventController *bwscroll =
      gtk_event_controller_scroll_new(GTK_EVENT_CONTROLLER_SCROLL_VERTICAL);
  g_signal_connect(bwscroll, "scroll", G_CALLBACK(on_rx_bw_scroll), tb);
  gtk_widget_add_controller(tb->rx_bw_label, bwscroll);
  gtk_box_append(GTK_BOX(rx_box), tb->rx_bw_label);

  gtk_box_append(GTK_BOX(bar_top), rx_box);

  /* --- Row 2: Squelch, Decoder Toggles, Actions, Settings --- */
  tb->sql_scale =
      gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 2.0, 15.0, 0.2);
  gtk_widget_set_size_request(tb->sql_scale, 90, -1);
  tb->updating = 1;
  gtk_range_set_value(GTK_RANGE(tb->sql_scale), state->squelch_snr);
  tb->updating = 0;
  g_signal_connect(tb->sql_scale, "value-changed",
                   G_CALLBACK(on_squelch_changed), tb);
  gtk_box_append(GTK_BOX(bar_bot), tb->sql_scale);

  tb->sql_value_label = gtk_label_new("3.8 (AUTO)");
  gtk_label_set_width_chars(GTK_LABEL(tb->sql_value_label), 11);
  gtk_label_set_max_width_chars(GTK_LABEL(tb->sql_value_label), 11);
  gtk_label_set_ellipsize(GTK_LABEL(tb->sql_value_label), PANGO_ELLIPSIZE_END);
  gtk_label_set_xalign(GTK_LABEL(tb->sql_value_label), 0.5f);
  gtk_box_append(GTK_BOX(bar_bot), tb->sql_value_label);

  tb->auto_toggle = gtk_toggle_button_new_with_label("Auto SQL");
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->auto_toggle),
                               state->auto_squelch != 0);
  tb->updating = 0;
  g_signal_connect(tb->auto_toggle, "toggled", G_CALLBACK(on_auto_toggled), tb);
  gtk_box_append(GTK_BOX(bar_bot), tb->auto_toggle);

  tb->nb_toggle = gtk_toggle_button_new_with_label("NB");
  gtk_widget_set_tooltip_text(tb->nb_toggle,
                              "Broadband QRN impulse noise blanker");
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->nb_toggle),
                               state->noise_blanker != 0);
  tb->updating = 0;
  g_signal_connect(tb->nb_toggle, "toggled", G_CALLBACK(on_nb_toggled), tb);
  gtk_box_append(GTK_BOX(bar_bot), tb->nb_toggle);

  int has_nn = nn_morse_weights_loaded(),
      nn_on = (has_nn && state->use_nn_decoder != 0),
      hyb_on = (nn_on && state->hybrid_spots != 0);
  tb->nn_toggle = gtk_toggle_button_new_with_label(!nn_on ? "vit" : (hyb_on ? "hybrid" : "vit+nn"));
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->nn_toggle), nn_on);
  tb->updating = 0;
  gtk_widget_set_sensitive(tb->nn_toggle, has_nn != 0);
  g_signal_connect(tb->nn_toggle, "toggled", G_CALLBACK(on_nn_toggled), tb);
  gtk_box_append(GTK_BOX(bar_bot), tb->nn_toggle);

  int has_wpm = nn_wpm_weights_loaded(),
      wpm_on = (has_wpm && state->use_nn_wpm != 0);
  tb->wpm_toggle = gtk_toggle_button_new_with_label(wpm_on ? "wpm+nn" : "wpm");
  tb->updating = 1;
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->wpm_toggle), wpm_on);
  tb->updating = 0;
  gtk_widget_set_sensitive(tb->wpm_toggle, has_wpm != 0);
  g_signal_connect(tb->wpm_toggle, "toggled", G_CALLBACK(on_wpm_toggled), tb);
  gtk_box_append(GTK_BOX(bar_bot), tb->wpm_toggle);

  GtkWidget *clear_btn = gtk_button_new_with_label("Clear");
  g_signal_connect(clear_btn, "clicked", G_CALLBACK(on_clear_clicked), tb);
  gtk_box_append(GTK_BOX(bar_bot), clear_btn);

  tb->rec_toggle = gtk_toggle_button_new_with_label("Rec");
  gtk_widget_set_tooltip_text(
      tb->rec_toggle, "Record live stream to WAV for offline decoder testing");
  gtk_widget_set_sensitive(tb->rec_toggle, !state->is_wav_mode);
  g_signal_connect(tb->rec_toggle, "toggled", G_CALLBACK(on_rec_toggled), tb);
  gtk_box_append(GTK_BOX(bar_bot), tb->rec_toggle);

  tb->ann_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 3);
  tb->ann_entry = gtk_entry_new();
  gtk_entry_set_placeholder_text(GTK_ENTRY(tb->ann_entry), "Call @ RX...");
  gtk_widget_set_size_request(tb->ann_entry, 105, -1);
  gtk_widget_set_tooltip_text(
      tb->ann_entry,
      "Type callsign heard at current RX frequency and press Enter to log to .ann");
  g_signal_connect(tb->ann_entry, "activate",
                   G_CALLBACK(on_ann_entry_activate), tb);
  GtkWidget *ann_btn = gtk_button_new_with_label("Log");
  g_signal_connect(ann_btn, "clicked", G_CALLBACK(on_ann_log_clicked), tb);
  gtk_box_append(GTK_BOX(tb->ann_box), tb->ann_entry);
  gtk_box_append(GTK_BOX(tb->ann_box), ann_btn);
  gtk_widget_set_visible(tb->ann_box, wav_rec_is_active(state) != 0);
  gtk_box_append(GTK_BOX(bar_bot), tb->ann_box);

  GtkWidget *export_btn = gtk_button_new_with_label("Export");
  g_signal_connect(export_btn, "clicked", G_CALLBACK(on_export_clicked), tb);
  gtk_box_append(GTK_BOX(bar_bot), export_btn);

  gtk_box_append(GTK_BOX(bar_bot), ui_toolbar_build_settings_button(tb));
  return tb;
}

void ui_toolbar_update(UiToolbar *tb) {
  if (!tb || !tb->state)
    return;
  int sdr = (tb->state->rtlsdr_mode != 0 || tb->state->rtltcp_mode != 0 ||
             tb->state->kiwisdr_mode != 0 || tb->state->spyserver_mode != 0);
  if (sdr && !tb->gains_synced && audio_session_get_gain_count(tb->session) > 1)
    sync_gain_options(tb);

  if ((tb->state->rtlsdr_mode || tb->state->spyserver_mode || tb->state->kiwisdr_mode) && tb->freq_spin) {
    int u_ab = (tb->state->active_bins >= 160 && tb->state->active_bins <= NUM_BINS)
                   ? tb->state->active_bins
                   : 413;
    double u_center = 0.5 * (bin_to_hz(0) + bin_to_hz(u_ab - 1)) / 1000.0;
    double cur_khz =
        (tb->state->dial_khz > 1.5)
            ? (tb->state->dial_khz - tb->state->iq_offset_khz + (tb->state->kiwisdr_mode ? 0.0 : IF_CENTER_KHZ) + u_center)
            : 0.0;
    double spin_khz = gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin));
    if (!gtk_widget_has_focus(tb->freq_spin) && cur_khz > 10.0 && fabs(spin_khz - cur_khz) > 0.25) {
      tb->updating = 1;
      gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->freq_spin), cur_khz);
      if (tb->band_dropdown) {
        for (guint b = 0; b < G_N_ELEMENTS(k_band_khz); b++) {
          if (cur_khz >= k_band_khz[b] - 200.0 &&
              cur_khz <= k_band_khz[b] + 500.0) {
            gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->band_dropdown), b);
            break;
          }
        }
      }
      tb->updating = 0;
    }
  }

  DecoderState *state = tb->state;
  if (tb->nn_toggle && state->use_nn_decoder && nn_morse_weights_loaded()) {
    int th = atomic_load_explicit(&state->nn_throttle_hold, memory_order_relaxed);
    if (th > 0) {
      atomic_fetch_sub_explicit(&state->nn_throttle_hold, 1, memory_order_relaxed);
      gtk_button_set_label(GTK_BUTTON(tb->nn_toggle), "vit (cpu)");
      gtk_widget_add_css_class(tb->nn_toggle, "warning");
    } else {
      gtk_button_set_label(GTK_BUTTON(tb->nn_toggle), state->hybrid_spots ? "hybrid" : "vit+nn");
      gtk_widget_remove_css_class(tb->nn_toggle, "warning");
    }
  }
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
  double bar_val = (state->clip_hold_frames > 0) ? 1.0 : ((lvl_db + 60.0) / 60.0);
  gtk_level_bar_set_value(GTK_LEVEL_BAR(tb->level_bar), bar_val);
  char db_buf[64];
  if (state->clip_hold_frames > 0 || lvl_db >= -1.0)
    snprintf(db_buf, sizeof(db_buf), "CLIP (%.0f dB)", lvl_db);
  else if (lvl_db < -48.0)
    snprintf(db_buf, sizeof(db_buf), "LOW (%.0f dB)", lvl_db);
  else
    snprintf(db_buf, sizeof(db_buf), "%.0f dBFS", lvl_db);
  gtk_label_set_text(GTK_LABEL(tb->level_label), db_buf);

  if (tb->rx_label) {
    double dial = state->dial_khz;
    double mon_hz = state->monitor_hz;
    int abins = state->active_bins;
    if (abins < 160)
      abins = 160;
    if (abins > NUM_BINS)
      abins = NUM_BINS;
    (void)abins;
    double bw_hz = state->monitor_bw_hz;
    char rx_buf[64], bw_buf[32];
    if (dial > 0.0) {
      snprintf(rx_buf, sizeof(rx_buf), "RX %.2f kHz",
               dial + (mon_hz / 1000.0));
    } else {
      snprintf(rx_buf, sizeof(rx_buf), "RX %.0f Hz", mon_hz);
    }
    snprintf(bw_buf, sizeof(bw_buf), "| BW %.0f Hz", bw_hz);
    gtk_label_set_text(GTK_LABEL(tb->rx_label), rx_buf);
    if (tb->rx_bw_label)
      gtk_label_set_text(GTK_LABEL(tb->rx_bw_label), bw_buf);
  }
}
