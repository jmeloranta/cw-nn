#include "config.h"
#include "ui_kiwisdr.h"
#include "ui_spyserver.h"
#include "ui_toolbar_internal.h"
#include <stdio.h>
#include <string.h>

static const char *k_direct_names[] = {"Off (Quadrature)", "Direct I",
                                       "Direct Q", NULL};

static void save_source_config(DecoderState *st) {
  if (!st)
    return;
  ma_mutex_lock(&st->state_mutex);
  config_save(st);
  ma_mutex_unlock(&st->state_mutex);
}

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
  st->spyserver_mode = 0;
  st->is_wav_mode = 0;
  st->iq_mode = 0;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = 0.0;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  ui_toolbar_apply_width_khz(st, 5.0);
  if (!audio_session_switch_source(tb->session, NULL, st->audio_dev_index))
    ui_toolbar_set_status_banner(st, "Failed to open audio capture device.");
  else
    ui_toolbar_set_status_banner(st, "Listening on Soundcard (5 kHz)...");
  ui_toolbar_refresh_source_bar(tb, st->audio_dev_index);
  save_source_config(st);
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
  st->spyserver_mode = 0;
  st->is_wav_mode = 1;
  st->iq_mode = iq;
  snprintf(st->wav_path, sizeof(st->wav_path), "%s", path);
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = 0.0;
  st->spot_count = 0;
  if (iq) {
    st->active_bins = 0;
    st->monitor_audio = 1;
  }
  ma_mutex_unlock(&st->state_mutex);
  if (!iq)
    ui_toolbar_apply_width_khz(st, 5.0);
  if (!audio_session_switch_source(tb->session, path, -1))
    ui_toolbar_set_status_banner(st, "Failed to open WAV file.");
  else
    ui_toolbar_set_status_banner(st, "Playing WAV file...");
  ui_toolbar_refresh_source_bar(tb, 0);
  save_source_config(st);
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
      const char *base = strrchr(path, '/');
      base = base ? (base + 1) : path;
      if (strstr(base, "Winrad") || strstr(base, "_iq") || strstr(base, "_IQ") ||
          strstr(base, "-iq") || strstr(base, "-IQ") || strstr(base, ".iq") ||
          strstr(base, ".IQ") || strncmp(base, "iq_", 3) == 0 ||
          strncmp(base, "IQ_", 3) == 0)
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
  st->spyserver_mode = 0;
  st->is_wav_mode = 0;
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
  st->dial_khz = tune_khz + st->iq_offset_khz - IF_CENTER_KHZ;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  ui_toolbar_apply_width_khz(st, 80.0);
  if (!audio_session_switch_source(tb->session, NULL, 1))
    ui_toolbar_set_status_banner(
        st, "Failed to open RTL-SDR (check USB/librtlsdr).");
  else
    ui_toolbar_set_status_banner(st, "Connected to RTL-SDR...");
  ui_toolbar_refresh_source_bar(tb, 1);
  save_source_config(st);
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
  st->spyserver_mode = 0;
  st->is_wav_mode = 0;
  st->iq_mode = 1;
  snprintf(st->rtltcp_host, sizeof(st->rtltcp_host), "%s", host);
  double tune_khz =
      tb->freq_spin ? gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin))
                    : 7020.0;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = tune_khz + st->iq_offset_khz - IF_CENTER_KHZ;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  ui_toolbar_apply_width_khz(st, 80.0);
  if (!audio_session_switch_source(tb->session, NULL, 1))
    ui_toolbar_set_status_banner(st, "Failed to connect to rtl_tcp server.");
  else
    ui_toolbar_set_status_banner(st, "Connected to rtl_tcp...");
  ui_toolbar_refresh_source_bar(tb, 1);
  save_source_config(st);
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
  st->spyserver_mode = 0;
  st->is_wav_mode = 0;
  st->iq_mode = 1;
  st->monitor_audio = 1;
  snprintf(st->kiwisdr_host, sizeof(st->kiwisdr_host), "%s", host);
  snprintf(st->kiwisdr_pwd, sizeof(st->kiwisdr_pwd), "%s", pwd ? pwd : "");
  double tune_khz =
      tb->freq_spin ? gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin))
                    : 7020.0;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = tune_khz + st->iq_offset_khz - IF_CENTER_KHZ;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  ui_toolbar_apply_width_khz(st, 10.0);
  if (!audio_session_switch_source(tb->session, NULL, 0))
    ui_toolbar_set_status_banner(st, "Failed to start KiwiSDR session.");
  else
    ui_toolbar_set_status_banner(st, "Connecting to KiwiSDR...");
  ui_toolbar_refresh_source_bar(tb, 0);
  save_source_config(st);
  gtk_popover_popdown(GTK_POPOVER(tb->source_popover));
}

static void on_kiwisdr_picked(const char *host, int port, void *user_data) {
  (void)host;
  (void)port;
  on_src_kiwisdr_clicked(NULL, user_data);
}

static void on_src_spyserver_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state || !tb->session || !tb->spy_host_entry)
    return;
  const char *host = gtk_editable_get_text(GTK_EDITABLE(tb->spy_host_entry));
  if (!host || host[0] == '\0')
    return;
  audio_session_stop(tb->session);
  DecoderState *st = tb->state;
  st->rtlsdr_mode = 1;
  st->rtltcp_mode = 0;
  st->kiwisdr_mode = 0;
  st->spyserver_mode = 1;
  st->is_wav_mode = 0;
  st->iq_mode = 1;
  st->monitor_audio = 1;
  st->spyserver_int16 =
      (tb->spy_int16_check &&
       gtk_check_button_get_active(GTK_CHECK_BUTTON(tb->spy_int16_check)))
          ? 1
          : 0;
  snprintf(st->spyserver_host, sizeof(st->spyserver_host), "%s", host);
  double tune_khz =
      tb->freq_spin ? gtk_spin_button_get_value(GTK_SPIN_BUTTON(tb->freq_spin))
                    : 7020.0;
  ma_mutex_lock(&st->state_mutex);
  st->dial_khz = tune_khz + st->iq_offset_khz - IF_CENTER_KHZ;
  st->spot_count = 0;
  ma_mutex_unlock(&st->state_mutex);
  ui_toolbar_apply_width_khz(st, 80.0);
  if (!audio_session_switch_source(tb->session, NULL, 0))
    ui_toolbar_set_status_banner(st, "Failed to connect to SpyServer.");
  else
    ui_toolbar_set_status_banner(st, "Connected to SpyServer...");
  ui_toolbar_refresh_source_bar(tb, 0);
  save_source_config(st);
  gtk_popover_popdown(GTK_POPOVER(tb->source_popover));
}

static void on_spyserver_picked(const char *host, int port, void *user_data) {
  (void)host;
  (void)port;
  on_src_spyserver_clicked(NULL, user_data);
}

static void on_spyserver_int16_toggled(GtkCheckButton *btn,
                                       gpointer user_data) {
  UiToolbar *tb = (UiToolbar *)user_data;
  if (!tb || !tb->state)
    return;
  tb->state->spyserver_int16 = gtk_check_button_get_active(btn) ? 1 : 0;
  save_source_config(tb->state);
  if (tb->state->spyserver_mode && tb->session &&
      tb->state->spyserver_host[0]) {
    audio_session_stop(tb->session);
    audio_session_switch_source(tb->session, NULL, 0);
  }
}

GtkWidget *ui_toolbar_build_source_button(UiToolbar *tb) {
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
  // Page 1: Soundcard
  GtkWidget *p_snd = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  GtkWidget *snd_lbl = gtk_label_new("Capture CW audio from system soundcard:");
  gtk_label_set_xalign(GTK_LABEL(snd_lbl), 0.0f);
  gtk_box_append(GTK_BOX(p_snd), snd_lbl);
  GtkWidget *snd_btn = gtk_button_new_with_label("Switch to Soundcard");
  g_signal_connect(snd_btn, "clicked", G_CALLBACK(on_src_soundcard_clicked),
                   tb);
  gtk_box_append(GTK_BOX(p_snd), snd_btn);
  gtk_stack_add_titled(GTK_STACK(stack), p_snd, "snd", "Audio");
  // Page 2: WAV File
  GtkWidget *p_wav = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  GtkWidget *wav_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
  tb->wav_path_entry = gtk_entry_new();
  gtk_entry_set_placeholder_text(GTK_ENTRY(tb->wav_path_entry),
                                 "path/to/recording.wav");
  if (tb->state->wav_path[0])
    gtk_editable_set_text(GTK_EDITABLE(tb->wav_path_entry),
                          tb->state->wav_path);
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
  // Page 3: RTL-SDR USB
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
  // Page 4: rtl_tcp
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
  // Page 5: KiwiSDR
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
  // Page 6: SpyServer
  GtkWidget *p_spy = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
  GtkWidget *spy_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
  tb->spy_host_entry = gtk_entry_new();
  gtk_entry_set_placeholder_text(GTK_ENTRY(tb->spy_host_entry),
                                 "example.com:5555");
  gtk_widget_set_hexpand(tb->spy_host_entry, TRUE);
  if (tb->state->spyserver_host[0])
    gtk_editable_set_text(GTK_EDITABLE(tb->spy_host_entry),
                          tb->state->spyserver_host);
  gtk_box_append(GTK_BOX(spy_row), tb->spy_host_entry);
  GtkWidget *spy_browse = ui_spyserver_create_browse_button(
      GTK_EDITABLE(tb->spy_host_entry), NULL, on_spyserver_picked, tb);
  gtk_box_append(GTK_BOX(spy_row), spy_browse);
  gtk_box_append(GTK_BOX(p_spy), spy_row);

  tb->spy_int16_check = gtk_check_button_new_with_label(
      "16-bit IQ (INT16) — unchecked uses 8-bit (UINT8)");
  gtk_check_button_set_active(GTK_CHECK_BUTTON(tb->spy_int16_check),
                              tb->state->spyserver_int16 != 0);
  g_signal_connect(tb->spy_int16_check, "toggled",
                   G_CALLBACK(on_spyserver_int16_toggled), tb);
  gtk_box_append(GTK_BOX(p_spy), tb->spy_int16_check);

  GtkWidget *spy_btn = gtk_button_new_with_label("Connect SpyServer");
  g_signal_connect(spy_btn, "clicked", G_CALLBACK(on_src_spyserver_clicked),
                   tb);
  gtk_box_append(GTK_BOX(p_spy), spy_btn);
  gtk_stack_add_titled(GTK_STACK(stack), p_spy, "spy", "SpyServer");
  if (tb->state->spyserver_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "spy");
  else if (tb->state->kiwisdr_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "kiwi");
  else if (tb->state->rtltcp_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "tcp");
  else if (tb->state->rtlsdr_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "rtl");
  else if (tb->state->is_wav_mode)
    gtk_stack_set_visible_child_name(GTK_STACK(stack), "wav");
  return btn;
}
