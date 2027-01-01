#include "ui.h"
#include "mon_out.h"
#include "config.h"
#include "dsp.h"
#include "telnet_spot.h"
#include "ui_channels.h"
#include "ui_spectrum.h"
#include "ui_toolbar.h"
#include <locale.h>
#include <glib-unix.h>
#include <stdatomic.h>
#include <gtk/gtk.h>
#include <signal.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  DecoderState *state;
  AudioSession *session;
  UiToolbar *toolbar;
  UiChannels *channels;
  UiSpectrum *spectrum;
  GtkWidget *window;
  GtkWidget *spot_label;
  GtkWidget *trk_label;
  GtkWidget *nb_label;
  GtkWidget *nn_label;
  guint tick_id;
  int shutting_down;
  int poll_div;
  int chan_div;
  int last_title_bins;
  char last_spot[96];
  unsigned long last_nb;
  int last_nb_on;
  int last_ver;
  int last_unver;
  int last_nn_state;
} SkimmerAppCtx;

static SkimmerAppCtx g_ctx;

static void update_window_title(int active_bins) {
  if (!g_ctx.window)
    return;
  int def_bins = (NUM_BINS < 413) ? NUM_BINS : 413;
  int nbins =
      (active_bins >= 160 && active_bins <= NUM_BINS) ? active_bins : def_bins;
  if (nbins == g_ctx.last_title_bins)
    return;
  g_ctx.last_title_bins = nbins;
  int lo_hz = (int)llround(bin_to_hz(0));
  int hi_hz = (int)llround(bin_to_hz(nbins - 1));
  char title[96];
  snprintf(title, sizeof(title), "Multi-Channel CW Skimmer (%d Hz – %d Hz)",
           lo_hz, hi_hz);
  gtk_window_set_title(GTK_WINDOW(g_ctx.window), title);
}

static gboolean on_ui_tick(gpointer user_data) {
  (void)user_data;
  if (g_ctx.shutting_down || !g_ctx.state) {
    g_ctx.tick_id = 0;
    return G_SOURCE_REMOVE;
  }

  if (++g_ctx.poll_div >= 8) {
    g_ctx.poll_div = 0;
    telnet_spot_poll();
  }

  char spot_copy[96] = {0};
  unsigned long cur_nb = 0;
  int cur_nb_on = 1;
  int cur_bins = 0;
  int cur_ver = 0, cur_unver = 0;
  int cur_nn_state = 0;

  ma_mutex_lock(&g_ctx.state->state_mutex);
  ui_toolbar_update(g_ctx.toolbar);
  if (++g_ctx.chan_div >= 3) {
    g_ctx.chan_div = 0;
    ui_channels_update(g_ctx.channels);
  }
  snprintf(spot_copy, sizeof(spot_copy), "%s", g_ctx.state->last_spot_banner);
  cur_nb = g_ctx.state->nb_blanked_frames;
  cur_nb_on = g_ctx.state->noise_blanker;
  cur_bins = g_ctx.state->active_bins;
  int th = atomic_load_explicit(&g_ctx.state->nn_throttle_hold, memory_order_relaxed);
  int dropping = (g_ctx.state->monitor_audio && g_ctx.state->frame_count > 120 &&
                  mon_out_buffered() < 1920);
  int is_net = (g_ctx.state->kiwisdr_mode || g_ctx.state->spyserver_mode ||
                g_ctx.state->rtltcp_mode);
  if (dropping)
    cur_nn_state = is_net ? 4 : 3;
  else if (g_ctx.state->use_nn_decoder)
    cur_nn_state = (th > 0) ? 2 : (g_ctx.state->hybrid_spots ? 5 : 1);
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (g_ctx.state->stations[i].active) {
      if (g_ctx.state->stations[i].verified)
        cur_ver++;
      else
        cur_unver++;
    }
  }
  ma_mutex_unlock(&g_ctx.state->state_mutex);

  update_window_title(cur_bins);

  if (strcmp(g_ctx.last_spot, spot_copy) != 0) {
    gtk_label_set_text(GTK_LABEL(g_ctx.spot_label), spot_copy);
    snprintf(g_ctx.last_spot, sizeof(g_ctx.last_spot), "%s", spot_copy);
  }
  if (g_ctx.last_ver != cur_ver || g_ctx.last_unver != cur_unver) {
    char trk_buf[32];
    snprintf(trk_buf, sizeof(trk_buf), "Trk: %dV/%dU", cur_ver, cur_unver);
    gtk_label_set_text(GTK_LABEL(g_ctx.trk_label), trk_buf);
    g_ctx.last_ver = cur_ver;
    g_ctx.last_unver = cur_unver;
  }
  if (g_ctx.last_nn_state != cur_nn_state) {
    g_ctx.last_nn_state = cur_nn_state;
    if (cur_nn_state == 4)
      gtk_label_set_markup(GTK_LABEL(g_ctx.nn_label), "<span foreground=\"#f85149\" weight=\"bold\">DEC: DROP (NET)</span>");
    else if (cur_nn_state == 3)
      gtk_label_set_markup(GTK_LABEL(g_ctx.nn_label), "<span foreground=\"#f85149\" weight=\"bold\">DEC: DROP (CPU)</span>");
    else if (cur_nn_state == 2)
      gtk_label_set_markup(GTK_LABEL(g_ctx.nn_label), "<span foreground=\"#d29922\" weight=\"bold\">DEC: VIT (CPU)</span>");
    else if (cur_nn_state == 5)
      gtk_label_set_text(GTK_LABEL(g_ctx.nn_label), "DEC: HYBRID");
    else if (cur_nn_state == 1)
      gtk_label_set_text(GTK_LABEL(g_ctx.nn_label), "DEC: NN+VIT");
    else
      gtk_label_set_text(GTK_LABEL(g_ctx.nn_label), "DEC: VIT");
  }
  if (g_ctx.last_nb != cur_nb || g_ctx.last_nb_on != cur_nb_on) {
    char nb_buf[48];
    if (!cur_nb_on)
      snprintf(nb_buf, sizeof(nb_buf), "NB: OFF");
    else
      snprintf(nb_buf, sizeof(nb_buf), "NB Blanked: %lu", cur_nb);
    gtk_label_set_text(GTK_LABEL(g_ctx.nb_label), nb_buf);
    g_ctx.last_nb = cur_nb;
    g_ctx.last_nb_on = cur_nb_on;
  }

  ui_spectrum_tick(g_ctx.spectrum);
  return G_SOURCE_CONTINUE;
}

static gboolean on_window_close_request(GtkWindow *win, gpointer user_data) {
  (void)win;
  (void)user_data;
  g_ctx.shutting_down = 1;
  if (g_ctx.tick_id != 0) {
    g_source_remove(g_ctx.tick_id);
    g_ctx.tick_id = 0;
  }
  if (g_ctx.session) {
    audio_session_stop(g_ctx.session);
  }
  if (g_ctx.state && g_ctx.state->config_path[0] != '\0') {
    ma_mutex_lock(&g_ctx.state->state_mutex);
    config_save(g_ctx.state);
    ma_mutex_unlock(&g_ctx.state->state_mutex);
  }
  g_ctx.toolbar = NULL;
  g_ctx.channels = NULL;
  g_ctx.spectrum = NULL;
  return FALSE;
}

static void apply_dark_css(void) {
  GtkSettings *settings = gtk_settings_get_default();
  if (settings) {
    g_object_set(settings, "gtk-application-prefer-dark-theme", TRUE, NULL);
  }

  GtkCssProvider *provider = gtk_css_provider_new();
  const char *css =
      ".skimmer-main { background-color: #0d1117; color: #e6edf3; "
      "font-family: Monospace; }"
      ".toolbar { background-color: #161b22; padding: 8px; border-bottom: 1px "
      "solid #30363d; }"
      ".toolbar button, .toolbar togglebutton, .toolbar menubutton > button { "
      "background-color: #21262d; color: #e6edf3; border: 1px solid #30363d; "
      "border-radius: 5px; padding: 4px 10px; }"
      ".toolbar button:hover, .toolbar togglebutton:hover, "
      ".toolbar menubutton > button:hover { background-color: #30363d; "
      "color: #ffffff; }"
      ".toolbar togglebutton:checked { background-color: #1f6feb; "
      "color: #ffffff; border-color: #388bfd; font-weight: bold; }"
      ".channel-row { background-color: #161b22; border: 1px solid #21262d; "
      "border-radius: 6px; padding: 4px 10px; }"
      ".spots-panel { background-color: #161b22; border: 1px solid #30363d; "
      "border-radius: 6px; padding: 6px; }"
      ".spots-header { padding: 2px 4px 6px 4px; border-bottom: 1px solid "
      "#30363d; font-weight: bold; color: #79c0ff; }"
      ".status-bar { background-color: #161b22; padding: 6px 10px; border-top: "
      "1px solid #30363d; }";
  gtk_css_provider_load_from_string(provider, css);
  gtk_style_context_add_provider_for_display(
      gdk_display_get_default(), GTK_STYLE_PROVIDER(provider),
      GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
  g_object_unref(provider);
}

static void on_app_activate(GtkApplication *app, gpointer user_data) {
  (void)user_data;
  /* GTK switches to the user's locale; config, CSV and SDR commands need '.' */
  setlocale(LC_NUMERIC, "C");
  apply_dark_css();

  GtkWidget *window = gtk_application_window_new(app);
  g_ctx.window = window;
  g_ctx.last_title_bins = -1;
  gtk_widget_add_css_class(window, "skimmer-main");
  update_window_title(g_ctx.state ? g_ctx.state->active_bins : 0);
  gtk_window_set_default_size(GTK_WINDOW(window), 1140, 760);
  g_signal_connect(window, "close-request", G_CALLBACK(on_window_close_request),
                   NULL);

  GtkWidget *root = gtk_box_new(GTK_ORIENTATION_VERTICAL, 6);
  gtk_window_set_child(GTK_WINDOW(window), root);

  int default_dev = 0;
  g_ctx.toolbar =
      ui_toolbar_create(root, g_ctx.state, g_ctx.session, &default_dev);
  g_ctx.spectrum = ui_spectrum_create(root, g_ctx.state);
  g_ctx.channels = ui_channels_create(root, g_ctx.state);

  GtkWidget *status_bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 12);
  gtk_widget_add_css_class(status_bar, "status-bar");
  gtk_box_append(GTK_BOX(root), status_bar);

  g_ctx.spot_label = gtk_label_new(g_ctx.state->last_spot_banner);
  gtk_widget_set_hexpand(g_ctx.spot_label, TRUE);
  gtk_label_set_xalign(GTK_LABEL(g_ctx.spot_label), 0.0f);
  gtk_label_set_ellipsize(GTK_LABEL(g_ctx.spot_label), PANGO_ELLIPSIZE_END);
  gtk_box_append(GTK_BOX(status_bar), g_ctx.spot_label);

  g_ctx.trk_label = gtk_label_new("Trk: 0V/0U");
  gtk_label_set_width_chars(GTK_LABEL(g_ctx.trk_label), 12);
  gtk_label_set_max_width_chars(GTK_LABEL(g_ctx.trk_label), 12);
  gtk_label_set_xalign(GTK_LABEL(g_ctx.trk_label), 1.0f);
  gtk_box_append(GTK_BOX(status_bar), g_ctx.trk_label);

  g_ctx.nn_label = gtk_label_new("DEC: VIT");
  gtk_label_set_width_chars(GTK_LABEL(g_ctx.nn_label), 16);
  gtk_label_set_max_width_chars(GTK_LABEL(g_ctx.nn_label), 16);
  gtk_label_set_xalign(GTK_LABEL(g_ctx.nn_label), 1.0f);
  gtk_box_append(GTK_BOX(status_bar), g_ctx.nn_label);

  g_ctx.nb_label = gtk_label_new("NB Blanked: 0");
  gtk_label_set_width_chars(GTK_LABEL(g_ctx.nb_label), 18);
  gtk_label_set_max_width_chars(GTK_LABEL(g_ctx.nb_label), 18);
  gtk_label_set_xalign(GTK_LABEL(g_ctx.nb_label), 1.0f);
  gtk_box_append(GTK_BOX(status_bar), g_ctx.nb_label);

  audio_session_start(g_ctx.session,
                      g_ctx.state->is_wav_mode ? -1 : default_dev);
  g_ctx.tick_id = g_timeout_add(80, on_ui_tick, NULL);

  gtk_window_present(GTK_WINDOW(window));
}

int run_gtk_ui(DecoderState *state, AudioSession *session) {
  memset(&g_ctx, 0, sizeof(g_ctx));
  g_ctx.state = state;
  g_ctx.session = session;
  g_ctx.last_nb = (unsigned long)-1;
  g_ctx.last_nb_on = -1;
  g_ctx.last_ver = -1;
  g_ctx.last_unver = -1;
  g_ctx.last_nn_state = -1;

  GtkApplication *app =
      gtk_application_new("org.hamradio.cwskimmer", G_APPLICATION_NON_UNIQUE);
  guint sigint_id = g_unix_signal_add(SIGINT, G_SOURCE_FUNC(g_application_quit), app);
  guint sigterm_id = g_unix_signal_add(SIGTERM, G_SOURCE_FUNC(g_application_quit), app);
  g_signal_connect(app, "activate", G_CALLBACK(on_app_activate), NULL);
  int status = g_application_run(G_APPLICATION(app), 0, NULL);

  g_ctx.shutting_down = 1;
  if (g_ctx.tick_id != 0) {
    g_source_remove(g_ctx.tick_id);
    g_ctx.tick_id = 0;
  }
  if (sigint_id > 0)
    g_source_remove(sigint_id);
  if (sigterm_id > 0)
    g_source_remove(sigterm_id);
  g_object_unref(app);
  return status == 0;
}
