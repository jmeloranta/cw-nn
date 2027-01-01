#include "ui_channels.h"
#include "morse.h"
#include "spotter.h"
#include "ui_markup.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  UiChannels *owner;
  int row;
} DropSlotCtx;

typedef struct {
  int was_active, last_has_rf, last_wpm, last_snr, last_tx, last_cond, last_ver,
      last_monitored;
  long long last_freq_key;
  char last_sym[16], last_text[TEXT_VIEW_LEN + 1];
} RowCache;

struct UiChannels {
  DecoderState *state;
  GtkWidget *left_scroll;
  GtkWidget *rows_box;
  GtkWidget *row_box[MAX_UI_ROWS];
  GtkWidget *freq[MAX_UI_ROWS], *wpm[MAX_UI_ROWS], *snr[MAX_UI_ROWS],
      *tx[MAX_UI_ROWS], *cond[MAX_UI_ROWS];
  GtkWidget *sym[MAX_UI_ROWS], *text[MAX_UI_ROWS], *drop[MAX_UI_ROWS];
  int station_idx[MAX_UI_ROWS];
  int station_track_id[MAX_UI_ROWS];
  DropSlotCtx slot_ctx[MAX_UI_ROWS];
  RowCache cache[MAX_UI_ROWS];
  double last_mon_hz;

  GtkWidget *spots_list;
  GtkWidget *spots_count_lbl;
  GtkWidget *spot_rows[MAX_SPOTS];
  GtkWidget *spot_lbls[MAX_SPOTS];
  char last_spot_markup[MAX_SPOTS][320];
  int last_spot_slot[MAX_SPOTS];
  int last_spot_sig;
  int last_spot_has_rf;
};

static void on_drop_track_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  DropSlotCtx *ctx = (DropSlotCtx *)user_data;
  if (!ctx || !ctx->owner || !ctx->owner->state)
    return;
  UiChannels *ch = ctx->owner;
  ma_mutex_lock(&ch->state->state_mutex);
  int idx = ch->station_idx[ctx->row];
  int tid = ch->station_track_id[ctx->row];
  if (idx >= 0 && idx < MAX_STATIONS && ch->state->stations[idx].active &&
      ch->state->stations[idx].track_id == tid) {
    flush_station_log(ch->state, &ch->state->stations[idx]);
    ch->state->stations[idx].active = 0;
  }
  ma_mutex_unlock(&ch->state->state_mutex);
}

static void on_spot_row_activated(GtkListBox *box, GtkListBoxRow *row,
                                  gpointer user_data) {
  (void)box;
  UiChannels *ch = (UiChannels *)user_data;
  if (!ch || !ch->state || !row)
    return;
  int idx = GPOINTER_TO_INT(g_object_get_data(G_OBJECT(row), "spot-idx"));
  if (idx < 0 || idx >= MAX_SPOTS)
    return;

  ma_mutex_lock(&ch->state->state_mutex);
  double hz = ch->state->spots[idx].freq_hz;
  if (ch->state->spots[idx].callsign[0] != '\0' && hz >= 150.0 &&
      hz <= 96000.0) {
    ch->state->monitor_hz = hz;
    if (ch->state->dial_khz > 0.0) {
      snprintf(ch->state->last_spot_banner, sizeof(ch->state->last_spot_banner),
               "Tuned Monitor -> %s @ %.2f kHz", ch->state->spots[idx].callsign,
               ch->state->dial_khz + (hz / 1000.0));
    } else {
      snprintf(ch->state->last_spot_banner, sizeof(ch->state->last_spot_banner),
               "Tuned Monitor -> %s @ %.1f Hz", ch->state->spots[idx].callsign,
               hz);
    }
  }
  ma_mutex_unlock(&ch->state->state_mutex);
}

static void on_clear_spots_clicked(GtkButton *btn, gpointer user_data) {
  (void)btn;
  UiChannels *ch = (UiChannels *)user_data;
  if (!ch || !ch->state)
    return;
  ma_mutex_lock(&ch->state->state_mutex);
  ch->state->spot_count = 0;
  memset(ch->state->spots, 0, sizeof(ch->state->spots));
  spotter_clear_history();
  ma_mutex_unlock(&ch->state->state_mutex);
  ch->last_spot_sig = -1;
}

static int compute_spots_sig(const DecoderState *state) {
  int limit = (state->spot_count < MAX_SPOTS) ? state->spot_count : MAX_SPOTS;
  unsigned int h = (unsigned int)state->spot_count * 1315423911u;
  for (int i = 0; i < limit; i++) {
    const DxSpot *sp = &state->spots[i];
    for (const char *p = sp->callsign; *p; p++)
      h = h * 33u + (unsigned char)*p;
    for (const char *p = sp->time_str; *p; p++)
      h = h * 33u + (unsigned char)*p;
    for (const char *p = sp->mode_tag; *p; p++)
      h = h * 33u + (unsigned char)*p;
    h = h * 33u + (unsigned int)sp->wpm;
    h = h * 33u + (unsigned int)sp->snr_db;
  }
  return (int)(h & 0x7fffffff);
}

static void rebuild_spots_panel(UiChannels *ch, int has_rf) {
  DecoderState *state = ch->state;
  int total = state->spot_count;
  int limit = (total < MAX_SPOTS) ? total : MAX_SPOTS;

  DxSpot copy[MAX_SPOTS];
  int order[MAX_SPOTS];
  for (int k = 0; k < limit; k++) {
    int slot =
        (total <= MAX_SPOTS) ? (limit - 1 - k) : ((total - 1 - k) % MAX_SPOTS);
    if (slot < 0)
      slot += MAX_SPOTS;
    copy[k] = state->spots[slot];
    order[k] = slot;
  }

  char hdr_buf[32];
  snprintf(hdr_buf, sizeof(hdr_buf), "Spots (%d)", limit);
  gtk_label_set_text(GTK_LABEL(ch->spots_count_lbl), hdr_buf);
  for (int k = 0; k < MAX_SPOTS; k++) {
    if (k >= limit || copy[k].callsign[0] == '\0') {
      if (gtk_widget_get_visible(ch->spot_rows[k]))
        gtk_widget_set_visible(ch->spot_rows[k], FALSE);
      ch->last_spot_markup[k][0] = '\0';
      ch->last_spot_slot[k] = -1;
      continue;
    }
    const DxSpot *sp = &copy[k];
    char *esc_call = g_markup_escape_text(sp->callsign, -1);
    char *esc_time = g_markup_escape_text(sp->time_str, -1);
    char *esc_tag = g_markup_escape_text(sp->mode_tag, -1);

    char freq_str[24];
    if (has_rf)
      snprintf(freq_str, sizeof(freq_str), "%.1f",
               state->dial_khz + (sp->freq_hz / 1000.0));
    else
      snprintf(freq_str, sizeof(freq_str), "%.0f", sp->freq_hz);

    char markup[320];
    const char *call_col = sp->in_db ? "#7ee787" : "#79c0ff";
    const char *star = sp->in_db ? "*" : "";
    const char *tag_col = (strcmp(sp->mode_tag, "TEST") == 0) ? "#ffa657" : "#a5d6ff";
    snprintf(markup, sizeof(markup),
             "<span foreground='#8b949e'>%s</span> "
             "<span foreground='%s' weight='bold'>%s%s</span> "
             "<span foreground='#e6edf3'>%s</span> "
             "<span foreground='#56d364'>%ddB</span> "
             "<span foreground='#d29922'>%dWPM</span> "
             "<span foreground='%s'>%s</span>",
             esc_time, call_col, esc_call, star, freq_str, sp->snr_db, sp->wpm,
             tag_col, esc_tag);

    g_free(esc_call);
    g_free(esc_time);
    g_free(esc_tag);

    if (strcmp(ch->last_spot_markup[k], markup) != 0) {
      gtk_label_set_markup(GTK_LABEL(ch->spot_lbls[k]), markup);
      snprintf(ch->last_spot_markup[k], sizeof(ch->last_spot_markup[k]), "%s", markup);
    }
    if (ch->last_spot_slot[k] != order[k]) {
      g_object_set_data(G_OBJECT(ch->spot_rows[k]), "spot-idx",
                        GINT_TO_POINTER(order[k]));
      ch->last_spot_slot[k] = order[k];
    }
    if (!gtk_widget_get_visible(ch->spot_rows[k]))
      gtk_widget_set_visible(ch->spot_rows[k], TRUE);
  }
}

UiChannels *ui_channels_create(GtkWidget *parent, DecoderState *state) {
  UiChannels *ch = g_new0(UiChannels, 1);
  ch->state = state;
  ch->last_spot_sig = -1;
  ch->last_spot_has_rf = -1;
  ch->last_mon_hz = -1.0;

  GtkCssProvider *mon_css = gtk_css_provider_new();
  gtk_css_provider_load_from_string(
      mon_css,
      ".channel-row-monitored {"
      "  background-color: rgba(255, 158, 44, 0.16);"
      "  border-left: 3px solid #ff9e2c;"
      "  border-radius: 4px;"
      "  padding-left: 5px;"
      "}");
  gtk_style_context_add_provider_for_display(
      gdk_display_get_default(), GTK_STYLE_PROVIDER(mon_css),
      GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
  g_object_unref(mon_css);

  GtkWidget *paned = gtk_paned_new(GTK_ORIENTATION_HORIZONTAL);
  gtk_widget_set_vexpand(paned, TRUE);
  gtk_widget_set_margin_start(paned, 8);
  gtk_widget_set_margin_end(paned, 8);
  gtk_paned_set_position(GTK_PANED(paned), 700);
  g_object_set_data_full(G_OBJECT(paned), "ch-data", ch, g_free);
  gtk_box_append(GTK_BOX(parent), paned);

  GtkWidget *left_scroll = gtk_scrolled_window_new();
  ch->left_scroll = left_scroll;
  gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(left_scroll),
                                 GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
  gtk_widget_set_hexpand(left_scroll, TRUE);
  gtk_widget_set_vexpand(left_scroll, TRUE);
  gtk_paned_set_start_child(GTK_PANED(paned), left_scroll);
  gtk_paned_set_resize_start_child(GTK_PANED(paned), TRUE);
  gtk_paned_set_shrink_start_child(GTK_PANED(paned), TRUE);

  GtkWidget *rows_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
  ch->rows_box = rows_box;
  gtk_widget_set_margin_end(rows_box, 6);
  gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(left_scroll), rows_box);

  for (int i = 0; i < MAX_UI_ROWS; i++) {
    ch->station_idx[i] = -1;
    ch->station_track_id[i] = -1;
    ch->cache[i].was_active = -1;
    ch->cache[i].last_monitored = -1;
    ch->slot_ctx[i].owner = ch;
    ch->slot_ctx[i].row = i;

    GtkWidget *row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    ch->row_box[i] = row;
    gtk_widget_add_css_class(row, "channel-row");

    ch->freq[i] = gtk_label_new("");
    gtk_widget_set_size_request(ch->freq[i], 138, -1);
    gtk_label_set_xalign(GTK_LABEL(ch->freq[i]), 0.0f);

    ch->wpm[i] = gtk_label_new("");
    gtk_widget_set_size_request(ch->wpm[i], 62, -1);

    ch->snr[i] = gtk_label_new("");
    gtk_widget_set_size_request(ch->snr[i], 54, -1);

    ch->tx[i] = gtk_label_new("");
    gtk_widget_set_size_request(ch->tx[i], 48, -1);

    ch->cond[i] = gtk_label_new("");
    gtk_widget_set_size_request(ch->cond[i], 38, -1);

    ch->sym[i] = gtk_label_new("");
    gtk_widget_set_size_request(ch->sym[i], 65, -1);
    gtk_label_set_xalign(GTK_LABEL(ch->sym[i]), 0.0f);

    ch->text[i] = gtk_label_new("");
    gtk_widget_set_hexpand(ch->text[i], TRUE);
    gtk_label_set_xalign(GTK_LABEL(ch->text[i]), 0.0f);
    gtk_label_set_ellipsize(GTK_LABEL(ch->text[i]), PANGO_ELLIPSIZE_START);

    ch->drop[i] = gtk_button_new_with_label("×");
    gtk_widget_set_sensitive(ch->drop[i], FALSE);
    g_signal_connect(ch->drop[i], "clicked", G_CALLBACK(on_drop_track_clicked),
                     &ch->slot_ctx[i]);

    gtk_box_append(GTK_BOX(row), ch->freq[i]);
    gtk_box_append(GTK_BOX(row), ch->wpm[i]);
    gtk_box_append(GTK_BOX(row), ch->snr[i]);
    gtk_box_append(GTK_BOX(row), ch->tx[i]);
    gtk_box_append(GTK_BOX(row), ch->cond[i]);
    gtk_box_append(GTK_BOX(row), ch->sym[i]);
    gtk_box_append(GTK_BOX(row), ch->text[i]);
    gtk_box_append(GTK_BOX(row), ch->drop[i]);
    gtk_box_append(GTK_BOX(rows_box), row);
  }

  GtkWidget *spots_frame = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
  gtk_widget_add_css_class(spots_frame, "spots-panel");
  gtk_widget_set_size_request(spots_frame, 420, -1);
  gtk_widget_set_margin_start(spots_frame, 6);
  gtk_paned_set_end_child(GTK_PANED(paned), spots_frame);
  gtk_paned_set_resize_end_child(GTK_PANED(paned), FALSE);
  gtk_paned_set_shrink_end_child(GTK_PANED(paned), FALSE);

  GtkWidget *spots_hdr = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
  gtk_widget_add_css_class(spots_hdr, "spots-header");
  ch->spots_count_lbl = gtk_label_new("Spots (0)");
  gtk_label_set_xalign(GTK_LABEL(ch->spots_count_lbl), 0.0f);
  gtk_widget_set_hexpand(ch->spots_count_lbl, TRUE);
  gtk_box_append(GTK_BOX(spots_hdr), ch->spots_count_lbl);

  GtkWidget *clear_spots_btn = gtk_button_new_with_label("Clear");
  gtk_widget_set_tooltip_text(clear_spots_btn, "Clear DX spots list");
  g_signal_connect(clear_spots_btn, "clicked",
                   G_CALLBACK(on_clear_spots_clicked), ch);
  gtk_box_append(GTK_BOX(spots_hdr), clear_spots_btn);
  gtk_box_append(GTK_BOX(spots_frame), spots_hdr);
  GtkWidget *spots_scroll = gtk_scrolled_window_new();
  gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(spots_scroll),
                                 GTK_POLICY_EXTERNAL, GTK_POLICY_AUTOMATIC);
  gtk_widget_set_vexpand(spots_scroll, TRUE);
  gtk_box_append(GTK_BOX(spots_frame), spots_scroll);
  ch->spots_list = gtk_list_box_new();
  gtk_list_box_set_selection_mode(GTK_LIST_BOX(ch->spots_list),
                                  GTK_SELECTION_SINGLE);
  gtk_widget_set_tooltip_text(ch->spots_list,
                              "Click any spot to tune monitor audio");
  g_signal_connect(ch->spots_list, "row-activated",
                   G_CALLBACK(on_spot_row_activated), ch);
  for (int k = 0; k < MAX_SPOTS; k++) {
    ch->last_spot_slot[k] = -1;
    GtkWidget *row_box = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    gtk_widget_set_margin_start(row_box, 4);
    gtk_widget_set_margin_end(row_box, 4);
    gtk_widget_set_margin_top(row_box, 2);
    gtk_widget_set_margin_bottom(row_box, 2);
    ch->spot_lbls[k] = gtk_label_new(NULL);
    gtk_label_set_xalign(GTK_LABEL(ch->spot_lbls[k]), 0.0f);
    gtk_widget_set_hexpand(ch->spot_lbls[k], TRUE);
    gtk_box_append(GTK_BOX(row_box), ch->spot_lbls[k]);
    ch->spot_rows[k] = gtk_list_box_row_new();
    gtk_list_box_row_set_child(GTK_LIST_BOX_ROW(ch->spot_rows[k]), row_box);
    gtk_widget_set_visible(ch->spot_rows[k], FALSE);
    gtk_list_box_append(GTK_LIST_BOX(ch->spots_list), ch->spot_rows[k]);
  }
  gtk_scrolled_window_set_child(GTK_SCROLLED_WINDOW(spots_scroll),
                                ch->spots_list);
  return ch;
}

void ui_channels_update(UiChannels *ch) {
  if (!ch || !ch->state)
    return;
  DecoderState *state = ch->state;
  int has_rf = (state->dial_khz > 0.0), sorted_idx[MAX_STATIONS];
  int active_count = get_sorted_verified_stations(state, sorted_idx);
  double mon_hz = state->monitor_hz;
  double bw_hz = (state->monitor_bw_hz >= 40.0 && state->monitor_bw_hz <= 1000.0)
                     ? state->monitor_bw_hz
                     : 150.0;
  double half_bw = bw_hz * 0.5;
  for (int i = 0; i < MAX_UI_ROWS; i++) {
    RowCache *rc = &ch->cache[i];
    if (i < active_count) {
      int st_idx = sorted_idx[i];
      const StationTracker *st = &state->stations[st_idx];
      ch->station_idx[i] = st_idx;
      ch->station_track_id[i] = st->track_id;
      int ver = st->verified ? 1 : 0;
      double rf_khz = state->dial_khz + (st->kf_freq_hz / 1000.0);
      long long freq_key =
          has_rf ? llround(rf_khz * 100.0) : llround(st->kf_freq_hz * 10.0);
      int wpm =
          (int)((st->est_dot_ms > 1.0 ? (1200.0 / st->est_dot_ms) : 20.0) +
                0.5);
      int b = (st->tracked_bin >= 0 && st->tracked_bin < NUM_BINS)
                  ? st->tracked_bin
                  : 0;
      double nf = (state->local_noise_floor[b] > 1e-6)
                      ? state->local_noise_floor[b]
                      : st->env_low;
      double snr_ratio = (nf > 1e-6) ? (st->env_high / nf) : 1.0;
      int snr_db =
          (snr_ratio > 1.0) ? (int)(20.0 * log10(snr_ratio) - 12.0 + 0.5) : 1;
      snr_db = (snr_db < 1) ? 1 : ((snr_db > 60) ? 60 : snr_db);
      double contrast =
          (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
      int has_qrn =
          (state->qrn_hold_frames > 0) ||
          (state->avg_noise_floor > 0.05 &&
           (st->env_low > state->avg_noise_floor * 1.45 ||
            state->local_noise_floor[b] > state->avg_noise_floor * 1.55));
      int cond = st->qrm_collision
                     ? 1
                     : (has_qrn ? 4
                                : (fabs(st->kf_drift_hz_s) >= 1.2
                                       ? 2
                                       : ((contrast > 6.5 &&
                                           st->last_frame_snr < contrast * 0.45)
                                              ? 3
                                              : 0)));
      if (rc->was_active != 1 || rc->last_has_rf != has_rf ||
          rc->last_freq_key != freq_key || rc->last_ver != ver) {
        char fbuf[40], fmarkup[128];
        snprintf(fbuf, sizeof(fbuf),
                 has_rf ? "[%d] %8.2f kHz" : "[%d] %6.1f Hz", i + 1,
                 has_rf ? rf_khz : st->kf_freq_hz);
        if (ver) {
          gtk_label_set_text(GTK_LABEL(ch->freq[i]), fbuf);
        } else {
          snprintf(fmarkup, sizeof(fmarkup),
                   "<span foreground='#d29922'>%s</span>", fbuf);
          gtk_label_set_markup(GTK_LABEL(ch->freq[i]), fmarkup);
        }
        rc->last_has_rf = has_rf;
        rc->last_freq_key = freq_key;
      }
      if (rc->was_active != 1 || rc->last_wpm != wpm) {
        char wbuf[24];
        snprintf(wbuf, sizeof(wbuf), "%2d WPM", wpm);
        gtk_label_set_text(GTK_LABEL(ch->wpm[i]), wbuf);
        rc->last_wpm = wpm;
      }
      if (rc->was_active != 1 || rc->last_snr != snr_db) {
        char sbuf[64];
        const char *col = (snr_db >= 15)
                              ? "#79c0ff"
                              : ((snr_db >= 6) ? "#c9d1d9" : "#d29922");
        snprintf(sbuf, sizeof(sbuf), "<span foreground='%s'>%2d dB</span>", col,
                 snr_db);
        gtk_label_set_markup(GTK_LABEL(ch->snr[i]), sbuf);
        rc->last_snr = snr_db;
      }
      if (rc->was_active != 1 || rc->last_tx != st->is_tone_active) {
        gtk_label_set_markup(GTK_LABEL(ch->tx[i]),
                             st->is_tone_active ? "● TX" : "○ --");
        rc->last_tx = st->is_tone_active;
      }
      if (rc->was_active != 1 || rc->last_cond != cond) {
        static const char *k_cm[5] = {"CLR", "QRM", "DRF", "QSB", "QRN"};
        gtk_label_set_markup(GTK_LABEL(ch->cond[i]), k_cm[cond]);
        rc->last_cond = cond;
      }
      if (rc->was_active != 1 ||
          strcmp(rc->last_sym, st->current_symbol) != 0) {
        gtk_label_set_text(GTK_LABEL(ch->sym[i]), st->current_symbol);
        snprintf(rc->last_sym, sizeof(rc->last_sym), "%s", st->current_symbol);
      }
      if (rc->was_active != 1 || strcmp(rc->last_text, st->rolling_text) != 0 ||
          rc->last_ver != ver) {
        char markup[2048];
        if (!ver && st->rolling_text[0] == '\0') {
          snprintf(
              markup, sizeof(markup),
              "<span foreground='#8b949e' style='italic'>acquiring...</span>");
        } else if (!ver) {
          char inner[1800];
          format_highlighted_markup(st->rolling_text, inner, sizeof(inner));
          snprintf(markup, sizeof(markup),
                   "<span foreground='#d29922'>%s</span>", inner);
        } else {
          format_highlighted_markup(st->rolling_text, markup, sizeof(markup));
        }
        gtk_label_set_markup(GTK_LABEL(ch->text[i]), markup);
        snprintf(rc->last_text, sizeof(rc->last_text), "%s", st->rolling_text);
      }
      rc->last_ver = ver;
      int in_passband =
          (isfinite(mon_hz) && fabs(st->kf_freq_hz - mon_hz) <= half_bw) ? 1
                                                                        : 0;
      if (rc->last_monitored != in_passband && ch->row_box[i]) {
        if (in_passband)
          gtk_widget_add_css_class(ch->row_box[i], "channel-row-monitored");
        else
          gtk_widget_remove_css_class(ch->row_box[i], "channel-row-monitored");
        rc->last_monitored = in_passband;
      }
      if (rc->was_active != 1) {
        gtk_widget_set_sensitive(ch->drop[i], TRUE);
        rc->was_active = 1;
      }
    } else if (rc->was_active != 0 || rc->last_has_rf != has_rf) {
      ch->station_idx[i] = -1;
    ch->station_track_id[i] = -1;
      char fbuf[40];
      snprintf(fbuf, sizeof(fbuf),
               has_rf ? "[%d]  ----.-- kHz" : "[%d]  ---.- Hz", i + 1);
      gtk_label_set_text(GTK_LABEL(ch->freq[i]), fbuf);
      gtk_label_set_text(GTK_LABEL(ch->wpm[i]), "-- WPM");
      gtk_label_set_markup(GTK_LABEL(ch->snr[i]), "-- dB");
      gtk_label_set_markup(GTK_LABEL(ch->tx[i]), "○ --");
      gtk_label_set_markup(GTK_LABEL(ch->cond[i]), "---");
      gtk_label_set_text(GTK_LABEL(ch->sym[i]), "");
      gtk_label_set_text(GTK_LABEL(ch->text[i]), "");
      gtk_widget_set_sensitive(ch->drop[i], FALSE);
      rc->last_sym[0] = '\0';
      rc->last_text[0] = '\0';
      rc->last_has_rf = has_rf;
      if (rc->last_monitored != 0 && ch->row_box[i]) {
        gtk_widget_remove_css_class(ch->row_box[i], "channel-row-monitored");
        rc->last_monitored = 0;
      }
      rc->last_ver = -1;
      rc->was_active = 0;
    }
  }
  if (isfinite(mon_hz) && fabs(mon_hz - ch->last_mon_hz) > 0.5) {
    int best_row = -1;
    double best_df = 120.0;
    for (int i = 0; i < active_count && i < MAX_UI_ROWS; i++) {
      double df = fabs(state->stations[sorted_idx[i]].kf_freq_hz - mon_hz);
      if (df <= best_df) {
        best_df = df;
        best_row = i;
      }
    }
    if (best_row >= 0 && ch->left_scroll && ch->rows_box &&
        ch->row_box[best_row]) {
      GtkAdjustment *vadj = gtk_scrolled_window_get_vadjustment(
          GTK_SCROLLED_WINDOW(ch->left_scroll));
      if (vadj) {
        double lower = gtk_adjustment_get_lower(vadj);
        double upper = gtk_adjustment_get_upper(vadj);
        double page = gtk_adjustment_get_page_size(vadj);
        graphene_rect_t bounds;
        double row_mid = 0.0;
        if (gtk_widget_compute_bounds(ch->row_box[best_row], ch->rows_box,
                                      &bounds)) {
          row_mid = (double)bounds.origin.y + (double)bounds.size.height * 0.5;
        } else {
          double row_h = (upper - lower) / (double)MAX_UI_ROWS;
          row_mid = ((double)best_row + 0.5) * row_h;
        }
        double target = row_mid - page * 0.5;
        double max_val = (upper > page) ? (upper - page) : lower;
        if (target < lower)
          target = lower;
        if (target > max_val)
          target = max_val;
        gtk_adjustment_set_value(vadj, target);
        ch->last_mon_hz = mon_hz;
      }
    } else if (active_count > 0) {
      ch->last_mon_hz = mon_hz;
    }
  }

  int sig = compute_spots_sig(state);
  if (sig != ch->last_spot_sig || has_rf != ch->last_spot_has_rf) {
    rebuild_spots_panel(ch, has_rf);
    ch->last_spot_sig = sig;
    ch->last_spot_has_rf = has_rf;
  }
}
