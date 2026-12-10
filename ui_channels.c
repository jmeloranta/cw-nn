#include "ui_channels.h"
#include "morse.h"
#include "ui_markup.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    UiChannels *owner;
    int row;
} DropSlotCtx;
typedef struct {
    int was_active, last_wpm, last_snr, last_tx, last_cond;
    long long last_freq_key;
    char last_sym[16], last_text[TEXT_VIEW_LEN + 1];
} RowCache;

struct UiChannels {
    DecoderState *state;
    GtkWidget *freq[MAX_UI_ROWS], *wpm[MAX_UI_ROWS], *snr[MAX_UI_ROWS], *tx[MAX_UI_ROWS], *cond[MAX_UI_ROWS];
    GtkWidget *sym[MAX_UI_ROWS], *text[MAX_UI_ROWS], *drop[MAX_UI_ROWS];
    int station_idx[MAX_UI_ROWS];
    DropSlotCtx slot_ctx[MAX_UI_ROWS];
    RowCache cache[MAX_UI_ROWS];
};

static void on_drop_track_clicked(GtkButton *btn, gpointer user_data) {
    (void)btn;
    DropSlotCtx *ctx = (DropSlotCtx *)user_data;
    if (!ctx || !ctx->owner || !ctx->owner->state) return;
    UiChannels *ch = ctx->owner;
    ma_mutex_lock(&ch->state->state_mutex);
    int idx = ch->station_idx[ctx->row];
    if (idx >= 0 && idx < MAX_STATIONS && ch->state->stations[idx].active) {
        flush_station_log(ch->state, &ch->state->stations[idx]);
        ch->state->stations[idx].active = 0;
    }
    ma_mutex_unlock(&ch->state->state_mutex);
}

UiChannels *ui_channels_create(GtkWidget *parent, DecoderState *state) {
    UiChannels *ch = g_new0(UiChannels, 1);
    ch->state = state;
    GtkWidget *rows_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
    gtk_widget_set_margin_start(rows_box, 8);
    gtk_widget_set_margin_end(rows_box, 8);
    g_object_set_data_full(G_OBJECT(rows_box), "ch-data", ch, g_free);
    gtk_box_append(GTK_BOX(parent), rows_box);

    for (int i = 0; i < MAX_UI_ROWS; i++) {
        ch->station_idx[i] = -1;
        ch->cache[i].was_active = -1;
        ch->slot_ctx[i].owner = ch;
        ch->slot_ctx[i].row = i;

        GtkWidget *row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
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
        g_signal_connect(ch->drop[i], "clicked", G_CALLBACK(on_drop_track_clicked), &ch->slot_ctx[i]);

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
    return ch;
}

void ui_channels_update(UiChannels *ch) {
    if (!ch || !ch->state) return;
    DecoderState *state = ch->state;
    int has_rf = (state->dial_khz > 0.0), sorted_idx[MAX_STATIONS];
    int active_count = get_sorted_verified_stations(state, sorted_idx);

    for (int i = 0; i < MAX_UI_ROWS; i++) {
        RowCache *rc = &ch->cache[i];
        if (i < active_count) {
            int st_idx = sorted_idx[i];
            ch->station_idx[i] = st_idx;
            const StationTracker *st = &state->stations[st_idx];

            double rf_khz = state->dial_khz + (st->kf_freq_hz / 1000.0);
            long long freq_key = has_rf ? llround(rf_khz * 100.0) : llround(st->kf_freq_hz * 10.0);
            int wpm = (int)((st->est_dot_ms > 1.0 ? (1200.0 / st->est_dot_ms) : 20.0) + 0.5);
            int b = (st->tracked_bin >= 0 && st->tracked_bin < NUM_BINS) ? st->tracked_bin : 0;
            double nf = (state->local_noise_floor[b] > 1e-6) ? state->local_noise_floor[b] : st->env_low;
            double snr_ratio = (nf > 1e-6) ? (st->env_high / nf) : 1.0;
            int snr_db = (snr_ratio > 1.0) ? (int)(20.0 * log10(snr_ratio) - 12.0 + 0.5) : 1;
            snr_db = (snr_db < 1) ? 1 : ((snr_db > 60) ? 60 : snr_db);
            double contrast = (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
            int has_qrn =
                (state->qrn_hold_frames > 0) ||
                (state->avg_noise_floor > 0.05 && (st->env_low > state->avg_noise_floor * 1.45 ||
                                                   state->local_noise_floor[b] > state->avg_noise_floor * 1.55));
            int cond = st->qrm_collision
                           ? 1
                           : (has_qrn ? 4
                                      : (fabs(st->kf_drift_hz_s) >= 1.2
                                             ? 2
                                             : ((contrast > 6.5 && st->last_frame_snr < contrast * 0.45) ? 3 : 0)));

            if (rc->was_active != 1 || rc->last_freq_key != freq_key) {
                char fbuf[40];
                snprintf(fbuf, sizeof(fbuf), has_rf ? "[%d] %8.2f kHz" : "[%d] %6.1f Hz", i + 1,
                         has_rf ? rf_khz : st->kf_freq_hz);
                gtk_label_set_text(GTK_LABEL(ch->freq[i]), fbuf);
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
                const char *col = (snr_db >= 15) ? "#79c0ff" : ((snr_db >= 6) ? "#c9d1d9" : "#d29922");
                snprintf(sbuf, sizeof(sbuf), "<span foreground=\"%s\">%2d dB</span>", col, snr_db);
                gtk_label_set_markup(GTK_LABEL(ch->snr[i]), sbuf);
                rc->last_snr = snr_db;
            }
            if (rc->was_active != 1 || rc->last_tx != st->is_tone_active) {
                gtk_label_set_markup(GTK_LABEL(ch->tx[i]),
                                     st->is_tone_active ? "<span foreground=\"#3fb950\" weight=\"bold\">● TX</span>"
                                                        : "<span foreground=\"#484f58\">○ --</span>");
                rc->last_tx = st->is_tone_active;
            }
            if (rc->was_active != 1 || rc->last_cond != cond) {
                static const char *k_cm[5] = {"<span foreground=\"#7ee787\">CLR</span>",
                                              "<span foreground=\"#ff7b72\" weight=\"bold\">QRM</span>",
                                              "<span foreground=\"#f2cc60\" weight=\"bold\">DRF</span>",
                                              "<span foreground=\"#d2a8ff\" weight=\"bold\">QSB</span>",
                                              "<span foreground=\"#ffa657\" weight=\"bold\">QRN</span>"};
                gtk_label_set_markup(GTK_LABEL(ch->cond[i]), k_cm[cond]);
                rc->last_cond = cond;
            }
            if (rc->was_active != 1 || strcmp(rc->last_sym, st->current_symbol) != 0) {
                gtk_label_set_text(GTK_LABEL(ch->sym[i]), st->current_symbol);
                snprintf(rc->last_sym, sizeof(rc->last_sym), "%s", st->current_symbol);
            }
            if (rc->was_active != 1 || strcmp(rc->last_text, st->rolling_text) != 0) {
                char markup[2048];
                format_highlighted_markup(st->rolling_text, markup, sizeof(markup));
                gtk_label_set_markup(GTK_LABEL(ch->text[i]), markup);
                snprintf(rc->last_text, sizeof(rc->last_text), "%s", st->rolling_text);
            }
            if (rc->was_active != 1) {
                gtk_widget_set_sensitive(ch->drop[i], TRUE);
                rc->was_active = 1;
            }
        } else if (rc->was_active != 0) {
            ch->station_idx[i] = -1;
            char fbuf[40];
            snprintf(fbuf, sizeof(fbuf), has_rf ? "[%d]  ----.-- kHz" : "[%d]  ---.- Hz", i + 1);
            gtk_label_set_text(GTK_LABEL(ch->freq[i]), fbuf);
            gtk_label_set_text(GTK_LABEL(ch->wpm[i]), "-- WPM");
            gtk_label_set_markup(GTK_LABEL(ch->snr[i]), "<span foreground=\"#484f58\">-- dB</span>");
            gtk_label_set_markup(GTK_LABEL(ch->tx[i]), "<span foreground=\"#484f58\">○ --</span>");
            gtk_label_set_markup(GTK_LABEL(ch->cond[i]), "<span foreground=\"#484f58\">---</span>");
            gtk_label_set_text(GTK_LABEL(ch->sym[i]), "");
            gtk_label_set_text(GTK_LABEL(ch->text[i]), "");
            gtk_widget_set_sensitive(ch->drop[i], FALSE);
            rc->last_sym[0] = '\0';
            rc->last_text[0] = '\0';
            rc->was_active = 0;
        }
    }
}
