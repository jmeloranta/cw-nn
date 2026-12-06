#include "ui_toolbar.h"
#include "ui_export.h"
#include "morse.h"
#include <stdio.h>

static const char *k_band_names[] = { "80m", "40m", "30m", "20m", "17m", "15m", "12m", "10m", NULL };
static const double k_band_khz[]  = { 3520.0, 7020.0, 10115.0, 14020.0, 18080.0, 21020.0, 24900.0, 28020.0 };

struct UiToolbar {
    DecoderState *state;
    AudioSession *session;
    GtkWidget *device_dropdown, *band_dropdown, *freq_spin, *gain_spin;
    GtkWidget *level_bar, *level_label, *sql_scale, *sql_value_label, *auto_toggle, *nn_toggle;
    int updating;
};

static void on_export_clicked(GtkButton *btn, gpointer user_data) {
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || !tb->state) return;
    GtkRoot *root = gtk_widget_get_root(GTK_WIDGET(btn));
    ui_export_prompt(GTK_IS_WINDOW(root) ? GTK_WINDOW(root) : NULL, tb->state);
}

static void on_device_changed(GObject *obj, GParamSpec *pspec, gpointer user_data) {
    (void)pspec;
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || tb->updating || !tb->session || !tb->state || tb->state->is_wav_mode) return;
    guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
    if (sel != GTK_INVALID_LIST_POSITION) audio_session_start(tb->session, (int)sel);
}

static void on_band_changed(GObject *obj, GParamSpec *pspec, gpointer user_data) {
    (void)pspec;
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || tb->updating || !tb->freq_spin) return;
    guint sel = gtk_drop_down_get_selected(GTK_DROP_DOWN(obj));
    if (sel < 8) gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->freq_spin), k_band_khz[sel]);
}

static void on_freq_changed(GtkSpinButton *spin, gpointer user_data) {
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || tb->updating || !tb->session) return;
    audio_session_set_freq_khz(tb->session, gtk_spin_button_get_value(spin));
}

static void on_gain_changed(GtkSpinButton *spin, gpointer user_data) {
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || tb->updating || !tb->session) return;
    audio_session_set_gain_db(tb->session, gtk_spin_button_get_value(spin));
}

static void on_squelch_changed(GtkRange *range, gpointer user_data) {
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || tb->updating || !tb->state) return;
    double val = gtk_range_get_value(range);
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->squelch_snr = val;
    ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_auto_toggled(GtkToggleButton *btn, gpointer user_data) {
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || tb->updating || !tb->state) return;
    gboolean active = gtk_toggle_button_get_active(btn);
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->auto_squelch = active ? 1 : 0;
    ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_nn_toggled(GtkToggleButton *btn, gpointer user_data) {
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || tb->updating || !tb->state) return;
    gboolean active = gtk_toggle_button_get_active(btn);
    ma_mutex_lock(&tb->state->state_mutex);
    tb->state->use_nn_decoder = active ? 1 : 0;
    for (int i = 0; i < MAX_STATIONS; i++)
        if (tb->state->stations[i].active) nn_morse_reset(&tb->state->stations[i].nn);
    ma_mutex_unlock(&tb->state->state_mutex);
}

static void on_clear_clicked(GtkButton *btn, gpointer user_data) {
    (void)btn;
    UiToolbar *tb = (UiToolbar *)user_data;
    if (!tb || !tb->state) return;
    ma_mutex_lock(&tb->state->state_mutex);
    for (int i = 0; i < MAX_STATIONS; i++) {
        if (tb->state->stations[i].active) {
            flush_station_log(tb->state, &tb->state->stations[i]);
            tb->state->stations[i].text_len = 0;
            tb->state->stations[i].rolling_text[0] = '\0';
        }
    }
    ma_mutex_unlock(&tb->state->state_mutex);
}

UiToolbar *ui_toolbar_create(GtkWidget *parent, DecoderState *state, AudioSession *session, int *out_default_dev) {
    UiToolbar *tb = g_new0(UiToolbar, 1);
    tb->state = state;
    tb->session = session;

    GtkWidget *bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_widget_add_css_class(bar, "toolbar");
    g_object_set_data_full(G_OBJECT(bar), "tb-data", tb, g_free);
    gtk_box_append(GTK_BOX(parent), bar);

    GtkStringList *dev_list = gtk_string_list_new(NULL);
    int default_dev = 0;
    if (state->is_wav_mode) {
        gtk_string_list_append(dev_list, state->source_name);
    } else {
        int count = audio_session_get_device_count(session);
        for (int i = 0; i < count; i++) {
            int is_def = 0;
            const char *name = audio_session_get_device_name(session, i, &is_def);
            char item[160];
            snprintf(item, sizeof(item), "%s%s", name ? name : "Unknown", is_def ? " (Default)" : "");
            gtk_string_list_append(dev_list, item);
            if (is_def) default_dev = i;
        }
        if (count == 0) gtk_string_list_append(dev_list, "No Capture Devices");
    }
    if (out_default_dev) *out_default_dev = default_dev;

    tb->device_dropdown = gtk_drop_down_new(G_LIST_MODEL(dev_list), NULL);
    gtk_widget_set_size_request(tb->device_dropdown, 185, -1);
    tb->updating = 1;
    gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->device_dropdown), (guint)default_dev);
    tb->updating = 0;
    if (state->is_wav_mode) gtk_widget_set_sensitive(tb->device_dropdown, FALSE);
    g_signal_connect(tb->device_dropdown, "notify::selected", G_CALLBACK(on_device_changed), tb);
    gtk_box_append(GTK_BOX(bar), tb->device_dropdown);

    if (state->rtlsdr_mode) {
        double init_khz = (state->dial_khz > 0.0) ? (state->dial_khz - state->iq_offset_khz + 1.5) : 7020.0;
        guint init_band = 1;
        for (guint b = 0; b < 8; b++) if (init_khz >= k_band_khz[b] - 200.0 && init_khz <= k_band_khz[b] + 500.0) init_band = b;
        tb->band_dropdown = gtk_drop_down_new_from_strings(k_band_names);
        tb->updating = 1;
        gtk_drop_down_set_selected(GTK_DROP_DOWN(tb->band_dropdown), init_band);
        tb->updating = 0;
        g_signal_connect(tb->band_dropdown, "notify::selected", G_CALLBACK(on_band_changed), tb);
        gtk_box_append(GTK_BOX(bar), tb->band_dropdown);

        tb->freq_spin = gtk_spin_button_new_with_range(100.0, 1700000.0, 1.0);
        gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->freq_spin), 1);
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->freq_spin), init_khz);
        g_signal_connect(tb->freq_spin, "value-changed", G_CALLBACK(on_freq_changed), tb);
        gtk_box_append(GTK_BOX(bar), tb->freq_spin);

        gtk_box_append(GTK_BOX(bar), gtk_label_new("Gain:"));
        tb->gain_spin = gtk_spin_button_new_with_range(-1.0, 50.0, 1.0);
        gtk_spin_button_set_digits(GTK_SPIN_BUTTON(tb->gain_spin), 1);
        gtk_spin_button_set_value(GTK_SPIN_BUTTON(tb->gain_spin), (state->rtlsdr_gain_tenths >= 0) ? (state->rtlsdr_gain_tenths / 10.0) : -1.0);
        g_signal_connect(tb->gain_spin, "value-changed", G_CALLBACK(on_gain_changed), tb);
        gtk_box_append(GTK_BOX(bar), tb->gain_spin);
    }

    tb->level_bar = gtk_level_bar_new_for_interval(0.0, 1.0);
    gtk_widget_set_size_request(tb->level_bar, 85, 14);
    gtk_widget_set_valign(tb->level_bar, GTK_ALIGN_CENTER);
    gtk_box_append(GTK_BOX(bar), tb->level_bar);

    tb->level_label = gtk_label_new("-60 dBFS");
    gtk_widget_set_size_request(tb->level_label, 82, -1);
    gtk_box_append(GTK_BOX(bar), tb->level_label);

    gtk_box_append(GTK_BOX(bar), gtk_label_new("SQL:"));
    tb->sql_scale = gtk_scale_new_with_range(GTK_ORIENTATION_HORIZONTAL, 2.0, 15.0, 0.2);
    gtk_widget_set_size_request(tb->sql_scale, 100, -1);
    tb->updating = 1;
    gtk_range_set_value(GTK_RANGE(tb->sql_scale), state->squelch_snr);
    tb->updating = 0;
    g_signal_connect(tb->sql_scale, "value-changed", G_CALLBACK(on_squelch_changed), tb);
    gtk_box_append(GTK_BOX(bar), tb->sql_scale);

    tb->sql_value_label = gtk_label_new("3.8 (AUTO)");
    gtk_widget_set_size_request(tb->sql_value_label, 85, -1);
    gtk_box_append(GTK_BOX(bar), tb->sql_value_label);

    tb->auto_toggle = gtk_toggle_button_new_with_label("Auto SQL");
    tb->updating = 1;
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->auto_toggle), state->auto_squelch != 0);
    tb->updating = 0;
    g_signal_connect(tb->auto_toggle, "toggled", G_CALLBACK(on_auto_toggled), tb);
    gtk_box_append(GTK_BOX(bar), tb->auto_toggle);

    int has_nn = nn_morse_weights_loaded();
    tb->nn_toggle = gtk_toggle_button_new_with_label("NN+Vit");
    tb->updating = 1;
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(tb->nn_toggle), has_nn && state->use_nn_decoder != 0);
    tb->updating = 0;
    gtk_widget_set_sensitive(tb->nn_toggle, has_nn != 0);
    g_signal_connect(tb->nn_toggle, "toggled", G_CALLBACK(on_nn_toggled), tb);
    gtk_box_append(GTK_BOX(bar), tb->nn_toggle);

    GtkWidget *clear_btn = gtk_button_new_with_label("Clear");
    g_signal_connect(clear_btn, "clicked", G_CALLBACK(on_clear_clicked), tb);
    gtk_box_append(GTK_BOX(bar), clear_btn);

    GtkWidget *export_btn = gtk_button_new_with_label("Export Info");
    g_signal_connect(export_btn, "clicked", G_CALLBACK(on_export_clicked), tb);
    gtk_box_append(GTK_BOX(bar), export_btn);
    return tb;
}

void ui_toolbar_update(UiToolbar *tb) {
    if (!tb || !tb->state) return;
    DecoderState *state = tb->state;
    double disp_sql = state->squelch_snr + (state->auto_squelch ? state->dyn_squelch_offset : 0.0);
    if (disp_sql > 15.0) disp_sql = 15.0;

    char sql_buf[32];
    snprintf(sql_buf, sizeof(sql_buf), "%.1f (%s)", disp_sql, state->auto_squelch ? "AUTO" : "MAN");
    gtk_label_set_text(GTK_LABEL(tb->sql_value_label), sql_buf);

    double lvl_db = state->peak_dbfs;
    if (lvl_db < -60.0) lvl_db = -60.0;
    if (lvl_db > 0.0) lvl_db = 0.0;
    gtk_level_bar_set_value(GTK_LEVEL_BAR(tb->level_bar), (lvl_db + 60.0) / 60.0);

    char db_buf[64];
    if (state->clip_hold_frames > 0 || lvl_db >= -1.0)
      snprintf(db_buf, sizeof(db_buf), "CLIP (%.0f dB)", lvl_db);
    else if (lvl_db < -48.0)
      snprintf(db_buf, sizeof(db_buf), "LOW (%.0f dB)", lvl_db);
    else
      snprintf(db_buf, sizeof(db_buf), "%.0f dBFS", lvl_db);
    gtk_label_set_markup(GTK_LABEL(tb->level_label), db_buf);
}
