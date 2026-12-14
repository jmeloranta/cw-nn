#define _POSIX_C_SOURCE 200809L
#include "ui_export.h"
#include "ui_markup.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static int write_decode_report(DecoderState *state, const char *filepath) {
  if (!state || !filepath)
    return 0;
  FILE *f = fopen(filepath, "w");
  if (!f)
    return 0;

  ma_mutex_lock(&state->state_mutex);

  time_t now = time(NULL);
  struct tm tm_buf;
  char ts[32] = "Unknown";
  if (localtime_r(&now, &tm_buf)) {
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm_buf);
  }

  double eff_sql = state->squelch_snr +
                   (state->auto_squelch ? state->dyn_squelch_offset : 0.0);
  if (eff_sql > 15.0)
    eff_sql = 15.0;

  fprintf(f, "================================================================="
             "=======\n");
  fprintf(f, " MULTI-CHANNEL CW SKIMMER - DECODE REPORT\n");
  fprintf(f, "================================================================="
             "=======\n");
  fprintf(f, " Generated     : %s\n", ts);
  fprintf(f, " Audio Source  : %s\n", state->source_name);
  if (state->dial_khz > 0.0) {
    fprintf(f, " VFO Dial      : %.3f kHz (USB)\n", state->dial_khz);
  }
  fprintf(f, " Input Peak    : %.1f dBFS\n", state->peak_dbfs);
  fprintf(f, " Noise Floor   : %.3f\n", state->avg_noise_floor);
  fprintf(f,
          " Squelch SNR   : %.1f (Base: %.1f, Auto Offset: +%.1f, Mode: %s)\n",
          eff_sql, state->squelch_snr, state->dyn_squelch_offset,
          state->auto_squelch ? "AUTO" : "MANUAL");
  fprintf(f, " NB Blanked    : %lu frames\n", state->nb_blanked_frames);
  fprintf(f, " Text Log File : %s\n", state->log_path);
  fprintf(f, " Spot CSV File : %s\n", state->csv_path);
  fprintf(f, "================================================================="
             "=======\n\n");

  int sorted_idx[MAX_STATIONS];
  int active_count = get_sorted_verified_stations(state, sorted_idx);

  fprintf(f, "ACTIVE DECODED CHANNELS (%d)\n", active_count);
  fprintf(f, "-----------------------------------------------------------------"
             "-------\n");
  if (active_count == 0) {
    fprintf(f, " (No active verified stations)\n");
  } else {
    for (int i = 0; i < active_count; i++) {
      const StationTracker *st = &state->stations[sorted_idx[i]];
      double wpm = (st->est_dot_ms > 1.0) ? (1200.0 / st->est_dot_ms) : 20.0;
      double contrast =
          (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;

      const char *cond = "CLR";
      if (st->qrm_collision)
        cond = "QRM";
      else if (fabs(st->kf_drift_hz_s) >= 1.2)
        cond = "DRF";
      else if (contrast > 6.5 && st->last_frame_snr < contrast * 0.45)
        cond = "QSB";

      if (state->dial_khz > 0.0) {
        double rf_khz = state->dial_khz + (st->kf_freq_hz / 1000.0);
        fprintf(f,
                " [%d] TRK %02d | %8.3f kHz (%6.1f Hz) | %2.0f WPM | %s | "
                "Drift: %+.2f Hz/s\n",
                i + 1, st->track_id, rf_khz, st->kf_freq_hz, wpm, cond,
                st->kf_drift_hz_s);
      } else {
        fprintf(
            f,
            " [%d] TRK %02d | %6.1f Hz | %2.0f WPM | %s | Drift: %+.2f Hz/s\n",
            i + 1, st->track_id, st->kf_freq_hz, wpm, cond, st->kf_drift_hz_s);
      }

      int log_len = st->log_idx;
      if (log_len > (int)sizeof(st->log_buf))
        log_len = (int)sizeof(st->log_buf);
      if (log_len > 0) {
        fprintf(f, "     Session Text : %.*s\n", log_len, st->log_buf);
      }
      fprintf(f, "     Rolling View : %s\n\n", st->rolling_text);
    }
  }

  int total = (state->spot_count < 0) ? 0 : state->spot_count;
  int spot_total = (total > MAX_SPOTS) ? MAX_SPOTS : total;

  fprintf(f, "CAPTURED DX SPOTS (%d)\n", spot_total);
  fprintf(f, "-----------------------------------------------------------------"
             "-------\n");
  if (spot_total == 0) {
    fprintf(f, " (No DX spots recorded yet)\n");
  } else {
    for (int i = 0; i < spot_total; i++) {
      int slot =
          (total <= MAX_SPOTS) ? i : ((total - spot_total + i) % MAX_SPOTS);
      const DxSpot *sp = &state->spots[slot];
      if (state->dial_khz > 0.0) {
        fprintf(f, " %s | %-10s %s | %8.3f kHz | %2d WPM | %2d dB SNR | %s\n",
                sp->time_str, sp->callsign, sp->in_db ? "[SCP]" : "     ",
                state->dial_khz + (sp->freq_hz / 1000.0), sp->wpm, sp->snr_db,
                sp->mode_tag);
      } else {
        fprintf(f, " %s | %-10s %s | %6.1f Hz | %2d WPM | %2d dB SNR | %s\n",
                sp->time_str, sp->callsign, sp->in_db ? "[SCP]" : "     ",
                sp->freq_hz, sp->wpm, sp->snr_db, sp->mode_tag);
      }
    }
  }

  const char *slash = strrchr(filepath, '/');
  const char *base = slash ? (slash + 1) : filepath;
  snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
           "Exported report: %s", base);

  ma_mutex_unlock(&state->state_mutex);
  fclose(f);
  return 1;
}

static void on_export_dialog_finish(GObject *source, GAsyncResult *res,
                                    gpointer user_data) {
  GtkFileDialog *dialog = GTK_FILE_DIALOG(source);
  DecoderState *state = (DecoderState *)user_data;
  GError *err = NULL;

  GFile *file = gtk_file_dialog_save_finish(dialog, res, &err);
  if (file) {
    char *path = g_file_get_path(file);
    if (path && state) {
      if (!write_decode_report(state, path)) {
        ma_mutex_lock(&state->state_mutex);
        snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
                 "Error: Failed to write decode report");
        ma_mutex_unlock(&state->state_mutex);
      }
    }
    g_free(path);
    g_object_unref(file);
  } else if (err) {
    g_error_free(err);
  }
  g_object_unref(dialog);
}

void ui_export_prompt(GtkWindow *parent, DecoderState *state) {
  if (!state)
    return;

  time_t now = time(NULL);
  struct tm tm_buf;
  char default_name[64];
  if (localtime_r(&now, &tm_buf)) {
    strftime(default_name, sizeof(default_name), "cw_decode_%Y%m%d_%H%M%S.txt",
             &tm_buf);
  } else {
    snprintf(default_name, sizeof(default_name), "cw_decode_report.txt");
  }

  GtkFileDialog *dialog = gtk_file_dialog_new();
  gtk_file_dialog_set_title(dialog, "Export Decode Information");
  gtk_file_dialog_set_initial_name(dialog, default_name);
  gtk_file_dialog_save(dialog, parent, NULL, on_export_dialog_finish, state);
}
