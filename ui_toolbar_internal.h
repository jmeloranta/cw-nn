#ifndef UI_TOOLBAR_INTERNAL_H
#define UI_TOOLBAR_INTERNAL_H

#include "ui_toolbar.h"

struct UiToolbar {
  DecoderState *state;
  AudioSession *session;
  GtkWidget *source_btn, *device_dropdown, *band_dropdown, *freq_spin,
      *gain_dropdown, *width_dropdown;
  GtkWidget *level_bar, *level_label, *rx_label, *rx_bw_label, *sql_scale, *sql_value_label,
      *auto_toggle, *nb_toggle, *nn_toggle, *wpm_toggle, *rec_toggle, *ann_box, *ann_entry;
  /* Source popover widgets */
  GtkWidget *source_popover, *wav_path_entry, *wav_iq_check, *rtl_idx_spin,
      *rtl_direct_dd, *rtl_ppm_spin, *rtltcp_entry, *kiwi_host_entry,
      *kiwi_pwd_entry;
  GtkWidget *spy_host_entry;
  GtkWidget *spy_int16_check;
  /* Settings popover widgets */
  GtkWidget *mon_check, *mon_hz_spin, *mon_bw_dd, *strict_check, *nb_level_spin,
      *vfo_spin, *width_spin, *iq_off_spin, *telnet_port_spin, *telnet_toggle,
      *db_entry, *db_status, *mode_dd, *mode_status, *hamdb_check,
      *hamdb_status;
  int updating, gains_synced;
  GtkWidget *call_entry;
};

void ui_toolbar_apply_width_khz(DecoderState *state, double w_khz);
void ui_toolbar_set_status_banner(DecoderState *state, const char *msg);
void ui_toolbar_refresh_source_bar(UiToolbar *tb, int default_dev);

GtkWidget *ui_toolbar_build_source_button(UiToolbar *tb);
GtkWidget *ui_toolbar_build_settings_button(UiToolbar *tb);

#endif // UI_TOOLBAR_INTERNAL_H
