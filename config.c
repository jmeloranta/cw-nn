#define _POSIX_C_SOURCE 200809L
#include "config.h"
#include "online_verify.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static void ensure_parent_dir(const char *filepath) {
  char dir[512];
  snprintf(dir, sizeof(dir), "%s", filepath);
  char *slash = strrchr(dir, '/');
  if (!slash || slash == dir)
    return;
  *slash = '\0';
  for (char *p = dir + 1; *p; p++) {
    if (*p == '/') {
      *p = '\0';
      (void)mkdir(dir, 0755);
      *p = '/';
    }
  }
  (void)mkdir(dir, 0755);
}

static int parse_int(const char *s, int *out) {
  char *end = NULL;
  errno = 0;
  long v = strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v < INT_MIN || v > INT_MAX)
    return 0;
  *out = (int)v;
  return 1;
}

static int parse_double(const char *s, double *out) {
  char *end = NULL;
  errno = 0;
  double v = strtod(s, &end);
  if (errno != 0 || end == s || *end != '\0' || !isfinite(v))
    return 0;
  *out = v;
  return 1;
}

static void set_upper_call(DecoderState *st, const char *src) {
  size_t j = 0;
  while (src && src[j] && j + 1 < sizeof(st->my_call)) {
    unsigned char ch = (unsigned char)src[j];
    st->my_call[j++] = (char)((ch >= 'a' && ch <= 'z') ? (ch - 'a' + 'A') : ch);
  }
  st->my_call[j] = '\0';
}

void config_init_default_path(DecoderState *state) {
  if (!state)
    return;
  const char *home = getenv("HOME");
  if (home && home[0])
    snprintf(state->config_path, sizeof(state->config_path),
             "%s/.config/cwskimmer.conf", home);
  else
    snprintf(state->config_path, sizeof(state->config_path), "cwskimmer.conf");
}

void config_set_path(DecoderState *state, const char *path) {
  if (!state || !path || !path[0])
    return;
  snprintf(state->config_path, sizeof(state->config_path), "%s", path);
}

int config_load(DecoderState *state) {
  if (!state || !state->config_path[0])
    return -1;
  FILE *fp = fopen(state->config_path, "r");
  if (!fp)
    return -1;

  char line[1024];
  int iv = 0;
  double dv = 0.0;
  while (fgets(line, sizeof(line), fp)) {
    line[strcspn(line, "\r\n")] = '\0';
    if (line[0] == '\0' || line[0] == '#')
      continue;
    char *eq = strchr(line, '=');
    if (!eq)
      continue;
    *eq = '\0';
    const char *key = line;
    const char *val = eq + 1;

    if (strcmp(key, "call") == 0) {
      set_upper_call(state, val);
    } else if (strcmp(key, "telnet_port") == 0 && parse_int(val, &iv) &&
               iv >= 0 && iv <= 65535) {
      state->telnet_port = iv;
    } else if (strcmp(key, "strict_db") == 0 && parse_int(val, &iv)) {
      state->strict_db = iv ? 1 : 0;
    } else if (strcmp(key, "hamdb_verify") == 0 && parse_int(val, &iv)) {
      online_verify_set_enabled(iv ? 1 : 0);
    } else if (strcmp(key, "db_path") == 0 && val[0]) {
      snprintf(state->db_path, sizeof(state->db_path), "%s", val);
    } else if (strcmp(key, "mode") == 0 && val[0]) {
      snprintf(state->mode_name, sizeof(state->mode_name), "%s", val);
    } else if (strcmp(key, "lua_path") == 0 && val[0]) {
      snprintf(state->lua_path, sizeof(state->lua_path), "%s", val);
    } else if (strcmp(key, "ctc_weights") == 0 && val[0]) {
      snprintf(state->ctc_weights_path, sizeof(state->ctc_weights_path), "%s", val);
    } else if (strcmp(key, "log_path") == 0 && val[0]) {
      snprintf(state->log_path, sizeof(state->log_path), "%s", val);
    } else if (strcmp(key, "csv_path") == 0 && val[0]) {
      snprintf(state->csv_path, sizeof(state->csv_path), "%s", val);
    } else if (strcmp(key, "squelch_snr") == 0 && parse_double(val, &dv)) {
      state->squelch_snr = fmin(15.0, fmax(2.0, dv));
    } else if (strcmp(key, "auto_squelch") == 0 && parse_int(val, &iv)) {
      state->auto_squelch = iv ? 1 : 0;
    } else if (strcmp(key, "noise_blanker") == 0 && parse_int(val, &iv)) {
      state->noise_blanker = iv ? 1 : 0;
    } else if (strcmp(key, "nb_thresh") == 0 && parse_double(val, &dv)) {
      state->nb_thresh = fmin(8.0, fmax(2.0, dv));
    } else if (strcmp(key, "use_nn_decoder") == 0 && parse_int(val, &iv)) {
      state->use_nn_decoder = iv ? 1 : 0;
    } else if (strcmp(key, "hybrid_spots") == 0 && parse_int(val, &iv)) {
      state->hybrid_spots = iv ? 1 : 0;
    } else if (strcmp(key, "use_nn_wpm") == 0 && parse_int(val, &iv)) {
      state->use_nn_wpm = iv ? 1 : 0;
    } else if (strcmp(key, "dial_khz") == 0 && parse_double(val, &dv) &&
               dv >= 0.0) {
      state->dial_khz = dv;
    } else if (strcmp(key, "iq_offset_khz") == 0 && parse_double(val, &dv)) {
      state->iq_offset_khz = fmin(85.0, fmax(-85.0, dv));
    } else if (strcmp(key, "active_bins") == 0 && parse_int(val, &iv) &&
               iv >= 160 && iv <= NUM_BINS) {
      state->active_bins = iv;
    } else if (strcmp(key, "monitor_audio") == 0 && parse_int(val, &iv)) {
      state->monitor_audio = iv ? 1 : 0;
    } else if (strcmp(key, "monitor_hz") == 0 && parse_double(val, &dv) &&
               dv >= 150.0 && dv <= 85000.0) {
      state->monitor_hz = dv;
    } else if (strcmp(key, "monitor_bw_hz") == 0 && parse_double(val, &dv) &&
               dv >= 50.0 && dv <= 2000.0) {
      state->monitor_bw_hz = dv;
    } else if (strcmp(key, "source_type") == 0) {
      state->rtlsdr_mode = 0;
      state->rtltcp_mode = 0;
      state->kiwisdr_mode = 0;
      state->spyserver_mode = 0;
      state->is_wav_mode = 0;
      if (strcmp(val, "rtlsdr") == 0) {
        state->rtlsdr_mode = 1;
        state->iq_mode = 1;
      } else if (strcmp(val, "rtltcp") == 0) {
        state->rtlsdr_mode = 1;
        state->rtltcp_mode = 1;
        state->iq_mode = 1;
      } else if (strcmp(val, "kiwisdr") == 0) {
        state->rtlsdr_mode = 1;
        state->kiwisdr_mode = 1;
        state->iq_mode = 1;
      } else if (strcmp(val, "spyserver") == 0) {
        state->rtlsdr_mode = 1;
        state->spyserver_mode = 1;
        state->iq_mode = 1;
      }
    } else if (strcmp(key, "wav_path") == 0) {
      snprintf(state->wav_path, sizeof(state->wav_path), "%s", val);
    } else if (strcmp(key, "iq_mode") == 0 && parse_int(val, &iv)) {
      state->iq_mode = iv ? 1 : 0;
    } else if (strcmp(key, "audio_dev_index") == 0 && parse_int(val, &iv)) {
      state->audio_dev_index = iv;
    } else if (strcmp(key, "rtlsdr_dev_index") == 0 && parse_int(val, &iv) &&
               iv >= 0) {
      state->rtlsdr_dev_index = iv;
    } else if (strcmp(key, "rtlsdr_gain_tenths") == 0 && parse_int(val, &iv)) {
      state->rtlsdr_gain_tenths = iv;
    } else if (strcmp(key, "rtlsdr_direct") == 0 && parse_int(val, &iv)) {
      state->rtlsdr_direct = iv;
    } else if (strcmp(key, "rtlsdr_ppm") == 0 && parse_int(val, &iv)) {
      state->rtlsdr_ppm = iv;
    } else if (strcmp(key, "rtlsdr_bw_khz") == 0 && parse_int(val, &iv)) {
      state->rtlsdr_bw_khz = iv;
    } else if (strcmp(key, "upconverter_khz") == 0 && parse_double(val, &dv)) {
      state->upconverter_khz = dv;
    } else if (strcmp(key, "rtltcp_host") == 0) {
      snprintf(state->rtltcp_host, sizeof(state->rtltcp_host), "%s", val);
    } else if (strcmp(key, "kiwisdr_host") == 0) {
      snprintf(state->kiwisdr_host, sizeof(state->kiwisdr_host), "%s", val);
    } else if (strcmp(key, "kiwisdr_pwd") == 0) {
      snprintf(state->kiwisdr_pwd, sizeof(state->kiwisdr_pwd), "%s", val);
    } else if (strcmp(key, "spyserver_host") == 0) {
      snprintf(state->spyserver_host, sizeof(state->spyserver_host), "%s", val);
    } else if (strcmp(key, "spyserver_gain") == 0 && parse_int(val, &iv)) {
      state->spyserver_gain = iv;
    } else if (strcmp(key, "spyserver_int16") == 0 && parse_int(val, &iv)) {
      state->spyserver_int16 = iv ? 1 : 0;
    }
  }
  fclose(fp);
  return 0;
}

int config_save(const DecoderState *state) {
  if (!state || !state->config_path[0])
    return -1;
  ensure_parent_dir(state->config_path);
  char tmp[528];
  snprintf(tmp, sizeof(tmp), "%s.tmp", state->config_path);
  int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0)
    return -1;
  (void)fchmod(fd, 0600);
  FILE *fp = fdopen(fd, "w");
  if (!fp) {
    close(fd);
    remove(tmp);
    return -1;
  }

  const char *src_type = "soundcard";
  if (state->spyserver_mode)
    src_type = "spyserver";
  else if (state->kiwisdr_mode)
    src_type = "kiwisdr";
  else if (state->rtltcp_mode)
    src_type = "rtltcp";
  else if (state->rtlsdr_mode)
    src_type = "rtlsdr";
  else if (state->is_wav_mode) {
    if (state->spyserver_host[0])
      src_type = "spyserver";
    else if (state->kiwisdr_host[0])
      src_type = "kiwisdr";
    else if (state->rtltcp_host[0])
      src_type = "rtltcp";
  }

  double user_vfo = state->dial_khz;
  if (state->iq_mode && user_vfo > 1.5)
    user_vfo = user_vfo - state->iq_offset_khz + IF_CENTER_KHZ;

  fprintf(fp, "# CWSkimmer configuration\n");
  fprintf(fp, "call=%s\n", state->my_call);
  fprintf(fp, "telnet_port=%d\n", state->telnet_port);
  fprintf(fp, "strict_db=%d\n", state->strict_db ? 1 : 0);
  fprintf(fp, "hamdb_verify=%d\n", online_verify_is_enabled() ? 1 : 0);
  fprintf(fp, "db_path=%s\n", state->db_path);
  fprintf(fp, "mode=%s\n", state->mode_name);
  fprintf(fp, "lua_path=%s\n", state->lua_path);
  fprintf(fp, "ctc_weights=%s\n", state->ctc_weights_path);
  fprintf(fp, "log_path=%s\n", state->log_path);
  fprintf(fp, "csv_path=%s\n", state->csv_path);

  fprintf(fp, "squelch_snr=%.2f\n", state->squelch_snr);
  fprintf(fp, "auto_squelch=%d\n", state->auto_squelch ? 1 : 0);
  fprintf(fp, "noise_blanker=%d\n", state->noise_blanker ? 1 : 0);
  fprintf(fp, "nb_thresh=%.2f\n", state->nb_thresh);
  fprintf(fp, "use_nn_decoder=%d\n", state->use_nn_decoder ? 1 : 0);
  fprintf(fp, "hybrid_spots=%d\n", state->hybrid_spots ? 1 : 0);
  fprintf(fp, "use_nn_wpm=%d\n", state->use_nn_wpm ? 1 : 0);
  fprintf(fp, "dial_khz=%.3f\n", user_vfo);
  fprintf(fp, "iq_offset_khz=%.3f\n", state->iq_offset_khz);
  fprintf(fp, "active_bins=%d\n", state->active_bins);
  fprintf(fp, "monitor_audio=%d\n", state->monitor_audio ? 1 : 0);
  fprintf(fp, "monitor_hz=%.1f\n", state->monitor_hz);
  fprintf(fp, "monitor_bw_hz=%.1f\n", state->monitor_bw_hz);

  fprintf(fp, "source_type=%s\n", src_type);
  fprintf(fp, "wav_path=\n");
  fprintf(fp, "iq_mode=%d\n", (strcmp(src_type, "soundcard") != 0) ? 1 : 0);
  fprintf(fp, "audio_dev_index=%d\n", state->audio_dev_index);
  fprintf(fp, "rtlsdr_dev_index=%d\n", state->rtlsdr_dev_index);
  fprintf(fp, "rtlsdr_gain_tenths=%d\n", state->rtlsdr_gain_tenths);
  fprintf(fp, "rtlsdr_direct=%d\n", state->rtlsdr_direct);
  fprintf(fp, "rtlsdr_ppm=%d\n", state->rtlsdr_ppm);
  fprintf(fp, "rtlsdr_bw_khz=%d\n", state->rtlsdr_bw_khz);
  fprintf(fp, "upconverter_khz=%.3f\n", state->upconverter_khz);
  fprintf(fp, "rtltcp_host=%s\n", state->rtltcp_host);
  fprintf(fp, "kiwisdr_host=%s\n", state->kiwisdr_host);
  fprintf(fp, "kiwisdr_pwd=%s\n", state->kiwisdr_pwd);
  fprintf(fp, "spyserver_host=%s\n", state->spyserver_host);
  fprintf(fp, "spyserver_gain=%d\n", state->spyserver_gain);
  fprintf(fp, "spyserver_int16=%d\n", state->spyserver_int16 ? 1 : 0);
  int write_err = ferror(fp);
  if (fclose(fp) != 0 || write_err) {
    remove(tmp);
    return -1;
  }
  return rename(tmp, state->config_path);
}
