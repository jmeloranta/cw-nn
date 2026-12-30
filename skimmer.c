#define _DEFAULT_SOURCE
#include "skimmer.h"
#include "audio.h"
#include "calldb.h"
#include "config.h"
#include "kiwisdr_in.h"
#include "morse.h"
#include "morse_internal.h"
#include "nn_wpm.h"
#include "online_verify.h"
#include "rtlsdr_in.h"
#include "rtltcp_in.h"
#include "spyserver_in.h"
#include "telnet_spot.h"
#include "ui.h"
#include "wav_rec.h"
#include "window.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void set_my_call(DecoderState *st, const char *src) {
  if (!st || !src)
    return;
  size_t j = 0;
  while (src[j] && j + 1 < sizeof(st->my_call)) {
    unsigned char ch = (unsigned char)src[j];
    st->my_call[j++] = (char)((ch >= 'a' && ch <= 'z') ? (ch - 'a' + 'A') : ch);
  }
  st->my_call[j] = '\0';
}

int run_gtk_ui(DecoderState *state, AudioSession *session);
static volatile sig_atomic_t keep_running = 1;

static void handle_sigint(int sig) {
  (void)sig;
  keep_running = 0;
}

int compare_doubles(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da > db) - (da < db);
}

static int parse_double_arg(const char *s, double *out) {
  char *end = NULL;
  errno = 0;
  double v = strtod(s, &end);
  if (errno != 0 || end == s || *end != '\0' || !isfinite(v))
    return 0;
  *out = v;
  return 1;
}

static int parse_int_arg(const char *s, int *out) {
  char *end = NULL;
  errno = 0;
  long v = strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v < INT_MIN || v > INT_MAX)
    return 0;
  *out = (int)v;
  return 1;
}

static int prescan_cli_flags(int argc, char **argv, DecoderState *state,
                             int *has_cli_wav) {
  int explicit_cfg = 0;
  if (has_cli_wav)
    *has_cli_wav = 0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
      config_set_path(state, argv[++i]);
      explicit_cfg = 1;
    } else if (strncmp(argv[i], "--config=", 9) == 0 && argv[i][9] != '\0') {
      config_set_path(state, argv[i] + 9);
      explicit_cfg = 1;
    } else if (argv[i][0] == '-') {
      if ((strcmp(argv[i], "--call") == 0 || strcmp(argv[i], "-s") == 0 ||
           strcmp(argv[i], "--squelch") == 0 ||
           strcmp(argv[i], "--nb-level") == 0 ||
           strcmp(argv[i], "--nb-thresh") == 0 || strcmp(argv[i], "-f") == 0 ||
           strcmp(argv[i], "--freq") == 0 || strcmp(argv[i], "-w") == 0 ||
           strcmp(argv[i], "--width") == 0 || strcmp(argv[i], "-d") == 0 ||
           strcmp(argv[i], "--db") == 0 || strcmp(argv[i], "--mode") == 0 ||
           strcmp(argv[i], "--lua") == 0 ||
           strcmp(argv[i], "--ctc-weights") == 0 ||
           strcmp(argv[i], "--iq-offset") == 0 ||
           strcmp(argv[i], "--spyserver") == 0 ||
           strcmp(argv[i], "--spyserver-gain") == 0 ||
           strcmp(argv[i], "--rtltcp") == 0 ||
           strcmp(argv[i], "--kiwisdr") == 0 ||
           strcmp(argv[i], "--rtlsdr-gain") == 0 ||
           strcmp(argv[i], "--rtlsdr-direct") == 0 ||
           strcmp(argv[i], "--tuner-bw") == 0 ||
           strcmp(argv[i], "--ppm") == 0 ||
           strcmp(argv[i], "--upconverter") == 0 ||
           strcmp(argv[i], "--dump-ctc-data") == 0 ||
           strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--log") == 0 ||
           strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--csv") == 0) &&
          i + 1 < argc) {
        i++;
      } else if (strcmp(argv[i], "--telnet") == 0 && i + 1 < argc &&
                 isdigit((unsigned char)argv[i + 1][0])) {
        i++;
      } else if (strcmp(argv[i], "--rtlsdr") == 0 && i + 1 < argc &&
                 isdigit((unsigned char)argv[i + 1][0])) {
        i++;
      } else if (strcmp(argv[i], "--record") == 0 && i + 1 < argc &&
                 argv[i + 1][0] != '-') {
        i++;
      }
      if (strcmp(argv[i - 1], "--kiwisdr") == 0 && i + 1 < argc &&
          argv[i + 1][0] != '-') {
        i++;
      }
    } else if (has_cli_wav) {
      *has_cli_wav = 1;
    }
  }
  return explicit_cfg;
}

static void print_usage(const char *prog) {
  printf("Usage: %s [options] [input.wav]\n", prog);
  printf("      --config <path>      Config file path (default: "
         "~/.config/cwskimmer.conf)\n");
  printf(
      "      --call <callsign>    Station callsign (KiwiSDR + RBN spotter)\n");
  printf("  -s, --squelch <snr>      Base SNR threshold (default: 3.8)\n");
  printf("      --no-auto            Disable auto-squelch on startup\n");
  printf("  -f, --freq <khz>         VFO / I/Q center freq in kHz\n");
  printf("  -w, --width <khz>        Passband width in kHz (2.0..85.0)\n");
  printf("  -d, --db <path>          Callsign DB (default: MASTER.SCP)\n");
  printf("      --nb / --no-nb       Enable/disable QRN noise blanker "
         "(default: on)\n");
  printf("      --nb-level <snr>     Noise blanker SNR threshold 2.0..8.0 "
         "(default: 3.5)\n");
  printf("      --strict-db          Only spot calls in callsign DB\n");
  printf("      --mode <name>        Operating mode: contest, iaru, cqww, general, cqonly, dx, raw\n");
  printf("      --lua <script>       Override Lua post-processing script\n");
  printf("      --ctc-weights <file> Override external .ctc weight file\n");
  printf("      --telnet [port]      Start Telnet DX server (default: 7300)\n");
  printf("      --nn / --no-nn       Enable/disable neural decoder + WPM\n");
  printf("      --hybrid-spots       Rescue MASTER.SCP spots from shadow "
         "Viterbi decode\n");
  printf("      --nn-wpm / --no-nn-wpm  Toggle neural WPM independently\n");
  printf("      --iq                 Stereo I/Q WAV (+1500 Hz IF + AGC)\n");
  printf("      --iq-offset <khz>    Pan I/Q baseband offset in kHz\n");
  printf("      --rtlsdr [idx]       Capture live I/Q from RTL-SDR\n");
  printf("      --rtltcp <h[:p]>     Capture live I/Q from rtl_tcp\n");
  printf("      --kiwisdr <h[:p]> [pw] Capture live HF I/Q from KiwiSDR\n");
  printf("      --spyserver <h[:p]>  Capture live I/Q from Airspy SpyServer\n");
  printf(
      "      --spyserver-gain <n> SpyServer gain step index (default: auto)\n");
  printf("      --rtlsdr-gain <db>   Manual gain in dB (default: auto)\n");
  printf("      --rtlsdr-direct <m>  Direct sampling: 0=off, 1=I, 2=Q\n");
  printf("      --tuner-bw <khz>     Tuner IF filter width in kHz\n");
  printf("      --ppm <ppm>          Crystal error in PPM (default: 0)\n");
  printf("      --upconverter <khz>  HF upconverter LO freq in kHz\n");
  printf("      --monitor / --no-monitor  Toggle speaker monitor audio\n");
  printf("      --record [path]      Record live stream to WAV (auto-named if "
         "omitted)\n");
  printf("      --dump-ctc-data <f>  Dump verified CTC training records to "
         ".bin\n");
  printf("  -l, --log <path>         Decoded text log file\n");
  printf("  -c, --csv <path>         DX spot CSV log file\n");
  printf("  -q, --quiet              Headless mode (no GUI)\n");
  printf("      --debug-elements     Print element timings on speed lock\n");
  printf("  -h, --help               Show this help message\n");
}

static int apply_operating_mode(DecoderState *state, const char *mode,
                              int override_lua, int override_ctc) {
  static const struct {
    const char *id;
    const char *lua;
    const char *ctc;
  } k_modes[] = {
      {"contest", "scripts/contest.lua", "weights/contest.ctc"},
      {"iaru", "scripts/iaru.lua", "weights/contest.ctc"},
      {"cqww", "scripts/cqww.lua", "weights/contest.ctc"},
      {"general", "scripts/general.lua", "weights/general.ctc"},
      {"cqonly", "scripts/cqonly.lua", "weights/general.ctc"},
      {"dx", "scripts/dx.lua", "weights/dx.ctc"},
      {"raw", "scripts/raw.lua", ""},
  };
  for (size_t i = 0; i < sizeof(k_modes) / sizeof(k_modes[0]); i++) {
    if (strcmp(mode, k_modes[i].id) == 0) {
      snprintf(state->mode_name, sizeof(state->mode_name), "%s", k_modes[i].id);
      if (!override_lua)
        snprintf(state->lua_path, sizeof(state->lua_path), "%s", k_modes[i].lua);
      if (!override_ctc)
        snprintf(state->ctc_weights_path, sizeof(state->ctc_weights_path), "%s",
                 k_modes[i].ctc);
      return 0;
    }
  }
  return -1;
}

static int parse_args(int argc, char **argv, DecoderState *state,
                      const char **wav_path, int *width_explicit,
                      int *freq_explicit, int *offset_explicit) {
  int monitor_explicit = 0;
  for (int i = 1; i < argc; i++) {
    const char *a = argv[i];
    int has_val = (i + 1 < argc), iv = 0;
    double dv = 0.0;
    if (strcmp(a, "--config") == 0 && has_val) {
      config_set_path(state, argv[++i]);
    } else if (strncmp(a, "--config=", 9) == 0) {
      config_set_path(state, a + 9);
    } else if (strcmp(a, "--call") == 0 && has_val) {
      set_my_call(state, argv[++i]);
    } else if (strncmp(a, "--call=", 7) == 0) {
      set_my_call(state, a + 7);
    } else if ((strcmp(a, "-s") == 0 || strcmp(a, "--squelch") == 0) &&
               has_val && parse_double_arg(argv[++i], &dv)) {
      state->squelch_snr = fmax(2.0, dv);
    } else if (strcmp(a, "--no-auto") == 0) {
      state->auto_squelch = 0;
    } else if (strcmp(a, "--nb") == 0) {
      state->noise_blanker = 1;
    } else if (strcmp(a, "--no-nb") == 0) {
      state->noise_blanker = 0;
    } else if ((strcmp(a, "--nb-level") == 0 ||
                strcmp(a, "--nb-thresh") == 0) &&
               has_val && parse_double_arg(argv[++i], &dv)) {
      state->nb_thresh = fmin(8.0, fmax(2.0, dv));
    } else if ((strcmp(a, "-f") == 0 || strcmp(a, "--freq") == 0) && has_val &&
               parse_double_arg(argv[++i], &dv)) {
      state->dial_khz = dv;
      if (freq_explicit)
        *freq_explicit = 1;
    } else if ((strcmp(a, "-w") == 0 || strcmp(a, "--width") == 0) && has_val &&
               parse_double_arg(argv[++i], &dv)) {
      double w_khz = fmin(85.0, fmax(2.0, dv));
      int bins = (int)llround((w_khz * 1000.0) / BIN_HZ) - MIN_BIN + 1;
      state->active_bins =
          (bins < 160) ? 160 : ((bins > NUM_BINS) ? NUM_BINS : bins);
      if (width_explicit)
        *width_explicit = 1;
    } else if ((strcmp(a, "-d") == 0 || strcmp(a, "--db") == 0) && has_val) {
      snprintf(state->db_path, sizeof(state->db_path), "%s", argv[++i]);
    } else if (strcmp(a, "--strict-db") == 0) {
      state->strict_db = 1;
    } else if (strcmp(a, "--mode") == 0 && has_val) {
      if (apply_operating_mode(state, argv[++i], 0, 0) != 0) {
        fprintf(stderr, "Error: Unknown mode '%s'\n", argv[i]);
        return -1;
      }
    } else if (strncmp(a, "--mode=", 7) == 0) {
      if (apply_operating_mode(state, a + 7, 0, 0) != 0) {
        fprintf(stderr, "Error: Unknown mode '%s'\n", a + 7);
        return -1;
      }
    } else if (strcmp(a, "--lua") == 0 && has_val) {
      snprintf(state->lua_path, sizeof(state->lua_path), "%s", argv[++i]);
      state->mode_name[0] = '\0';
    } else if (strncmp(a, "--lua=", 6) == 0) {
      snprintf(state->lua_path, sizeof(state->lua_path), "%s", a + 6);
      state->mode_name[0] = '\0';
    } else if (strcmp(a, "--ctc-weights") == 0 && has_val) {
      snprintf(state->ctc_weights_path, sizeof(state->ctc_weights_path), "%s",
               argv[++i]);
    } else if (strncmp(a, "--ctc-weights=", 14) == 0) {
      snprintf(state->ctc_weights_path, sizeof(state->ctc_weights_path), "%s",
               a + 14);
    } else if (strcmp(a, "--telnet") == 0) {
      if (has_val && isdigit((unsigned char)argv[i + 1][0])) {
        if (!parse_int_arg(argv[++i], &iv) || iv <= 0 || iv > 65535)
          return -1;
        state->telnet_port = iv;
      } else {
        state->telnet_port = 7300;
      }
    } else if (strcmp(a, "--nn") == 0) {
      state->use_nn_decoder = 1;
      state->use_nn_wpm = 1;
    } else if (strcmp(a, "--no-nn") == 0) {
      state->use_nn_decoder = 0;
      state->use_nn_wpm = 0;
    } else if (strcmp(a, "--nn-wpm") == 0) {
      state->use_nn_wpm = 1;
    } else if (strcmp(a, "--no-nn-wpm") == 0) {
      state->use_nn_wpm = 0;
    } else if (strcmp(a, "--hybrid-spots") == 0) {
      state->hybrid_spots = 1;
    } else if (strcmp(a, "--iq") == 0) {
      state->iq_mode = 1;
      if (!monitor_explicit)
        state->monitor_audio = 1;
    } else if (strcmp(a, "--iq-offset") == 0 && has_val &&
               parse_double_arg(argv[++i], &dv)) {
      state->iq_offset_khz = dv;
      if (offset_explicit)
        *offset_explicit = 1;
    } else if (strcmp(a, "--rtlsdr") == 0) {
      state->rtlsdr_mode = 1;
      state->rtltcp_mode = 0;
      state->kiwisdr_mode = 0;
      state->spyserver_mode = 0;
      state->is_wav_mode = 0;
      state->iq_mode = 1;
      if (has_val && isdigit((unsigned char)argv[i + 1][0])) {
        if (!parse_int_arg(argv[++i], &iv) || iv < 0)
          return -1;
        state->rtlsdr_dev_index = iv;
      }
    } else if (strcmp(a, "--spyserver") == 0 && has_val) {
      state->spyserver_mode = 1;
      state->rtlsdr_mode = 1;
      state->rtltcp_mode = 0;
      state->kiwisdr_mode = 0;
      state->is_wav_mode = 0;
      state->iq_mode = 1;
      snprintf(state->spyserver_host, sizeof(state->spyserver_host), "%s",
               argv[++i]);
    } else if (strcmp(a, "--spyserver-gain") == 0 && has_val &&
               parse_int_arg(argv[++i], &iv)) {
      state->spyserver_gain = iv;
    } else if (strcmp(a, "--spyserver-int16") == 0) {
      state->spyserver_int16 = 1;
    } else if (strcmp(a, "--spyserver-uint8") == 0) {
      state->spyserver_int16 = 0;
    } else if (strcmp(a, "--rtltcp") == 0 && has_val) {
      state->rtltcp_mode = 1;
      state->rtlsdr_mode = 1;
      state->kiwisdr_mode = 0;
      state->spyserver_mode = 0;
      state->is_wav_mode = 0;
      state->iq_mode = 1;
      snprintf(state->rtltcp_host, sizeof(state->rtltcp_host), "%s", argv[++i]);
    } else if (strcmp(a, "--kiwisdr") == 0 && has_val) {
      state->kiwisdr_mode = 1;
      state->rtlsdr_mode = 1;
      state->rtltcp_mode = 0;
      state->spyserver_mode = 0;
      state->is_wav_mode = 0;
      state->iq_mode = 1;
      if (!monitor_explicit)
        state->monitor_audio = 1;
      snprintf(state->kiwisdr_host, sizeof(state->kiwisdr_host), "%s",
               argv[++i]);
      if (i + 1 < argc && argv[i + 1][0] != '-')
        snprintf(state->kiwisdr_pwd, sizeof(state->kiwisdr_pwd), "%s",
                 argv[++i]);
    } else if (strcmp(a, "--rtlsdr-gain") == 0 && has_val &&
               parse_double_arg(argv[++i], &dv)) {
      state->rtlsdr_gain_tenths = (int)llround(dv * 10.0);
    } else if (strcmp(a, "--rtlsdr-direct") == 0 && has_val &&
               parse_int_arg(argv[++i], &iv)) {
      state->rtlsdr_direct = iv;
    } else if (strcmp(a, "--tuner-bw") == 0 && has_val &&
               parse_int_arg(argv[++i], &iv)) {
      state->rtlsdr_bw_khz = iv;
    } else if (strcmp(a, "--ppm") == 0 && has_val &&
               parse_int_arg(argv[++i], &iv)) {
      state->rtlsdr_ppm = iv;
    } else if (strcmp(a, "--upconverter") == 0 && has_val &&
               parse_double_arg(argv[++i], &dv)) {
      state->upconverter_khz = dv;
    } else if (strcmp(a, "--monitor") == 0) {
      state->monitor_audio = 1;
      monitor_explicit = 1;
    } else if (strcmp(a, "--no-monitor") == 0) {
      state->monitor_audio = 0;
      monitor_explicit = 1;
    } else if (strcmp(a, "--record") == 0) {
      state->is_recording = 1;
      if (has_val && argv[i + 1][0] != '-')
        snprintf(state->record_path, sizeof(state->record_path), "%s",
                 argv[++i]);
    } else if (strncmp(a, "--record=", 9) == 0) {
      state->is_recording = 1;
      snprintf(state->record_path, sizeof(state->record_path), "%s", a + 9);
    } else if (strcmp(a, "--dump-ctc-data") == 0 && has_val) {
      snprintf(state->ctc_dump_path, sizeof(state->ctc_dump_path), "%s",
               argv[++i]);
    } else if (strncmp(a, "--dump-ctc-data=", 16) == 0) {
      snprintf(state->ctc_dump_path, sizeof(state->ctc_dump_path), "%s",
               a + 16);
    } else if ((strcmp(a, "-l") == 0 || strcmp(a, "--log") == 0) && has_val) {
      snprintf(state->log_path, sizeof(state->log_path), "%s", argv[++i]);
    } else if ((strcmp(a, "-c") == 0 || strcmp(a, "--csv") == 0) && has_val) {
      snprintf(state->csv_path, sizeof(state->csv_path), "%s", argv[++i]);
    } else if (strcmp(a, "-q") == 0 || strcmp(a, "--quiet") == 0) {
      state->quiet_mode = 1;
    } else if (strcmp(a, "--debug-elements") == 0) {
      state->debug_elements = 1;
    } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
      print_usage(argv[0]);
      return 1;
    } else if (a[0] != '-') {
      if (*wav_path) {
        fprintf(stderr, "Error: Unexpected extra argument '%s'\n", a);
        return -1;
      }
      state->rtlsdr_mode = 0;
      state->rtltcp_mode = 0;
      state->kiwisdr_mode = 0;
      state->spyserver_mode = 0;
      state->is_wav_mode = 1;
      if (width_explicit && !(*width_explicit))
        state->active_bins = 0;
      *wav_path = a;
      snprintf(state->wav_path, sizeof(state->wav_path), "%s", a);
    } else {
      int known_val_opt = (strcmp(a, "-s") == 0 || strcmp(a, "--squelch") == 0 ||
                           strcmp(a, "-f") == 0 || strcmp(a, "--freq") == 0 ||
                           strcmp(a, "-w") == 0 || strcmp(a, "--width") == 0 ||
                           strcmp(a, "-d") == 0 || strcmp(a, "--db") == 0 ||
                           strcmp(a, "--nb-level") == 0 || strcmp(a, "--nb-thresh") == 0 ||
                           strcmp(a, "--iq-offset") == 0 || strcmp(a, "--ppm") == 0 ||
                           strcmp(a, "--upconverter") == 0);
      fprintf(stderr, known_val_opt
                          ? "Error: Invalid or missing value for option '%s'\n"
                          : "Error: Invalid or unexpected option '%s'\n",
              a);
      print_usage(argv[0]);
      return -1;
    }
  }
  return 0;
}

static void autodetect_iq_wav_filename(DecoderState *state,
                                       const char *wav_path, int freq_explicit,
                                       int offset_explicit) {
  if (!state || !wav_path || !wav_path[0])
    return;
  const char *base = strrchr(wav_path, '/');
  base = base ? (base + 1) : wav_path;

  if (strstr(base, "_iq_") != NULL)
    state->iq_mode = 1;

  const char *p = base;
  double center_khz = 0.0;
  while ((p = strchr(p, '_')) != NULL) {
    p++;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end > p && v > 10.0 &&
        (strncmp(end, "kHz", 3) == 0 || strncmp(end, "khz", 3) == 0)) {
      center_khz = v;
      break;
    }
  }
  if (center_khz <= 10.0)
    return;

  int is_kiwi_cap = (strncmp(base, "cwcap_kiwisdr_", 14) == 0);
  int is_cwcap_sdr = (strncmp(base, "cwcap_spyserver_", 16) == 0 ||
                      strncmp(base, "cwcap_rtlsdr_", 13) == 0 ||
                      strncmp(base, "cwcap_rtltcp_", 13) == 0 || is_kiwi_cap);
  if (!offset_explicit && state->iq_offset_khz == 0.0 && is_cwcap_sdr) {
    if (is_kiwi_cap) {
      state->iq_offset_khz = -3.5;
    } else {
      static const double cw_edges[] = {1800.0,  3500.0,  7000.0,
                                        10100.0, 14000.0, 18068.0,
                                        21000.0, 24890.0, 28000.0};
      for (size_t i = 0; i < sizeof(cw_edges) / sizeof(cw_edges[0]); i++) {
        double delta = center_khz - cw_edges[i];
        if (delta >= 5.0 && delta <= 105.0) {
          state->iq_offset_khz = -delta;
          break;
        }
      }
    }
  }

  if (!freq_explicit && state->dial_khz <= 0.0)
    state->dial_khz = is_kiwi_cap ? (center_khz + 3.5) : center_khz;
}

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define CWSKIMMER_HAVE_TSAN 1
#endif
#elif defined(__SANITIZE_THREAD__)
#define CWSKIMMER_HAVE_TSAN 1
#endif

#ifdef CWSKIMMER_HAVE_TSAN
const char *__tsan_default_suppressions(void) {
  return "race:libgomp\n"
         "race:libglib-2.0.so\n"
         "race:libgobject-2.0.so\n"
         "race:libgio-2.0.so\n"
         "race:libgtk-4.so\n"
         "race:libpango\n"
         "race:libfontconfig.so\n"
         "race:libgallium\n"
         "race:libpulse\n";
}
#endif

int main(int argc, char **argv) {
  setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
  setenv("GOMP_SPINCOUNT", "100", 0);
  struct sigaction sa;
#ifdef _OPENMP
  setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
#endif
  signal(SIGPIPE, SIG_IGN);
  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = handle_sigint;
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGTERM, &sa, NULL);
  DecoderState *state = calloc(1, sizeof(DecoderState));
  if (!state)
    return 1;
  state->next_track_id = 1;
  state->active_bins = 413;
  state->squelch_snr = 3.8;
  state->monitor_hz = 1500.0;
  state->monitor_bw_hz = 150.0;
  state->auto_squelch = 1;
  state->noise_blanker = 1;
  state->nb_thresh = 3.5;
  state->use_nn_decoder = nn_morse_weights_loaded() ? 1 : 0;
  state->use_nn_wpm = nn_wpm_weights_loaded() ? 1 : 0;
  state->peak_dbfs = -60.0;
  state->audio_dev_index = -1;
  state->rtlsdr_gain_tenths = -1;
  state->spyserver_gain = -1;
  state->spyserver_int16 = 1;
  snprintf(state->db_path, sizeof(state->db_path), "MASTER.SCP");
  snprintf(state->log_path, sizeof(state->log_path), "cw_skimmer_log.txt");
  snprintf(state->csv_path, sizeof(state->csv_path), "cw_spots.csv");
  snprintf(state->mode_name, sizeof(state->mode_name), "contest");
  snprintf(state->lua_path, sizeof(state->lua_path), "scripts/contest.lua");
  snprintf(state->ctc_weights_path, sizeof(state->ctc_weights_path), "weights/contest.ctc");
  snprintf(state->last_spot_banner, sizeof(state->last_spot_banner),
           "Listening for CQ / QRZ / Callsigns...");

  online_verify_init();
  config_init_default_path(state);
  int has_cli_wav = 0;
  int explicit_cfg = prescan_cli_flags(argc, argv, state, &has_cli_wav);
  const char *test_env = getenv("CWSKIMMER_NO_ONLINE_VERIFY");
  int skip_cfg =
      ((test_env && test_env[0] == '1') || has_cli_wav) && !explicit_cfg;
  if (!skip_cfg)
    config_load(state);

  const char *wav_path = NULL;
  int width_explicit = (state->active_bins != 413) ? 1 : 0;
  int freq_explicit = 0, offset_explicit = 0;
  int arg_rc = parse_args(argc, argv, state, &wav_path, &width_explicit,
                          &freq_explicit, &offset_explicit);
  if (arg_rc != 0) {
    online_verify_shutdown();
    free(state);
    return arg_rc > 0 ? 0 : 1;
  }
  if (!wav_path && state->is_wav_mode && state->wav_path[0])
    wav_path = state->wav_path;
  if (wav_path)
    autodetect_iq_wav_filename(state, wav_path, freq_explicit, offset_explicit);

#ifdef _OPENMP
  int max_threads = 1;
  if (getenv("OMP_NUM_THREADS") == NULL) {
    int nprocs = omp_get_num_procs();
    int headless_wav = (state->quiet_mode && wav_path != NULL);
    if (headless_wav) {
      max_threads = (nprocs > 8) ? 8 : ((nprocs > 1) ? nprocs : 1);
    } else {
      max_threads = (nprocs > 2) ? (nprocs - 1) : 1;
      if (max_threads > 2)
	max_threads = 2;
    }
  } else max_threads = omp_get_max_threads();
  omp_set_dynamic(0);
  omp_set_num_threads(max_threads);
#endif

  if (state->ctc_weights_path[0] != '\0') {
    if (!nn_morse_load_ctc_weights(state->ctc_weights_path) && state->quiet_mode)
      fprintf(stderr, "[CTC] Using built-in weights (%s not found)\n",
              state->ctc_weights_path);
  } else {
    nn_morse_reset_ctc_weights();
  }
  if (cw_lua_set_script(state->lua_path) != 0 ||
      cw_lua_validate_script(state->lua_path) != 0) {
    online_verify_shutdown();
    free(state);
    return 1;
  }
  cw_lua_prewarm_all(state->stations, sizeof(state->stations[0]), MAX_STATIONS);
  if (state->quiet_mode)
    fprintf(stderr, "[LUA] Loaded %s\n", state->lua_path);
  if (state->quiet_mode)
    state->monitor_audio = 0;
  if (state->iq_mode && !width_explicit)
    state->active_bins = state->rtlsdr_mode ? 4101 : 0;
  if (state->rtlsdr_mode && state->dial_khz <= 0.0)
    state->dial_khz = 7020.0;
  if (state->iq_mode && state->dial_khz > 1.5)
    state->dial_khz += state->iq_offset_khz - 1.5;
  if (!skip_cfg && !state->quiet_mode && (explicit_cfg || argc > 1))
    config_save(state);
  if (state->use_nn_decoder && !nn_morse_weights_loaded())
    fprintf(stderr, "[NN] Warning: nn_weights.h not compiled in.\n");
  if (state->use_nn_wpm && !nn_wpm_weights_loaded())
    fprintf(stderr, "[NN] Warning: nn_wpm_weights.h not compiled in.\n");
  int loaded_calls = calldb_load(state->db_path);
  if (loaded_calls > 0 && state->quiet_mode)
    fprintf(stderr, "[CALLDB] Loaded %d callsigns from %s\n", loaded_calls,
            state->db_path);
  if (ma_mutex_init(&state->state_mutex) != MA_SUCCESS) {
    calldb_free();
    online_verify_shutdown();
    free(state);
    return 1;
  }
  window_init_hann(state->hann_window, WIN_SIZE);
  window_init_hann(state->corr_hann_window, CORR_WIN_SIZE);
  state->ring_fill = WIN_SIZE / 2;
  state->log_file = fopen(state->log_path, "a");
  if (!state->log_file) {
    fprintf(stderr, "[LOG] Warning: cannot open %s (%s)\n", state->log_path,
            strerror(errno));
  } else {
    time_t now = time(NULL);
    struct tm tm_buf;
    char ts[32];
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", localtime_r(&now, &tm_buf));
    if (state->quiet_mode)
      printf("\n--- Session started: %s ---\n", ts);
    fprintf(state->log_file, "\n--- Session started: %s ---\n", ts);
    fflush(state->log_file);
  }
  state->spot_file = fopen(state->csv_path, "a");
  if (!state->spot_file)
    fprintf(stderr, "[CSV] Warning: cannot open %s (%s)\n", state->csv_path,
            strerror(errno));
  if (ma_mutex_init(&state->ctc_dump_mutex) != MA_SUCCESS) {
    if (state->spot_file)
      fclose(state->spot_file);
    if (state->log_file)
      fclose(state->log_file);
    ma_mutex_uninit(&state->state_mutex);
    calldb_free();
    online_verify_shutdown();
    free(state);
    return 1;
  }
  if (state->ctc_dump_path[0]) {
    state->ctc_dump_file = fopen(state->ctc_dump_path, "wb");
    if (state->ctc_dump_file) {
      uint32_t hdr[3] = {0u, 256u, (uint32_t)NN_CTC_FEAT_DIM};
      fwrite(hdr, sizeof(uint32_t), 3, state->ctc_dump_file);
      fflush(state->ctc_dump_file);
    } else {
      fprintf(stderr, "[CTC-DUMP] Warning: cannot open %s (%s)\n",
              state->ctc_dump_path, strerror(errno));
    }
  }
  if (state->telnet_port > 0 && telnet_spot_start(state->telnet_port) < 0)
    fprintf(stderr, "[TELNET] Failed to bind port %d\n", state->telnet_port);
  int auto_rec = state->is_recording;
  state->is_recording = 0;
  if (auto_rec && wav_path == NULL)
    wav_rec_start(state, state->record_path, NULL, 0);
  int ok = 0;
  if (state->quiet_mode) {
    if (state->spyserver_mode)
      ok = run_spyserver_quiet(state, &keep_running);
    else if (state->kiwisdr_mode)
      ok = run_kiwisdr_quiet(state, &keep_running);
    else if (state->rtltcp_mode)
      ok = run_rtltcp_quiet(state, &keep_running);
    else if (state->rtlsdr_mode)
      ok = run_rtlsdr_quiet(state, &keep_running);
    else if (wav_path != NULL)
      ok = run_wav_playback_quiet(state, wav_path, &keep_running);
    else
      ok = run_live_capture_quiet(state, &keep_running);
  } else {
    AudioSession *sess = audio_session_create(state, wav_path);
    if (sess) {
      ok = run_gtk_ui(state, sess);
      audio_session_destroy(sess);
    }
  }
  wav_rec_stop(state);
  ma_mutex_lock(&state->state_mutex);
  for (int i = 0; i < MAX_STATIONS; i++) {
    StationTracker *st = &state->stations[i];
    if (st->active) {
      for (int f = 0; f < 160 && st->active; f++) {
        st->prev_p_tone = st->p_tone;
        st->p_tone = 0.01;
        process_station_morse(state, st, 0, 5.0);
      }
      if (st->active)
        flush_station_log(state, st);
    }
    cw_lua_tracker_close(&st->lua_vm);
  }
  ma_mutex_unlock(&state->state_mutex);
  online_verify_shutdown();
  telnet_spot_stop();
  if (state->ctc_dump_file) {
    if (fseek(state->ctc_dump_file, 0L, SEEK_SET) == 0)
      fwrite(&state->ctc_dump_count, sizeof(uint32_t), 1, state->ctc_dump_file);
    fclose(state->ctc_dump_file);
    fprintf(stderr, "[CTC-DUMP] Wrote %u verified sequences to %s\n",
            state->ctc_dump_count, state->ctc_dump_path);
  }
  ma_mutex_uninit(&state->ctc_dump_mutex);
  if (state->log_file)
    fclose(state->log_file);
  if (state->spot_file)
    fclose(state->spot_file);
  ma_mutex_uninit(&state->state_mutex);
  calldb_free();
  free(state);
  return ok ? 0 : 1;
}
