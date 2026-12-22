# CWSkimmer (Neural Network & Multi-Channel CW Decoder)

A high-performance, real-time, multi-channel Morse code (CW) skimmer written in
C11 with a GTK4 waterfall/spectrum UI, DX Cluster Telnet server, scriptable Lua
token, spot-trigger, and online-verification policy hooks, and a hybrid acoustic +
neural network decoding pipeline.

## Features
- **Wideband Multi-Channel Tracking:** Simultaneously acquires, tracks, and
  decodes dozens of CW signals across audio WAVs, Airspy / Airspy HF+ receivers
  via SpyServer (`spyserver_in.c`, `ui_spyserver.c` with automatic DDC panning),
  RTL-SDR / `rtl_tcp` I/Q streams, or KiwiSDR receivers using shared
  Hann/Blackman-sinc resampling, polyphase I/Q decimation (`window.c`), a 1.0 s
  jitter buffer, and `TCP_QUICKACK` stall mitigation (`kiwisdr_in.c`), with full
  200 Hz acquisition frame rates up to 48 kHz spans (`dsp.c`, `dsp_acq.c`) and
  immediate amber candidate track highlighting (`ui_channels.c`, `ui_spectrum.c`).
- **Live Stream WAV Recorder (`wav_rec.c`):** Captures pre-DSP 192 kHz 16-bit
  PCM `.wav` recordings (2-channel stereo I/Q for Airspy SpyServer, RTL-SDR,
  `rtl_tcp`, and KiwiSDR; 1-channel audio for sound cards) via the GTK4 toolbar
  `Rec` button or `--record [path]`. Auto-named SpyServer recordings update
  their filename to the actual Airspy LO center frequency upon sync and
  auto-detect `--iq`, `-f`, and `--iq-offset` on playback (`skimmer.c`,
  `audio_wav.c`).
- **Airspy SpyServer & KiwiSDR Browsers (`ui_spyserver.c`, `ui_kiwisdr.c`):**
  Connects to local or remote Airspy / Airspy HF+ SpyServers (`--spyserver`,
  `--spyserver-gain`) and discovers public KiwiSDR nodes with local disk caching
  (`~/.cache/cwskimmer_kiwisdr.js`), parallel `/status` probing to filter out
  `ext_api=0` nodes, and one-click `Auto-Connect Open API` selection.
- **2D Time-Frequency Acquisition CNN (`nn_acq.c`):** Evaluates `16 x 9`
  noise-normalized log-SNR time-frequency patches (`v1` 2D CNN) to detect weak
  DX stations while rejecting key clicks, unkeyed carriers, and far Hann
  window sidelobes before allocating tracker slots.
- **Hybrid Neural Network & 64-Element Viterbi Decoding:** Combines a 16-channel
  spectro-temporal + envelope neural network (`v10` CNN) and a 26-channel
  `CTC v6` BiGRU (40 classes, incorporating inter-hop phase velocity `cur_dphi`,
  4-subhop peak-to-average beat ratio `cur_par`, and 8 phase-normalized 4-subhop
  complex baseband `(I, Q)` channels) in `nn_morse.c` with 16-beam `MASTER.SCP`
  (automatically disabled in `general.lua` and `raw.lua` modes) and ITU
  callsign-structure CTC search, 64-element Viterbi/NN buffers, rolling CTC
  phrase retention across split bursts, pre-trigger complex I/Q and sub-hop
  edge replay (`dsp_acq.c`), multi-hypothesis turnover speed locking
  (`speed_lock.c`), hand-key/Farnsworth timing tolerance (`viterbi_score.c`),
  neural WPM estimation (`nn_wpm.c`), and normalized cross-word candidate
  reranking (`nn_rerank.c`).
- **Glued/Split Token Recovery & Callsign Correction (`morse_tokens.c`, `morse_callcorr.c`, `morse_emit.c`):**
  Splits glued contest exchanges (`285NN`, `28ENN`, `HA3NUT4`, `NST`/`TST`
  contest tokens, `E`/`T`-prefixed repeated callsigns, and trailing `MASTER.SCP`
  callsigns), rejoins QSB-split callsigns (`KE 0UI`, `ES 9C`, `K1TT T`),
  recovers clipped opening characters, and filters non-`MASTER.SCP` QRM
  mashups before track verification while bypassing `MASTER.SCP` callsign
  substitution when `NN_BEAM_MODE_GENERAL` (`general.lua` / `raw.lua`) is active.
- **Lua Post-Processing & Spot Extraction (`lua_post.c`, `ui_settings_popover.c`):**
  Pre-warms per-tracker isolated Lua VMs (plus a private verification worker VM)
  with minimal standard libraries (`base`, `package`, `table`, `string`, `math`)
  and live hot-reload switching from the CLI (`--lua <script>`) or the GTK4
  `Settings` popover (displaying the selected script's filename with full-path
  tooltip). Delegates `pick_token(ctx)`, `extract_spots(ctx)`,
  `should_online_verify(base)`, and `filter_online_spot(ctx)` to Lua while
  exposing `cw.morse_dist`, `cw.in_scp`, `cw.has_call_shape`, `cw.is_abbrev`,
  `cw.has_db`, `cw.scp_suggest`, `cw.is_spot_call`, `cw.is_cq_mod`, and
  `cw.set_beam_mode`.
- **Background HamDB Verification (`online_verify.c`):** Sends
  `MASTER.SCP`-verified run spots straight to Telnet while checking non-SCP
  spots and S&P candidates serially on a background `pthread` via HamDB
  (`libcurl` when available) with a persistent 7-day cache in
  `~/.cache/cwskimmer_callcache.txt` (1-hour TTL on transient errors). Filtering
  rules live in Lua, and runtime controls (enable toggle, cache counts, and
  `Clear Cache`) live in the GTK4 `Settings` popover.
- **Co-Channel, QSB & Pileup Separation:** Uses sub-bin 3-probe phasor
  cancellation with 2x2 Hermitian Gram projection for close-spaced (`8`–`45 Hz`)
  simultaneous keying—including strong unverified pileup interferers
  (`correlator_probe.c`, `dsp.c`), 3-channel co-channel and off-center (`+/-9 Hz`)
  pileup shadow trackers (`cochannel_shadow.c`), QSB trough envelope tracking
  with transient click clamping and phase-coherent deep-fade detection
  (`correlator.c`), and toggleable QRN impulse blanking across both the FFT
  decoder (`dsp.c`) and speaker monitor (`mon_out.c`, `--nb` / `--no-nb`,
  `--nb-level`, and toolbar `NB` + `Settings` controls).
- **Steady-State Plateau SNR & Clean Contest Spotting (`spots.c`):** Measures
  signal strength from steady-state key-down plateaus, keeps duplicate re-spot
  prevention (256-entry spot and S&P history rings) and worked-station /
  `--strict-db` filtering in C, and separates co-channel contest S&P callers
  (`[S&P*]`) from primary run stations (`[SPOT*]`) on the waterfall and DX
  Cluster while preserving co-channel QSO spots in `scripts/general.lua`.
- **Zero Python Dependencies:** Synthetic training data generation (including
  Watterson HF fading/multipath simulation, mid-dah QSB troughs, opening-element
  Hann-window clipping, and randomized multi-character contest prefixes) and
  model training are implemented in pure OpenMP-accelerated C.
- **DX Cluster & Logging:** Built-in Telnet DX spot server (gating broadcasts on
  client callsign login), CSV spot logging, and `MASTER.SCP` callsign database
  validation.

## Dependencies
- **Compiler & Build:** `gcc` (with `-std=c11` and `-fopenmp`), `make`,
  `pkg-config`
- **Libraries:** `gtk4` (`libgtk-4-dev`), Lua (`lua5.4`, `lua5.3`, `lua`, or
  `luajit` development package via `pkg-config`), `libm`, `libpthread`, `libdl`
- **Optional Network Support:** `libcurl` (`libcurl4-openssl-dev`) for
  public KiwiSDR/SpyServer directory refreshes and background HamDB lookups on
  non-`MASTER.SCP` spots (disable HamDB lookups at launch with
  `CWSKIMMER_NO_ONLINE_VERIFY=1` or toggle live in `Settings`)
- **Optional Hardware Support:** Airspy / Airspy HF+ via `spyserver` (built-in
  TCP/IP client, no extra library needed); `librtlsdr` (`librtlsdr-dev`) for
  direct RTL-SDR USB dongle capture
- **Optional Formatting:** `clang-format` (`sudo apt install clang-format`)

## Building

### Option A: Standard Build (Using Pre-Trained Weights)
If `nn_weights.h`, `nn_wpm_weights.h`, `nn_rerank_weights.h`,
`nn_ctc_weights.h`, and `nn_acq_weights.h` are already present in the
repository:
```bash
make
```

### Option B: Full Training & Build from Scratch
Training is isolated from regular `make` builds and only runs when explicitly
requested. If any `Winrad*.wav` I/Q recordings are present in the project
directory, `gen_nn_data` samples background noise from the first matching file
while `gen_ctc_data` and `gen_acq_data` sample across all matching files:
```bash
make train
```
*(To retrain only the CTC CRNN or 2D Acquisition CNN individually without
regenerating the other headers, run `make train-ctc` or `make train-acq`.)*
## Usage

```bash
# Headless / quiet mode using the default contest profile (scripts/contest.lua)
./skimmer -q --nn test_contest.wav

# Headless mode with IARU HF Championship or CQ WW CW contest profiles
./skimmer -q --nn --iq --lua scripts/iaru.lua Winrad_20090913_202519Z_7020kHz.wav
./skimmer -q --nn --lua scripts/cqww.lua test_contest.wav

# Headless mode with the general band / ragchew profile or raw pass-through mode
./skimmer -q --nn --lua scripts/general.lua test_track1.wav
./skimmer -q --lua scripts/raw.lua test_track1.wav

# Headless mode using the classical Viterbi decoder (no neural network)
./skimmer -q --no-nn --lua scripts/general.lua test_track1.wav

# Capture or record live I/Q from Airspy / Airspy HF+ (SpyServer), KiwiSDR, rtl_tcp, or RTL-SDR
./skimmer -q --spyserver 127.0.0.1:5555 -f 7000 --nn --no-nb --record
./skimmer -q --spyserver 127.0.0.1:5555 --spyserver-gain 4 -f 14020 --nn
./skimmer -q --kiwisdr kiwi.example.org:8073 -f 7020 --record
./skimmer -q --rtltcp 127.0.0.1:1234 -f 14025 --record capture_20m.wav
./skimmer -q --record audio_capture.wav

# Replay an auto-named Airspy SpyServer I/Q capture (auto-detects --iq, -f, and --iq-offset)
./skimmer -q --nn --no-nb cwcap_spyserver_iq_7020kHz_20261219_061323Z.wav

# Replay a generic 2-channel SDR I/Q capture or 1-channel audio capture
./skimmer -q --nn --iq cwcap_kiwisdr_iq_7020kHz_20261218_020000Z.wav
./skimmer -q --nn audio_capture.wav

# Customize or disable the broadband QRN impulse noise blanker at launch
./skimmer --nb --nb-level 4.0
./skimmer --no-nb

# Disable background HamDB lookups at launch
CWSKIMMER_NO_ONLINE_VERIFY=1 ./skimmer -q --nn test_contest.wav

# Launch the GTK4 graphical waterfall & channel monitor (switch Lua, NB Level & HamDB in Settings)
./skimmer
```

## Lua Profiles
- `scripts/contest.lua` (default): Contest arbitration across Viterbi, single-
  and multi-word CTC phrases, and `MASTER.SCP` neighbor candidates,
  `SNN`/`VNN`/`HNN` -> `5NN` normalization, run-station-only `extract_spots(ctx)`
  trigger extraction (with S&P separation for pileup callers), and HamDB
  verification hooks.
- `scripts/iaru.lua`: Wraps `scripts/contest.lua` with 5..6 character `*HQ`
  callsign handling (preserving portable suffixes and working even when unlisted
  in `MASTER.SCP` or HamDB), ITU zone (`1`–`90`) cut-digit parsing (with
  post-RST prosign guards), and exact + 1-element fuzzy IARU member-society
  abbreviations, spotting active run stations only.
- `scripts/cqww.lua`: Wraps `scripts/contest.lua` with soft CQ zone (`1`–`40`)
  prefix cross-checks across all 40 zones and run-station-only spot triggers.
- `scripts/general.lua`: Preserves Q-codes, ragchew vocabulary, prosigns, and
  short CW notation alongside general-band QSO spotting (`allow_qso_spots = true`)
  while setting `cw.set_beam_mode("general")` to bypass `MASTER.SCP` callsign
  substitution across CTC beam search, token splitting/rejoining, and Lua
  post-processing.
- `scripts/raw.lua`: Pass-through profile that disables all Lua token rewriting,
  DX spot extraction, and HamDB lookups while enabling `cw.set_beam_mode("general")`
  to prevent `MASTER.SCP` callsign substitution.
- `scripts/common.lua`: Shared helpers (`split_portable`, `is_dit_noise`,
  `extract_spots` supporting run-station triggers `CQ`, `TEST`, `QRZ?`, and `TU`,
  plus opt-in `allow_qso_spots` for `DE` and `<CALL> 5NN` QSO exchanges,
  `is_us_prefix`, `should_online_verify`, and `filter_online_spot`), resolved
  automatically via `package.path`.

## Regression Tests
The `Makefile` includes synthetic multi-station test generators covering QSB
fading, VFO drift, QRN static bursts, speed shifts, dense contest pileups, and
a real IARU contest capture (`Winrad_20090913_202519Z_7020kHz.wav`). The four
synthetic targets export `CWSKIMMER_NO_ONLINE_VERIFY=1`, while the two IARU
capture targets run with `scripts/iaru.lua` and report unique run spots,
`MASTER.SCP` hits, verified `[S&P*]` callers, and HamDB (`[HAMDB*]`) verified
spot counts:

```bash
# Run all 6 automated test suites (Viterbi, NN, contest, and IARU captures)
make check-all

# Run the 7 synthetic tracks with scripts/general.lua (Viterbi and NN)
make test
make nn-tests

# Run contest pileup checks with scripts/contest.lua (Viterbi and NN)
make contest-test nn-contest-test

# Run the real IARU I/Q capture checks with scripts/iaru.lua
make iaru-contest-test nn-iaru-contest-test
```

## Thread Safety Checking
The `Makefile` provides an instrumented **ThreadSanitizer (`-fsanitize=thread`)**
build (`./skimmer-tsan` in `build-tsan/`) compiled without `-fopenmp` (falling
back to sequential station loops to avoid false positives on OpenMP barriers) so
you can verify data-race freedom across audio/SDR threads, Telnet, HamDB
verification, and the GTK4 UI. A `tsan.supp` suppression file is included to
filter out uninstrumented GLib, GTK4, Mesa/Gallium, and PulseAudio internals:

```bash
# Build and run the automated ThreadSanitizer test (exits non-zero if any race is logged)
make tsan-test

# Build ./skimmer-tsan only, then run interactively with the GTK4 UI or a live SDR
make tsan
TSAN_OPTIONS="suppressions=tsan.supp halt_on_error=0 log_path=tsan.log" ./skimmer-tsan --nn --telnet 7300
```

*(Note: Inspect any generated `tsan.log.*` files after interactive runs. Running
`make clean` removes `./skimmer-tsan`, `build-tsan/`, and `tsan.log.*`.)*

## Code Formatting
Format all project C source and header files (`APP_C`, `APP_H`, and `TOOL_C`)
before committing:

```bash
# Format all tracked C sources and headers via Makefile
make format

# Or format all C source/header files directly in place
clang-format -i *.c *.h

# Check formatting without modifying files (dry run)
clang-format --dry-run --Werror *.c *.h
```

*(Note: Avoid running `clang-format` on large auto-generated `nn_*_weights.h`
arrays unless needed, as `make format` automatically excludes them.)*

## Cleaning Build Artifacts
- `make clean`: Removes object files, binaries (`skimmer`, `skimmer-tsan`),
  `build-tsan/`, `tsan.log.*`, and generated test WAVs (preserves trained
  `nn_*_weights.h` headers).
- `make clean-weights`: Removes generated training `.bin` datasets and
  `nn_*_weights.h` headers.
- `make distclean`: Runs both `clean` and `clean-weights`.

## Acknowledgments
- `Winrad_20090913_202519Z_7020kHz.wav` (48 kHz I/Q recording centered on
  7020 kHz, recorded 2009-09-13 at 20:25:19Z during a 2009 IARU Region 1 CW
  contest using a crystal-controlled SDR and an 80/40/30 m trap inverted-V
  dipole at 9 m) courtesy of Klaus, DK3QN (DK3QN SDR .wav files).
