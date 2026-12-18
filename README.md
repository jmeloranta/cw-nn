# CWSkimmer (Neural Network & Multi-Channel CW Decoder)

A high-performance, real-time, multi-channel Morse code (CW) skimmer written in
C11 with a GTK4 waterfall/spectrum UI, DX Cluster Telnet server, scriptable Lua
token, spot-trigger, and online-verification policy hooks, and a hybrid acoustic +
neural network decoding pipeline.

## Features
- **Wideband Multi-Channel Tracking:** Simultaneously acquires, tracks, and
  decodes dozens of CW signals across audio WAVs, RTL-SDR / `rtl_tcp` I/Q
  streams, or KiwiSDR receivers using shared Hann/Blackman-sinc resampling and
  polyphase I/Q decimation (`window.c`).
- **Live Stream WAV Recorder (`wav_rec.c`):** Captures raw, pre-DSP 192 kHz
  16-bit PCM `.wav` recordings (2-channel stereo I/Q for RTL-SDR, `rtl_tcp`,
  and KiwiSDR; 1-channel audio for sound cards) via the GTK4 toolbar `Rec`
  button or `--record [path]` for offline decoder tuning and regression tests.
- **KiwiSDR Server Browser & `ext_api` Probing (`ui_kiwisdr.c`,
  `kiwisdr_in.c`):** Discovers public KiwiSDR nodes with local disk caching
  (`~/.cache/cwskimmer_kiwisdr.js`), parallel `/status` probing to filter out
  `ext_api=0` nodes, and one-click `Auto-Connect Open API` selection.
- **Hybrid Neural Network & Viterbi Decoding:** Combines a 16-channel
  spectro-temporal + envelope neural network (`v10` CNN) and an 18-channel
  `CTC v4` BiGRU (40 classes, including inter-hop phase velocity `cur_dphi`) in
  `nn_morse.c` with 12-beam `MASTER.SCP` and ITU callsign-structure CTC
  search, pre-trigger neural replay (`dsp_acq.c`), multi-hypothesis speed
  locking (`speed_lock.c`), neural WPM estimation (`nn_wpm.c`), and cross-word
  candidate reranking (`nn_rerank.c`).
- **Lua Post-Processing & Spot Extraction (`lua_post.c`):** Pre-warms
  per-tracker isolated Lua VMs (plus a private verification worker VM) with
  minimal standard libraries (`base`, `package`, `table`, `string`, `math`) and
  live hot-reload switching from the CLI (`--lua <script>`) or the GTK4
  `Settings` popover. Delegates `pick_token(ctx)`, `extract_spots(ctx)`,
  `should_online_verify(base)`, and `filter_online_spot(ctx)` to Lua while
  exposing `cw.morse_dist`, `cw.in_scp`, `cw.has_call_shape`, `cw.is_abbrev`,
  `cw.has_db`, `cw.scp_suggest`, `cw.is_spot_call`, and `cw.is_cq_mod`.
- **Background HamDB Verification (`online_verify.c`):** Sends
  `MASTER.SCP`-verified spots straight to Telnet while checking non-SCP spots
  serially on a background `pthread` via HamDB (`libcurl` when available) with a
  persistent 7-day cache in `~/.cache/cwskimmer_callcache.txt` (1-hour TTL on
  transient errors). Filtering rules live in Lua, and runtime controls (enable
  toggle, cache counts, and `Clear Cache`) live in the GTK4 `Settings` popover.
- **Co-Channel & Pileup Separation:** Uses sub-bin 3-probe phasor cancellation
  with 2x2 Hermitian Gram projection for close-spaced (`8`–`45 Hz`) simultaneous
  keying (`correlator_probe.c`), dual low/high-threshold co-channel shadow
  trackers including zero-beat high-contrast pileups (`cochannel_shadow.c`,
  `dsp.c`), QSB trough envelope tracking (`correlator.c`), and toggleable QRN
  impulse blanking across both the FFT decoder (`dsp.c`) and speaker monitor
  (`mon_out.c`, `--nb` / `--no-nb`, `--nb-level`, and toolbar `NB` +
  `Settings` controls).
- **Steady-State Plateau SNR & Clean Spotting:** Measures signal strength from
  steady-state key-down plateaus, keeps duplicate re-spot prevention (256-entry
  spot history ring) and worked-station / `--strict-db` filtering in C
  (`spots.c`).
- **Zero Python Dependencies:** Synthetic training data generation (including
  Watterson HF fading/multipath simulation) and model training are implemented
  in pure OpenMP-accelerated C.
- **DX Cluster & Logging:** Built-in Telnet DX spot server (gating broadcasts on
  client callsign login), CSV spot logging, and `MASTER.SCP` callsign database
  validation.

## Dependencies
- **Compiler & Build:** `gcc` (with `-std=c11` and `-fopenmp`), `make`,
  `pkg-config`
- **Libraries:** `gtk4` (`libgtk-4-dev`), Lua (`lua5.4`, `lua5.3`, `lua`, or
  `luajit` development package via `pkg-config`), `libm`, `libpthread`, `libdl`
- **Optional Network Support:** `libcurl` (`libcurl4-openssl-dev`) for
  public KiwiSDR server directory refreshes and background HamDB lookups on
  non-`MASTER.SCP` spots (disable HamDB lookups at launch with
  `CWSKIMMER_NO_ONLINE_VERIFY=1` or toggle live in `Settings`)
- **Optional Hardware Support:** `librtlsdr` (`librtlsdr-dev`) for direct
  RTL-SDR USB dongle capture
- **Optional Formatting:** `clang-format` (`sudo apt install clang-format`)

## Building

### Option A: Standard Build (Using Pre-Trained Weights)
If `nn_weights.h`, `nn_wpm_weights.h`, `nn_rerank_weights.h`, and
`nn_ctc_weights.h` are already present in the repository:
```bash
make
```

### Option B: Full Training & Build from Scratch
Training is isolated from regular `make` builds and only runs when explicitly
requested. If any `Winrad*.wav` I/Q recordings are present in the project
directory, `gen_nn_data` samples background noise from the first matching file
and `gen_ctc_data` samples across all matching files:
```bash
make train
```
*(To retrain only the CTC model without regenerating the other headers, run
`make train-ctc && make`.)*

## Usage

```bash
# Headless / quiet mode using the default contest profile (scripts/contest.lua)
./skimmer -q --nn test_contest.wav

# Headless mode with IARU HF Championship or CQ WW CW contest profiles
./skimmer -q --nn --iq --lua scripts/iaru.lua Winrad_20090913_202519Z_7020kHz.wav
./skimmer -q --nn --lua scripts/cqww.lua test_contest.wav

# Headless mode with the general band / ragchew profile
./skimmer -q --nn --lua scripts/general.lua test_track1.wav

# Headless mode using the classical Viterbi decoder (no neural network)
./skimmer -q --no-nn --lua scripts/general.lua test_track1.wav

# Record a live stream (KiwiSDR, rtl_tcp, RTL-SDR, or sound card) to WAV
./skimmer -q --kiwisdr kiwi.example.org:8073 -f 7020 --record
./skimmer -q --rtltcp 127.0.0.1:1234 -f 14025 --record capture_20m.wav
./skimmer -q --record audio_capture.wav

# Replay a recorded 2-channel SDR I/Q capture or 1-channel audio capture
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
- `scripts/contest.lua` (default): Contest arbitration across Viterbi, CTC, and
  `MASTER.SCP` neighbor candidates, `SNN`/`VNN`/`HNN` -> `5NN` normalization,
  default `extract_spots(ctx)` trigger extraction, and HamDB verification hooks.
- `scripts/iaru.lua`: Wraps `scripts/contest.lua` with 5..6 character `*HQ`
  callsign handling (even when unlisted in `MASTER.SCP` or HamDB), ITU zone
  (`1`–`90`) cut-digit parsing (with post-RST prosign guards), and IARU
  member-society abbreviations.
- `scripts/cqww.lua`: Wraps `scripts/contest.lua` with soft CQ zone (`1`–`40`)
  prefix cross-checks across all 40 zones, opt-in secondary exchange fallback
  (`exchange_fallback = true`), and zone-verified online spot allowance.
- `scripts/general.lua`: Preserves Q-codes, ragchew vocabulary, prosigns, and
  short CW notation alongside general-band QSO text.
- `scripts/common.lua`: Shared helpers (`split_portable`, `is_dit_noise`,
  `extract_spots` supporting `CQ`, `TEST`, `QRZ?`, `TU`, `DE`, and `<CALL> 5NN`
  exchanges, `is_us_prefix`, `should_online_verify`, and `filter_online_spot`),
  resolved automatically via `package.path`.

## Regression Tests
The `Makefile` includes synthetic multi-station test generators covering QSB
fading, VFO drift, QRN static bursts, speed shifts, dense contest pileups, and
a real IARU contest capture (`Winrad_20090913_202519Z_7020kHz.wav`). The four
synthetic targets export `CWSKIMMER_NO_ONLINE_VERIFY=1`, while the two IARU
capture targets run with `scripts/iaru.lua` and report unique, `MASTER.SCP`,
and HamDB (`[HAMDB*]`) verified spot counts:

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
- `make clean`: Removes object files, binaries, and generated test WAVs
  (preserves trained `nn_*_weights.h` headers).
- `make clean-weights`: Removes generated training `.bin` datasets and
  `nn_*_weights.h` headers.
- `make distclean`: Runs both `clean` and `clean-weights`.

## Acknowledgments
- `Winrad_20090913_202519Z_7020kHz.wav` (48 kHz I/Q recording centered on
  7020 kHz, recorded 2009-09-13 at 20:25:19Z during a 2009 IARU Region 1 CW
  contest using a crystal-controlled SDR and an 80/40/30 m trap inverted-V
  dipole at 9 m) courtesy of Klaus, DK3QN (DK3QN SDR .wav files).
