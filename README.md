# CWSkimmer (Neural Network & Multi-Channel CW Decoder)

A real-time, multi-channel Morse code (CW) skimmer written in C11 with a GTK4
waterfall/spectrum UI, DX Cluster Telnet server, scriptable Lua profiles, and a
hybrid neural network + Viterbi decoding pipeline.

## Features
- **Wideband Multi-Channel Tracking:** Simultaneously acquires, tracks, and
  decodes dozens of CW signals across audio WAV files, Airspy / Airspy HF+
  receivers via SpyServer (with automatic DDC panning), RTL-SDR / `rtl_tcp`
  streams, or KiwiSDR receivers (`http://` and verified `https://` TLS) up to
  48 kHz spans, with center-of-spectrum VFO alignment, mouse-wheel spectrum
  zoom/pan, wheel VFO/monitor/passband tuning, and automatic channel-row
  centering and passband highlighting.
- **Live Stream WAV Recorder & Annotation Logger:** Captures pre-DSP 48 kHz
  16-bit PCM `.wav` recordings (stereo I/Q for SDRs, mono audio for sound cards)
  via the GTK4 `Rec` button or `--record` with automatic rollover splitting at
  the 4 GB RIFF WAV limit (`_part002.wav`, etc.), automatically tagging SDR
  recordings with the tuned center frequency and logging live callsign/frequency
  annotations to `<recording>.ann` (`--extract-ann` converts mono or I/Q `.ann`
  windows to `real_manual.bin`).
- **Airspy SpyServer & KiwiSDR Browsers:** Connects to local or remote
  SpyServer nodes (`--spyserver`) and discovers public KiwiSDR receivers with
  local caching, `/status` availability probing, and one-click auto-connect.
- **2D Time-Frequency Acquisition CNN:** Evaluates noise-normalized
  time-frequency patches to detect weak DX stations while rejecting key clicks,
  unkeyed carriers, and window sidelobes before allocating tracker slots.
- **Hybrid Neural Network & Viterbi Decoding:** Combines a spectro-temporal
  element/gap CNN, a 46-feature `CTC v11` 2-block Dilated Depthwise-Separable
  Conv1D (`{1, 3}`) + 4-head Relative-Bias Multi-Head Self-Attention (MHSA)
  sequence decoder (with dual-hypothesis speed batching, optional `ggml`
  Vulkan/GPU acceleration, boxcar-averaged frames, simultaneous 40 ms + 90 ms `dx_narrow_hann_window`
  5-probe I/Q features, sub-hop beat I/Q, verified pitch-hold Kalman AFC, and
  multi-repeat CTC consensus), `MASTER.SCP` / ITU callsign beam
  search, multi-hypothesis speed locking, 8–42 WPM slow-CW & hand-key/Farnsworth timing tolerance,
  neural WPM estimation, cross-word reranking, and optional shadow-Viterbi
  `MASTER.SCP` spot rescue (`--hybrid-spots`).
- **Operating Modes & Runtime `.ctc`/`.acq` Weights:** Selects among 7 built-in
  operating modes (`--mode <name>` or the GTK4 `Settings` popover) that pair
  per-tracker Lua post-processing profiles (`contest.lua`, `iaru.lua`,
  `cqww.lua`, `general.lua`, `cqonly.lua`, `dx.lua`, `raw.lua`) with loadable
  `.ctc` CTC weight files (`weights/contest.ctc`, `weights/general.ctc`,
  `weights/dx.ctc`) and Weak-DX acquisition weights (`weights/dx.acq`),
  falling back cleanly to compiled-in `nn_ctc_weights.h` and `nn_acq_weights.h`.
  Explicit `--lua` and `--ctc-weights` overrides are preserved regardless of
  flag ordering relative to `--mode`.
- **Background HamDB Verification:** Sends `MASTER.SCP`-verified run spots
  directly to Telnet while verifying non-SCP spots and S&P candidates in the
  background via HamDB (`libcurl`) with a 7-day local cache and thread-safe
  callsign database reloads.
- **Co-Channel, QSB & Pileup Separation:** Uses `95 Hz` adjacent-track
  acquisition/merge separation, sub-bin 3-probe phasor cancellation (`8`–`45 Hz`
  spacing), dual 40 ms + 90 ms narrow-filter (`~22 Hz` main lobe) I/Q probes, co-channel pileup shadow trackers, QSB
  trough tracking, and a toggleable QRN impulse noise blanker (`--nb` /
  `--no-nb`).
- **DX Cluster & Logging:** Built-in Telnet DX spot server, CSV spot logging,
  and `MASTER.SCP` callsign validation.
- **Zero Python Dependencies:** Synthetic training data generation (including
  Watterson HF fading, QSB troughs, asymmetric bug/hand-key element clipping, and
  overlapping multi-caller pileups) and model training are implemented in pure
  OpenMP-accelerated C, with centralized tuning constants in `nn_config.h`,
  validation `CER` early stopping, `--finetune` / `--hard-focus` / `--mix`
  checkpoint adaptation, and `--dump-ctc-data` real-capture dataset export.

## CTC v11 Neural Architecture (`CtcNetV10`, 312,816 Parameters)

```text
                         INPUT FEATURES (Speed-Normalized, Boxcar-Averaged)
                        [ T = 256 frames x 46 features ]
        (envelope, 5 FFT bins, 40ms + 90ms narrow 5-probe I/Q, sub-hop beat)
                                        |
                                        v
+-------------------------------------------------------------------------------+

|  STEM STAGE 1: Conv1D (k=5, stride=1, pad=2) + LeakyReLU (alpha=0.05)         |
|  [ 256 x 46 ] --> [ 256 x 64 ]                                                |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+

|  STEM STAGE 2: Conv1D (k=3, stride=1, pad=1) + LeakyReLU (alpha=0.05)         |
|  [ 256 x 64 ] --> [ 256 x 128 ]  (d_model = 128)                              |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+===============================================================================+

|  CONFORMER-STYLE BLOCK  b in { 0, 1 }   |   CTC10_DILS_INIT = { 1, 3 }        |
|  (Block 0: dil=1 [5-frame span]  -->  Block 1: dil=3 [13-frame span])         |
|                                                                               |
|    +---------------------------------------------------------------------+    |
|    | 1. Depthwise-Separable Conv1D Sub-layer                             |    |
|    |    x --> LayerNorm --> DWConv1D (k=5, dil=dils[b]) --> LeakyReLU    |    |
|    |      --> PWConv1D (128->128) --> LeakyReLU --> (+) x                |    |
|    +---------------------------------------------------------------------+    |
|                                       |                                       |
|                                       v                                       |
|    +---------------------------------------------------------------------+    |
|    | 2. Relative-Bias Multi-Head Self-Attention (4 Heads x 32 Dim)       |    |
|    |    x --> LayerNorm --> Q, K, V projections (128->128)                |    |
|    |      --> Scaled Dot-Product + rel_bias[4][+/-48 frames] --> Softmax |    |
|    |      --> Dropout (12% train) --> Out Proj (128->128) --> (+) x      |    |
|    +---------------------------------------------------------------------+    |
|                                       |                                       |
|                                       v                                       |
|    +---------------------------------------------------------------------+    |
|    | 3. Position-Wise Feed-Forward Network (FFN)                         |    |
|    |    x --> LayerNorm --> Linear (128->192) --> LeakyReLU               |    |
|    |      --> Dropout (12% train) --> Linear (192->128) --> (+) x        |    |
|    +---------------------------------------------------------------------+    |
+=======================================+=======================================+
                                        |  (Repeated 2x: Block 0 -> Block 1)
                                        v
+-------------------------------------------------------------------------------+

|  OUTPUT HEAD: Final LayerNorm --> Linear Classifier (128 -> 40) --> LogSoftmax|
|  [ 256 x 128 ] --> [ 256 x 40 log-probabilities ]                             |
|  Classes: 0..25 (A-Z), 26..35 (0-9), 36 (/), 37 (?), 38 (space), 39 (blank)   |
+---------------------------------------+---------------------------------------+
                                        |
                    +-------------------+-------------------+
                    v                                       v
      +--------------------------+            +---------------------------+

      |     TRAINING (C11/OMP)   |            |   INFERENCE (Vulkan/CPU)  |
      |  Forward-Backward CTC    |            |  Prefix Beam Search (W=16)|
      |  Loss + AdamW + Cosine   |            |  + MASTER.SCP & CW Bigram |
      +--------------------------+            +---------------------------+
```
## Dependencies

### Arch Linux Packages
Install the required build toolchain, core libraries, and optional GPU/SDR/TLS
packages via `pacman`:
```bash
# Required build tools and core libraries
sudo pacman -S --needed base-devel pkgconf gtk4 lua curl openssl

# Optional: GPU/CPU acceleration via ggml (install ggml-vulkan for Vulkan GPU support)
sudo pacman -S --needed ggml ggml-vulkan

# Optional: Direct RTL-SDR USB capture, zip packaging, and code formatting
sudo pacman -S --needed rtl-sdr zip clang
```
*(Note: On Arch Linux, `ggml` splits hardware backends into separate packages
such as `ggml-vulkan` and `ggml-blas`. Always upgrade `ggml` and its backend
packages together in a single `sudo pacman -Syu` transaction.)*

### General Linux / Debian / Ubuntu Dependencies
- **Compiler & Build:** `gcc` (with `-std=c11` and `-fopenmp`), `make`,
  `pkg-config`
- **Libraries:** `gtk4` (`libgtk-4-dev`), Lua (`lua5.4`, `lua5.3`, `lua`, or
  `luajit` development package via `pkg-config`), `libm`, `libpthread`, `libdl`
- **Optional GPU Acceleration:** `ggml` (`libggml` + `libggml-base` with
  Vulkan, CUDA, or Metal backend) enabled via `make USE_GGML=1`
- **Optional Network & TLS Support:** `libcurl` (`libcurl4-openssl-dev`) for
  KiwiSDR/SpyServer directory refreshes and background HamDB lookups (disable at
  launch with `CWSKIMMER_NO_ONLINE_VERIFY=1` or toggle live in `Settings`);
  `openssl` (`libssl-dev`) for verified `https://` / `wss://` KiwiSDR sessions
- **Optional Hardware Support:** Airspy / Airspy HF+ via `spyserver` (built-in
  TCP/IP client); `librtlsdr` (`librtlsdr-dev`) for direct RTL-SDR USB capture
- **Optional Formatting:** `clang-format` (`sudo apt install clang-format`)

## Building

### Standard Build (Using Pre-Trained Weights)
If `nn_weights.h`, `nn_wpm_weights.h`, `nn_rerank_weights.h`,
`nn_ctc_weights.h`, and `nn_acq_weights.h` are already present:
```bash
# Standard CPU build
make

# GPU-accelerated build (Vulkan / CUDA / Metal via ggml)
make USE_GGML=1
```

### Training & Fine-Tuning from Scratch
Training is isolated from regular `make` builds, reads shared feature,
curriculum (8-epoch clean-alphabet warmup before QRM/noise), and early-stopping
hyperparameters from `nn_config.h`, and samples background noise from any
`tests/Winrad*.wav` I/Q recordings:
```bash
# Full data generation and training from scratch (pass USE_GGML=1 for GPU CTC training)
make USE_GGML=1 train

# Retrain only the CTC v11 sequence model (also exports weights/general.ctc)
make USE_GGML=1 train-ctc

# Build all 3 runtime .ctc weight profiles (general.ctc, contest.ctc, dx.ctc):
# 1. Train base general CTC weights (28 epochs, automatically exports weights/general.ctc)
make USE_GGML=1 train-ctc

# 2. Capture off-air IARU sequences (real_iaru.bin) and fine-tune -> weights/general.ctc
make USE_GGML=1 finetune-ctc

# 3. Fine-tune on hard pileups/QSB/QRM -> weights/contest.ctc
make USE_GGML=1 finetune-ctc-contest

# 4. Fine-tune on Weak-DX curriculum (-6..+14 dB SNR, Watterson QSB) -> weights/dx.ctc
make USE_GGML=1 finetune-ctc-dx

# Extract manual .wav.ann annotations into real_manual.bin and fine-tune with --mix
./skimmer --extract-ann cwcap_spyserver_iq_7020kHz_20261219_061323Z.wav
make extract-ann WAV=cwcap_spyserver_iq_7020kHz_20261219_061323Z.wav

# Or invoke train_nn_ctc directly with custom off-air mixing or --hard-focus sampling
./train_nn_ctc nn_ctc_data.bin 12 --finetune --mix real_iaru.bin --mix-pct 15
./train_nn_ctc nn_ctc_dx.bin 8 --finetune --in-ctc weights/dx.ctc --out-ctc weights/dx.ctc --mix real_manual.bin --mix-pct 20
./train_nn_ctc nn_ctc_hard.bin 10 --finetune --hard-focus
make USE_GGML=1

# Retrain only the 2D Acquisition CNN (or build Weak-DX weights/dx.acq)
make train-acq
make train-acq-dx
```

### Manual Annotation & Fine-Tuning Workflow
1. **Record & Annotate Live:** Enable `Rec` in the GTK4 toolbar (or `--record`),
   tune the monitor passband onto a target station, type the true callsign/text
   into `Call @ RX...`, and click `Log` right after the transmission ends to
   record `<capture>.wav` + `<capture>.wav.ann`.
2. **Extract Windows:** Convert `.ann` annotations into `real_manual.bin`
   (appends across multiple captures):
   ```bash
   ./skimmer --extract-ann <capture>.wav
   # or: make extract-ann WAV=<capture>.wav
   ```
3. **Fine-Tune Weights:** Copy `real_manual.bin` to your training machine and
   mix it into CTC fine-tuning (`--mix real_manual.bin --mix-pct 20`):
   ```bash
   ./train_nn_ctc nn_ctc_dx.bin 8 --finetune --in-ctc weights/dx.ctc --out-ctc weights/dx.ctc --mix real_manual.bin --mix-pct 20
   ```

## Usage

```bash
# Generate all 8 synthetic regression WAVs in tests/ (including 9–11 WPM & Farnsworth track 8)
make tests

# Select an operating mode (pairs Lua rules + .ctc weights automatically)
./skimmer -q --nn --mode contest tests/test_contest.wav
./skimmer -q --nn --mode dx tests/test_track2.wav
./skimmer -q --nn --mode general --ctc-weights weights/general.ctc tests/test_track1.wav

# Headless mode with IARU HF Championship or CQ WW CW contest profiles
./skimmer -q --nn --iq --lua scripts/iaru.lua tests/Winrad_20090913_202519Z_7020kHz.wav
./skimmer -q --nn --hybrid-spots --iq --iq-offset -24 --lua scripts/iaru.lua tests/Winrad_20090913_202519Z_7020kHz.wav
./skimmer -q --nn --lua scripts/cqww.lua tests/test_contest.wav

# Headless mode with general band / ragchew profile or raw pass-through mode
./skimmer -q --nn --lua scripts/general.lua tests/test_track1.wav
./skimmer -q --lua scripts/raw.lua tests/test_track1.wav

# Headless mode using the classical Viterbi decoder (no neural network)
./skimmer -q --no-nn --lua scripts/general.lua tests/test_track1.wav

# Capture or record live I/Q from Airspy (SpyServer), KiwiSDR, rtl_tcp, or RTL-SDR
./skimmer -q --spyserver 127.0.0.1:5555 -f 7000 --nn --no-nb --record
./skimmer -q --spyserver 127.0.0.1:5555 --spyserver-gain 4 -f 14020 --nn
./skimmer -q --kiwisdr kiwi.example.org:8073 -f 7020 --record
./skimmer -q --rtltcp 127.0.0.1:1234 -f 14025 --record capture_20m.wav
./skimmer -q --record audio_capture.wav

# Replay an auto-named SpyServer capture (auto-detects --iq, -f, and --iq-offset)
./skimmer -q --nn --no-nb cwcap_spyserver_iq_7020kHz_20261219_061323Z.wav

# Replay a generic 2-channel SDR I/Q capture or 1-channel audio capture
./skimmer -q --nn --iq cwcap_kiwisdr_iq_7020kHz_20261218_020000Z.wav
./skimmer -q --nn audio_capture.wav

# Export verified off-air CTC training sequences or extract .wav.ann annotations
./skimmer -q --no-nb --nn --hybrid-spots --iq --iq-offset -24 --lua scripts/iaru.lua --dump-ctc-data real_iaru.bin tests/Winrad_20090913_202519Z_7020kHz.wav
./skimmer --extract-ann cwcap_spyserver_iq_7020kHz_20261219_061323Z.wav --out-bin real_manual.bin

# Customize or disable the broadband QRN impulse noise blanker at launch
./skimmer --nb --nb-level 4.0
./skimmer --no-nb

# Disable background HamDB lookups at launch
CWSKIMMER_NO_ONLINE_VERIFY=1 ./skimmer -q --nn tests/test_contest.wav

# Launch the GTK4 graphical waterfall & channel monitor (optionally with --hybrid-spots)
./skimmer
./skimmer --hybrid-spots
```
## Lua Profiles
- `scripts/contest.lua` (default): Contest token arbitration across Viterbi,
  CTC, and `MASTER.SCP` candidates, post-`TU` sign-off recovery, QSK-clipped
  callsign/exchange rescue, strict run-station spot extraction (with S&P
  separation for pileup callers), and HamDB hooks.
- `scripts/iaru.lua`: Wraps `scripts/contest.lua` with `*HQ` callsign handling
  (including unlisted HQ stations), ITU zone (`1`–`90`) cut-digit parsing, and
  IARU member-society abbreviations.
- `scripts/cqww.lua`: Wraps `scripts/contest.lua` with CQ zone (`1`–`40`)
  prefix cross-checks and run-station-only spot triggers.
- `scripts/general.lua`: Preserves Q-codes, ragchew vocabulary, and prosigns
  with general QSO spotting while disabling `MASTER.SCP` callsign substitution.
- `scripts/cqonly.lua`: Spots only stations actively calling `CQ` (ignoring S&P
  callers), verifying base callsigns against `MASTER.SCP` without rewriting.
- `scripts/dx.lua`: Weak-DX profile focused on `CQ DX`, `DE`, and split
  (`UP`/`QSX`) calls with relaxed repeat rules and HamDB verification.
- `scripts/raw.lua`: Pass-through profile that disables Lua token rewriting,
  spot extraction, HamDB lookups, and `MASTER.SCP` callsign substitution.
- `scripts/common.lua`: Shared callsign, portable suffix validation, spot
  extraction, and HamDB verification helpers.

## Testing & Maintenance

Regression tests and fixtures live in `tests/` (driven by `tests/run_tests.sh`):

```bash
# Run all 6 standard regression and contest capture suites
make check-all

# Run Weak-DX QSB/flutter benchmark (compares NN vs Viterbi on tests/test_dx.wav)
make USE_GGML=1 dx-test

# Run full-band 48 kHz IARU contest capture checks (--iq-offset -24)
make iaru-fullband-test
make USE_GGML=1 nn-iaru-fullband-test

# Run every suite including full-band IARU in one pass
bash tests/run_tests.sh all

# Run individual test suites
make test nn-tests contest-test nn-contest-test dx-test iaru-contest-test nn-iaru-contest-test iaru-fullband-test nn-iaru-fullband-test

# Build and run ThreadSanitizer data-race verification (with OpenMP enabled)
make tsan-test

# Format C source and header files
make format

# Package C/H sources, runtime weights/*, Lua scripts, MASTER.SCP, and tests into cw-nn.zip
make zip

# Clean build artifacts (preserves trained weight headers and .bin datasets),
# or distclean to remove all datasets and weights
make clean
make distclean
```

*(Note: `iaru-contest-test`, `nn-iaru-contest-test`, `iaru-fullband-test`, `nn-iaru-fullband-test`, and `check-all` require `tests/Winrad_20090913_202519Z_7020kHz.wav`; run `make test nn-tests contest-test nn-contest-test` if testing without the Winrad I/Q capture.)*

## Acknowledgments
- `tests/Winrad_20090913_202519Z_7020kHz.wav` (48 kHz I/Q recording centered
  on 7020 kHz, recorded 2009-09-13 at 20:25:19Z during a 2009 IARU Region 1 CW
  contest using a crystal-controlled SDR and an 80/40/30 m trap inverted-V
  dipole at 9 m) courtesy of Klaus, DK3QN (DK3QN SDR .wav files).
