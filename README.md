# CW Skimmer (`cw-nn`)

A real-time, multi-channel Morse code (CW) skimmer written in pure C11 with a GTK4 waterfall/spectrum GUI, headless CLI/telnet DX spotter, and an integrated OpenMP neural network stack (tone slicer, element/gap classifier, WPM estimator, and frame-level Conv1D + BiGRU + CTC word decoder).

---

## Features

* **Wideband Multi-Channel Tracking & Auto-Width I/Q:**
  * Simultaneously tracks and decodes dozens of CW signals across a `5.0 kHz` default audio passband or up to **`85.0 kHz`** of baseband I/Q (`-w <khz>`).
  * When `--iq` is used on a `.wav` recording without `-w`, the passband width automatically scales to the recording's native Nyquist bandwidth (e.g., `24 kHz` for a `48 kHz` I/Q WAV, up to `85 kHz` for `192 kHz` I/Q WAVs) in both GUI and CLI modes.
  * Uses sub-bin Goertzel/phasor correlators, Kalman frequency/drift tracking, sub-window time-domain Successive Interference Cancellation (SIC) for adjacent-channel QRM (`10–220 Hz`), and a **Co-Channel Dual-Threshold Shadow Slicer (`cochannel_shadow.c`)** to separate overlapping pileup callers (`0.3–10 Hz` apart) at independent WPM cadences.
* **Hybrid Bayesian + Neural Signal Processing (`--nn`):**
  * **Tone Slicer & Element/Gap CNN (`nn_morse.c` / `nn_weights.h`):** Dilated 1D CNN evaluating 12 spectro-temporal features (envelope, derivative, phase coherence, SNR, 5-bin local spectrum, `±9 Hz` spatial probes, and speed prior) to guide Bayesian tone detection and Viterbi decoding.
  * **Neural WPM Estimator (`nn_wpm.c` / `nn_wpm_weights.h`):** Predicts dot/dash timing directly from element and gap distributions across `12–45 WPM`, including Farnsworth spacing and heavy bug weighting.
  * **Frame-Level CRNN + CTC Word Decoder (`nn_morse_ctc_decode` / `nn_ctc_weights.h`):** A 2-layer dilated Conv1D + Bidirectional GRU trained with Connectionist Temporal Classification (CTC) over speed-normalized spectro-temporal frames (`A–Z`, `0–9`, `/`, `?`) to rescue QSK-clipped words, heavy bug fists, and multipath-faded callsigns alongside 2-word Viterbi segmentation (`speed_lock.c`).
* **Callsign Verification & Contest Spotter (`calldb.c`, `morse_callcorr.c`, `spots.c`):**
  * Validates decoded callsigns against `MASTER.SCP` (with automatic `/` portable/prefix base lookup), preserves high-SNR special-event ITU callsigns, resolves 1-character Morse neighbors and double-digit split artifacts, splits glued contest exchanges (`5NN` + zone, `TEST`, `TU`), and emits deduplicated DX spots (`[SPOT*]` / `[SPOT]`) to stdout, CSV, log files, and local Telnet clients.
* **Flexible Audio & SDR Inputs (CLI or Live GUI Switching):**
  * Live soundcard audio via `miniaudio`
  * Pre-recorded mono/stereo or complex I/Q `.wav` files (`--iq`)
  * Direct RTL-SDR (`librtlsdr`), `rtl_tcp`, and KiwiSDR network streams
* **Interactive GTK4 UI & Silent Headless Mode (`-q`):**
  * Real-time spectrum display and smooth waterfall with tracked carrier markers.
  * **Split Active Channels & DX Spots View (`ui_channels.c`):** Live channel decode rows on the left alongside a scrollable **DX Spots** panel on the right (**green** with `*` for `MASTER.SCP` matches, **blue** for unverified calls). Clicking any spot immediately tunes monitor audio (`monitor_hz`) to that station's frequency.
  * **Live Toolbar Controls (`ui_toolbar.c`):** Hot-swap audio/SDR sources via the **Source** menu (`Audio`, `WAV` file browser, `RTL-SDR`, `rtl_tcp`, `KiwiSDR`), toggle decoders (`vit+nn`, `wpm+nn`, `Auto SQL`), adjust squelch, export spots/QSOs, and configure **Monitor Audio**, **Strict `MASTER.SCP`**, **VFO Frequency**, **Passband Width**, **I/Q Offset**, **Telnet DX Server**, and **Callsign DB reload** live in **Settings**—or use `-q` for fast, silent headless operation.

---

## Installation & Training

### 1. Install System Dependencies

* **Debian / Ubuntu:**
  ```bash
  sudo apt update
  sudo apt install build-essential pkg-config libgtk-4-dev librtlsdr-dev
  ```
* **Fedora / RHEL:**
  ```bash
  sudo dnf install gcc make pkgconf-pkg-config gtk4-devel rtl-sdr-devel
  ```
* **Arch Linux:**
  ```bash
  sudo pacman -S base-devel pkgconf gtk4 rtl-sdr
  ```
*(Note: `librtlsdr` is optional; if not installed, `make` automatically builds without direct USB RTL-SDR support while keeping WAV, soundcard, `rtl_tcp`, and KiwiSDR inputs enabled.)*

### 2. Add `MASTER.SCP` (Optional, Recommended)

Download the plain-text `MASTER.SCP` callsign database from [supercheckpartial.com](http://supercheckpartial.com) and place it in the repository root directory:

```bash
cp /path/to/MASTER.SCP ./MASTER.SCP
```

### 3. Train the Neural Network Weights & Compile

All training data generators and trainers are written in pure OpenMP C—no Python runtime is required.

* **Option A — Quick Build (if `nn_*_weights.h` headers are already present):**
  ```bash
  make
  ```
* **Option B — Full From-Scratch Neural Training + Compilation:**
  *(If a `Winrad*.wav` off-air I/Q recording is present in the directory, the training generators automatically sample real HF band noise from it.)*
  ```bash
  # 1. Generate datasets & train tone slicer, element/gap CNN, WPM, and reranker networks
  make train

  # 2. Generate 24,000 Watterson HF multipath words & train the Conv1D + BiGRU + CTC decoder
  make train-ctc

  # 3. Compile ./skimmer with all trained neural network weight headers linked in
  make
  ```

### 4. Verify the Build

```bash
make nn-tests nn-contest-test
```

### Build & Maintenance Targets

| Target | Description |
| :--- | :--- |
| `make` | Build `./skimmer` |
| `make train` | Regenerate element/tone/WPM/rerank datasets and retrain `nn_weights.h`, `nn_wpm_weights.h`, `nn_rerank_weights.h` |
| `make train-ctc` | Generate `24,000` Watterson HF multipath + off-air noise words and train `nn_ctc_weights.h` |
| `make tests` | Generate synthetic test tracks `1–6` and run Viterbi-only (`--no-nn`) |
| `make nn-tests` | Generate synthetic test tracks `1–6` and run full NN + CTC (`--nn`) |
| `make contest-test` | Generate `test_contest.wav` and run Viterbi-only (`--no-nn`) |
| `make nn-contest-test` | Generate `test_contest.wav` and run full NN + CTC (`--nn`) |
| `make clean` | Remove object files, binaries, and generated test `.wav` / `.bin` files |
| `make distclean` | Run `clean` and remove all generated `nn_*_weights.h` headers |

---

## Usage

### Run with Live Audio or SDR (GTK4 GUI)

```bash
# Launch GUI (switch between Soundcard, WAV, RTL-SDR, rtl_tcp, or KiwiSDR via the Source button)
./skimmer --nn

# Open a complex I/Q WAV directly in the GTK4 waterfall + DX Spots GUI
./skimmer --nn --iq -f 7020 Winrad_20090913_202519Z_7020kHz.wav

# Connect directly to a remote KiwiSDR HF receiver
./skimmer --nn --kiwisdr https://example.com -f 7020
```

### Run on a WAV File (Silent Headless CLI)

```bash
# Standard mono/stereo audio WAV
./skimmer -q --nn test_contest.wav

# Complex I/Q WAV recording (automatically uses full WAV Nyquist width up to 85 kHz)
./skimmer -q --nn --iq Winrad_20090913_202519Z_7020kHz.wav

# Restrict I/Q scan width to 5 kHz and log spots/tracks to file
./skimmer -q --nn --iq -w 5 -l session.log Winrad_20090913_202519Z_7020kHz.wav

# Compare against pure Viterbi without neural networks
./skimmer -q --no-nn --iq Winrad_20090913_202519Z_7020kHz.wav
```

---

## Neural Network Architecture

1. **Frame-Level CTC CRNN (`gen_ctc_data.c` + `train_nn_ctc.c`):**
   * Synthesizes words drawn from `MASTER.SCP`, contest abbreviations, and alphanumeric strings across `14–42 WPM`.
   * Applies a **2-path ITU-R Watterson HF ionospheric Rayleigh fading channel** (`0.5–3.0 ms` differential delay, `0.3–3.5 Hz` Doppler spread), QSK first-element clipping, variable dash-to-dot weighting (`2.75–4.15×`), adjacent-channel QRM (`45–220 Hz`), and background noise sampled from `Winrad*.wav`.
   * Trains a 2-layer Conv1D + Bidirectional GRU (`48` hidden units per direction) with forward-backward CTC loss and exports `nn_ctc_weights.h`.
2. **Element, Tone Slicer & WPM Networks (`gen_nn_data.c`, `train_nn_morse.c`, `gen_wpm_data.c`, `train_nn_wpm.c`):**
   * Exports `nn_weights.h`, `nn_wpm_weights.h`, and `nn_rerank_weights.h` for real-time frame slicing, timing estimation, and candidate reranking.

---

## Project Layout

* **DSP, Tracking & Co-Channel Separation:** `dsp.c`, `dsp_acq.c`, `fft.c`, `tracker.c`, `correlator.c`, `correlator_probe.c`, `cochannel_shadow.c`
* **Morse Timing & Viterbi:** `morse.c`, `morse_table.c`, `speed_lock.c`, `speed_hyp.c`, `viterbi.c`, `viterbi_helper.c`, `viterbi_score.c`, `viterbi_repair.c`
* **Neural Networks & Training:** `nn_morse.c`, `nn_wpm.c`, `nn_rerank.c`, `gen_nn_data.c`, `train_nn_morse.c`, `gen_wpm_data.c`, `train_nn_wpm.c`, `train_nn_rerank.c`, `gen_ctc_data.c`, `train_nn_ctc.c`
* **Callsign Correction & Spotter:** `calldb.c`, `morse_emit.c`, `morse_tokens.c`, `morse_callcorr.c`, `spots.c`, `spot_validate.c`, `telnet_spot.c`
* **Audio / SDR I/O & UI:** `audio.c`, `audio_wav.c`, `rtlsdr_in.c`, `rtltcp_in.c`, `kiwisdr_in.c`, `main.c`, `mon_out.c`, `ui.c`, `ui_toolbar.c`, `ui_spectrum.c`, `ui_waterfall.c`, `ui_channels.c`, `ui_markup.c`, `ui_export.c`
