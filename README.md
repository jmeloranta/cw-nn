# CW Skimmer (`cw-nn`)

A real-time, multi-channel Morse code (CW) skimmer written in pure C11 with a GTK4 waterfall/spectrum GUI, headless CLI/telnet DX spotter, and an integrated OpenMP neural network stack (tone slicer, element/gap classifier, WPM estimator, and frame-level Conv1D + BiGRU + CTC word decoder).

---

## Features

* **Wideband Multi-Channel Tracking:** Simultaneously tracks and decodes up to dozens of CW signals across a `50–5000 Hz` audio passband (or baseband I/Q) using sub-bin Goertzel/phasor correlators, Kalman frequency/drift tracking, and Successive Interference Cancellation (SIC) for adjacent-channel QRM (`70–220 Hz`).
* **Hybrid Bayesian + Neural Signal Processing (`--nn`):**
  * **Tone Slicer & Element/Gap CNN (`nn_morse.c` / `nn_weights.h`):** Dilated 1D CNN evaluating 12 spectro-temporal features (envelope, derivative, phase coherence, SNR, 5-bin local spectrum, `±9 Hz` spatial probes, and speed prior) to guide Bayesian tone detection and Viterbi decoding.
  * **Neural WPM Estimator (`nn_wpm.c` / `nn_wpm_weights.h`):** Predicts dot/dash timing directly from element and gap distributions across `12–45 WPM`, including Farnsworth spacing and heavy bug weighting.
  * **Frame-Level CRNN + CTC Word Decoder (`nn_morse_ctc_decode` / `nn_ctc_weights.h`):** A 2-layer dilated Conv1D + Bidirectional GRU trained with Connectionist Temporal Classification (CTC) over speed-normalized spectro-temporal frames (`A–Z`, `0–9`, `/`, `?`) to rescue QSK-clipped words, heavy bug fists, and multipath-faded callsigns alongside Viterbi.
* **Callsign Verification & Contest Spotter (`calldb.c`, `morse_callcorr.c`, `spots.c`):**
  * Validates decoded callsigns against `MASTER.SCP`, resolves 1-character Morse neighbors and clipped prefixes, splits glued contest exchanges (`5NN` + zone, `TEST`, `TU`), and emits deduplicated DX spots (`[SPOT*]` / `[SPOT]`) to stdout, CSV, log files, and local Telnet clients.
* **Flexible Audio & SDR Inputs:**
  * Live soundcard audio via `miniaudio`
  * Pre-recorded mono/stereo or I/Q `.wav` files (`--iq`)
  * Direct RTL-SDR (`librtlsdr`), `rtl_tcp`, and KiwiSDR network streams
* **Interactive GTK4 UI & Headless Mode (`-q`):**
  * Real-time spectrum display, waterfall with tracked carrier markers, per-channel live text view, and QSO/spot export—or `-q` for headless CLI/skimmer operation.

---

## Dependencies

* **Compiler:** GCC or Clang with C11 and OpenMP support (`-fopenmp`)
* **Libraries:**
  * `gtk4` (`pkg-config --cflags --libs gtk4`)
  * `libm`, `libpthread`, `libdl`
  * *Optional:* `librtlsdr` (`pkg-config --exists librtlsdr`) for direct RTL-SDR USB dongle support
* **Data:** Place `MASTER.SCP` in the working directory for callsign database verification and `SPOT*` tagging.

---

## Building

```bash
make
```

This builds the `./skimmer` executable using existing pre-trained weight headers (`nn_weights.h`, `nn_wpm_weights.h`, `nn_rerank_weights.h`, and `nn_ctc_weights.h` if present).

### Build & Maintenance Targets

| Target | Description |
| :--- | :--- |
| `make` | Build `./skimmer` |
| `make tests` | Generate synthetic test tracks `1–6` and run Viterbi-only (`--no-nn`) |
| `make nn-tests` | Generate synthetic test tracks `1–6` and run full NN + CTC (`--nn`) |
| `make contest-test` | Generate `test_contest.wav` and run Viterbi-only (`--no-nn`) |
| `make nn-contest-test` | Generate `test_contest.wav` and run full NN + CTC (`--nn`) |
| `make train-ctc` | Generate `24,000` Watterson HF multipath + off-air noise words and train `nn_ctc_weights.h` |
| `make train` | Regenerate element/tone/WPM/rerank datasets and retrain `nn_weights.h`, `nn_wpm_weights.h`, `nn_rerank_weights.h` |
| `make clean` | Remove object files, binaries, and generated test `.wav` / `.bin` files |
| `make distclean` | Run `clean` and remove all generated `nn_*_weights.h` headers |

---

## Usage

### Run on a WAV File (Headless CLI)

```bash
# Standard mono/stereo audio WAV
./skimmer -q --nn test_contest.wav

# Complex I/Q WAV recording (e.g., Winrad / SDR recording)
./skimmer -q --nn --iq Winrad_20090913_202519Z_7020kHz.wav

# Compare against pure Viterbi without neural networks
./skimmer -q --no-nn --iq Winrad_20090913_202519Z_7020kHz.wav
```

### Run with Live Audio or SDR (GTK4 GUI)

```bash
# Default soundcard input with GUI
./skimmer --nn

# Log decoded tracks and spots to file
./skimmer -q --nn --iq -l session.log Winrad_20090913_202519Z_7020kHz.wav
```

---

## Neural Network Training Pipeline

All training data generators and trainers are written in pure OpenMP C—no Python runtime is required.

1. **Frame-Level CTC CRNN (`gen_ctc_data.c` + `train_nn_ctc.c`):**
   * Synthesizes words drawn from `MASTER.SCP`, contest abbreviations, and alphanumeric strings across `14–42 WPM`.
   * Applies a **2-path ITU-R Watterson HF ionospheric Rayleigh fading channel** (`0.5–3.0 ms` differential delay, `0.3–3.5 Hz` Doppler spread), QSK first-element clipping, variable dash-to-dot weighting (`2.75–4.15×`), adjacent-channel QRM (`45–220 Hz`), and background noise sampled from `Winrad*.wav`.
   * Trains a 2-layer Conv1D + Bidirectional GRU (`48` hidden units per direction) with forward-backward CTC loss and exports `nn_ctc_weights.h`.

   ```bash
   make train-ctc && make
   ```

2. **Element, Tone Slicer & WPM Networks (`gen_nn_data.c`, `train_nn_morse.c`, `gen_wpm_data.c`, `train_nn_wpm.c`):**

   ```bash
   make train
   ```

---

## Project Layout

* **DSP & Tracking:** `dsp.c`, `dsp_acq.c`, `fft.c`, `tracker.c`, `correlator.c`, `correlator_probe.c`
* **Morse Timing & Viterbi:** `morse.c`, `morse_table.c`, `speed_lock.c`, `speed_hyp.c`, `viterbi.c`, `viterbi_helper.c`, `viterbi_score.c`, `viterbi_repair.c`
* **Neural Networks & Training:** `nn_morse.c`, `nn_wpm.c`, `nn_rerank.c`, `gen_nn_data.c`, `train_nn_morse.c`, `gen_wpm_data.c`, `train_nn_wpm.c`, `train_nn_rerank.c`, `gen_ctc_data.c`, `train_nn_ctc.c`
* **Callsign Correction & Spotter:** `calldb.c`, `morse_emit.c`, `morse_tokens.c`, `morse_callcorr.c`, `spots.c`, `spot_validate.c`, `telnet_spot.c`
* **Audio / SDR I/O & UI:** `audio.c`, `audio_wav.c`, `rtlsdr_in.c`, `rtltcp_in.c`, `kiwisdr_in.c`, `main.c`, `mon_out.c`, `ui*.c`
