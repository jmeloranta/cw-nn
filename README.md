# CW-NN Skimmer

A real-time, multi-channel **CW (Morse Code) Skimmer** written in pure C11 with a GTK4 waterfall/spectrum UI, Bayesian + Kalman multi-station tracking, Successive Interference Cancellation (SIC) for contest pileups, Viterbi sequence decoding, and an optional **zero-dependency pure-C11/OpenMP 1D-CNN (`vit+nn`)** neural decoder.

---

## Key Features

* **Multi-Channel Wideband DSP (`192 kHz` IF Pipeline)**
  * Tracks up to **128 simultaneous stations** across passbands from **2 kHz to 85 kHz** (`11.72 Hz/bin` zero-padded 16384-pt FFT at `5 ms` hop rate).
  * **Pre-Trigger Ring Replay (`1.36 s`)**: Rewinds audio upon signal acquisition so the opening `CQ` or first callsign letters are never clipped.
  * **2-State Kalman AFC & Sub-Bin Tracking**: Tracks drifting signals (`DRF`) while locking verified contest Run stations on-frequency against off-frequency pileup callers.
* **Contest Pileup & Noise Resilience**
  * **Coherent SIC Nulling + Adaptive 40 ms Matched Filter**: Cancels spectral leakage from adjacent strong stations (`25–220 Hz` away) during `QRM` collisions.
  * **Dual-Envelope QSB Slicer & Wideband QRN Blanker**: Adapts to deep fading (`QSB`) and blanks atmospheric static crashes (`QRN`).
  * **Bimodal WPM & Run/Caller Turn-Over Tracking**: Locks onto operator keying speeds (`12–45+ WPM`) and re-snaps rapidly when a slower or faster S&P caller answers a Run station.
* **Hybrid Viterbi + Pure-C11 Neural Decoder (`vit` / `vit+nn`)**
  * **Dynamic Programming Viterbi Segmenter**: Evaluates character timing, gap ratios, callsign grammar states, and element split/merge repairs.
  * **Pure-C11 Dilated Conv1D + Squeeze-and-Excitation CNN**: Trained and inferred entirely in C11 + OpenMP (no Python/PyTorch required). Uses 10-feature speed-normalized windows (including inter-frame phase coherence and 5-bin spectral context) to assist character scoring and `WORD_GAP` segmentation.
* **Contest Spotter & Callsign Verification (`MASTER.SCP`)**
  * Verifies callsigns against `MASTER.SCP` (1-character and Morse-element edit-distance rescue, plus multi-send consensus voting).
  * Automatically spots Run stations (`CQ`, `TEST`, `QRZ?`, `<CALL> TEST`) to the UI banner, `cw_skimmer_log.txt`, and `cw_spots.csv` while filtering out transient S&P callers.
* **Flexible Audio & SDR Inputs + Click-to-Monitor**
  * Supports **Stereo I/Q WAV**, **Mono Audio WAV**, **Soundcard/Microphone Capture**, **RTL-SDR (`librtlsdr`)**, **`rtl_tcp`**, and **KiwiSDR** network streams.
  * Clicking any trace on the GTK4 spectrum/waterfall tunes a complex BFO + `440 Hz` CW bandpass filter onto that station at a `650 Hz` sidetone.

---

## Requirements

* **Compiler**: `gcc` (C11 with OpenMP `-fopenmp`)
* **Libraries**:
  * `gtk4` (`pkg-config --cflags --libs gtk4`)
  * `librtlsdr` *(optional, auto-detected via `pkg-config` for `--rtlsdr` support)*
  * Standard POSIX math/pthread/dl libraries (`-lm -lpthread -ldl`)
* **Callsign Database** *(optional)*: Place `MASTER.SCP` in the working directory (or pass `-d /path/to/MASTER.SCP`).

---

## Building & Training

```bash
# Train the pure-C11 CNN (if nn_weights.h is missing) and build skimmer + benchmark generators
make

# Force-regenerate synthetic training data and retrain the neural network from scratch
make train

# Verify all source files adhere to the <= 200 lines/file rule
make check-lines

# Run synthetic regression benchmarks (pure Viterbi vs. Hybrid NN+Viterbi)
make tests
make nn-tests
```

---

## Usage

```bash
./skimmer [options] [input.wav]
```

### Common Examples

```bash
# Decode a stereo I/Q WAV recording on 40m with debug element logs and CSV spots
./skimmer -f 7020.0 -c cw_spots.csv --iq recording_7020kHz.wav

# Run headless (-q) with Hybrid NN+Viterbi (--nn) enabled
./skimmer -q --nn --iq -c spots.csv -l decode.log recording_7020kHz.wav

# Live RTL-SDR capture on 7020 kHz with 40 kHz skimmer passband
./skimmer --rtlsdr 0 -f 7020.0 -w 40.0

# Live KiwiSDR stream
./skimmer --kiwisdr https://kiwisdr.com -f 14025.0
```

### CLI Options

| Option | Description |
| :--- | :--- |
| `-s, --squelch <snr>` | Base detection SNR threshold (default: `3.8`) |
| `--no-auto` | Disable dynamic auto-squelch on startup |
| `-f, --freq <khz>` | USB VFO / I/Q center frequency in kHz (e.g., `7020.0`) |
| `-w, --width <khz>` | Decoder passband width in kHz (`2.0`–`85.0`, default: `5.0`) |
| `-d, --db <file>` | Path to `MASTER.SCP` callsign database (default: `MASTER.SCP`) |
| `--strict-db` | Only emit DX spots verified in `MASTER.SCP` |
| `--nn` / `--no-nn` | Enable or disable the Hybrid `vit+nn` decoder on startup |
| `--iq` | Treat stereo WAV input as quadrature I/Q (`+1500 Hz` IF shift + AGC) |
| `--iq-offset <khz>` | Pan I/Q baseband offset in kHz (`-40.0` to `+40.0`) |
| `--rtlsdr [idx]` | Capture live I/Q from RTL-SDR device index (default: `0`) |
| `--rtltcp <host[:port]>` | Capture live I/Q from a remote `rtl_tcp` server (default port `1234`) |
| `--kiwisdr <host[:port]> [pwd]` | Capture live HF I/Q from a KiwiSDR server (default port `8073`) |
| `--rtlsdr-gain <db>` | Set RTL-SDR/Kiwi manual gain in dB (default: auto) |
| `--rtlsdr-direct <mode>` | RTL-SDR direct sampling: `0`=off, `1`=I-ADC, `2`=Q-ADC (HF) |
| `--tuner-bw <khz>` | Analog tuner IF filter bandwidth in kHz (`0`=auto) |
| `--ppm <err>` | Crystal frequency correction in PPM (default: `0`) |
| `--upconverter <khz>` | HF upconverter LO frequency in kHz (e.g., `125000.0`) |
| `--monitor` / `--no-monitor` | Enable or disable speaker/headphone CW monitor audio |
| `-l, --log <file>` | Decoded text output log file (default: `cw_skimmer_log.txt`) |
| `-c, --csv <file>` | DX spot output log file (default: `cw_spots.csv`) |
| `-q, --quiet` | Headless mode (no GTK4 GUI; print spots to stdout) |
| `--debug-elements` | Print element timings and acquisition diagnostics to stderr/log |

---

## GTK4 Interface Controls

* **Waterfall & Spectrum**: Click anywhere on the spectrum or waterfall to tune the narrowband CW monitor receiver (`650 Hz` pitch) onto that frequency.
* **Toolbar**:
  * **Device / Band / Freq / Gain / Width**: Select input source, amateur band preset, VFO frequency, RF gain, and passband width (`5k`–`80k`).
  * **Squelch Slider & `Auto SQL`**: Adjust base SNR threshold or let auto-squelch adapt to band noise.
  * **`vit` / `vit+nn` Toggle**: Switch live between pure Viterbi and Hybrid Neural+Viterbi decoding.
  * **`Clear` / `Export Info`**: Clear active channel text buffers or export decoded logs and spots.
* **Channel Table**: Displays active verified channels with frequency, WPM, live `TX` keying indicator, channel condition badge (`CLR`, `QRM`, `QRN`, `DRF`, `QSB`), current Morse symbol, and syntax-highlighted decoded text (`×` drops a track).

---

## Project Layout

* **`main.c`, `skimmer.h`**: CLI parsing, lifecycle, and shared `DecoderState` / `StationTracker` definitions.
* **`dsp.c`, `dsp_acq.c`, `fft.c`, `tracker.c`**: FFT framing, noise-floor estimation, pre-trigger acquisition, and Kalman AFC.
* **`correlator.c`, `correlator_probe.c`**: Coherent complex correlator, dual-envelope QSB slicer, and SIC QRM nulling.
* **`morse.c`, `morse_table.c`, `speed_lock.c`, `speed_hyp.c`**: Adaptive WPM estimation, bimodal timing, and turn-over tracking.
* **`viterbi*.c`**: Dynamic programming Morse sequence decoder, callsign state machine, and element repair.
* **`morse_emit.c`, `morse_tokens.c`, `morse_callcorr.c`**: Token segmentation, glued exchange splitting, and `MASTER.SCP` rescue.
* **`nn_morse.c`, `gen_nn_data.c`, `train_nn_morse.c`**: Pure-C11/OpenMP neural network data generator, trainer, and inference engine.
* **`spots.c`, `spot_validate.c`, `calldb.c`**: Run-station spot extraction, deduplication, and `MASTER.SCP` binary search.
* **`audio*.c`, `mon_out.c`, `rtlsdr_in.c`, `rtltcp_in.c`, `kiwisdr_in.c`**: Audio/SDR capture backends and click-to-tune CW audio monitor.
* **`ui*.c`**: Modular GTK4 dark-mode interface (toolbar, spectrum/waterfall, channel list, and export dialog).
