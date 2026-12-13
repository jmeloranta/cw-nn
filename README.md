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
| `make train` | Regenerate element/tone/WPM/rerank datasets and retrain all neural weight headers (`nn_weights.h`, `nn_wpm_weights.h`, `nn_rerank_weights.h`, `nn_ctc_weights.h`) |
| `make train-ctc` | Generate `24,000` Watterson HF multipath + off-air noise words and train `nn_ctc_weights.h` |
| `make tests` | Generate synthetic test tracks `1–7` (including mid-transmission speed jumps) and run Viterbi-only (`--no-nn`) |
| `make nn-tests` | Generate synthetic test tracks `1–7` (including mid-transmission speed jumps) and run full NN + CTC (`--nn`) |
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
   * Applies a **2-path ITU-R Watterson HF ionospheric Rayleigh fading channel** (`0.5–3.0 ms` differential delay, `0.3–3.5 Hz` Doppler spread), QSK first-element clipping, intra-word speed drift, variable dash-to-dot weighting (`2.75–4.15×`), adjacent-channel QRM (`45–220 Hz`), and background noise sampled from `Winrad*.wav`.
   * Trains a 2-layer Conv1D + Bidirectional GRU (`48` hidden units per direction) with forward-backward CTC loss and exports `nn_ctc_weights.h`.
2. **Element, Tone Slicer & WPM Networks (`gen_nn_data.c`, `train_nn_morse.c`, `gen_wpm_data.c`, `train_nn_wpm.c`):**
   * Exports `nn_weights.h`, `nn_wpm_weights.h`, and `nn_rerank_weights.h` for real-time frame slicing, mid-transmission speed tracking, and candidate reranking.

---

## Project Layout

* **DSP, Tracking & Co-Channel Separation:** `dsp.c`, `dsp_acq.c`, `fft.c`, `tracker.c`, `correlator.c`, `correlator_probe.c`, `cochannel_shadow.c`
* **Morse Timing & Viterbi:** `morse.c`, `morse_table.c`, `speed_lock.c`, `speed_hyp.c`, `viterbi.c`, `viterbi_helper.c`, `viterbi_score.c`, `viterbi_repair.c`
* **Neural Networks & Training:** `nn_morse.c`, `nn_wpm.c`, `nn_rerank.c`, `gen_nn_data.c`, `train_nn_morse.c`, `gen_wpm_data.c`, `train_nn_wpm.c`, `train_nn_rerank.c`, `gen_ctc_data.c`, `train_nn_ctc.c`
* **Callsign Correction & Spotter:** `calldb.c`, `morse_emit.c`, `morse_tokens.c`, `morse_callcorr.c`, `spots.c`, `spot_validate.c`, `telnet_spot.c`
* **Audio / SDR I/O & UI:** `audio.c`, `audio_wav.c`, `rtlsdr_in.c`, `rtltcp_in.c`, `kiwisdr_in.c`, `main.c`, `mon_out.c`, `ui.c`, `ui_toolbar.c`, `ui_spectrum.c`, `ui_waterfall.c`, `ui_channels.c`, `ui_markup.c`, `ui_export.c`

