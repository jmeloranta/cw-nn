# CWSkimmer (Neural Network & Multi-Channel CW Decoder)

A high-performance, real-time, multi-channel Morse code (CW) skimmer written in C11 with a GTK4 waterfall/spectrum UI, DX Cluster Telnet server, and a hybrid acoustic + neural network decoding pipeline.

## Features
- **Wideband Multi-Channel Tracking:** Simultaneously acquires, tracks, and decodes dozens of CW signals across audio WAVs, RTL-SDR / `rtl_tcp` I/Q streams, or KiwiSDR receivers.
- **Hybrid Neural Network & Viterbi Decoding:** Combines a 16-channel spectro-temporal + envelope neural network (`v10` CNN in `nn_morse.c`) and an 18-channel, 40-class multi-word CTC BiGRU (`CTC v4` with `SPACE=38`, `BLANK=39`, carrier-normalized phase step `dphi`, and linear sub-hop peak-to-average ratio) with 12-beam `MASTER.SCP`, ITU callsign-structure, and soft contest bigram search, pause/headroom-gated CTC buffer resets, multi-hypothesis speed locking (`speed_lock.c`), joint Viterbi/CTC/`MASTER.SCP` arbitration (`morse_callcorr.c`), neural WPM estimation (`nn_wpm.c`), and cross-word candidate reranking (`nn_rerank.c`).
- **Co-Channel & Pileup Separation:** Uses sub-bin 3-probe phasor cancellation (`correlator_probe.c`), dual low/high-threshold co-channel shadow trackers (`cochannel_shadow.c`), QSB trough envelope tracking (`correlator.c`), active-subband QRN impulse blanking (`dsp.c`), and `±15–45 Hz` overlapping pileup augmentation during CTC training (`gen_ctc_data.c`).
- **Steady-State Plateau SNR & Clean Spotting:** Measures signal strength from steady-state key-down plateaus, prevents duplicate re-spots with a 256-entry spot history ring (`spots.c`), and filters worked-station exchanges and cross-frequency spurs.
- **Zero Python Dependencies:** Synthetic training data generation (including Watterson HF fading/multipath simulation and multi-word contest phrases) and model training are implemented in pure OpenMP-accelerated C.
- **DX Cluster & Logging:** Built-in Telnet DX spot server, CSV spot logging, and `MASTER.SCP` callsign database validation.

## Dependencies
- **Compiler & Build:** `gcc` (with `-std=c11` and `-fopenmp`), `make`, `pkg-config`
- **Libraries:** `gtk4` (`libgtk-4-dev`), `libm`, `libpthread`, `libdl`
- **Optional Hardware Support:** `librtlsdr` (`librtlsdr-dev`) for direct RTL-SDR USB dongle capture
- **Optional Formatting:** `clang-format` (`sudo apt install clang-format`)

## Building

### Option A: Standard Build (Using Pre-Trained Weights)
If `nn_weights.h`, `nn_wpm_weights.h`, `nn_rerank_weights.h`, and `nn_ctc_weights.h` are already present in the repository:
```bash
make
```

### Option B: Full Training & Build from Scratch
Training is isolated from regular `make` builds and only runs when explicitly requested. If any `Winrad*.wav` I/Q recordings are present in the project directory, `gen_nn_data` samples background noise from the first matching file and `gen_ctc_data` samples across all matching files:
```bash
make train
```
*(To retrain only the 18-channel, 40-class CTC model without regenerating `nn_weights.h`, run `make train-ctc && make`.)*

## Usage

```bash
# Headless / quiet mode on a WAV file using the neural network decoder
./skimmer -q --nn test_contest.wav

# Headless mode using the classical Viterbi decoder (no neural network)
./skimmer -q --no-nn test_track1.wav

# Launch the GTK4 graphical waterfall & channel monitor
./skimmer
```

## Regression Tests
The `Makefile` includes synthetic multi-station test generators covering QSB fading, VFO drift, QRN static bursts, speed shifts, and dense contest pileups:

```bash
# Run automated NN regression assertions across all 7 synthetic tracks
make nn-tests

# Run the automated contest pileup & SNR regression check
make nn-contest-test

# Run classical Viterbi decoding across the synthetic tracks
make tests contest-test
```

## Code Formatting
Format all project C source and header files (`APP_C`, `APP_H`, and `TOOL_C`) before committing:

```bash
# Format all tracked C sources and headers via Makefile (excludes nn_*_weights.h)
make format

# Or format all C source/header files directly in place (excluding generated weights)
clang-format -i $(ls *.c *.h | grep -v '^nn_.*_weights\.h$')

# Check formatting without modifying files (dry run)
clang-format --dry-run --Werror $(ls *.c *.h | grep -v '^nn_.*_weights\.h$')
```

*(Note: Avoid running `clang-format` on large auto-generated `nn_*_weights.h` arrays, as `make format` automatically excludes them.)*

## Cleaning Build Artifacts
- `make clean`: Removes object files, binaries, and generated test WAVs (preserves trained `nn_*_weights.h` headers).
- `make clean-weights`: Removes generated training `.bin` datasets and `nn_*_weights.h` headers.
- `make distclean`: Runs both `clean` and `clean-weights`.
