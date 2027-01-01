#define _DEFAULT_SOURCE
#include "ann_extract.h"
#include "dsp.h"
#include "audio.h"
#include "audio_internal.h"
#include "dsp_internal.h"
#include "morse.h"
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ANN_MAX_ENTRIES 512

typedef struct {
  uint64_t frame_start;
  uint64_t frame_end;
  double audio_hz;
  double rf_khz;
  char text[25];
  int extracted;
  int seeded;
  int track_id;
} AnnItem;

typedef struct {
  int32_t n_frames;
  int32_t label_len;
  int32_t is_qrm;
  int32_t is_hard;
  float snr_db;
  int32_t labels[24];
  float frames[256][NN_CTC_FEAT_DIM];
} CtcRec;

static int ann_char_id(char c) {
  if (c == ' ')
    return NN_CTC_SPACE_ID;
  c = (char)toupper((unsigned char)c);
  if (c >= 'A' && c <= 'Z')
    return c - 'A';
  if (c >= '0' && c <= '9')
    return 26 + (c - '0');
  if (c == '/')
    return 36;
  if (c == '?')
    return 37;
  return -1;
}

static int parse_ann_file(const char *ann_path, AnnItem *items, int max_items) {
  FILE *fp = fopen(ann_path, "r");
  if (!fp)
    return -1;
  char line[512];
  int count = 0;
  while (fgets(line, sizeof(line), fp) && count < max_items) {
    char *fe_p = strstr(line, "frame_end=");
    char *hz_p = strstr(line, "audio_hz=");
    char *rf_p = strstr(line, "rf_khz=");
    char *tx_p = strstr(line, "text=");
    if (!fe_p || !tx_p)
      continue;
    uint64_t fend = strtoull(fe_p + 10, NULL, 10);
    double ahz = hz_p ? strtod(hz_p + 9, NULL) : 0.0;
    double rf = rf_p ? strtod(rf_p + 7, NULL) : 0.0;
    char *t = tx_p + 5;
    size_t len = strlen(t);
    while (len > 0 && (t[len - 1] == '\r' || t[len - 1] == '\n' || t[len - 1] == ' '))
      t[--len] = '\0';
    if (len == 0 || len > 24)
      continue;
    AnnItem *it = &items[count];
    memset(it, 0, sizeof(*it));
    memcpy(it->text, t, len);
    it->text[len] = '\0';
    it->audio_hz = ahz;
    it->rf_khz = rf;
    double dur_s = fmin(11.0, fmax(4.5, 3.2 + 0.45 * (double)len));
    uint64_t lookback = (uint64_t)(dur_s * SAMPLE_RATE);
    uint64_t post = (uint64_t)(0.45 * SAMPLE_RATE);
    it->frame_start = (fend > lookback) ? (fend - lookback) : 0;
    it->frame_end = fend + post;
    count++;
  }
  fclose(fp);
  return count;
}

static StationTracker *find_or_seed_tracker(DecoderState *state, double target_hz,
                                            int allow_seed) {
  int best_i = -1;
  double best_df = 42.0;
  for (int i = 0; i < MAX_STATIONS; i++) {
    StationTracker *st = &state->stations[i];
    if (!st->active)
      continue;
    double df = fabs(st->kf_freq_hz - target_hz);
    if (df < best_df) {
      best_df = df;
      best_i = i;
    }
  }
  if (best_i >= 0)
    return &state->stations[best_i];
  if (!allow_seed)
    return NULL;
  int bin = (int)llround(target_hz / BIN_HZ) - MIN_BIN;
  if (bin < 2 || bin >= state->active_bins - 2 || bin >= NUM_BINS - 2)
    return NULL;
  for (int i = 0; i < MAX_STATIONS; i++) {
    if (!state->stations[i].active) {
      init_tracker(&state->stations[i], state->next_track_id++, bin,
                   state->local_noise_floor);
      state->stations[i].kf_freq_hz = target_hz;
      state->stations[i].verified = 1;
      return &state->stations[i];
    }
  }
  return NULL;
}

static int build_ctc_rec(const StationTracker *st, const char *text, CtcRec *rec) {
  if (!st || st->nn.ctc_len < 20)
    return 0;
  memset(rec, 0, sizeof(*rec));
  for (size_t i = 0; text[i] && rec->label_len < 24; i++) {
    int id = ann_char_id(text[i]);
    if (id < 0)
      return 0;
    rec->labels[rec->label_len++] = id;
  }
  if (rec->label_len <= 0)
    return 0;

  int s_idx = 0, e_idx = st->nn.ctc_len - 1;
  while (s_idx < e_idx && st->nn.ctc_frames[s_idx][0] < 0.22f)
    s_idx++;
  while (e_idx > s_idx && st->nn.ctc_frames[e_idx][0] < 0.22f)
    e_idx--;
  s_idx = (s_idx > 14) ? (s_idx - 14) : 0;
  e_idx = (e_idx + 18 < st->nn.ctc_len) ? (e_idx + 18) : (st->nn.ctc_len - 1);
  int raw_span = e_idx - s_idx + 1;
  if (raw_span < 20)
    return 0;

  double dot_ms = (st->locked_dot_ms > 10.0) ? st->locked_dot_ms : st->est_dot_ms;
  if (dot_ms < 20.0 || dot_ms > 165.0)
    dot_ms = 55.0;
  int cap_stride = (st->nn.ctc_stride > 0) ? st->nn.ctc_stride : 1;
  int desired_stride = (int)llround(dot_ms / NN_CFG_CTC_STRIDE_DIVISOR);
  if (desired_stride < 1)
    desired_stride = 1;
  if (desired_stride > NN_CFG_CTC_MAX_STRIDE)
    desired_stride = NN_CFG_CTC_MAX_STRIDE;
  int decimate = (desired_stride + cap_stride / 2) / cap_stride;
  if (decimate < 1)
    decimate = 1;

  int min_dec = (raw_span + 255) / 256;
  if (decimate < min_dec)
    decimate = min_dec;
  for (int i = s_idx; i <= e_idx && rec->n_frames < 256; i += decimate) {
    int ej = (i + decimate <= e_idx) ? (i + decimate) : (e_idx + 1);
    float inv_c = 1.0f / (float)(ej - i);
    float *dst = rec->frames[rec->n_frames++];
    memset(dst, 0, sizeof(float) * NN_CTC_FEAT_DIM);
    for (int j = i; j < ej; j++)
      for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
        dst[c] += st->nn.ctc_frames[j][c];
    for (int c = 0; c < NN_CTC_FEAT_DIM; c++)
      dst[c] *= inv_c;
  }
  if (rec->n_frames < 4 * rec->label_len + 2)
    return 0;

  double hop_ms = (HOP_SIZE * 1000.0) / SAMPLE_RATE;
  float tpd = (float)(dot_ms / hop_ms);
  float f11 = (logf(tpd) - 2.1f) * 0.8f;
  rec->frames[0][11] = (f11 < -1.2f) ? -1.2f : ((f11 > 1.5f) ? 1.5f : f11);
  for (int t = 1; t < rec->n_frames; t++)
    rec->frames[t][11] = rec->frames[0][11];

  rec->is_qrm = st->qrm_collision ? 1 : 0;
  rec->is_hard = 1;
  double contrast = (st->env_low > 1e-6) ? (st->env_high / st->env_low) : 1.0;
  rec->snr_db = (float)(20.0 * log10((contrast > 1.0) ? contrast : 1.0));
  return 1;
}

static FILE *open_append_ctc_bin(const char *path, uint32_t *existing_count) {
  *existing_count = 0;
  FILE *fp = fopen(path, "r+b");
  if (fp) {
    uint32_t hdr[3] = {0};
    long target_off = 0;
    if (fread(hdr, sizeof(uint32_t), 3, fp) == 3 && hdr[1] == 256u &&
        hdr[2] == (uint32_t)NN_CTC_FEAT_DIM) {
      target_off = 12L + (long)((size_t)hdr[0] * sizeof(CtcRec));
      if (fseek(fp, target_off, SEEK_SET) == 0) {
        *existing_count = hdr[0];
        return fp;
      }
    }
    fprintf(stderr, "[ANN-EXT] Refusing to overwrite incompatible/corrupt %s\n",
            path);
    fclose(fp);
    return NULL;
  }
  if (errno != ENOENT)
    return NULL;
  fp = fopen(path, "wb");
  if (!fp)
    return NULL;
  uint32_t hdr[3] = {0u, 256u, (uint32_t)NN_CTC_FEAT_DIM};
  fwrite(hdr, sizeof(uint32_t), 3, fp);
  return fp;
}

int ann_extract_wav(DecoderState *state, const char *wav_path,
                    const char *out_bin_path) {
  if (!state || !wav_path || !wav_path[0])
    return 0;
  char ann_path[520];
  snprintf(ann_path, sizeof(ann_path), "%s.ann", wav_path);
  AnnItem items[ANN_MAX_ENTRIES];
  int n_items = parse_ann_file(ann_path, items, ANN_MAX_ENTRIES);
  if (n_items <= 0) {
    fprintf(stderr, "[ANN-EXT] No valid annotations found in %s\n", ann_path);
    return 0;
  }
  const char *dst_path = (out_bin_path && out_bin_path[0]) ? out_bin_path : "real_manual.bin";
  uint32_t total_count = 0;
  FILE *out_fp = open_append_ctc_bin(dst_path, &total_count);
  if (!out_fp) {
    fprintf(stderr, "[ANN-EXT] Failed to open %s for writing\n", dst_path);
    return 0;
  }

  state->is_wav_mode = 1;
  detect_iq_wav_width(state, wav_path);
  if (state->active_bins <= 0)
    state->active_bins = (NUM_BINS < 413) ? NUM_BINS : 413;
  ma_uint32 ch = state->iq_mode ? 2 : 1;
  ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, ch, SAMPLE_RATE);
  ma_decoder dec;
  if (ma_decoder_init_file(wav_path, &cfg, &dec) != MA_SUCCESS) {
    fprintf(stderr, "[ANN-EXT] Failed to open WAV %s\n", wav_path);
    fclose(out_fp);
    return 0;
  }

  float raw_buf[1024], mono_buf[512];
  double step_ms = ((double)HOP_SIZE / SAMPLE_RATE) * 1000.0;
  double iq_phase = 0.0, agc_peak = 1e-4;
  uint64_t cur_frame = 0;
  int added = 0;

  for (;;) {
    ma_uint64 got = 0;
    ma_result res = ma_decoder_read_pcm_frames(&dec, raw_buf, 512, &got);
    if (got > 0) {
      if (state->iq_mode) {
        mix_iq_to_if(raw_buf, mono_buf, (ma_uint32)got, state->iq_offset_khz,
                     &iq_phase, &agc_peak);
        audio_process_chunk(state, mono_buf, (ma_uint32)got, step_ms);
      } else {
        audio_process_chunk(state, raw_buf, (ma_uint32)got, step_ms);
      }
      cur_frame += got;

      for (int i = 0; i < n_items; i++) {
        if (items[i].extracted)
          continue;
        double target_hz =
            (items[i].rf_khz > 0.0 && state->dial_khz > 0.0)
                ? ((items[i].rf_khz - state->dial_khz) * 1000.0)
                : items[i].audio_hz;
        if (target_hz <= 0.0)
          continue;

        if (cur_frame >= items[i].frame_start && cur_frame <= items[i].frame_end) {
          if (!items[i].seeded &&
              cur_frame >= items[i].frame_start + (SAMPLE_RATE / 2)) {
            int overlap = 0;
            for (int j = 0; j < n_items; j++) {
              if (j != i && !items[j].extracted && items[j].seeded &&
                  fabs(items[j].audio_hz - target_hz) < 42.0) {
                items[j].extracted = 1;
                overlap = 1;
              }
            }
            if (overlap) {
              items[i].extracted = 1;
              continue;
            }
            StationTracker *st = find_or_seed_tracker(state, target_hz, 1);
            if (st) {
              nn_morse_ctc_reset(&st->nn);
              items[i].seeded = 1;
              items[i].track_id = st->track_id;
            }
          }
        } else if (cur_frame > items[i].frame_end) {
          items[i].extracted = 1;
          StationTracker *st = NULL;
          if (items[i].seeded) {
            for (int s = 0; s < MAX_STATIONS; s++) {
              if (state->stations[s].active &&
                  state->stations[s].track_id == items[i].track_id) {
                st = &state->stations[s];
                break;
              }
            }
          }
          CtcRec rec;
          if (st && build_ctc_rec(st, items[i].text, &rec) &&
              fwrite(&rec, sizeof(rec), 1, out_fp) == 1) {
            total_count++;
            added++;
            fprintf(stderr,
                    "[ANN-EXT] Extracted '%s' @ %.1f Hz (%d frames, SNR=%.1f dB)\n",
                    items[i].text, target_hz, rec.n_frames, rec.snr_db);
          } else {
            fprintf(stderr,
                    "[ANN-EXT] Skipped '%s' @ %.1f Hz (insufficient signal/frames)\n",
                    items[i].text, target_hz);
          }
        }
      }
    }
    if (res != MA_SUCCESS || got == 0)
      break;
  }

  for (int i = 0; i < n_items; i++) {
    if (items[i].extracted || !items[i].seeded)
      continue;
    items[i].extracted = 1;
    StationTracker *st = NULL;
    for (int s = 0; s < MAX_STATIONS; s++) {
      if (state->stations[s].active &&
          state->stations[s].track_id == items[i].track_id) {
        st = &state->stations[s];
        break;
      }
    }
    CtcRec rec;
    if (st && build_ctc_rec(st, items[i].text, &rec) &&
        fwrite(&rec, sizeof(rec), 1, out_fp) == 1) {
      total_count++;
      added++;
      fprintf(stderr,
              "[ANN-EXT] Flushed '%s' @ %.1f Hz (%d frames, SNR=%.1f dB)\n",
              items[i].text, items[i].audio_hz, rec.n_frames, rec.snr_db);
    }
  }

  ma_decoder_uninit(&dec);
  if (fseek(out_fp, 0L, SEEK_SET) == 0)
    fwrite(&total_count, sizeof(uint32_t), 1, out_fp);
  fclose(out_fp);
  printf("[ANN-EXT] Added %d/%d annotated sequences -> %s (total %u records)\n",
         added, n_items, dst_path, total_count);
  return added > 0;
}
