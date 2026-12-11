qp_i = qp_r * qs_i + qp_i * qs_r;
qp_r = nr;
}
}
double bg = (sc->use_real && g_real_buf)
                ? (sc->real_gain * (double)g_real_buf[sc->real_pos])
                : (sc->noise_sigma * (double)noise_tbl[n_idx]);
if (sc->use_real && g_real_len > 0 &&
    (sc->real_pos += SIM_STRIDE) >= g_real_len)
  sc->real_pos -= g_real_len;
st_dec->corr_ring[st_dec->corr_head] = (float)(sig + qrm + bg);
n_idx = (n_idx + 1u) & NOISE_TBL_MASK;
if ((st_dec->corr_head += SIM_STRIDE) >= PRETRIG_RING_SIZE)
  st_dec->corr_head -= PRETRIG_RING_SIZE;
if ((st_dec->ring_fill += SIM_STRIDE) >= HOP_SIZE) {
  st_dec->ring_fill -= HOP_SIZE;
  step_sim_frame(st_dec, st, step_ms);
}
t += dt_step;
}
sc->phase =
    key_down
        ? atan2(sp_i, sp_r)
        : fmod(ph + (2.0 * M_PI * (sc->freq_hz + sc->drift_hz_s * sc->t_sec) /
                     SAMPLE_RATE) *
                        num_samples,
               2.0 * M_PI);
sc->qrm_phase = atan2(qp_i, qp_r);
sc->t_sec = t;
}
typedef struct {
  int32_t y, key_state, ctc_len, y_ctc[NN_CTC_MAX_LEN];
  float tfeat[NN_TIMING_DIM], x[NN_WIN_TICKS][NN_FEAT_DIM],
      x_key[NN_WIN_TICKS][NN_FEAT_DIM];
} TrainRec;
int main(int argc, char **argv) {
  int total_samples = (argc > 1) ? atoi(argv[1]) : 96000;
  const char *out_path = (argc > 2) ? argv[2] : "nn_train_data.bin";
  if (argc > 3)
    load_real_noise_wav(argv[3]);
  TrainRec *recs = calloc((size_t)total_samples, sizeof(TrainRec));
  FILE *fp = fopen(out_path, "wb");
  if (!recs || !fp)
    return 1;
  double dummy_mags[NUM_BINS];
  for (int b = 0; b < NUM_BINS; b++) {
    dummy_mags[b] = 2.5;
    double dphi = (2.0 * M_PI * (MIN_BIN + b) * SIM_STRIDE) / FFT_SIZE;
    g_gz_cos[b] = cos(dphi);
    g_gz_sin[b] = sin(dphi);
    g_gz_coeff[b] = 2.0 * g_gz_cos[b];
  }
#pragma omp parallel
  {
    DecoderState *dec = calloc(1, sizeof(DecoderState));
    float *noise_tbl = malloc(NOISE_TBL_SIZE * sizeof(float));
    uint32_t init_rng = 0x517CC1B7u ^ (uint32_t)(uintptr_t)&dec;
    for (int i = 0; i < NOISE_TBL_SIZE; i++)
      noise_tbl[i] = (float)(rand_u(&init_rng) + rand_u(&init_rng) +
                             rand_u(&init_rng) - 1.5) *
                     2.0f;
    for (int i = 0; i < WIN_SIZE; i++)
      dec->hann_window[i] =
          0.5 * (1.0 - cos((2.0 * M_PI * i) / (WIN_SIZE - 1)));
#pragma omp for schedule(static, 64)
    for (int n = 0; n < total_samples; n++) {
      uint32_t rng = 0x9E3779B9u ^ (uint32_t)(n * 2654435761u);
      int cls = n % NN_NUM_CLASSES, mode = n % NN_KEY_CLASSES,
          is_contest = (rand_u(&rng) < 0.65);
      if (mode == 1 && (ALPHABET[cls] == 'E' || ALPHABET[cls] == 'T'))
        cls = (cls + 1) % NN_NUM_CLASSES;
      double wpm = is_contest ? rand_range(&rng, 25.0, 44.0)
                              : rand_range(&rng, 12.0, 42.0),
             dot_ms = 1200.0 / wpm;
      double key_wt = rand_range(&rng, 0.80, 1.38),
             jitter = rand_range(&rng, 0.0, 0.18),
             freq_hz = rand_range(&rng, 240.0, 4600.0);
      double snr_db = (rand_u(&rng) < 0.45) ? rand_range(&rng, 2.0, 13.0)
                                            : rand_range(&rng, 13.0, 36.0);
      int use_real = (g_real_buf != NULL && rand_u(&rng) < 0.65);
      SimChan sc = {
          .freq_hz = freq_hz,
          .drift_hz_s =
              (rand_u(&rng) < 0.4) ? rand_range(&rng, -4.0, 4.0) : 0.0,
          .qrm_hz = freq_hz + ((rand_u(&rng) < 0.5) ? -1.0 : 1.0) *
                                  rand_range(&rng, 20.0, 140.0),
          .qrm_ratio = rand_range(&rng, 0.4, 1.6),
          .sig_amp = 0.04 * pow(10.0, snr_db / 20.0) * 0.25,
          .noise_sigma = 0.04,
          .qsb_rate = rand_range(&rng, 0.3, 5.0),
          .qsb_depth = rand_range(&rng, 0.15, 0.90),
          .phase = rand_range(&rng, 0.0, 2.0 * M_PI),
          .qrm_phase = rand_range(&rng, 0.0, 2.0 * M_PI),
          .real_gain = rand_range(&rng, 0.6, 1.5),
          .click_boost =
              (rand_u(&rng) < 0.30) ? rand_range(&rng, 0.15, 0.45) : 0.0,
          .has_qrm = (rand_u(&rng) < (use_real ? 0.40 : 0.65)),
          .qrm_state = (rand_u(&rng) < 0.5),
          .qrm_rem = (int)(0.05 * SAMPLE_RATE),
          .use_real = use_real,
          .real_pos =
              use_real
                  ? ((size_t)(rand_u(&rng) * (double)(g_real_len - 1)) & ~3u)
                  : 0};
      int bin = (int)llround((freq_hz / BIN_HZ) - MIN_BIN), snap_st = -1;
      bin = (bin < 5) ? 5 : ((bin >= NUM_BINS - 5) ? NUM_BINS - 6 : bin);
      dec->ring_fill = dec->corr_head = 0;
      memset(dec->corr_ring, 0, sizeof(dec->corr_ring));
      StationTracker st;
      init_tracker(&st, 1, bin, dummy_mags);
      st.kf_freq_hz =
          freq_hz +
          ((rand_u(&rng) < 0.5) ? rand_range(&rng, -14.0, 14.0) : 0.0);
      st.verified = st.early_redecoded = st.nn.enabled = 1;
      st.est_dot_ms = dot_ms * rand_range(&rng, 0.88, 1.14);
      feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                         ((int)((dot_ms * 7.0 / 1000.0) * SAMPLE_RATE)) & ~3);
      char cw[10];
      int cw_len = gen_balanced_cw_word(&rng, ALPHABET[cls], cw),
          use_cw = (rand_u(&rng) < 0.78),
          n_prev = use_cw ? (cw_len - 1) : (1 + (int)(rand_u(&rng) * 3.0));
      if (!use_cw) {
        for (int p = 0; p < n_prev; p++)
          cw[p] =
              ALPHABET[(int)(rand_u(&rng) * NN_NUM_CLASSES) % NN_NUM_CLASSES];
        cw[n_prev] = ALPHABET[cls];
        cw[n_prev + 1] = '\0';
      }
      int wlen = (int)strlen(cw), c_start = (wlen > 4) ? (wlen - 4) : 0;
      for (int c = c_start; c < wlen && recs[n].ctc_len < NN_CTC_MAX_LEN; c++)
        recs[n].y_ctc[recs[n].ctc_len++] = char_to_cls(cw[c]);
      for (int p = 0; p < wlen - 1; p++) {
        const char *pat = encode_symbol(cw[p]);
        for (int k = 0; pat[k]; k++) {
          double d = (pat[k] == '-' ? dot_ms * 3.0 : dot_ms) * key_wt *
                     rand_range(&rng, 1.0 - jitter, 1.0 + jitter);
          feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 1,
                             ((int)((d / 1000.0) * SAMPLE_RATE)) & ~3);
          if (pat[k + 1])
            feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                               ((int)((dot_ms / 1000.0) * SAMPLE_RATE)) & ~3);
        }
        feed_audio_segment(
            dec, &st, &rng, noise_tbl, &sc, 0,
            ((int)((dot_ms * rand_range(&rng, 2.5, 3.5) / 1000.0) *
                   SAMPLE_RATE)) &
                ~3);
      }
      cls = char_to_cls(cw[wlen - 1]);
      const char *tpat = encode_symbol(ALPHABET[cls]);
      int tlen = (int)strlen(tpat), pick_k = (int)(rand_u(&rng) * tlen) % tlen;
      double cur_gap = dot_ms * 3.0;
      for (int k = 0; tpat[k]; k++) {
        double d = (tpat[k] == '-' ? dot_ms * 3.0 : dot_ms) * key_wt *
                   rand_range(&rng, 1.0 - jitter, 1.0 + jitter);
        int ts = ((int)((d / 1000.0) * SAMPLE_RATE)) & ~3;
        feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 1, ts);
        if (mode == 0 && (k == pick_k || !tpat[k + 1])) {
          nn_morse_export_window(&st.nn, recs[n].x_key);
          snap_st = 0;
        }
        if (st.viterbi_len < 32) {
          st.viterbi_durs[st.viterbi_len] = d;
          st.viterbi_gaps[st.viterbi_len++] = cur_gap;
        }
        if (tpat[k + 1]) {
          cur_gap = dot_ms * (2.0 - key_wt) *
                    rand_range(&rng, 1.0 - jitter, 1.0 + jitter);
          feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                             ((int)((cur_gap / 1000.0) * SAMPLE_RATE)) & ~3);
          if (mode == 1) {
            nn_morse_export_window(&st.nn, recs[n].x_key);
            snap_st = 1;
          }
        }
      }
      feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                         (HOP_SIZE + (int)(rand_u(&rng) * HOP_SIZE)) & ~3);
      recs[n].y = cls;
      nn_morse_export_window(&st.nn, recs[n].x);
      if (rand_u(&rng) < 0.85) {
        float inv_d = 1.0f / (float)st.est_dot_ms;
        for (int k = 0; k < 6 && st.viterbi_len - 1 - k >= 0; k++) {
          int idx = st.viterbi_len - 1 - k;
          recs[n].tfeat[2 * k] =
              fminf(1.5f, (float)st.viterbi_durs[idx] * inv_d * 0.33f);
          recs[n].tfeat[2 * k + 1] =
              fminf(1.5f, (float)st.viterbi_gaps[idx] * inv_d * 0.20f);
        }
      }
      if (snap_st < 0) {
        double gm = (mode == 3) ? rand_range(&rng, 4.6, 8.0)
                                : rand_range(&rng, 2.2, 3.6);
        feed_audio_segment(dec, &st, &rng, noise_tbl, &sc, 0,
                           ((int)((dot_ms * gm / 1000.0) * SAMPLE_RATE)) & ~3);
        nn_morse_export_window(&st.nn, recs[n].x_key);
        snap_st = (mode == 3) ? 3 : 2;
      }
      recs[n].key_state = snap_st;
    }
    free(noise_tbl);
    free(dec);
  }
  uint32_t hdr[3] = {(uint32_t)total_samples, NN_WIN_TICKS, NN_FEAT_DIM};
  fwrite(hdr, sizeof(uint32_t), 3, fp);
  fwrite(recs, sizeof(TrainRec), (size_t)total_samples, fp);
  fclose(fp);
  free(recs);
  free(g_real_buf);
  printf("[GEN-NN] Wrote %d CTC+dual windows to %s\n", total_samples, out_path);
  return 0;
}
