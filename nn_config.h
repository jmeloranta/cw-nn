#ifndef NN_CONFIG_H
#define NN_CONFIG_H

/* --- Shared Probe & Feature Normalization Constants --- */
#ifndef NN_CFG_PROBE_DF_HZ
#define NN_CFG_PROBE_DF_HZ 9.0
#endif

#ifndef NN_CFG_ENV_HIGH_MIN_RATIO
#define NN_CFG_ENV_HIGH_MIN_RATIO 2.1f
#endif

#ifndef NN_CFG_PROBE5_IQ_CLAMP
#define NN_CFG_PROBE5_IQ_CLAMP 1.5f
#endif

#ifndef NN_CFG_QRM_BLEED_FACTOR
#define NN_CFG_QRM_BLEED_FACTOR 0.35f
#endif

#ifndef NN_CFG_CTC_STRIDE_DIVISOR
#define NN_CFG_CTC_STRIDE_DIVISOR 13.0
#endif

#ifndef NN_CFG_CTC_MAX_STRIDE
#define NN_CFG_CTC_MAX_STRIDE 8
#endif

#ifndef NN_CFG_CTC_MIN_CONF_LOGP
#define NN_CFG_CTC_MIN_CONF_LOGP -4.8f
#endif

/* --- CTC Dataset Curriculum & Simulator Constants (gen_ctc_data.c) --- */
#ifndef NN_CFG_SIM_STRIDE
#define NN_CFG_SIM_STRIDE 4
#endif

#ifndef NN_CFG_SIM_AFC_GAIN
#define NN_CFG_SIM_AFC_GAIN 0.14
#endif

#ifndef NN_CFG_SIM_AFC_MAX_PULL_HZ
#define NN_CFG_SIM_AFC_MAX_PULL_HZ 18.0
#endif

#ifndef NN_CFG_CTC_MIN_WPM
#define NN_CFG_CTC_MIN_WPM 8.0
#endif

#ifndef NN_CFG_CTC_MAX_WPM
#define NN_CFG_CTC_MAX_WPM 42.0
#endif

#ifndef NN_CFG_CTC_PHRASE_MIN_WPM
#define NN_CFG_CTC_PHRASE_MIN_WPM 16.0
#endif

#ifndef NN_CFG_FARNSWORTH_PROB
#define NN_CFG_FARNSWORTH_PROB 0.22
#endif

#ifndef NN_CFG_FARNSWORTH_GAP_MIN
#define NN_CFG_FARNSWORTH_GAP_MIN 1.35
#endif

#ifndef NN_CFG_FARNSWORTH_GAP_MAX
#define NN_CFG_FARNSWORTH_GAP_MAX 2.40
#endif

#ifndef NN_CFG_COLD_START_PROB
#define NN_CFG_COLD_START_PROB 0.50
#endif

#ifndef NN_CFG_CLOSE_PILEUP_PROB
#define NN_CFG_CLOSE_PILEUP_PROB 0.35
#endif

#ifndef NN_CFG_CLOSE_PILEUP_OFF_MIN
#define NN_CFG_CLOSE_PILEUP_OFF_MIN 12.0
#endif

#ifndef NN_CFG_CLOSE_PILEUP_OFF_MAX
#define NN_CFG_CLOSE_PILEUP_OFF_MAX 45.0
#endif

#ifndef NN_CFG_CLOSE_PILEUP_RATIO_MIN
#define NN_CFG_CLOSE_PILEUP_RATIO_MIN 0.35
#endif

#ifndef NN_CFG_CLOSE_PILEUP_RATIO_MAX
#define NN_CFG_CLOSE_PILEUP_RATIO_MAX 1.25
#endif

#ifndef NN_CFG_HARD_BUG_PROB
#define NN_CFG_HARD_BUG_PROB 0.50
#endif

#ifndef NN_CFG_DAH_RATIO_MAX
#define NN_CFG_DAH_RATIO_MAX 4.25
#endif

/* --- CTC Training & Curriculum Hyperparameters (train_nn_ctc.c) --- */
#ifndef NN_CFG_CTC_BATCH_SIZE
#define NN_CFG_CTC_BATCH_SIZE 64
#endif

#ifndef NN_CFG_CTC_PEAK_LR
#define NN_CFG_CTC_PEAK_LR 8.0e-4f
#endif

#ifndef NN_CFG_CTC_MIN_LR
#define NN_CFG_CTC_MIN_LR 4.0e-5f
#endif

#ifndef NN_CFG_CTC_FINETUNE_LR_MULT
#define NN_CFG_CTC_FINETUNE_LR_MULT 0.30f
#endif

#ifndef NN_CFG_CTC_GRAD_CLIP
#define NN_CFG_CTC_GRAD_CLIP 5.0f
#endif

#ifndef NN_CFG_CTC_WEIGHT_DECAY
#define NN_CFG_CTC_WEIGHT_DECAY 1e-4f
#endif

#ifndef NN_CFG_CTC_LR_PATIENCE
#define NN_CFG_CTC_LR_PATIENCE 3
#endif

#ifndef NN_CFG_CTC_STOP_PATIENCE
#define NN_CFG_CTC_STOP_PATIENCE 7
#endif

#ifndef NN_CFG_CTC_MIN_EPOCHS
#define NN_CFG_CTC_MIN_EPOCHS 12
#endif

#ifndef NN_CFG_CURRIC_CLEAN_EPOCHS
#define NN_CFG_CURRIC_CLEAN_EPOCHS 5
#endif

#ifndef NN_CFG_CURRIC_MIN_SNR
#define NN_CFG_CURRIC_MIN_SNR 15.0f
#endif

#endif /* NN_CONFIG_H */
