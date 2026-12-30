#ifndef ANN_EXTRACT_H
#define ANN_EXTRACT_H

#include "skimmer.h"

int ann_extract_wav(DecoderState *state, const char *wav_path,
                    const char *out_bin_path);

#endif
