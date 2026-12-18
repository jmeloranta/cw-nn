#ifndef CONFIG_H
#define CONFIG_H

#include "skimmer.h"

void config_init_default_path(DecoderState *state);
void config_set_path(DecoderState *state, const char *path);
int config_load(DecoderState *state);
int config_save(const DecoderState *state);

#endif // CONFIG_H
