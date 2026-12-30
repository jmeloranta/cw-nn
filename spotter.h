#ifndef SPOTTER_H
#define SPOTTER_H

#include "skimmer.h"

void spotter_init(DecoderState *state);
void spotter_cleanup(DecoderState *state);
void spotter_process_station_text(DecoderState *state, StationTracker *st);

void spotter_clear_history(void);
#endif // SPOTTER_H
