#ifndef TELNET_SPOT_H
#define TELNET_SPOT_H

#include "skimmer.h"

int telnet_spot_start(int port);
void telnet_spot_poll(void);
void telnet_spot_broadcast(const DecoderState *state, const DxSpot *sp);
void telnet_spot_stop(void);

#endif // TELNET_SPOT_H
