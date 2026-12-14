#ifndef LUA_POST_H
#define LUA_POST_H

#include <stddef.h>

typedef struct lua_State lua_State;

int cw_lua_set_script(const char *path);
const char *cw_lua_get_script(void);
int cw_lua_validate_script(const char *path);
int cw_lua_switch_script(const char *path);
void cw_lua_prewarm_all(void *stations, size_t stride, int count);
void cw_lua_tracker_close(lua_State **slot);

int cw_lua_pick_token(lua_State **slot,
                      const void *st,
                      const char *vit_tok, float vit_cost,
                      const char *ctc_tok, float ctc_conf,
                      double freq_hz, float wpm, float snr_db,
                      char *out, size_t out_cap);

#endif // LUA_POST_H
