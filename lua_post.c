#include "lua_post.h"
#include "calldb.h"
#include "morse_emit_internal.h"
#include "skimmer.h"
#include "spotter_internal.h"

#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

extern int flat_morse_dist(const char *a, const char *b);

static pthread_mutex_t g_lua_path_lock = PTHREAD_MUTEX_INITIALIZER;
static char g_lua_script_path[512];
static _Atomic unsigned int g_lua_gen = 1;

static void lua_watchdog_hook(lua_State *L, lua_Debug *ar) {
  (void)ar;
  luaL_error(L, "Lua script instruction limit exceeded");
}

static int is_helper_module_path(const char *path) {
  if (!path)
    return 0;
  const char *base = strrchr(path, '/');
  base = base ? (base + 1) : path;
  return strcmp(base, "common.lua") == 0;
}

int cw_lua_set_script(const char *path) {
  nn_morse_set_beam_mode(NN_BEAM_MODE_CONTEST);
  if (!path || !path[0]) {
    pthread_mutex_lock(&g_lua_path_lock);
    g_lua_script_path[0] = '\0';
    pthread_mutex_unlock(&g_lua_path_lock);
    atomic_fetch_add(&g_lua_gen, 1);
    return 0;
  }
  if (is_helper_module_path(path)) {
    fprintf(stderr, "[LUA] %s is a helper module, not a standalone rule set\n",
            path);
    return -1;
  }
  size_t n = strlen(path);
  if (n >= sizeof(g_lua_script_path))
    return -1;
  pthread_mutex_lock(&g_lua_path_lock);
  memcpy(g_lua_script_path, path, n + 1);
  pthread_mutex_unlock(&g_lua_path_lock);
  atomic_fetch_add(&g_lua_gen, 1);
  return 0;
}

const char *cw_lua_get_script(void) {
  static _Thread_local char tls_path[512];
  pthread_mutex_lock(&g_lua_path_lock);
  if (g_lua_script_path[0] == '\0') {
    pthread_mutex_unlock(&g_lua_path_lock);
    return NULL;
  }
  snprintf(tls_path, sizeof(tls_path), "%s", g_lua_script_path);
  pthread_mutex_unlock(&g_lua_path_lock);
  return tls_path;
}

static int l_morse_dist(lua_State *L) {
  const char *a = luaL_checkstring(L, 1);
  const char *b = luaL_checkstring(L, 2);
  lua_pushinteger(L, flat_morse_dist(a, b));
  return 1;
}

static int l_in_scp(lua_State *L) {
  const char *w = luaL_checkstring(L, 1);
  lua_pushboolean(L, calldb_count() > 0 && calldb_exists(w));
  return 1;
}

static int l_has_call_shape(lua_State *L) {
  lua_pushboolean(L, has_callsign_shape(luaL_checkstring(L, 1)));
  return 1;
}

static int l_is_abbrev(lua_State *L) {
  lua_pushboolean(L, is_valid_cw_abbrev(luaL_checkstring(L, 1)));
  return 1;
}

static int l_has_db(lua_State *L) {
  lua_pushboolean(L, calldb_count() > 0);
  return 1;
}

static int l_scp_suggest(lua_State *L) {
  const char *w = luaL_checkstring(L, 1);
  char nbr[16] = {0};
  if (calldb_count() > 0 && (calldb_suggest_1char(w, nbr, sizeof(nbr)) ||
                             calldb_suggest_morse(w, nbr, sizeof(nbr)))) {
    lua_pushstring(L, nbr);
    return 1;
  }
  lua_pushnil(L);
  return 1;
}

static int l_is_spot_call(lua_State *L) {
  lua_pushboolean(L, spot_is_valid_callsign(luaL_checkstring(L, 1)));
  return 1;
}

static int l_is_cq_mod(lua_State *L) {
  lua_pushboolean(L, spot_is_cq_modifier(luaL_checkstring(L, 1)));
  return 1;
}

static void open_minimal_lua_libs(lua_State *L) {
  static const luaL_Reg libs[] = {
      {LUA_GNAME, luaopen_base},       {LUA_LOADLIBNAME, luaopen_package},
      {LUA_TABLIBNAME, luaopen_table}, {LUA_STRLIBNAME, luaopen_string},
      {LUA_MATHLIBNAME, luaopen_math}, {NULL, NULL},
  };
  for (const luaL_Reg *lib = libs; lib->func; lib++) {
    luaL_requiref(L, lib->name, lib->func, 1);
    lua_pop(L, 1);
  }
  const char *blocked[] = {"load", "loadfile", "dofile", NULL};
  for (int i = 0; blocked[i]; i++) {
    lua_pushnil(L);
    lua_setglobal(L, blocked[i]);
  }
  lua_getglobal(L, "package");
  if (lua_istable(L, -1)) {
    lua_pushnil(L);
    lua_setfield(L, -2, "loadlib");
    lua_pushstring(L, "");
    lua_setfield(L, -2, "cpath");
  }
  lua_pop(L, 1);
}

static int l_set_beam_mode(lua_State *L) {
  const char *mode = luaL_checkstring(L, 1);
  if (strcmp(mode, "general") == 0)
    nn_morse_set_beam_mode(NN_BEAM_MODE_GENERAL);
  else
    nn_morse_set_beam_mode(NN_BEAM_MODE_CONTEST);
  return 0;
}

static void register_cw_lib(lua_State *L) {
  lua_newtable(L);
  lua_pushcfunction(L, l_morse_dist);
  lua_setfield(L, -2, "morse_dist");
  lua_pushcfunction(L, l_in_scp);
  lua_setfield(L, -2, "in_scp");
  lua_pushcfunction(L, l_has_call_shape);
  lua_setfield(L, -2, "has_call_shape");
  lua_pushcfunction(L, l_is_abbrev);
  lua_setfield(L, -2, "is_abbrev");
  lua_pushcfunction(L, l_has_db);
  lua_setfield(L, -2, "has_db");
  lua_pushcfunction(L, l_scp_suggest);
  lua_setfield(L, -2, "scp_suggest");
  lua_pushcfunction(L, l_is_spot_call);
  lua_setfield(L, -2, "is_spot_call");
  lua_pushcfunction(L, l_is_cq_mod);
  lua_setfield(L, -2, "is_cq_mod");
  lua_pushcfunction(L, l_set_beam_mode);
  lua_setfield(L, -2, "set_beam_mode");
  lua_setglobal(L, "cw");
}

static void prepend_lua_package_path(lua_State *L, const char *script_path) {
  char dir[512] = "scripts";
  if (script_path) {
    const char *slash = strrchr(script_path, '/');
    if (slash && slash > script_path &&
        (size_t)(slash - script_path) < sizeof(dir)) {
      size_t dlen = (size_t)(slash - script_path);
      memcpy(dir, script_path, dlen);
      dir[dlen] = '\0';
    }
  }
  lua_getglobal(L, "package");
  if (lua_istable(L, -1)) {
    lua_pushfstring(L, "%s/?.lua;scripts/?.lua", dir);
    lua_setfield(L, -2, "path");
  }
  lua_pop(L, 1);
}

int cw_lua_validate_script(const char *path) {
  if (!path || !path[0])
    return 0;
  if (is_helper_module_path(path)) {
    fprintf(stderr, "[LUA] %s is a helper module, not a standalone rule set\n",
            path);
    return -1;
  }
  int saved_mode = nn_morse_get_beam_mode();
  lua_State *L = luaL_newstate();
  if (!L)
    return -1;
  open_minimal_lua_libs(L);
  register_cw_lib(L);
  prepend_lua_package_path(L, path);
  lua_sethook(L, lua_watchdog_hook, LUA_MASKCOUNT, 500000);
  int do_rc = luaL_dofile(L, path);
  lua_sethook(L, NULL, 0, 0);
  if (do_rc != LUA_OK) {
    fprintf(stderr, "[LUA] invalid script (%s): %s\n", path,
            lua_tostring(L, -1));
    lua_close(L);
    nn_morse_set_beam_mode(saved_mode);
    return -1;
  }
  lua_getglobal(L, "extract_spots");
  int has_extract = lua_isfunction(L, -1);
  lua_pop(L, 1);
  lua_getglobal(L, "pick_token");
  int has_pick = lua_isfunction(L, -1);
  lua_pop(L, 1);
  lua_close(L);
  nn_morse_set_beam_mode(saved_mode);
  if (!has_extract && !has_pick) {
    fprintf(stderr, "[LUA] %s defines neither extract_spots nor pick_token\n",
            path);
    return -1;
  }
  return 0;
}

int cw_lua_switch_script(const char *path) {
  if (!path || !path[0])
    return -1;
  if (cw_lua_validate_script(path) != 0)
    return -1;
  return cw_lua_set_script(path);
}

static lua_State *ensure_tracker_vm(lua_State **slot) {
  const char *path = cw_lua_get_script();
  if (!path || !slot)
    return NULL;
  unsigned int cur_gen = atomic_load(&g_lua_gen);
  if (*slot) {
    lua_getfield(*slot, LUA_REGISTRYINDEX, "_cw_gen");
    unsigned int vm_gen = (unsigned int)lua_tointeger(*slot, -1);
    lua_pop(*slot, 1);
    if (vm_gen == cur_gen)
      return *slot;
    lua_close(*slot);
    *slot = NULL;
  }
  lua_State *L = luaL_newstate();
  if (!L)
    return NULL;
  open_minimal_lua_libs(L);
  register_cw_lib(L);
  prepend_lua_package_path(L, path);
  lua_sethook(L, lua_watchdog_hook, LUA_MASKCOUNT, 500000);
  int do_rc = luaL_dofile(L, path);
  lua_sethook(L, NULL, 0, 0);
  if (do_rc != LUA_OK) {
    fprintf(stderr, "[LUA] load failed (%s): %s\n", path, lua_tostring(L, -1));
    lua_close(L);
    return NULL;
  }
  lua_pushinteger(L, (lua_Integer)cur_gen);
  lua_setfield(L, LUA_REGISTRYINDEX, "_cw_gen");
  *slot = L;
  return L;
}

void cw_lua_prewarm_all(void *stations, size_t stride, int count) {
  const char *path = cw_lua_get_script();
  if (!path || !stations || stride < sizeof(StationTracker))
    return;
  unsigned char *base = (unsigned char *)stations;
  for (int i = 0; i < count; i++) {
    StationTracker *st = (StationTracker *)(base + (size_t)i * stride);
    ensure_tracker_vm(&st->lua_vm);
  }
}

void cw_lua_tracker_close(lua_State **slot) {
  if (slot && *slot) {
    lua_close(*slot);
    *slot = NULL;
  }
}

int cw_lua_pick_token(lua_State **slot, const void *st_ptr, const char *vit_tok,
                      float vit_cost, const char *ctc_tok, float ctc_conf,
                      double freq_hz, float wpm, float snr_db, char *out,
                      size_t out_cap) {
  const StationTracker *st = (const StationTracker *)st_ptr;
  if (!out || out_cap == 0)
    return 0;
  lua_State *L = ensure_tracker_vm(slot);
  if (!L)
    return 0;
  lua_getglobal(L, "pick_token");
  if (!lua_isfunction(L, -1)) {
    lua_pop(L, 1);
    return 0;
  }

  lua_newtable(L);
  lua_pushstring(L, vit_tok ? vit_tok : "");
  lua_setfield(L, -2, "vit_tok");
  lua_pushnumber(L, (lua_Number)vit_cost);
  lua_setfield(L, -2, "vit_cost");
  lua_pushstring(L, ctc_tok ? ctc_tok : "");
  lua_setfield(L, -2, "ctc_tok");
  lua_pushnumber(L, (lua_Number)ctc_conf);
  lua_setfield(L, -2, "ctc_conf");
  lua_pushnumber(L, (lua_Number)freq_hz);
  lua_setfield(L, -2, "freq_hz");
  lua_pushnumber(L, (lua_Number)wpm);
  lua_setfield(L, -2, "wpm");
  lua_pushnumber(L, (lua_Number)snr_db);
  lua_setfield(L, -2, "snr_db");
  lua_pushstring(L, st ? st->runner_callsign : "");
  lua_setfield(L, -2, "runner_call");
  lua_pushstring(L, st ? st->last_callsign : "");
  lua_setfield(L, -2, "last_call");
  lua_pushstring(L, st ? st->log_buf : "");
  lua_setfield(L, -2, "log_buf");
  lua_pushboolean(L, st ? st->qrm_collision : 0);
  lua_setfield(L, -2, "qrm_collision");
  lua_sethook(L, lua_watchdog_hook, LUA_MASKCOUNT, 500000);
  int p_rc = lua_pcall(L, 1, 1, 0);
  lua_sethook(L, NULL, 0, 0);
  if (p_rc != LUA_OK) {
    fprintf(stderr, "[LUA] pick_token error: %s\n", lua_tostring(L, -1));
    lua_pop(L, 1);
    return 0;
  }
  if (lua_isnil(L, -1)) {
    lua_pop(L, 1);
    return 0;
  }
  size_t len = 0;
  const char *res = lua_tolstring(L, -1, &len);
  if (!res) {
    lua_pop(L, 1);
    return 0;
  }
  if (len >= out_cap)
    len = out_cap - 1;
  memcpy(out, res, len);
  out[len] = '\0';
  lua_pop(L, 1);
  return 1;
}

int cw_lua_extract_spots(lua_State **slot, const void *state_ptr,
                         const void *st_ptr, char *const *tokens, int n_tok,
                         int start_tok, int ended_space, LuaSpotHit *hits,
                         int max_hits) {
  (void)state_ptr;
  const StationTracker *st = (const StationTracker *)st_ptr;
  if (!hits || max_hits <= 0 || n_tok <= 0)
    return 0;
  lua_State *L = ensure_tracker_vm(slot);
  if (!L)
    return 0;
  lua_getglobal(L, "extract_spots");
  if (!lua_isfunction(L, -1)) {
    lua_pop(L, 1);
    return 0;
  }

  lua_newtable(L);
  lua_createtable(L, n_tok, 0);
  for (int i = 0; i < n_tok; i++) {
    lua_pushstring(L, tokens[i]);
    lua_rawseti(L, -2, i + 1);
  }
  lua_setfield(L, -2, "tokens");
  lua_pushinteger(L, start_tok + 1);
  lua_setfield(L, -2, "start_idx");
  lua_pushboolean(L, ended_space);
  lua_setfield(L, -2, "ended_space");
  lua_pushnumber(L, st ? st->kf_freq_hz : 0.0);
  lua_setfield(L, -2, "freq_hz");

  lua_sethook(L, lua_watchdog_hook, LUA_MASKCOUNT, 500000);
  int e_rc = lua_pcall(L, 1, 1, 0);
  lua_sethook(L, NULL, 0, 0);
  if (e_rc != LUA_OK) {
    fprintf(stderr, "[LUA] extract_spots error: %s\n", lua_tostring(L, -1));
    lua_pop(L, 1);
    return 0;
  }
  int out_n = 0;
  if (lua_istable(L, -1)) {
    lua_Integer len = luaL_len(L, -1);
    for (lua_Integer i = 1; i <= len && out_n < max_hits; i++) {
      lua_rawgeti(L, -1, i);
      if (lua_istable(L, -1)) {
        lua_getfield(L, -1, "call");
        lua_getfield(L, -2, "tag");
        lua_getfield(L, -3, "strong");
        lua_getfield(L, -4, "near_check");
        const char *call = lua_tostring(L, -4);
        const char *tag = lua_tostring(L, -3);
        int strong = lua_toboolean(L, -2);
        int near_check = lua_toboolean(L, -1);
        if (call && call[0] != '\0') {
          snprintf(hits[out_n].callsign, sizeof(hits[out_n].callsign), "%s",
                   call);
          snprintf(hits[out_n].mode_tag, sizeof(hits[out_n].mode_tag), "%s",
                   (tag && tag[0] != '\0') ? tag : "QSO");
          hits[out_n].strong_ctx = strong ? 1 : 0;
          hits[out_n].near_check = near_check ? 1 : 0;
          out_n++;
        }
        lua_pop(L, 4);
      }
      lua_pop(L, 1);
    }
  }
  lua_pop(L, 1);
  return out_n;
}

static pthread_mutex_t g_verify_vm_lock = PTHREAD_MUTEX_INITIALIZER;
static lua_State *g_verify_vm = NULL;
static unsigned int g_verify_gen = 0;

static lua_State *ensure_verify_vm_locked(void) {
  const char *path = cw_lua_get_script();
  if (!path)
    return NULL;
  unsigned int cur_gen = atomic_load(&g_lua_gen);
  if (g_verify_vm && g_verify_gen == cur_gen)
    return g_verify_vm;
  if (g_verify_vm) {
    lua_close(g_verify_vm);
    g_verify_vm = NULL;
  }
  lua_State *L = luaL_newstate();
  if (!L)
    return NULL;
  open_minimal_lua_libs(L);
  register_cw_lib(L);
  prepend_lua_package_path(L, path);
  lua_sethook(L, lua_watchdog_hook, LUA_MASKCOUNT, 500000);
  int do_rc = luaL_dofile(L, path);
  lua_sethook(L, NULL, 0, 0);
  if (do_rc != LUA_OK) {
    fprintf(stderr, "[LUA] verify VM load failed (%s): %s\n", path,
            lua_tostring(L, -1));
    lua_close(L);
    return NULL;
  }
  g_verify_vm = L;
  g_verify_gen = cur_gen;
  return L;
}

int cw_lua_should_online_verify(const char *call) {
  if (!call)
    return 1;
  pthread_mutex_lock(&g_verify_vm_lock);
  lua_State *L = ensure_verify_vm_locked();
  if (!L) {
    pthread_mutex_unlock(&g_verify_vm_lock);
    return 1;
  }
  lua_getglobal(L, "should_online_verify");
  if (!lua_isfunction(L, -1)) {
    lua_pop(L, 1);
    pthread_mutex_unlock(&g_verify_vm_lock);
    return 1;
  }
  lua_pushstring(L, call);
  lua_sethook(L, lua_watchdog_hook, LUA_MASKCOUNT, 500000);
  int s_rc = lua_pcall(L, 1, 1, 0);
  lua_sethook(L, NULL, 0, 0);
  if (s_rc != LUA_OK) {
    fprintf(stderr, "[LUA] should_online_verify error: %s\n",
            lua_tostring(L, -1));
    lua_pop(L, 1);
    pthread_mutex_unlock(&g_verify_vm_lock);
    return 1;
  }
  int res = lua_isnil(L, -1) ? 1 : lua_toboolean(L, -1);
  lua_pop(L, 1);
  pthread_mutex_unlock(&g_verify_vm_lock);
  return res;
}

int cw_lua_filter_online_spot(const char *call, const char *base_call,
                              const char *status, int snr_db, int wpm,
                              double freq_hz, const char *mode_tag,
                              int decode_hits) {
  int fallback = strcmp(status ? status : "unknown", "invalid") != 0;
  pthread_mutex_lock(&g_verify_vm_lock);
  lua_State *L = ensure_verify_vm_locked();
  if (!L) {
    pthread_mutex_unlock(&g_verify_vm_lock);
    return fallback;
  }
  lua_getglobal(L, "filter_online_spot");
  if (!lua_isfunction(L, -1)) {
    lua_pop(L, 1);
    pthread_mutex_unlock(&g_verify_vm_lock);
    return fallback;
  }
  lua_newtable(L);
  lua_pushstring(L, call ? call : "");
  lua_setfield(L, -2, "call");
  lua_pushstring(L, base_call ? base_call : "");
  lua_setfield(L, -2, "base_call");
  lua_pushstring(L, status ? status : "unknown");
  lua_setfield(L, -2, "status");
  lua_pushinteger(L, snr_db);
  lua_setfield(L, -2, "snr_db");
  lua_pushinteger(L, wpm);
  lua_setfield(L, -2, "wpm");
  lua_pushnumber(L, freq_hz);
  lua_setfield(L, -2, "freq_hz");
  lua_pushstring(L, mode_tag ? mode_tag : "");
  lua_setfield(L, -2, "mode_tag");
  lua_pushinteger(L, decode_hits);
  lua_setfield(L, -2, "decode_hits");
  lua_sethook(L, lua_watchdog_hook, LUA_MASKCOUNT, 500000);
  int f_rc = lua_pcall(L, 1, 1, 0);
  lua_sethook(L, NULL, 0, 0);
  if (f_rc != LUA_OK) {
    fprintf(stderr, "[LUA] filter_online_spot error: %s\n",
            lua_tostring(L, -1));
    lua_pop(L, 1);
    pthread_mutex_unlock(&g_verify_vm_lock);
    return fallback;
  }
  int allow = lua_isnil(L, -1) ? fallback : lua_toboolean(L, -1);
  lua_pop(L, 1);
  pthread_mutex_unlock(&g_verify_vm_lock);
  return allow;
}
