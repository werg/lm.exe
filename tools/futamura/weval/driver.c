#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "lua.h"
#include "lauxlib.h"

#ifdef __wasm__
#define EXPORT(name) __attribute__((export_name(name)))
void lua_weval_freeze(lua_State *, int);
uint64_t lua_weval_calls(void);
#else
#define EXPORT(name)
#endif

#include "guest.h"

static lua_State *state;

static void initialize(int specialize) {
    state = luaL_newstate();
    if (!state || luaL_loadbuffer(state, (const char *) guest, sizeof(guest), "upstream-bitwise") ||
        lua_pcall(state, 0, 1, 0) || !lua_isfunction(state, -1)) abort();
#ifdef __wasm__
    lua_weval_freeze(state, specialize);
#endif
}

EXPORT("freeze_generic") void freeze_generic(void) { initialize(0); }
EXPORT("freeze_target") void freeze_target(void) { initialize(1); }

EXPORT("calls") uint64_t calls(void) {
#ifdef __wasm__
    return lua_weval_calls();
#else
    return 0;
#endif
}

EXPORT("run") int64_t call(int64_t value, int64_t distance) {
    lua_pushvalue(state, -1);
    lua_pushinteger(state, value);
    lua_pushinteger(state, distance);
    lua_call(state, 2, 1);
    int ok;
    int64_t result = lua_tointegerx(state, -1, &ok);
    if (!ok) abort();
    lua_pop(state, 1);
    return result;
}

#ifndef __wasm__
int main(void) {
    int64_t value, distance;
    freeze_generic();
    int status;
    while ((status = scanf("%" SCNd64 " %" SCNd64, &value, &distance)) == 2) {
        printf("%" PRId64 "\n", call(value, distance));
    }
    lua_close(state);
    return status == EOF ? EXIT_SUCCESS : EXIT_FAILURE;
}
#endif
