#ifndef CALLDB_H
#define CALLDB_H

#include <stddef.h>

int  calldb_load(const char *path);
int  calldb_exists(const char *callsign);
int  calldb_suggest_1char(const char *call, char *out_call, size_t cap);
int  calldb_suggest_morse(const char *call, char *out_call, size_t cap);
int  calldb_count(void);
void calldb_free(void);

#endif // CALLDB_H
