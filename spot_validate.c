#include "spotter_internal.h"
#include <string.h>
#include <ctype.h>

int spot_is_valid_callsign(const char *call) {
    int len = (int)strlen(call);
    if (len < 3 || len > 10) return 0;
    if (isdigit((unsigned char)call[0]) && len < 4) return 0;

    if (strcmp(call, "TEST") == 0 || strcmp(call, "POTA") == 0 || strcmp(call, "SOTA") == 0 ||
        strcmp(call, "IOTA") == 0 || strcmp(call, "QRZ") == 0 || strcmp(call, "5NN") == 0 ||
        strcmp(call, "599") == 0 || strcmp(call, "579") == 0 || strcmp(call, "559") == 0 ||
        strcmp(call, "QSL") == 0 || strcmp(call, "QTH") == 0 || strcmp(call, "QRM") == 0 ||
        strcmp(call, "QRN") == 0 || strcmp(call, "QSB") == 0) {
        return 0;
    }

    const char *slash = strchr(call, '/');
    if (slash) {
        if (strchr(slash + 1, '/') != NULL) return 0;
        size_t left_len = (size_t)(slash - call);
        size_t right_len = strlen(slash + 1);
        if (left_len == 0 || right_len == 0) return 0;
        if (left_len > 3 && right_len > 3) return 0;
    }

    int letters = 0, digits = 0, pre_chars = 0, suf_letters = 0, seen_digit = 0, seg_start = 1;
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)call[i];
        if (c == '/') { pre_chars = 0; suf_letters = 0; seen_digit = 0; seg_start = 1; continue; }
        if (isalpha(c)) {
            letters++;
            if (!seen_digit) pre_chars++;
            else suf_letters++;
            seg_start = 0;
        } else if (isdigit(c)) {
            digits++;
            if (seg_start) { pre_chars++; seg_start = 0; }
            else if (!seen_digit) seen_digit = 1;
            else if (suf_letters > 0) return 0;
        } else return 0;
    }

    if (letters < 2 || digits < 1 || pre_chars < 1 || pre_chars > 3 || suf_letters < 1 || suf_letters > 3) return 0;
    return isalnum((unsigned char)call[0]) && isalnum((unsigned char)call[len - 1]);
}

int spot_is_cq_modifier(const char *tok) {
    if (!tok || spot_is_valid_callsign(tok)) return 0;
    size_t len = strlen(tok);
    if (len < 2 || len > 7) return 0;
    for (size_t i = 0; i < len; i++) {
        if (!isalpha((unsigned char)tok[i])) return 0;
    }
    return 1;
}
