#include "calldb.h"
#include "spotter_internal.h"
#include <ctype.h>
#include <string.h>

static int is_valid_base_call(const char *s, size_t len) {
    if (len < 3 || len > 8) return 0;
    if (isdigit((unsigned char)s[0]) && len < 4) return 0;

    int letters = 0, digits = 0, pre_chars = 0, suf_letters = 0, seen_digit = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) {
            letters++;
            if (!seen_digit)
                pre_chars++;
            else
                suf_letters++;
        } else if (isdigit(c)) {
            digits++;
            if (i == 0)
                pre_chars++;
            else if (!seen_digit)
                seen_digit = 1;
            else if (suf_letters > 0)
                return 0;
        } else
            return 0;
    }
    if (letters >= 2 && digits >= 1 && (digits == 1 || isdigit((unsigned char)s[0])) && pre_chars >= 1 &&
        pre_chars <= 3 && suf_letters >= 1 && suf_letters <= 4)
        return 1;
    return (calldb_count() > 0 && letters >= 2 && digits >= 1 && suf_letters >= 1 && calldb_exists(s));
}

static int is_valid_portable_mod(const char *s, size_t len) {
    if (len < 1 || len > 4) return 0;
    for (size_t i = 0; i < len; i++) {
        if (!isalnum((unsigned char)s[i])) return 0;
    }
    return 1;
}

int spot_is_valid_callsign(const char *call) {
    size_t len = strlen(call);
    if (len < 3 || len > 11) return 0;

    if (strcmp(call, "TEST") == 0 || strcmp(call, "POTA") == 0 || strcmp(call, "SOTA") == 0 ||
        strcmp(call, "IOTA") == 0 || strcmp(call, "QRZ") == 0 || strcmp(call, "5NN") == 0 || strcmp(call, "599") == 0 ||
        strcmp(call, "579") == 0 || strcmp(call, "559") == 0 || strcmp(call, "QSL") == 0 || strcmp(call, "QTH") == 0 ||
        strcmp(call, "QRM") == 0 || strcmp(call, "QRN") == 0 || strcmp(call, "QSB") == 0) {
        return 0;
    }

    const char *slash = strchr(call, '/');
    if (!slash) return is_valid_base_call(call, len);
    if (strchr(slash + 1, '/') != NULL) return 0;

    size_t left_len = (size_t)(slash - call);
    const char *right = slash + 1;
    size_t right_len = strlen(right);

    if (right_len > left_len && right_len >= 3) {
        return is_valid_portable_mod(call, left_len) && is_valid_base_call(right, right_len);
    }
    return is_valid_base_call(call, left_len) && is_valid_portable_mod(right, right_len);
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
