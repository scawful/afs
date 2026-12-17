/*
 * afs_fast_json.c: growable byte buffers, NDJSON request building, params
 * validation, and the top-level "ok" response scanner for afs-fast.
 */

#include "afs_fast.h"

/* RPC method per command, indexed by enum afs_cmd (CMD_RPC uses argv). */
static const char k_methods[][17] = {
    "",           "ping",     "status",        "coord.status",     "work.ready",
    "watchdog.run", "shutdown", "messages.hook", "events.subscribe", ""};

void afs_buf_init(afs_buf *b, size_t max_cap) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->max_cap = max_cap;
}

void afs_buf_free(afs_buf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static bool buf_reserve(afs_buf *b, size_t extra) {
    size_t need;
    size_t new_cap;
    char *next;

    if (extra > b->max_cap || b->len > b->max_cap - extra) {
        errno = EOVERFLOW;
        return false;
    }
    need = b->len + extra;
    if (need + 1U <= b->cap) {
        return true;
    }
    new_cap = (b->cap == 0) ? AFS_INIT_BUF_BYTES : b->cap;
    while (new_cap < need + 1U) {
        if (new_cap > (b->max_cap + 1U) / 2U) {
            new_cap = b->max_cap + 1U;
            break;
        }
        new_cap *= 2U;
    }
    next = (char *)realloc(b->data, new_cap);
    if (next == NULL) {
        return false;
    }
    b->data = next;
    b->cap = new_cap;
    return true;
}

bool afs_buf_append(afs_buf *b, const char *src, size_t n) {
    if (!buf_reserve(b, n)) {
        return false;
    }
    if (n > 0) {
        memcpy(b->data + b->len, src, n);
        b->len += n;
    }
    b->data[b->len] = '\0';
    return true;
}

static bool buf_append_str(afs_buf *b, const char *s) {
    return afs_buf_append(b, s, strlen(s));
}

static bool buf_append_char(afs_buf *b, char c) {
    return afs_buf_append(b, &c, 1U);
}

static bool buf_append_u64(afs_buf *b, uint64_t val) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)val);
    if (n < 0 || (size_t)n >= sizeof(tmp)) {
        errno = EOVERFLOW;
        return false;
    }
    return afs_buf_append(b, tmp, (size_t)n);
}

static bool buf_append_json_string(afs_buf *b, const char *s) {
    static const char hex[] = "0123456789abcdef";
    const unsigned char *p = (const unsigned char *)s;

    if (!buf_append_char(b, '"')) {
        return false;
    }
    while (*p != '\0') {
        unsigned char c = *p++;
        const char *esc = NULL;
        bool ok;

        switch (c) {
            case '"': esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\b': esc = "\\b"; break;
            case '\f': esc = "\\f"; break;
            case '\n': esc = "\\n"; break;
            case '\r': esc = "\\r"; break;
            case '\t': esc = "\\t"; break;
            default: break;
        }
        if (esc != NULL) {
            ok = afs_buf_append(b, esc, 2U);
        } else if (c < 0x20U) {
            char u[6] = {'\\', 'u', '0', '0', 0, 0};
            u[4] = hex[(c >> 4) & 0x0fU];
            u[5] = hex[c & 0x0fU];
            ok = afs_buf_append(b, u, sizeof(u));
        } else {
            ok = buf_append_char(b, (char)c);
        }
        if (!ok) {
            return false;
        }
    }
    return buf_append_char(b, '"');
}

static bool is_json_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool afs_is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

bool afs_parse_u64(const char *s, uint64_t *out) {
    uint64_t val = 0;
    const char *p = s;

    if (s == NULL || s[0] == '\0') {
        return false;
    }
    while (*p != '\0') {
        uint64_t digit;
        if (!afs_is_ascii_digit(*p)) {
            return false;
        }
        digit = (uint64_t)(*p - '0');
        if (val > (UINT64_MAX - digit) / 10ULL) {
            return false;
        }
        val = val * 10ULL + digit;
        p++;
    }
    *out = val;
    return true;
}

static bool validate_single_line_json_object(const char *s, size_t len) {
    char stack[AFS_JSON_MAX_DEPTH];
    size_t depth = 0;
    bool in_str = false;
    size_t i;

    if (len < 2U || s[0] != '{') {
        fprintf(stderr, "afs-fast: params JSON must be a JSON object starting with '{'\n");
        return false;
    }
    for (i = 0; i < len; i++) {
        char c = s[i];
        if (c == '\n' || c == '\r' || c == '\0') {
            fprintf(stderr, "afs-fast: params JSON must not contain embedded newlines\n");
            return false;
        }
        if (in_str) {
            if (c == '\\') {
                if (i + 1U >= len) {
                    fprintf(stderr, "afs-fast: unterminated escape in params JSON\n");
                    return false;
                }
                if (s[i + 1U] == '\n' || s[i + 1U] == '\r' || s[i + 1U] == '\0') {
                    fprintf(stderr,
                            "afs-fast: params JSON must not contain embedded newlines\n");
                    return false;
                }
                i++;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{' || c == '[') {
            if (depth >= AFS_JSON_MAX_DEPTH) {
                fprintf(stderr, "afs-fast: params JSON nesting too deep\n");
                return false;
            }
            stack[depth++] = (c == '{') ? '}' : ']';
        } else if (c == '}' || c == ']') {
            if (depth == 0 || stack[depth - 1U] != c) {
                fprintf(stderr, "afs-fast: unbalanced brackets in params JSON\n");
                return false;
            }
            depth--;
            if (depth == 0 && i != len - 1U) {
                fprintf(stderr, "afs-fast: trailing content after params JSON object\n");
                return false;
            }
        }
    }
    if (in_str || depth != 0) {
        fprintf(stderr, "afs-fast: unterminated params JSON object\n");
        return false;
    }
    return true;
}

/* Appends the trimmed, validated rpc params object (argv or "-" for stdin). */
static bool append_rpc_params(const afs_cfg *cfg, afs_buf *req, afs_buf *stdin_buf,
                              bool *ok) {
    const char *raw = NULL;
    size_t start = 0;
    size_t end = 0;

    if (cfg->rpc_params == NULL) {
        *ok = *ok && buf_append_str(req, "{}");
        return true;
    }
    if (strcmp(cfg->rpc_params, "-") == 0) {
        if (!afs_read_all_stdin(stdin_buf)) {
            return false;
        }
        raw = (stdin_buf->data != NULL) ? stdin_buf->data : "";
        end = stdin_buf->len;
    } else {
        raw = cfg->rpc_params;
        end = strlen(raw);
    }
    while (start < end && is_json_ws(raw[start])) {
        start++;
    }
    while (end > start && is_json_ws(raw[end - 1U])) {
        end--;
    }
    if (!validate_single_line_json_object(raw + start, end - start)) {
        return false;
    }
    *ok = *ok && afs_buf_append(req, raw + start, end - start);
    return true;
}

bool afs_build_request(const afs_cfg *cfg, afs_buf *req) {
    afs_buf stdin_buf;
    const char *method;
    bool ok = true;

    if (cfg->cmd == CMD_NONE) {
        return false;
    }
    method = (cfg->cmd == CMD_RPC) ? cfg->rpc_method : k_methods[cfg->cmd];
    afs_buf_init(&stdin_buf, AFS_MAX_REQ_BYTES);

    ok = ok && buf_append_str(req, "{\"v\":1,\"id\":1,\"method\":");
    ok = ok && buf_append_json_string(req, method);
    ok = ok && buf_append_str(req, ",\"params\":");

    if (cfg->cmd == CMD_WORK_READY) {
        ok = ok && buf_append_char(req, '{');
        if (cfg->has_limit) {
            ok = ok && buf_append_str(req, "\"limit\":");
            ok = ok && buf_append_u64(req, cfg->limit);
        }
        ok = ok && buf_append_char(req, '}');
    } else if (cfg->cmd == CMD_MESSAGES_HOOK) {
        ok = ok && buf_append_str(req, "{\"agent\":");
        ok = ok && buf_append_json_string(req, cfg->agent);
        if (cfg->session_id != NULL) {
            ok = ok && buf_append_str(req, ",\"session_id\":");
            ok = ok && buf_append_json_string(req, cfg->session_id);
        }
        if (cfg->has_limit) {
            ok = ok && buf_append_str(req, ",\"limit\":");
            ok = ok && buf_append_u64(req, cfg->limit);
        }
        ok = ok && buf_append_str(req, ",\"mark_delivered\":");
        ok = ok && buf_append_str(req, cfg->mark_delivered ? "true" : "false");
        ok = ok && buf_append_char(req, '}');
    } else if (cfg->cmd == CMD_SUBSCRIBE) {
        ok = ok && buf_append_char(req, '{');
        if (cfg->has_since_seq) {
            ok = ok && buf_append_str(req, "\"since_seq\":");
            ok = ok && buf_append_u64(req, cfg->since_seq);
        }
        if (cfg->has_limit) {
            if (cfg->has_since_seq) {
                ok = ok && buf_append_char(req, ',');
            }
            ok = ok && buf_append_str(req, "\"limit\":");
            ok = ok && buf_append_u64(req, cfg->limit);
        }
        ok = ok && buf_append_char(req, '}');
    } else if (cfg->cmd == CMD_RPC) {
        if (!append_rpc_params(cfg, req, &stdin_buf, &ok)) {
            afs_buf_free(&stdin_buf);
            return false;
        }
    } else {
        ok = ok && buf_append_str(req, "{}");
    }

    ok = ok && buf_append_str(req, "}\n");
    afs_buf_free(&stdin_buf);

    if (!ok) {
        fprintf(stderr, "afs-fast: request exceeds maximum size (%u bytes)\n",
                AFS_MAX_REQ_BYTES);
    }
    return ok;
}

static bool skip_json_string(const char *s, size_t len, size_t *pos) {
    size_t i = *pos;

    if (i >= len || s[i] != '"') {
        return false;
    }
    i++;
    while (i < len) {
        if (s[i] == '\\') {
            if (i + 1U >= len) {
                return false;
            }
            i += 2U;
        } else if (s[i] == '"') {
            *pos = i + 1U;
            return true;
        } else {
            i++;
        }
    }
    return false;
}

static bool is_json_value_delim(const char *s, size_t len, size_t pos) {
    return pos >= len || is_json_ws(s[pos]) || s[pos] == ',' || s[pos] == '}';
}

static size_t skip_json_ws(const char *s, size_t len, size_t i) {
    while (i < len && is_json_ws(s[i])) {
        i++;
    }
    return i;
}

/*
 * String-aware scanner for the top-level boolean "ok" property (depth 1).
 * Ignores "ok" keys nested inside child objects or inside string literals.
 */
enum ok_state afs_json_find_top_level_ok(const char *s, size_t len) {
    size_t i = skip_json_ws(s, len, 0);
    size_t depth = 0;
    bool expect_key = false;
    enum ok_state found = OK_MISSING;

    if (i >= len || s[i] != '{') {
        return OK_MISSING;
    }

    while (i < len) {
        char c = s[i];
        if (c == '"') {
            size_t str_start = i;
            if (!skip_json_string(s, len, &i)) {
                return OK_MISSING;
            }
            if (depth == 1U && expect_key) {
                bool is_ok = (i - str_start == 4U && s[str_start + 1U] == 'o' &&
                              s[str_start + 2U] == 'k');
                expect_key = false;
                i = skip_json_ws(s, len, i);
                if (i >= len || s[i] != ':') {
                    return OK_MISSING;
                }
                i = skip_json_ws(s, len, i + 1U);
                if (is_ok) {
                    if (len - i >= 4U && memcmp(s + i, "true", 4U) == 0 &&
                        is_json_value_delim(s, len, i + 4U)) {
                        found = OK_TRUE;
                        i += 4U;
                    } else if (len - i >= 5U && memcmp(s + i, "false", 5U) == 0 &&
                               is_json_value_delim(s, len, i + 5U)) {
                        found = OK_FALSE;
                        i += 5U;
                    } else {
                        found = OK_MISSING;
                    }
                }
            }
        } else if (c == '{' || c == '[') {
            depth++;
            if (depth == 1U) {
                expect_key = (c == '{');
            }
            i++;
        } else if (c == '}' || c == ']') {
            if (depth == 0) {
                return OK_MISSING;
            }
            depth--;
            i++;
            if (depth == 0) {
                break;
            }
        } else if (c == ',' && depth == 1U) {
            expect_key = true;
            i++;
        } else {
            i++;
        }
    }
    return (depth == 0) ? found : OK_MISSING;
}
