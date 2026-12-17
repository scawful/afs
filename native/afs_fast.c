/*
 * afs-fast: tiny zero-dependency C99 thin client for the local afsd daemon.
 *
 * Speaks NDJSON v1 over an AF_UNIX SOCK_STREAM socket using portable POSIX
 * APIs (Linux and macOS). Exits 75 (EX_TEMPFAIL) when the daemon cannot be
 * reached so callers can fall back to the Python CLI.
 *
 * This file holds CLI parsing, socket path resolution, the request and
 * subscribe loops, and main(); see afs_fast_io.c and afs_fast_json.c.
 */

#include "afs_fast.h"

#define CMD_BIT(c) (1U << (unsigned)(c))
#define HOOK_CMDS CMD_BIT(CMD_MESSAGES_HOOK)
#define SUB_CMDS CMD_BIT(CMD_SUBSCRIBE)
#define LIMIT_CMDS (CMD_BIT(CMD_WORK_READY) | HOOK_CMDS | SUB_CMDS)
#define CFG_OFF(m) offsetof(afs_cfg, m)

/* Command names, indexed by enum afs_cmd. Char arrays avoid PIE relocations. */
static const char k_cmd_names[][14] = {
    "",         "ping",     "status",        "coord-status", "work-ready",
    "watchdog", "shutdown", "messages-hook", "subscribe",    "rpc"};

enum opt_kind {
    OPT_STR,      /* "--name value" or "--name=value", any string */
    OPT_NONEMPTY, /* as OPT_STR, but rejects an empty value */
    OPT_U64,      /* unsigned decimal; also sets the bool at has_off */
    OPT_TIMEOUT,  /* 1..AFS_MAX_TIMEOUT_MS into timeout_ms; sets has_off */
    OPT_FLAG      /* bare "--name" only; sets the bool at off */
};

typedef struct {
    char name[18];
    unsigned cmds; /* CMD_BIT mask of commands accepting it; 0 = global */
    enum opt_kind kind;
    size_t off;
    size_t has_off;
} afs_opt;

/* Matched in order; later entries only apply once their command is seen. */
static const afs_opt k_opts[] = {
    {"--socket", 0U, OPT_NONEMPTY, CFG_OFF(socket_path), 0},
    {"--context", 0U, OPT_NONEMPTY, CFG_OFF(context_dir), 0},
    {"--timeout-ms", 0U, OPT_TIMEOUT, CFG_OFF(timeout_ms), CFG_OFF(timeout_explicit)},
    {"--limit", LIMIT_CMDS, OPT_U64, CFG_OFF(limit), CFG_OFF(has_limit)},
    {"--agent", HOOK_CMDS, OPT_STR, CFG_OFF(agent), 0},
    {"--session-id", HOOK_CMDS, OPT_STR, CFG_OFF(session_id), 0},
    {"--watermark", HOOK_CMDS, OPT_NONEMPTY, CFG_OFF(watermark_path), 0},
    {"--cursor", HOOK_CMDS, OPT_NONEMPTY, CFG_OFF(cursor_path), 0},
    {"--mark-delivered", HOOK_CMDS, OPT_FLAG, CFG_OFF(mark_delivered), 0},
    {"--since-seq", SUB_CMDS, OPT_U64, CFG_OFF(since_seq), CFG_OFF(has_since_seq)},
    {"--include-ack", SUB_CMDS, OPT_FLAG, CFG_OFF(include_ack), 0},
};

static void print_usage(FILE *stream) {
    fputs(
        "Usage: afs-fast [global-options] <command> [command-options]\n"
        "\n"
        "Global options (before or after command):\n"
        "  --socket <path>       Daemon Unix socket path\n"
        "  --context <dir>       Context directory (<dir>/.afs/afsd.sock)\n"
        "  --timeout-ms <int>    Timeout in milliseconds (default: 1000)\n"
        "  -h, --help            Show this help message and exit\n"
        "  -V, --version         Show version and exit\n"
        "\n"
        "Commands:\n"
        "  ping\n"
        "  status\n"
        "  coord-status\n"
        "  work-ready [--limit N]\n"
        "  watchdog\n"
        "  shutdown\n"
        "  messages-hook --agent <name> [--session-id <id>] [--limit N]\n"
        "                [--mark-delivered] [--watermark <path> --cursor <path>]\n"
        "  subscribe [--since-seq N] [--limit N] [--include-ack]\n"
        "  rpc <method> [<params-json> | -]\n"
        "\n"
        "Exit codes:\n"
        "  0   Success or watermark-unchanged skip\n"
        "  1   Daemon returned ok:false or malformed response\n"
        "  2   Invalid usage, oversized socket path, or invalid JSON params\n"
        "  75  Daemon unavailable (missing socket, refused/reset, or timeout)\n",
        stream);
}

static enum afs_cmd parse_cmd(const char *s) {
    int c;
    for (c = CMD_PING; c <= CMD_RPC; c++) {
        if (strcmp(s, k_cmd_names[c]) == 0) {
            return (enum afs_cmd)c;
        }
    }
    return CMD_NONE;
}

/*
 * Matches "--name value" or "--name=value". Returns:
 *   1 if matched (and populates *val_out),
 *   0 if not matched,
 *  -1 if matched but value is missing.
 */
static int match_opt_val(int argc, char **argv, int *idx, const char *name,
                         const char **val_out) {
    const char *arg = argv[*idx];
    size_t nlen = strlen(name);

    if (strcmp(arg, name) == 0) {
        if (*idx + 1 >= argc) {
            fprintf(stderr, "afs-fast: option %s requires a value\n", name);
            return -1;
        }
        *idx += 1;
        *val_out = argv[*idx];
        return 1;
    }
    if (strncmp(arg, name, nlen) == 0 && arg[nlen] == '=') {
        *val_out = arg + nlen + 1U;
        return 1;
    }
    return 0;
}

/* Tries one table option against argv[*idx]; same return contract as above. */
static int apply_opt(const afs_opt *o, int argc, char **argv, int *idx, afs_cfg *cfg) {
    char *base = (char *)cfg;
    const char *val = NULL;
    uint64_t parsed = 0;
    int m;

    if (o->kind == OPT_FLAG) {
        if (strcmp(argv[*idx], o->name) != 0) {
            return 0;
        }
        *(bool *)(base + o->off) = true;
        return 1;
    }
    m = match_opt_val(argc, argv, idx, o->name, &val);
    if (m <= 0) {
        return m;
    }
    if (o->kind == OPT_STR || o->kind == OPT_NONEMPTY) {
        if (o->kind == OPT_NONEMPTY && val[0] == '\0') {
            fprintf(stderr, "afs-fast: %s must not be empty\n", o->name);
            return -1;
        }
        *(const char **)(base + o->off) = val;
        return 1;
    }
    if (!afs_parse_u64(val, &parsed) ||
        (o->kind == OPT_TIMEOUT && (parsed < 1ULL || parsed > AFS_MAX_TIMEOUT_MS))) {
        fprintf(stderr, "afs-fast: invalid %s: %s\n", o->name, val);
        return -1;
    }
    if (o->kind == OPT_TIMEOUT) {
        cfg->timeout_ms = (int)parsed;
    } else {
        *(uint64_t *)(base + o->off) = parsed;
    }
    *(bool *)(base + o->has_off) = true;
    return 1;
}

static bool parse_args(int argc, char **argv, afs_cfg *cfg) {
    int i;
    bool after_dd = false;

    memset(cfg, 0, sizeof(*cfg));
    cfg->timeout_ms = AFS_DEFAULT_TIMEOUT_MS;

    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if (!after_dd && arg[0] == '-' && arg[1] != '\0') {
            size_t k;
            int m = 0;

            if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
                cfg->show_help = true;
                return true;
            }
            if (strcmp(arg, "-V") == 0 || strcmp(arg, "--version") == 0) {
                cfg->show_version = true;
                return true;
            }
            if (strcmp(arg, "--") == 0) {
                after_dd = true;
                continue;
            }
            for (k = 0; k < sizeof(k_opts) / sizeof(k_opts[0]) && m == 0; k++) {
                if (k_opts[k].cmds != 0U && (k_opts[k].cmds & CMD_BIT(cfg->cmd)) == 0U) {
                    continue;
                }
                m = apply_opt(&k_opts[k], argc, argv, &i, cfg);
            }
            if (m < 0) {
                return false;
            }
            if (m > 0) {
                continue;
            }
            fprintf(stderr, "afs-fast: unknown option: %s\n", arg);
            return false;
        }

        if (cfg->cmd == CMD_NONE) {
            cfg->cmd = parse_cmd(arg);
            if (cfg->cmd == CMD_NONE) {
                fprintf(stderr, "afs-fast: unknown command: %s\n", arg);
                return false;
            }
        } else if (cfg->cmd == CMD_RPC && cfg->rpc_method == NULL) {
            cfg->rpc_method = arg;
        } else if (cfg->cmd == CMD_RPC && cfg->rpc_params == NULL) {
            cfg->rpc_params = arg;
        } else {
            fprintf(stderr, "afs-fast: unexpected argument: %s\n", arg);
            return false;
        }
    }

    if (cfg->cmd == CMD_NONE) {
        print_usage(stderr);
        return false;
    }
    if (cfg->cmd == CMD_MESSAGES_HOOK) {
        if (cfg->agent == NULL || cfg->agent[0] == '\0') {
            fprintf(stderr, "afs-fast: messages-hook requires non-empty --agent\n");
            return false;
        }
        if ((cfg->watermark_path == NULL) != (cfg->cursor_path == NULL)) {
            fprintf(stderr,
                    "afs-fast: --watermark and --cursor must be provided together\n");
            return false;
        }
    }
    if (cfg->cmd == CMD_RPC && (cfg->rpc_method == NULL || cfg->rpc_method[0] == '\0')) {
        fprintf(stderr, "afs-fast: rpc requires a non-empty <method>\n");
        return false;
    }
    return true;
}

static bool copy_path_checked(const char *base, const char *suffix, char *out,
                              size_t out_size) {
    size_t blen = strlen(base);
    size_t slen = strlen(suffix);

    if (slen > 0) {
        while (blen > 1U && base[blen - 1U] == '/') {
            blen--;
        }
        if (blen == 1U && base[0] == '/' && suffix[0] == '/') {
            blen = 0;
        }
    }
    if (blen >= out_size || slen >= out_size - blen) {
        fprintf(stderr, "afs-fast: socket path too long (%zu >= %zu bytes)\n",
                blen + slen, out_size);
        return false;
    }
    memcpy(out, base, blen);
    memcpy(out + blen, suffix, slen);
    out[blen + slen] = '\0';
    return true;
}

static bool resolve_socket_path(const afs_cfg *cfg, char *out, size_t out_size) {
    /* Lowest-priority fallbacks, tried in order after --socket/--context. */
    static const char k_env[][2][25] = {
        {"AFS_CONTEXT", "/.afs/afsd.sock"},
        {"AFS_CONTEXT_ROOT", "/.afs/afsd.sock"},
        {"HOME", "/.context/.afs/afsd.sock"},
    };
    const char *env;
    size_t k;

    if (cfg->socket_path != NULL) {
        return copy_path_checked(cfg->socket_path, "", out, out_size);
    }
    env = getenv("AFS_DAEMON_SOCKET");
    if (env != NULL && env[0] != '\0') {
        return copy_path_checked(env, "", out, out_size);
    }
    if (cfg->context_dir != NULL) {
        return copy_path_checked(cfg->context_dir, "/.afs/afsd.sock", out, out_size);
    }
    for (k = 0; k < sizeof(k_env) / sizeof(k_env[0]); k++) {
        env = getenv(k_env[k][0]);
        if (env != NULL && env[0] != '\0') {
            return copy_path_checked(env, k_env[k][1], out, out_size);
        }
    }
    fprintf(stderr,
            "afs-fast: cannot resolve socket path (set --socket, "
            "AFS_DAEMON_SOCKET, --context, AFS_CONTEXT, AFS_CONTEXT_ROOT, "
            "or HOME)\n");
    return false;
}

static int run_subscribe(const afs_cfg *cfg, afs_conn *conn, afs_buf *line) {
    enum read_status st;
    enum ok_state ok;
    int event_timeout_ms;
    uint64_t received = 0;

    st = afs_conn_read_line(conn, line, cfg->timeout_ms);
    if (st == READ_INTERRUPTED) {
        return AFS_EXIT_OK;
    }
    if (st != READ_OK) {
        return afs_report_read_failure(st, "waiting for subscribe ack");
    }

    ok = afs_json_find_top_level_ok(line->data, line->len);
    if (ok == OK_FALSE) {
        (void)afs_write_stdout_line(line);
        return AFS_EXIT_RPC_ERROR;
    }
    if (ok != OK_TRUE) {
        (void)afs_write_stdout_line(line);
        fprintf(stderr, "afs-fast: malformed subscribe ack envelope\n");
        return AFS_EXIT_RPC_ERROR;
    }
    if (cfg->include_ack && afs_write_stdout_line(line) != 0) {
        return (errno == EPIPE) ? AFS_EXIT_OK : AFS_EXIT_RPC_ERROR;
    }

    if (cfg->timeout_explicit) {
        event_timeout_ms = cfg->timeout_ms;
    } else {
        afs_set_socket_timeout(conn->fd, SO_RCVTIMEO, 0);
        event_timeout_ms = -1;
    }

    while (!cfg->has_limit || received < cfg->limit) {
        st = afs_conn_read_line(conn, line, event_timeout_ms);
        if (st == READ_EOF || st == READ_INTERRUPTED) {
            return AFS_EXIT_OK;
        }
        if (st != READ_OK) {
            return afs_report_read_failure(st, "waiting for event");
        }
        if (line->len == 0) {
            continue;
        }
        if (afs_write_stdout_line(line) != 0) {
            return (errno == EPIPE) ? AFS_EXIT_OK : AFS_EXIT_RPC_ERROR;
        }
        received++;
    }
    return AFS_EXIT_OK;
}

/* Reads one response line, echoes it, and maps its top-level "ok" to an exit. */
static int run_request(const afs_cfg *cfg, afs_conn *conn, afs_buf *line) {
    enum read_status st = afs_conn_read_line(conn, line, cfg->timeout_ms);
    enum ok_state ok;

    if (st != READ_OK) {
        return afs_report_read_failure(st, "reading response");
    }
    if (afs_write_stdout_line(line) != 0) {
        fprintf(stderr, "afs-fast: failed writing stdout: %s\n", strerror(errno));
        return AFS_EXIT_RPC_ERROR;
    }
    ok = afs_json_find_top_level_ok(line->data, line->len);
    if (ok == OK_TRUE) {
        return AFS_EXIT_OK;
    }
    if (ok != OK_FALSE) {
        fprintf(stderr, "afs-fast: response missing boolean top-level \"ok\"\n");
    }
    return AFS_EXIT_RPC_ERROR;
}

int main(int argc, char **argv) {
    afs_cfg cfg;
    afs_buf req;
    afs_buf line;
    afs_conn conn;
    struct sockaddr_un probe;
    char sock_path[sizeof(probe.sun_path)];
    int exit_code = AFS_EXIT_OK;

    afs_install_signals();

    if (!parse_args(argc, argv, &cfg)) {
        return AFS_EXIT_USAGE;
    }
    if (cfg.show_help) {
        print_usage(stdout);
        return AFS_EXIT_OK;
    }
    if (cfg.show_version) {
        printf("afs-fast %s\n", AFS_FAST_VERSION);
        return AFS_EXIT_OK;
    }

    if (cfg.cmd == CMD_MESSAGES_HOOK && afs_try_watermark_fast_path(&cfg)) {
        return AFS_EXIT_OK;
    }

    if (!resolve_socket_path(&cfg, sock_path, sizeof(sock_path))) {
        return AFS_EXIT_USAGE;
    }

    afs_buf_init(&req, AFS_MAX_REQ_BYTES);
    afs_buf_init(&line, AFS_MAX_LINE_BYTES);
    memset(&conn, 0, sizeof(conn));

    if (!afs_build_request(&cfg, &req)) {
        exit_code = AFS_EXIT_USAGE;
    } else if ((conn.fd = afs_connect_unix(sock_path, cfg.timeout_ms)) < 0) {
        if (errno == ENAMETOOLONG) {
            fprintf(stderr, "afs-fast: socket path too long: %s\n", sock_path);
            exit_code = AFS_EXIT_USAGE;
        } else {
            fprintf(stderr, "afs-fast: daemon unavailable (%s): %s\n",
                    sock_path, strerror(errno));
            exit_code = AFS_EXIT_TEMPFAIL;
        }
    } else {
        if (!afs_write_all(conn.fd, req.data, req.len, cfg.timeout_ms)) {
            fprintf(stderr, "afs-fast: failed sending request: %s\n", strerror(errno));
            exit_code = AFS_EXIT_TEMPFAIL;
        } else if (cfg.cmd == CMD_SUBSCRIBE) {
            exit_code = run_subscribe(&cfg, &conn, &line);
        } else {
            exit_code = run_request(&cfg, &conn, &line);
        }
        (void)close(conn.fd);
    }

    afs_buf_free(&req);
    afs_buf_free(&line);
    return exit_code;
}
