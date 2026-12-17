/*
 * afs_fast.h: shared declarations for the afs-fast C99 thin client.
 *
 * Translation units:
 *   afs_fast.c       CLI parsing, socket path resolution, RPC loops, main()
 *   afs_fast_io.c    signals, watermark fast path, socket and stdio I/O
 *   afs_fast_json.c  growable buffers, request building, response scanning
 */

#ifndef AFS_FAST_H
#define AFS_FAST_H

#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#ifndef AFS_FAST_VERSION
#define AFS_FAST_VERSION "0.2.0"
#endif

#define AFS_DEFAULT_TIMEOUT_MS 1000
#define AFS_MAX_TIMEOUT_MS 86400000ULL
#define AFS_INIT_BUF_BYTES 4096U
#define AFS_READ_CHUNK_BYTES 8192U
#define AFS_MAX_REQ_BYTES (1U * 1024U * 1024U)
#define AFS_MAX_LINE_BYTES (4U * 1024U * 1024U)
#define AFS_WATERMARK_MAX_LEN 64U
#define AFS_WATERMARK_READ_BYTES 256U
#define AFS_JSON_MAX_DEPTH 256U

enum afs_exit_code {
    AFS_EXIT_OK = 0, AFS_EXIT_RPC_ERROR = 1, AFS_EXIT_USAGE = 2, AFS_EXIT_TEMPFAIL = 75
};

/* Order matters: afs_fast.c and afs_fast_json.c index tables by this enum. */
enum afs_cmd {
    CMD_NONE = 0, CMD_PING, CMD_STATUS, CMD_COORD_STATUS, CMD_WORK_READY,
    CMD_WATCHDOG, CMD_SHUTDOWN, CMD_MESSAGES_HOOK, CMD_SUBSCRIBE, CMD_RPC
};

enum read_status {
    READ_OK = 0, READ_EOF, READ_TRUNCATED, READ_TIMEOUT, READ_INTERRUPTED,
    READ_TOO_LARGE, READ_IO_ERR
};

enum ok_state { OK_MISSING = 0, OK_TRUE, OK_FALSE };

typedef struct {
    char *data;
    size_t len;
    size_t cap;
    size_t max_cap;
} afs_buf;

typedef struct {
    int fd;
    char rbuf[AFS_READ_CHUNK_BYTES];
    size_t rpos;
    size_t rlen;
} afs_conn;

typedef struct {
    const char *socket_path;
    const char *context_dir;
    int timeout_ms;
    bool timeout_explicit;
    bool show_help;
    bool show_version;

    enum afs_cmd cmd;

    const char *agent;
    const char *session_id;
    const char *watermark_path;
    const char *cursor_path;
    bool mark_delivered;

    bool has_limit;
    uint64_t limit;

    bool has_since_seq;
    uint64_t since_seq;
    bool include_ack;

    const char *rpc_method;
    const char *rpc_params;
} afs_cfg;

/* afs_fast_json.c */
void afs_buf_init(afs_buf *b, size_t max_cap);
void afs_buf_free(afs_buf *b);
bool afs_buf_append(afs_buf *b, const char *src, size_t n);
bool afs_is_ascii_digit(char c);
bool afs_parse_u64(const char *s, uint64_t *out);
bool afs_build_request(const afs_cfg *cfg, afs_buf *req);
enum ok_state afs_json_find_top_level_ok(const char *s, size_t len);

/* afs_fast_io.c */
void afs_install_signals(void);
bool afs_try_watermark_fast_path(const afs_cfg *cfg);
bool afs_read_all_stdin(afs_buf *out);
void afs_set_socket_timeout(int fd, int optname, int timeout_ms);
int afs_connect_unix(const char *sock_path, int timeout_ms);
bool afs_write_all(int fd, const char *data, size_t len, int timeout_ms);
enum read_status afs_conn_read_line(afs_conn *c, afs_buf *out, int timeout_ms);
int afs_write_stdout_line(const afs_buf *line);
int afs_report_read_failure(enum read_status st, const char *ctx);

#endif /* AFS_FAST_H */
