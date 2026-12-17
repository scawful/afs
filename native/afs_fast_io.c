/*
 * afs_fast_io.c: signal handling, the watermark fast path, stdin reading, and
 * timeout-bounded AF_UNIX connect/write/line-read for afs-fast.
 */

#include "afs_fast.h"

static volatile sig_atomic_t g_stop_signal = 0;

static void handle_stop_signal(int signo) {
    g_stop_signal = (sig_atomic_t)(signo != 0 ? signo : 1);
}

void afs_install_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = SIG_IGN;
    sigemptyset(&sa.sa_mask);
    (void)sigaction(SIGPIPE, &sa, NULL);

    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_stop_signal;
    sigemptyset(&sa.sa_mask);
    /* Omit SA_RESTART so blocking poll() returns EINTR on shutdown signals. */
    (void)sigaction(SIGINT, &sa, NULL);
    (void)sigaction(SIGTERM, &sa, NULL);
}

static int64_t monotonic_ms(void) {
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000L);
    }
#endif
    {
        struct timeval tv;
        if (gettimeofday(&tv, NULL) == 0) {
            return (int64_t)tv.tv_sec * 1000 + (int64_t)(tv.tv_usec / 1000);
        }
    }
    return 0;
}

static bool is_line_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r';
}

static bool read_trimmed_digits(const char *path, char out[AFS_WATERMARK_MAX_LEN + 1U]) {
    char raw[AFS_WATERMARK_READ_BYTES];
    size_t total = 0, line_end = 0, start = 0, end, len, i;
    int fd = open(path, O_RDONLY | O_NONBLOCK);

    if (fd < 0) {
        return false;
    }
    while (total < sizeof(raw)) {
        ssize_t n = read(fd, raw + total, sizeof(raw) - total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            (void)close(fd);
            return false;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
        if (memchr(raw, '\n', total) != NULL) {
            break;
        }
    }
    (void)close(fd);

    while (line_end < total && raw[line_end] != '\n') {
        line_end++;
    }
    /* Reject overly long first lines without a newline rather than truncating. */
    if (line_end == sizeof(raw)) {
        return false;
    }

    end = line_end;
    while (start < end && is_line_ws(raw[start])) {
        start++;
    }
    while (end > start && is_line_ws(raw[end - 1U])) {
        end--;
    }

    len = end - start;
    if (len == 0 || len > AFS_WATERMARK_MAX_LEN) {
        return false;
    }
    for (i = start; i < end; i++) {
        if (!afs_is_ascii_digit(raw[i])) {
            return false;
        }
    }
    memcpy(out, raw + start, len);
    out[len] = '\0';
    return true;
}

bool afs_try_watermark_fast_path(const afs_cfg *cfg) {
    char wm[AFS_WATERMARK_MAX_LEN + 1U];
    char cur[AFS_WATERMARK_MAX_LEN + 1U];

    if (cfg->watermark_path == NULL || cfg->cursor_path == NULL) {
        return false;
    }
    if (!read_trimmed_digits(cfg->watermark_path, wm) ||
        !read_trimmed_digits(cfg->cursor_path, cur)) {
        return false;
    }
    if (strcmp(wm, cur) != 0) {
        return false;
    }
    printf("{\"v\":1,\"id\":1,\"ok\":true,\"result\":{\"skipped\":true,"
           "\"reason\":\"watermark_unchanged\",\"seq\":\"%s\",\"messages\":[]}}\n",
           wm);
    (void)fflush(stdout);
    return true;
}

bool afs_read_all_stdin(afs_buf *out) {
    char chunk[AFS_READ_CHUNK_BYTES];

    for (;;) {
        ssize_t n = read(STDIN_FILENO, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR && g_stop_signal == 0) {
                continue;
            }
            fprintf(stderr, "afs-fast: failed reading stdin: %s\n", strerror(errno));
            return false;
        }
        if (n == 0) {
            return true;
        }
        if (memchr(chunk, '\0', (size_t)n) != NULL) {
            fprintf(stderr, "afs-fast: params JSON on stdin contains NUL byte\n");
            return false;
        }
        if (!afs_buf_append(out, chunk, (size_t)n)) {
            fprintf(stderr, "afs-fast: params JSON on stdin exceeds limit\n");
            return false;
        }
    }
}

static bool set_fd_flags(int fd) {
    int flags = fcntl(fd, F_GETFD);
    if (flags < 0 || fcntl(fd, F_SETFD, flags | FD_CLOEXEC) < 0) {
        return false;
    }
    flags = fcntl(fd, F_GETFL);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        return false;
    }
    return true;
}

void afs_set_socket_timeout(int fd, int optname, int timeout_ms) {
    struct timeval tv;
    if (timeout_ms <= 0) {
        tv.tv_sec = 0;
        tv.tv_usec = 0;
    } else {
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
    }
    (void)setsockopt(fd, SOL_SOCKET, optname, &tv, sizeof(tv));
}

static int remaining_timeout_ms(int64_t deadline_ms) {
    int64_t rem = deadline_ms - monotonic_ms();
    if (rem <= 0) {
        return 0;
    }
    if (rem > INT_MAX) {
        return INT_MAX;
    }
    return (int)rem;
}

/* Closes fd, sets errno to err (0 keeps the current errno), returns -1. */
static int close_fail(int fd, int err) {
    int saved = (err != 0) ? err : errno;
    (void)close(fd);
    errno = saved;
    return -1;
}

int afs_connect_unix(const char *sock_path, int timeout_ms) {
    struct sockaddr_un addr;
    size_t plen = strlen(sock_path);
    int fd;
    int64_t deadline_ms = monotonic_ms() + timeout_ms;

    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (plen >= sizeof(addr.sun_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    memcpy(addr.sun_path, sock_path, plen + 1U);

    fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    if (!set_fd_flags(fd)) {
        return close_fail(fd, 0);
    }
    afs_set_socket_timeout(fd, SO_RCVTIMEO, timeout_ms);
    afs_set_socket_timeout(fd, SO_SNDTIMEO, timeout_ms);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
        return fd;
    }
    if (errno != EINPROGRESS && errno != EAGAIN && errno != EINTR) {
        return close_fail(fd, 0);
    }

    for (;;) {
        struct pollfd pfd;
        int wait_ms;
        int prc;
        int so_err = 0;
        socklen_t so_len = sizeof(so_err);

        if (g_stop_signal != 0) {
            return close_fail(fd, EINTR);
        }
        wait_ms = remaining_timeout_ms(deadline_ms);
        if (wait_ms <= 0) {
            return close_fail(fd, ETIMEDOUT);
        }
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        prc = poll(&pfd, 1, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return close_fail(fd, 0);
        }
        if (prc == 0) {
            return close_fail(fd, ETIMEDOUT);
        }
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) < 0) {
            return close_fail(fd, 0);
        }
        if (so_err != 0) {
            return close_fail(fd, so_err);
        }
        return fd;
    }
}

bool afs_write_all(int fd, const char *data, size_t len, int timeout_ms) {
    size_t sent = 0;
    int64_t deadline_ms = monotonic_ms() + timeout_ms;

    while (sent < len) {
        struct pollfd pfd;
        int wait_ms;
        int prc;
        ssize_t n;

        if (g_stop_signal != 0) {
            errno = EINTR;
            return false;
        }
        n = write(fd, data + sent, len - sent);
        if (n > 0) {
            sent += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
            return false;
        }
        wait_ms = remaining_timeout_ms(deadline_ms);
        if (wait_ms <= 0) {
            errno = ETIMEDOUT;
            return false;
        }
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        prc = poll(&pfd, 1, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (prc == 0) {
            errno = ETIMEDOUT;
            return false;
        }
    }
    return true;
}

enum read_status afs_conn_read_line(afs_conn *c, afs_buf *out, int timeout_ms) {
    bool has_deadline = (timeout_ms >= 0);
    int64_t deadline_ms = has_deadline ? (monotonic_ms() + timeout_ms) : 0;

    out->len = 0;
    if (out->data != NULL) {
        out->data[0] = '\0';
    }

    for (;;) {
        struct pollfd pfd;
        int wait_ms = -1;
        int prc;
        ssize_t n;

        if (c->rpos < c->rlen) {
            size_t avail = c->rlen - c->rpos;
            char *nl = (char *)memchr(c->rbuf + c->rpos, '\n', avail);
            size_t take = (nl != NULL) ? (size_t)(nl - (c->rbuf + c->rpos)) : avail;
            if (!afs_buf_append(out, c->rbuf + c->rpos, take)) {
                return (errno == EOVERFLOW) ? READ_TOO_LARGE : READ_IO_ERR;
            }
            if (nl != NULL) {
                c->rpos += take + 1U;
                return READ_OK;
            }
            c->rpos = 0;
            c->rlen = 0;
        }

        if (g_stop_signal != 0) {
            return READ_INTERRUPTED;
        }

        if (has_deadline) {
            wait_ms = remaining_timeout_ms(deadline_ms);
            if (wait_ms <= 0) {
                return READ_TIMEOUT;
            }
        }
        pfd.fd = c->fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        prc = poll(&pfd, 1, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) {
                if (g_stop_signal != 0) {
                    return READ_INTERRUPTED;
                }
                continue;
            }
            return READ_IO_ERR;
        }
        if (prc == 0) {
            return READ_TIMEOUT;
        }

        n = read(c->fd, c->rbuf, sizeof(c->rbuf));
        if (n > 0) {
            c->rpos = 0;
            c->rlen = (size_t)n;
            continue;
        }
        if (n == 0) {
            return (out->len > 0) ? READ_TRUNCATED : READ_EOF;
        }
        if (errno == EINTR) {
            if (g_stop_signal != 0) {
                return READ_INTERRUPTED;
            }
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
        }
        return READ_IO_ERR;
    }
}

int afs_write_stdout_line(const afs_buf *line) {
    if (line->len > 0 && fwrite(line->data, 1U, line->len, stdout) != line->len) {
        return -1;
    }
    if (fputc('\n', stdout) == EOF || fflush(stdout) != 0) {
        return -1;
    }
    return 0;
}

int afs_report_read_failure(enum read_status st, const char *ctx) {
    switch (st) {
        case READ_TIMEOUT:
            fprintf(stderr, "afs-fast: timed out %s\n", ctx);
            return AFS_EXIT_TEMPFAIL;
        case READ_EOF:
            fprintf(stderr, "afs-fast: daemon closed connection %s\n", ctx);
            return AFS_EXIT_TEMPFAIL;
        case READ_TRUNCATED:
            fprintf(stderr, "afs-fast: truncated line %s\n", ctx);
            return AFS_EXIT_TEMPFAIL;
        case READ_TOO_LARGE:
            fprintf(stderr, "afs-fast: line exceeds %u-byte limit %s\n",
                    AFS_MAX_LINE_BYTES, ctx);
            return AFS_EXIT_RPC_ERROR;
        case READ_INTERRUPTED:
            return (g_stop_signal > 0 && g_stop_signal < 128)
                       ? (128 + (int)g_stop_signal)
                       : AFS_EXIT_TEMPFAIL;
        case READ_IO_ERR:
        case READ_OK:
            fprintf(stderr, "afs-fast: read error %s: %s\n", ctx, strerror(errno));
            return AFS_EXIT_TEMPFAIL;
    }
    return AFS_EXIT_TEMPFAIL;
}
