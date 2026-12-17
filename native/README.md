# afs-fast

Tiny, zero-dependency C99 thin client for the local `afsd` Unix-domain socket daemon.
Built strictly against standard C99 and POSIX APIs for Linux and macOS, with fast
cold-start latency and a client-side watermark skip path for hook loops.

## Build and install

```sh
make -C native
make -C native PREFIX="$HOME/.local" install
```

Build artifacts (`afs-fast`, `*.o`, `build/`) are ignored by `native/.gitignore`.

To clean:

```sh
make -C native clean
```

## Socket resolution order

1. `--socket <path>`
2. `AFS_DAEMON_SOCKET`
3. `--context <dir>` -> `<dir>/.afs/afsd.sock`
4. `AFS_CONTEXT` -> `$AFS_CONTEXT/.afs/afsd.sock`
5. `AFS_CONTEXT_ROOT` -> `$AFS_CONTEXT_ROOT/.afs/afsd.sock`
6. `HOME` -> `$HOME/.context/.afs/afsd.sock`

Empty environment variables are treated as unset. Socket paths must fit inside the
platform `sockaddr_un.sun_path` limit (104 bytes on macOS, 108 bytes on Linux).

## Usage

```text
afs-fast [global-options] <command> [command-options]
```

Global options (accepted before or after the subcommand):

- `--socket <path>` — override daemon Unix socket path
- `--context <dir>` — context directory containing `.afs/afsd.sock`
- `--timeout-ms <int>` — connect/read/write timeout in milliseconds (default: `1000`)
- `-h`, `--help` — show usage and exit `0`
- `-V`, `--version` — print version and exit `0`

Commands:

| Command | RPC method | Notes |
| --- | --- | --- |
| `ping` | `ping` | Params `{}` |
| `status` | `status` | Params `{}` |
| `coord-status` | `coord.status` | Params `{}` |
| `work-ready [--limit N]` | `work.ready` | Includes `limit` when given |
| `watchdog` | `watchdog.run` | Params `{}` |
| `shutdown` | `shutdown` | Params `{}` |
| `messages-hook --agent <name> [opts]` | `messages.hook` | Supports `--session-id`, `--limit`, `--mark-delivered`, and `--watermark` + `--cursor` |
| `subscribe [opts]` | `events.subscribe` | Supports `--since-seq`, `--limit`, `--include-ack`; streams until limit, EOF, or `SIGINT`/`SIGTERM` |
| `rpc <method> [<params-json>]` | `<method>` | Defaults to `{}`; pass `-` to read a single-line JSON object from stdin |

### Watermark fast path

When `messages-hook` receives both `--watermark <path>` and `--cursor <path>`, it reads
the first whitespace-trimmed line of each file (up to 64 bytes). If both files exist,
contain only non-empty ASCII digits, and match identically, `afs-fast` prints:

```json
{"v":1,"id":1,"ok":true,"result":{"skipped":true,"reason":"watermark_unchanged","seq":"<val>","messages":[]}}
```

and exits `0` without opening the socket or writing any file. Otherwise it sends the
`messages.hook` RPC normally.

### Event streaming (`subscribe`)

`events.subscribe` expects a standard RPC ack line first, followed by newline-delimited
event frames. By default, only event lines are written to stdout (flushed after each
line); pass `--include-ack` to print the initial ack line too. After a successful ack,
the read timeout is disabled unless `--timeout-ms` was explicitly provided.

## Exit codes

- `0` — success (`ok: true`), watermark fast-path skip, clean `subscribe` end, or `--help`/`--version`
- `1` — daemon returned `ok: false` (raw JSON line is still printed to stdout) or malformed response
- `2` — invalid CLI usage, oversized socket path, or invalid JSON params
- `75` (`EX_TEMPFAIL`) — daemon unavailable (missing socket, connection refused/reset, or timeout)

Example fallback to the Python CLI when `afsd` is not running:

```sh
afs-fast ping || { rc=$?; [ "$rc" -eq 75 ] && afs health; }
```

## Wire protocol

- Transport: `AF_UNIX`, `SOCK_STREAM`, UTF-8 NDJSON (`\n`-terminated)
- Request cap: 1 MiB
- Response / event line cap: 4 MiB
- Request envelope: `{"v":1,"id":1,"method":"<name>","params":<object>}\n`
- Response envelope: `{"v":1,"id":1,"ok":true,"result":...}\n` or
  `{"v":1,"id":1,"ok":false,"error":{"code":"...","message":"..."}}\n`
