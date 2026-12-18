"""Canonical Crockford ULIDs: validation, parsing and monotonic generation."""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable

ULID_LENGTH = 26
_ULID_TS_CHARS = 10
_ULID_RAND_CHARS = 16
_ULID_RAND_BYTES = 10
_MAX_TIMESTAMP_MS = (1 << 48) - 1
_MAX_RANDOMNESS = (1 << 80) - 1
_CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_CROCKFORD_DECODE: dict[str, int] = {
    ch: idx for idx, ch in enumerate(_CROCKFORD_ALPHABET)
}
_STRICT_ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}\Z")


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _validate_timestamp_ms(value: object, *, field_name: str = "ts_ms") -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer number of milliseconds")
    if value < 0 or value > _MAX_TIMESTAMP_MS:
        raise ValueError(
            f"{field_name} must be between 0 and {_MAX_TIMESTAMP_MS}, got {value}"
        )
    return value


def _encode_base32(value: int, length: int) -> str:
    chars = ["0"] * length
    remaining = value
    for idx in range(length - 1, -1, -1):
        chars[idx] = _CROCKFORD_ALPHABET[remaining & 0x1F]
        remaining >>= 5
    return "".join(chars)


def _decode_base32(text: str) -> int:
    value = 0
    for ch in text:
        value = (value << 5) | _CROCKFORD_DECODE[ch]
    return value


def _encode_ulid(ts_ms: int, randomness: int) -> str:
    if ts_ms < 0 or ts_ms > _MAX_TIMESTAMP_MS:
        raise ValueError(f"ULID timestamp out of range: {ts_ms}")
    if randomness < 0 or randomness > _MAX_RANDOMNESS:
        raise ValueError(f"ULID randomness out of range: {randomness}")
    return _encode_base32(ts_ms, _ULID_TS_CHARS) + _encode_base32(
        randomness, _ULID_RAND_CHARS
    )


def is_valid_ulid(value: str) -> bool:
    """Return True iff *value* is a canonical 26-char uppercase Crockford ULID."""
    return isinstance(value, str) and bool(_STRICT_ULID_RE.fullmatch(value))


def normalize_ulid(value: str) -> str:
    """Strip whitespace, uppercase *value*, and validate as a canonical ULID."""
    if not isinstance(value, str):
        raise ValueError("ULID must be a string")
    normalized = value.strip().upper()
    if not is_valid_ulid(normalized):
        raise ValueError(f"invalid ULID: {value!r}")
    return normalized


def parse_ulid_timestamp_ms(ulid: str) -> int:
    """Decode the 48-bit Unix epoch millisecond timestamp from a canonical ULID."""
    if not is_valid_ulid(ulid):
        raise ValueError(f"invalid ULID: {ulid!r}")
    return _decode_base32(ulid[:_ULID_TS_CHARS])


class MonotonicUlidGenerator:
    """Thread-safe monotonic ULID generator.

    Within the same millisecond (or if the clock moves backward), increments the
    80-bit random component. If randomness overflows, advances the timestamp by
    1 ms and resets randomness to 0 rather than colliding.
    """

    def __init__(
        self,
        *,
        clock_ms: Callable[[], int] | None = None,
        randbytes: Callable[[int], bytes] | None = None,
    ) -> None:
        self._clock_ms = _now_ms if clock_ms is None else clock_ms
        self._randbytes = os.urandom if randbytes is None else randbytes
        self._lock = threading.Lock()
        self._last_ts_ms = -1
        self._last_random = 0

    def generate(self, ts_ms: int | None = None) -> str:
        """Generate the next strictly monotonic ULID."""
        if ts_ms is None:
            now_ms = _validate_timestamp_ms(self._clock_ms())
        else:
            now_ms = _validate_timestamp_ms(ts_ms)

        with self._lock:
            if self._last_ts_ms >= 0 and now_ms <= self._last_ts_ms:
                if self._last_random >= _MAX_RANDOMNESS:
                    if self._last_ts_ms >= _MAX_TIMESTAMP_MS:
                        raise OverflowError(
                            "ULID timestamp and randomness space exhausted"
                        )
                    self._last_ts_ms += 1
                    self._last_random = 0
                else:
                    self._last_random += 1
                out_ts = self._last_ts_ms
                out_rand = self._last_random
            else:
                raw = self._randbytes(_ULID_RAND_BYTES)
                if len(raw) != _ULID_RAND_BYTES:
                    raise ValueError(
                        f"randbytes must return {_ULID_RAND_BYTES} bytes, got {len(raw)}"
                    )
                out_ts = now_ms
                out_rand = int.from_bytes(raw, "big")
                self._last_ts_ms = out_ts
                self._last_random = out_rand

        return _encode_ulid(out_ts, out_rand)


_DEFAULT_ULID_GENERATOR = MonotonicUlidGenerator()
_EXPLICIT_TS_LOCK = threading.Lock()
_EXPLICIT_LAST_TS_MS = -1
_EXPLICIT_LAST_RANDOM = 0


def generate_ulid(ts_ms: int | None = None) -> str:
    """Generate a canonical 26-char ULID.

    When *ts_ms* is omitted, uses the process-wide monotonic generator so
    sequential calls are strictly ordered across same-millisecond bursts and
    backward clock steps. When *ts_ms* is explicitly provided, encodes that
    exact timestamp (incrementing randomness on repeated calls with the same
    *ts_ms*) without advancing the default wall-clock generator.
    """
    if ts_ms is None:
        return _DEFAULT_ULID_GENERATOR.generate()

    explicit_ms = _validate_timestamp_ms(ts_ms)
    global _EXPLICIT_LAST_TS_MS, _EXPLICIT_LAST_RANDOM
    with _EXPLICIT_TS_LOCK:
        if explicit_ms == _EXPLICIT_LAST_TS_MS:
            if _EXPLICIT_LAST_RANDOM >= _MAX_RANDOMNESS:
                if explicit_ms >= _MAX_TIMESTAMP_MS:
                    raise OverflowError("ULID timestamp and randomness space exhausted")
                explicit_ms += 1
                _EXPLICIT_LAST_TS_MS = explicit_ms
                _EXPLICIT_LAST_RANDOM = 0
            else:
                _EXPLICIT_LAST_RANDOM += 1
            out_rand = _EXPLICIT_LAST_RANDOM
        else:
            out_rand = int.from_bytes(os.urandom(_ULID_RAND_BYTES), "big")
            _EXPLICIT_LAST_TS_MS = explicit_ms
            _EXPLICIT_LAST_RANDOM = out_rand
    return _encode_ulid(explicit_ms, out_rand)
