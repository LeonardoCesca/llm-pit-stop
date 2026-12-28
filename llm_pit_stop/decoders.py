"""Incremental decoders and the normalized units consumed by Guard."""

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Record:
    value: dict
    raw: bytes | None = None


@dataclass(frozen=True, slots=True)
class Invalid:
    reason: str


@dataclass(frozen=True, slots=True)
class Marker:
    index: int
    start: int
    end: int
    prefix: str = field(default="", repr=False, compare=False)


Unit = str | Record | Invalid | Marker


class Decoder(Protocol):
    """One instance per session. Feed and finish may yield units lazily."""

    def feed(self, chunk: str | bytes, /) -> Iterator[Unit]: ...

    def finish(self) -> Iterator[Unit]: ...

    @property
    def partial(self) -> str | bytes: ...


class _InvalidJSON(ValueError):
    pass


def _object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise _InvalidJSON("DUPLICATE_KEY")
        result[key] = value
    return result


def _nonfinite(value: str) -> float:
    raise _InvalidJSON("NONFINITE_NUMBER")


def _float(value: str) -> float:
    number = float(value)
    return number if math.isfinite(number) else _nonfinite(value)


def _record(raw: bytes) -> Iterator[Record | Invalid]:
    if not raw.strip(b" \t\r"):
        return
    try:
        value = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_object,
            parse_constant=_nonfinite, parse_float=_float,
        )
    except UnicodeDecodeError:
        yield Invalid("INVALID_UTF8")
    except _InvalidJSON as error:
        yield Invalid(str(error))
    except (ValueError, RecursionError):
        yield Invalid("INVALID_JSON")
    else:
        yield Record(value, raw) if isinstance(value, dict) else Invalid("NOT_OBJECT")


class _DelimitedDecoder:
    def __init__(self, max_record_bytes: int):
        if type(max_record_bytes) is not int or max_record_bytes <= 0:
            raise ValueError("max_record_bytes must be a positive integer")
        self._limit = max_record_bytes
        self._buffer = bytearray()

    @property
    def partial(self) -> bytes:
        return bytes(self._buffer)

    def _line(self, raw: bytes, delimiter: bytes) -> Iterator[Unit]:
        raise NotImplementedError

    def feed(self, chunk: str | bytes) -> Iterator[Unit]:
        if not isinstance(chunk, (str, bytes)):
            yield Invalid("INVALID_CHUNK")
            return
        delimiter = "\n" if isinstance(chunk, str) else b"\n"
        start = 0
        while start < len(chunk):
            # A potential CR at the limit needs one more byte of lookahead.
            capacity = self._limit + 1 - len(self._buffer)
            search_end = min(len(chunk), start + capacity + 1)
            newline = chunk.find(delimiter, start, search_end)
            end = search_end if newline == -1 else newline
            if end - start > capacity:
                yield Invalid("RECORD_TOO_LARGE")
                return
            part = chunk[start:end]
            if isinstance(part, str):
                try:
                    part = part.encode("utf-8")
                except UnicodeEncodeError:
                    yield Invalid("INVALID_UTF8")
                    return
            if len(part) > capacity:
                yield Invalid("RECORD_TOO_LARGE")
                return
            if self._buffer:
                self._buffer.extend(part)
                raw = bytes(self._buffer) if newline != -1 else None
            else:
                raw = part if newline != -1 else None
                if raw is None:
                    self._buffer.extend(part)
            if newline == -1:
                if len(self._buffer) > self._limit and not self._buffer.endswith(b"\r"):
                    yield Invalid("RECORD_TOO_LARGE")
                return
            self._buffer.clear()
            crlf = raw.endswith(b"\r")
            if crlf:
                raw = raw[:-1]
            if len(raw) > self._limit:
                yield Invalid("RECORD_TOO_LARGE")
                return
            yield from self._line(raw, b"\r\n" if crlf else b"\n")
            start = newline + 1

    def finish(self) -> Iterator[Unit]:
        raw = bytes(self._buffer)
        self._buffer.clear()
        if len(raw) > self._limit:
            yield Invalid("RECORD_TOO_LARGE")
        else:
            yield from self._line(raw, b"")


class JsonLinesDecoder(_DelimitedDecoder):
    def _line(self, raw: bytes, delimiter: bytes) -> Iterator[Unit]:
        return _record(raw)
