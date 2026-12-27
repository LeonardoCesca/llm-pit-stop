"""Incremental literal and Unicode word matching over text chunks."""

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from unicodedata import category

from .decoders import Invalid, Marker, Unit


def _word(char: str) -> bool:
    return char == "_" or category(char)[0] in "LNM"


@dataclass(frozen=True, slots=True)
class _Pattern:
    text: str
    fallback: tuple[int, ...]

    @classmethod
    def compile(cls, text: str) -> "_Pattern":
        lengths = [0]
        matched = 0
        for char in text[1:]:
            while matched and text[matched] != char:
                matched = lengths[matched - 1]
            if text[matched] == char:
                matched += 1
            lengths.append(matched)
        return cls(text, tuple(lengths))


def _key(marker: Marker) -> tuple[int, int]:
    return marker.start, marker.index


class TextDecoder:
    @classmethod
    def create(
        cls, *, stop_at: str | list[str], match: str = "literal",
        ignore_case: bool = False, include_match: bool = False,
    ) -> Callable[[], "TextDecoder"]:
        markers = [stop_at] if isinstance(stop_at, str) else stop_at
        if not isinstance(markers, list) or not markers or any(
            not isinstance(marker, str) or not marker for marker in markers
        ):
            raise ValueError("stop_at must be a nonempty string or list of nonempty strings")
        if match not in ("literal", "word"):
            raise ValueError("match must be literal or word")
        if type(ignore_case) is not bool or type(include_match) is not bool:
            raise TypeError("ignore_case and include_match must be booleans")
        patterns = tuple(_Pattern.compile(s.casefold() if ignore_case else s) for s in markers)
        return lambda: cls(patterns, match == "word", ignore_case, include_match)

    def __init__(self, patterns: tuple[_Pattern, ...], word: bool, fold: bool, include: bool):
        self._patterns = patterns
        self._word = word
        self._fold = fold
        self._include = include
        self._positions: list[int | None] = [None] * max(len(p.text) for p in patterns)
        self._raw: deque[str] = deque()
        self._reset(0, False)

    def _reset(self, position: int, left_word: bool) -> None:
        self._matched = [0] * len(self._patterns)
        self._folded = 0
        self._end = self._start = position
        self._left_word = left_word
        self._best: Marker | None = None
        self._right: Marker | None = None

    @property
    def partial(self) -> str:
        return "".join(self._raw)

    def _offer(self, hit: Marker, *, right: bool = False) -> None:
        if right:
            if self._right is None or _key(hit) < _key(self._right):
                self._right = hit
        elif self._best is None or _key(hit) < _key(self._best):
            self._best = hit

    def _scan(self, char: str) -> tuple[int, Marker | None]:
        char_word = self._word and _word(char)
        if self._right is not None and not char_word:
            self._offer(self._right)
        self._right = None
        folded = char.casefold() if self._fold else char
        self._raw.append(char)
        width = len(self._positions)
        for offset, symbol in enumerate(folded):
            self._positions[self._folded % width] = (
                self._end if not offset and not self._left_word else None
            )
            self._folded += 1
            for index, pattern in enumerate(self._patterns):
                matched = self._matched[index]
                while matched and pattern.text[matched] != symbol:
                    matched = pattern.fallback[matched - 1]
                if pattern.text[matched] == symbol:
                    matched += 1
                if matched == len(pattern.text):
                    start = self._positions[(self._folded - matched) % width]
                    if start is not None and offset == len(folded) - 1:
                        self._offer(Marker(index, start, self._end + 1), right=self._word)
                    matched = pattern.fallback[matched - 1]
                self._matched[index] = matched
        self._end += 1
        self._left_word = char_word
        possible = _key(self._right) if self._right is not None else (self._end, 0)
        for index, pattern in enumerate(self._patterns):
            matched = self._matched[index]
            while matched:
                start = self._positions[(self._folded - matched) % width]
                if start is not None:
                    possible = min(possible, (start, index))
                    break
                matched = pattern.fallback[matched - 1]
            self._matched[index] = matched
        if self._best is not None and _key(self._best) < possible:
            return self._best.start, self._best
        return possible[0], None

    def _take(self, end: int) -> Iterator[str]:
        while self._start < end:
            self._start += 1
            yield self._raw.popleft()

    def _process(self, chunk: str, *, eof: bool) -> Iterator[Unit]:
        incoming = iter(chunk)
        replay: deque[str] = deque()
        output: list[str] = []
        while True:
            char = replay.popleft() if replay else next(incoming, None)
            if char is None:
                if not eof:
                    break
                if self._right is not None:
                    self._offer(self._right)
                hit = self._best
                safe = hit.start if hit is not None else self._end
            else:
                safe, hit = self._scan(char)
            output.extend(self._take(safe))
            if hit is not None:
                original = list(self._take(hit.end))
                if self._include:
                    output.extend(original)
                prefix = "".join(output)
                output.clear()
                yield Marker(hit.index, hit.start, hit.end, prefix)
                # Replay only the lookahead, with its original left boundary.
                self._raw.extend(replay)
                self._raw, replay = deque(), self._raw
                self._reset(hit.end, self._word and _word(original[-1]))
                continue
            if char is None:
                break
            if len(output) >= 1024:
                yield "".join(output)
                output.clear()
        if output:
            yield "".join(output)

    def feed(self, chunk: str | bytes) -> Iterator[Unit]:
        if isinstance(chunk, str):
            yield from self._process(chunk, eof=False)
        else:
            yield Invalid("INVALID_CHUNK")

    def finish(self) -> Iterator[Unit]:
        return self._process("", eof=True)
