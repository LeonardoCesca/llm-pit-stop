import pytest

from llm_pit_stop.decoders import Invalid, JsonLinesDecoder, Record


def test_incremental_utf8_and_crlf_at_exact_limit():
    line = '{"á":"🌍"}'.encode()
    decoder = JsonLinesDecoder(len(line))
    for byte in line + b"\r":
        assert list(decoder.feed(bytes([byte]))) == []
    assert list(decoder.feed(b'\n\n{}')) == [Record({"á": "🌍"}, line)]
    assert list(decoder.finish()) == [Record({}, b"{}")]


@pytest.mark.parametrize(("data", "reason"), [
    (b'{"x":1,"x":2}', "DUPLICATE_KEY"),
    (b'{"x":NaN}', "NONFINITE_NUMBER"),
    (b'{"x":1e999}', "NONFINITE_NUMBER"),
    (b'{"x":', "INVALID_JSON"),
    (b'{"x":"\xff"}', "INVALID_UTF8"),
    (b'[]', "NOT_OBJECT"),
])
def test_invalid_at_delimiter_or_eof(data, reason):
    decoder = JsonLinesDecoder(100)
    assert list(decoder.feed(data)) == []
    assert list(decoder.finish()) == [Invalid(reason)]
    assert list(JsonLinesDecoder(100).feed(data + b'\n')) == [Invalid(reason)]


def test_large_chunk_and_eof_without_delimiter():
    decoder = JsonLinesDecoder(2)
    assert list(decoder.feed(b'{}\r')) == []
    assert list(decoder.finish()) == [Invalid("RECORD_TOO_LARGE")]
    decoder = JsonLinesDecoder(2)
    assert list(decoder.feed("🌍" * 100_000)) == [Invalid("RECORD_TOO_LARGE")]
    assert len(decoder.partial) <= 2
