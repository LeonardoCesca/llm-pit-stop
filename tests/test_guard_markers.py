from itertools import chain

import pytest

from llm_pit_stop.decoders import Marker
from llm_pit_stop.markers import TextDecoder


@pytest.mark.parametrize(("options", "text", "prefix", "marker"), [
    ({}, "abc[FIM]resto", "abc", Marker(0, 3, 8)),
    ({"stop_at": "Quer saber mais?"}, "Sim. Quer saber mais? Não", "Sim. ", Marker(0, 5, 21)),
    ({"stop_at": ["\r\n", "\n"]}, "a\r\nb", "a", Marker(0, 1, 3)),
    ({"stop_at": ["\r\n\r\n", "\n\n"]}, "a\n\nb", "a", Marker(1, 1, 3)),
    ({"stop_at": ["pare", "aguarde"], "match": "word", "ignore_case": True},
     "repare! AGUARDE, agora", "repare! ", Marker(1, 8, 15)),
    ({"include_match": True}, "abc[FIM]resto", "abc[FIM]", Marker(0, 3, 8)),
    ({"stop_at": "fim", "match": "word", "ignore_case": True},
     "Enfim fim2 fim_extra final fim\u0301 fiM!", "Enfim fim2 fim_extra final fim\u0301 ", Marker(0, 32, 35)),
    ({"stop_at": "fim", "match": "word"}, " fim", " ", Marker(0, 1, 4)),
    ({"stop_at": "a b", "match": "word"}, "a bx a b", "a bx ", Marker(0, 5, 8)),
    ({"stop_at": ["END!", "END"]}, "END!", "", Marker(0, 0, 4)),
    ({"stop_at": ["END!", "END"]}, "END", "", Marker(1, 0, 3)),
    ({"stop_at": ["END!", "END"]}, "END?", "", Marker(1, 0, 3)),
    ({"stop_at": ["aba", "ba", "aba"]}, "aaba", "a", Marker(0, 1, 4)),
    ({"stop_at": "STRASSE", "ignore_case": True, "include_match": True},
     "Straße!", "Straße", Marker(0, 0, 6)),
    ({"stop_at": "s", "ignore_case": True}, "ßs", "ß", Marker(0, 1, 2)),
    ({"stop_at": "sa", "ignore_case": True}, "ßa", "ßa", None),
    ({"stop_at": "as", "ignore_case": True}, "aß", "aß", None),
    ({}, "abc[FI", "abc[FI", None),
])
def test_marker_at_every_cut(options, text, prefix, marker):
    for chunks in [[text], list(text), *([text[:i], text[i:]] for i in range(len(text) + 1))]:
        decoder = TextDecoder.create(**({"stop_at": "[FIM]"} | options))()
        emitted = []
        stream = (unit for chunk in chunks for unit in decoder.feed(chunk))
        for unit in chain(stream, decoder.finish()):
            if isinstance(unit, Marker):
                assert unit == marker
                emitted.append(unit.prefix)
                break
            emitted.append(unit)
        else:
            assert marker is None
        assert "".join(emitted) == prefix


def test_configuration_is_copied_and_validated():
    markers = [" "]
    factory = TextDecoder.create(stop_at=markers)
    markers[0] = "x"
    assert list(factory().feed(" a")) == [Marker(0, 0, 1), "a"]
    for invalid in (None, (), [], [""], "", [1]):
        with pytest.raises(ValueError):
            TextDecoder.create(stop_at=invalid)
