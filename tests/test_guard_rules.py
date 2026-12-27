import pytest

from llm_pit_stop.rules import Action, AllowedValues, Decision, RecordLimit, evaluate


def test_priority_and_first_tie():
    decisions = [
        Decision("PAUSE", "first"),
        Decision("CANCEL", "second"),
        Decision("CANCEL", "third"),
    ]
    calls = []

    def rule(decision):
        def check(record, index):
            calls.append((record, index))
            return decision
        return check

    assert evaluate(tuple(map(rule, decisions)), {}, 3) == decisions[1]
    assert calls == [({}, 3)] * 3
    assert evaluate((), {}, 1).action is Action.CONTINUE


def test_allowed_values_and_record_limit():
    values = {"OK"}
    rule = AllowedValues("status", values, on_failure="PAUSE")
    values.add("ERROR")
    assert rule({"status": "OK"}, 1).action is Action.CONTINUE
    assert rule({"status": "ERROR"}, 1) == Decision(
        "PAUSE", "VALUE_NOT_ALLOWED", "allowed_values", "status"
    )
    assert rule({}, 1).reason == "MISSING_FIELD"
    assert rule({"status": 1}, 1).reason == "INVALID_FIELD_TYPE"
    assert RecordLimit(2)({}, 3).reason == "RECORD_LIMIT"
    assert RecordLimit(0)({}, 1).action is Action.CANCEL
    with pytest.raises(ValueError):
        RecordLimit(-1)
