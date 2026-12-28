import pytest

from llm_pit_stop.__main__ import cli


def test_offline_demo_compares_delivery_and_literal_match(capsys, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "KEY_MUST_NOT_BE_READ")
    assert cli(["demo-semantic", "--auto"]) == 0
    output = capsys.readouterr().out
    assert "SIMULATED — no Jev API calls" in output
    assert "Literal 'tomorrow' matches units 2 and 3." in output
    assert "Shadow read 4 blocks and delivered units [1, 2, 3, 4]" in output
    assert "Enforce PAUSE read 3 blocks and delivered units [1, 2]" in output
    assert "After discard read 4 blocks and delivered units [1, 2, 4]" in output
    assert "Enforce CANCEL read 3 blocks and delivered units [1, 2]" in output
    assert "All 4 units arrived in 1 block." in output
    assert "Threshold 0.99 read 4 blocks and delivered units [1, 2, 3, 4]" in output
    assert "KEY_MUST_NOT_BE_READ" not in output


def test_live_requires_explicit_one_call_budget_key_and_model(capsys, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_MODEL", raising=False)
    assert cli(["demo-semantic", "--live", "--budget", "0"]) == 2
    assert cli(["demo-semantic", "--live", "--budget", "1", "--model", "jev-test"]) == 2
    captured = capsys.readouterr()
    assert captured.err.count("BLOCKED_LIVE") == 2


def test_invalid_cli_usage_does_not_echo_raw_values(capsys):
    with pytest.raises(SystemExit) as error:
        cli(["demo-semantic", "--api-key", "SECRET_SENTINEL"])
    assert error.value.code == 2
    assert "SECRET_SENTINEL" not in capsys.readouterr().err
