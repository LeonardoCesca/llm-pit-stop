import pytest

from examples.token_reports import compare_reports, save_report


def reports(tmp_path, interrupted_tokens=None, *, matching_config=True):
    full = tmp_path / "complete.json"
    partial = tmp_path / "interrupted.json"
    config = {"model": "groq/example", "prompt_sha256": "same-prompt"}
    save_report(full, {"config": config, "result": "complete", "completion_tokens": 100})
    if not matching_config:
        config = {**config, "prompt_sha256": "different-prompt"}
    save_report(
        partial,
        {"config": config, "result": "interrupted", "completion_tokens": interrupted_tokens},
    )
    return full, partial


def test_comparison_leaves_savings_unknown_without_interrupted_usage(tmp_path, capsys):
    full, partial = reports(tmp_path)
    compare_reports(full, partial, None)
    assert "--reported-completion-tokens" in capsys.readouterr().out


@pytest.mark.parametrize(("interrupted_tokens", "logged_tokens"), [(61, None), (None, 61)])
def test_comparison_uses_provider_completion_tokens(tmp_path, capsys, interrupted_tokens, logged_tokens):
    full, partial = reports(tmp_path, interrupted_tokens)
    compare_reports(full, partial, logged_tokens)
    output = capsys.readouterr().out
    assert "=100" in output and "=61" in output
    assert "+39 tokens" in output


def test_comparison_rejects_a_different_prompt(tmp_path):
    full, partial = reports(tmp_path, matching_config=False)
    with pytest.raises(ValueError, match="mesma pergunta|same question"):
        compare_reports(full, partial, None)
