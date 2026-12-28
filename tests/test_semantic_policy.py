from math import inf, nan, nextafter

import pytest

from llm_pit_stop.decision import Assessment, AssessmentFailure, Checkpoint, DecisionPolicy


@pytest.mark.parametrize(("probability", "violation"), [
    (0, False), (nextafter(.95, 0), False), (.95, True), (nextafter(.95, 1), True), (1, True),
])
@pytest.mark.parametrize("mode", ["shadow", "enforce"])
@pytest.mark.parametrize("action", ["PAUSE", "CANCEL"])
def test_policy_uses_unrounded_probabilities(probability, violation, mode, action):
    result = DecisionPolicy(threshold=.95, action=action, mode=mode).decide(
        Assessment(probability, "jev-pinned")
    )
    assert result.recommended == (action if violation else "CONTINUE")
    assert result.applied == (action if violation and mode == "enforce" else "CONTINUE")
    assert result.reason == ("SEMANTIC_VIOLATION" if violation else "BELOW_THRESHOLD")


@pytest.mark.parametrize("reason", list(AssessmentFailure))
def test_failures_are_not_violations(reason):
    assert DecisionPolicy(action="CANCEL").decide(reason).applied == "CONTINUE"
    result = DecisionPolicy(action="CANCEL", mode="enforce").decide(reason)
    assert (result.recommended, result.applied, result.reason) == ("PAUSE", "PAUSE", reason)


@pytest.mark.parametrize("invalid", [True, False, "0.95", None, 0, -1, inf, nan, 1.01, 10**1000])
def test_threshold_is_finite_and_positive(invalid):
    with pytest.raises(ValueError, match="threshold"):
        DecisionPolicy(threshold=invalid)


@pytest.mark.parametrize("invalid", [True, "0.95", None, -.1, inf, nan, 1.01])
def test_assessment_rejects_invalid_values(invalid):
    with pytest.raises(ValueError, match="probability"):
        Assessment(invalid, "jev-pinned")


def test_options_and_private_repr():
    for settings in ({"action": "CONTINUE"}, {"mode": "unsafe"}):
        with pytest.raises(ValueError):
            DecisionPolicy(**settings)
    with pytest.raises(ValueError, match="model"):
        Assessment(.4, "")
    with pytest.raises(ValueError, match="tokens"):
        Assessment(.4, "test-model", True, 0)
    with pytest.raises(ValueError, match="tokens"):
        Assessment(.4, "test-model", 0, -1)
    assert repr(Checkpoint(1, "PASSAGE_SENTINEL", "REFERENCE_SENTINEL", "QUESTION_SENTINEL")) == (
        "Checkpoint(index=1)"
    )
