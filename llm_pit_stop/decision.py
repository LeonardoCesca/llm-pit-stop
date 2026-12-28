"""Provider-neutral contracts and the local semantic decision policy."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from .rules import Action


def _model_id(model: str) -> str:
    if (
        not isinstance(model, str) or not model or len(model) > 256
        or not model.isprintable() or any(char.isspace() for char in model)
    ):
        raise ValueError("an explicit model identifier is required")
    return model


def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class Checkpoint:
    index: int
    text: str = field(repr=False)
    context: str = field(repr=False)
    question: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Assessment:
    probability: float
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self) -> None:
        if type(self.probability) not in (float, int) or not 0 <= self.probability <= 1:
            raise ValueError("probability must be a finite number from 0 to 1")
        _model_id(self.model)
        for count in (self.input_tokens, self.output_tokens):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("tokens must be nonnegative integers")


class DecisionEngine(Protocol):
    async def evaluate(self, checkpoint: Checkpoint, /) -> Assessment: ...


class AssessmentFailure(StrEnum):
    TIMEOUT = "TIMEOUT"
    AUTH_ERROR = "AUTH_ERROR"
    RATE_LIMIT = "RATE_LIMIT"
    REQUEST_ERROR = "REQUEST_ERROR"
    PROVIDER_ERROR = "PROVIDER_ERROR"
    INVALID_RESPONSE = "INVALID_RESPONSE"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    ENGINE_ERROR = "ENGINE_ERROR"
    REDACTION_ERROR = "REDACTION_ERROR"


class EngineError(Exception):
    """An evaluator error identified only by a stable, content-free code."""

    def __init__(self, reason: AssessmentFailure):
        self.reason = AssessmentFailure(reason)
        super().__init__(self.reason.value)


class SemanticMode(StrEnum):
    SHADOW = "shadow"
    ENFORCE = "enforce"


@dataclass(frozen=True, slots=True)
class PolicyResult:
    recommended: Action
    applied: Action
    reason: str


@dataclass(frozen=True, slots=True)
class DecisionPolicy:
    threshold: float = 0.95
    action: Action | str = Action.PAUSE
    mode: SemanticMode | str = SemanticMode.SHADOW

    def __post_init__(self) -> None:
        if type(self.threshold) not in (float, int) or not 0 < self.threshold <= 1:
            raise ValueError("threshold must be a finite number greater than 0 and at most 1")
        if self.action not in (Action.PAUSE, Action.CANCEL):
            raise ValueError("action must be PAUSE or CANCEL")
        if self.mode not in (SemanticMode.SHADOW, SemanticMode.ENFORCE):
            raise ValueError("mode must be shadow or enforce")
        object.__setattr__(self, "action", Action(self.action))
        object.__setattr__(self, "mode", SemanticMode(self.mode))

    def decide(self, result: Assessment | AssessmentFailure) -> PolicyResult:
        if isinstance(result, AssessmentFailure):
            recommendation, reason = Action.PAUSE, result.value
        elif result.probability >= self.threshold:
            recommendation, reason = self.action, "SEMANTIC_VIOLATION"
        else:
            recommendation, reason = Action.CONTINUE, "BELOW_THRESHOLD"
        applied = recommendation if self.mode is SemanticMode.ENFORCE else Action.CONTINUE
        return PolicyResult(recommendation, applied, reason)
