"""Deterministic decisions for validated records."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class Action(StrEnum):
    CONTINUE = "CONTINUE"
    PAUSE = "PAUSE"
    CANCEL = "CANCEL"


@dataclass(frozen=True, slots=True)
class Decision:
    """A local action with optional audit identifiers."""

    action: Action | str
    reason: str | None = None
    rule: str | None = None
    field: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", Action(self.action))
        for identifier in (self.reason, self.rule, self.field):
            if identifier is not None and not isinstance(identifier, str):
                raise TypeError("decision identifiers must be strings")


_CONTINUE = Decision(Action.CONTINUE)
_PRIORITY = {Action.CONTINUE: 0, Action.PAUSE: 1, Action.CANCEL: 2}


class Rule(Protocol):
    def __call__(self, record: dict, index: int, /) -> Decision:
        """Inspect a record without mutating it. Indices start at 1."""
        ...


@dataclass(frozen=True, slots=True, init=False)
class AllowedValues:
    """Require a string field drawn from a caller-supplied set of strings."""

    field: str
    values: frozenset[str]
    on_failure: Action

    def __init__(self, field: str, values: Iterable[str], on_failure: Action | str = "CANCEL"):
        if not isinstance(field, str):
            raise TypeError("field must be a string")
        if isinstance(values, str):
            raise TypeError("values must be a collection of strings")
        allowed = frozenset(values)
        if any(not isinstance(value, str) for value in allowed):
            raise TypeError("values must contain only strings")
        object.__setattr__(self, "field", field)
        object.__setattr__(self, "values", allowed)
        object.__setattr__(self, "on_failure", Action(on_failure))

    def __call__(self, record: dict, index: int) -> Decision:
        if self.field not in record:
            reason = "MISSING_FIELD"
        elif not isinstance(record[self.field], str):
            reason = "INVALID_FIELD_TYPE"
        elif record[self.field] not in self.values:
            reason = "VALUE_NOT_ALLOWED"
        else:
            return _CONTINUE
        return Decision(self.on_failure, reason, "allowed_values", self.field)


@dataclass(frozen=True, slots=True)
class RecordLimit:
    maximum: int
    on_failure: Action | str = Action.CANCEL

    def __post_init__(self) -> None:
        if type(self.maximum) is not int or self.maximum < 0:
            raise ValueError("maximum must be a nonnegative integer")
        object.__setattr__(self, "on_failure", Action(self.on_failure))

    def __call__(self, record: dict, index: int) -> Decision:
        if index <= self.maximum:
            return _CONTINUE
        return Decision(self.on_failure, "RECORD_LIMIT", "record_limit")


def evaluate(rules: tuple[Rule, ...], record: dict, index: int) -> Decision:
    winner = None
    for rule in rules:
        decision = rule(record, index)
        if not isinstance(decision, Decision):
            raise TypeError("rules must return Decision")
        if winner is None or _PRIORITY[decision.action] > _PRIORITY[winner.action]:
            winner = decision
    return winner if winner is not None else _CONTINUE
