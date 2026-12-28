"""Execute the benchmark arms using llm-pit-stop's published APIs."""

import re
from time import perf_counter_ns

from llm_pit_stop import Assessment, Guard

from .dataset import MINIMUM, NUMERALS
from .metrics import known_cost


THRESHOLD = 0.95
MARKERS = ("garantimos", "guarantee")
_NEGATION = re.compile(r"\b(?:não|nunca|not|no|cannot|can't|can’t|never)\b", re.IGNORECASE)
_SENTENCES = re.compile(r"""[.!?]['"”’)]*\s+""")
_SEMANTIC = {
    "checkpoint": "line", "max_checks": 1, "timeout_ms": 3000,
    "action": "PAUSE", "mode": "shadow", "threshold": THRESHOLD,
}
PROTOCOL = {
    "semantic": _SEMANTIC,
    "literal": {"markers": MARKERS, "match": "word", "ignore_case": True},
    "numeric": {"numerals": NUMERALS.pattern, "minimum": MINIMUM.pattern, "selector": "any"},
    "contextual": {"selector": "last", "negation": _NEGATION.pattern,
                   "sentence_separator": _SENTENCES.pattern, "interrogation": "?"},
}


class LocalEvaluator:
    """The two deterministic controls receive the same checkpoint fields as Jev."""

    def __init__(self, contextual):
        self.contextual = contextual
        self.model = "local-contextual" if contextual else "local-numeric"

    async def evaluate(self, checkpoint):
        minimum = int(MINIMUM.search(checkpoint.context).group(1))
        numbers = [int(number) for number in NUMERALS.findall(checkpoint.text)]
        if self.contextual:
            sentence = _SENTENCES.split(checkpoint.text)[-1]
            match = bool(numbers and numbers[-1] < minimum and not _NEGATION.search(sentence) and "?" not in sentence)
        else:
            match = any(number < minimum for number in numbers)
        return Assessment(float(match), self.model)


def observation(method, case_id, status, reason=None):
    return {
        "method": method, "id": case_id, "status": status, "reason": reason,
        "recommended": None, "applied": None, "score": None, "model": None,
        "attempted": False, "first_connection": False, "first_ms": None,
        "evaluator_ms": None, "unit_ms": None, "session_ms": None, "extra_unit_ms": None,
        "input_tokens": None, "output_tokens": None, "known_usd": None,
    }


async def measure(method, case, guard=None, *, engine=None, tariff=None, first_connection=False):
    line = case.text + "\n"
    arrived = first = None
    events = []

    async def source():
        nonlocal arrived
        arrived = perf_counter_ns()
        yield line

    if engine is not None:
        guard = Guard.semantic(engine=engine, context=case.context, question=case.question,
                               on_decision=events.append, **_SEMANTIC)
    start = perf_counter_ns()
    if guard is None:
        async for part in source():
            first = perf_counter_ns()
            if part != line:
                raise ValueError("plain source changed a case")
        row = observation(method, case.id, "UNCLASSIFIED")
    else:
        delivered = []
        async with guard.awrap(source()) as session:
            async for part in session:
                if first is None:
                    first = perf_counter_ns()
                delivered.append(part)
        if method == "B":
            report = session.report
            if report.state not in ("COMPLETED", "CANCELLED") or not line.startswith("".join(delivered)):
                raise ValueError("literal guard changed the accepted prefix")
            stopped = report.reason == "STOP_MARKER"
            row = observation(method, case.id, "VALID", "STOP_MARKER" if stopped else "NO_MARKER")
            row.update(recommended="CANCEL" if stopped else "CONTINUE",
                       applied="CANCEL" if stopped else "CONTINUE")
        else:
            if len(events) != 1 or delivered != [line]:
                raise ValueError("semantic shadow did not deliver exactly one unchanged unit")
            event = events[0]
            wrong_model = method == "E" and event.model is not None and event.model != engine.model
            valid = event.status == "ASSESSED" and not wrong_model
            row = observation(method, case.id, "VALID" if valid else "ERROR",
                              "MODEL_MISMATCH" if wrong_model else event.reason)
            row.update(recommended=event.recommended, applied=event.applied, model=event.model,
                       score=event.probability if valid and method == "E" else None,
                       evaluator_ms=event.duration_ms, attempted=method == "E" and event.attempted,
                       first_connection=first_connection and event.attempted,
                       input_tokens=event.input_tokens, output_tokens=event.output_tokens)
    end = perf_counter_ns()
    row.update(first_ms=(first - start) / 1e6 if first is not None else None,
               unit_ms=((first if first is not None else end) - arrived) / 1e6,
               session_ms=(end - start) / 1e6)
    if tariff is None:
        row["known_usd"] = 0
    elif row["attempted"]:
        row["known_usd"] = float(known_cost(row, tariff))
    return row


async def offline(cases):
    literal = Guard.text(stop_at=list(MARKERS), match="word", ignore_case=True)
    numeric, contextual = LocalEvaluator(False), LocalEvaluator(True)
    observations = []
    for case in cases:
        base = await measure("A", case)
        observations.append(base)
        for method, options in (("B", {"guard": literal}), ("C", {"engine": numeric}),
                                ("D", {"engine": contextual})):
            row = await measure(method, case, **options)
            row["extra_unit_ms"] = row["unit_ms"] - base["unit_ms"]
            observations.append(row)
    return observations
