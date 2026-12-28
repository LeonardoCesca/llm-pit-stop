"""Run the deterministic, credential-free example with python -m llm_pit_stop.guard_demo."""

import json

from .guard import Guard
from .rules import AllowedValues


def _lines():
    for index in range(1, 51):
        status = {2: "ERROR", 3: "MAYBE"}.get(index, "OK")
        yield json.dumps({"index": index, "status": status}) + "\n"


class _Source:
    def __init__(self, chunks):
        self._chunks = iter(chunks)
        self.reads = 0

    def __iter__(self):
        return self

    def __next__(self):
        chunk = next(self._chunks)
        self.reads += 1
        return chunk


def main() -> None:
    unprotected = _Source(_lines())
    delivered = sum(1 for chunk in unprotected for _ in chunk.splitlines())
    guard = Guard.jsonl(rules=[AllowedValues("status", {"OK", "ERROR"})])
    grouped = _Source(["".join(_lines())])
    protected = _Source(_lines())
    session = guard.wrap(protected)
    accepted = list(session)
    grouped_session = guard.wrap(grouped)
    grouped_accepted = list(grouped_session)
    if (
        (unprotected.reads, delivered, protected.reads, grouped.reads) != (50, 50, 3, 1)
        or [record["index"] for record in accepted] != [1, 2]
        or grouped_accepted != accepted
        or any(
            report.reason != "VALUE_NOT_ALLOWED" or report.record_index != 3
            for report in (session.report, grouped_session.report)
        )
    ):
        raise RuntimeError("Unexpected delivery or upstream reads")
    print("Without a guard  50 blocks read, 50 records delivered, 0 blocks left unread.")
    print("With a guard      3 blocks read,  2 records delivered, 47 blocks left unread.")
    print("Grouped input    1 block read containing 50 records, 2 delivered, 0 blocks left unread.")
    print(json.dumps(session.report.to_dict(), ensure_ascii=False))


if __name__ == "__main__":
    main()
