"""Offline support-ticket workflow with persistent recovery."""
import argparse

from llm_pit_stop import AgentRun


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database")
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    run = AgentRun(args.database, run_id="ticket-42", workflow_version="1")

    def fetch(key):
        print("CALL: fetch ticket")
        return {"id": 42, "message": "My payment was declined"}

    def classify(key):
        print("CALL: classify ticket (simulated LLM)")
        if not args.recover:
            raise ConnectionError("simulated provider outage")
        return {"category": "payments", "priority": "normal"}

    def update(key):
        print("CALL: update ticket (simulated tool)")
        return {"updated": True}

    try:
        ticket = run.step("fetch", fetch, input=42, retry_safe=True)
        decision = run.step("classify", classify, input=ticket,
                            retry_safe=True, retry_failed=args.recover)
        result = run.tool("update", update, input={"ticket": ticket, "decision": decision})
        print("Result:", result)
    except ConnectionError as exc:
        print("Interrupted:", exc)
        print("Run again with --recover to retry classification.")
    finally:
        print("Journal:", [(s["step_id"], s["state"], s["attempt"]) for s in run.status()])


if __name__ == "__main__":
    main()
