import asyncio
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from llm_pit_stop import Assessment


def _snippets():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    return re.findall(r"```python\n(.*?)\n```", readme.read_text(encoding="utf-8"), re.S)


def test_readme_examples_execute_verbatim(monkeypatch, capsys, tmp_path):
    from llm_pit_stop.providers import jev

    class MockJev:
        def __init__(self, *, api_key, model):
            assert api_key == "synthetic-readme-key"
            self.model = model

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def evaluate(self, checkpoint):
            return Assessment(.98 if checkpoint.index == 2 else .02, self.model, 5, 0)

    async def mocked_completion(**options):
        assert options["model"] == "synthetic/model"

        async def chunks():
            for part in ("A first paragraph.\n\n", "unread"):
                delta = SimpleNamespace(content=part)
                yield SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta)])

        return chunks()

    monkeypatch.setattr(jev, "JevEngine", MockJev)
    monkeypatch.setenv("TYPESAFE_API_KEY", "synthetic-readme-key")
    monkeypatch.setenv("TYPESAFE_MODEL", "synthetic-readme-model")
    monkeypatch.setenv("LLM_PIT_STOP_LIVE_MODEL", "synthetic/model")
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=mocked_completion))
    snippets = _snippets()
    assert len(snippets) == 8
    monkeypatch.chdir(tmp_path)
    for index, snippet in enumerate(snippets):
        globals_ = {"__name__": "__main__"}
        exec(compile(snippet, f"README.md example {index + 1}", "exec"), globals_)
        if "from llm_pit_stop import AgentRun" in snippet:
            assert globals_["result"] == {"category": "billing"}
            assert globals_["run"].status()[0]["state"] == "DONE"
        if "async def run(stream, emit):" in snippet:
            async def exercise():
                delivered = []

                async def stream():
                    yield "Accepted by policy.\n"
                    yield "The synthetic violation.\n"

                async def emit(line):
                    delivered.append(line)

                report = await globals_["run"](stream(), emit)
                assert delivered == ["Accepted by policy.\n", "The synthetic violation.\n"]
                assert report.suggested_violations == 1 and report.evaluator_input_tokens == 10

            asyncio.run(exercise())
    assert "A first paragraph." in capsys.readouterr().out
