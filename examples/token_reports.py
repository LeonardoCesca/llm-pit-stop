"""Local report and comparison helpers for the manual benchmark."""

import json
from pathlib import Path


def visible_tokens(model: str, text: str) -> int | None:
    try:
        import tiktoken

        name = model.split("/", 1)[-1].removeprefix("openai/")
        return len(tiktoken.encoding_for_model(name).encode_ordinary(text))
    except (ImportError, KeyError, OSError, ValueError):
        return None


def save_report(path: Path, report: dict) -> None:
    with path.open("x", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
        target.write("\n")


def compare_reports(
    baseline_path: Path, interrupted_path: Path, reported_completion_tokens: int | None
) -> None:
    baseline, interrupted = (
        json.loads(path.read_text(encoding="utf-8")) for path in (baseline_path, interrupted_path)
    )
    if not isinstance(baseline, dict) or not isinstance(interrupted, dict):
        raise ValueError("Use os arquivos JSON gerados por --report.")
    if baseline.get("result") != "complete" or interrupted.get("result") != "interrupted":
        raise ValueError("Informe primeiro uma execução completa e depois uma interrompida com q.")
    if not isinstance(baseline.get("config"), dict) or baseline["config"] != interrupted.get("config"):
        raise ValueError("Compare execuções com a mesma pergunta, modelo e configuração.")
    if baseline.get("finish_reason") == "length":
        raise ValueError("A execução de referência atingiu o limite de tokens. Gere uma referência completa.")

    baseline_visible = baseline.get("visible_tokens")
    interrupted_visible = interrupted.get("visible_tokens")
    if type(baseline_visible) is int and type(interrupted_visible) is int:
        print(f"Texto visível preservado: completa={baseline_visible}, interrompida={interrupted_visible} tokens.")

    baseline_usage = baseline.get("completion_tokens")
    interrupted_usage = interrupted.get("completion_tokens")
    if reported_completion_tokens is not None:
        if interrupted_usage is not None and interrupted_usage != reported_completion_tokens:
            raise ValueError("A contagem fornecida difere da registrada para a execução interrompida.")
        interrupted_usage = reported_completion_tokens
    if type(baseline_usage) is not int or type(interrupted_usage) is not int:
        print("Economia desconhecida. Falta o consumo de saída informado pelo provider.")
        print("Se o log da chamada interrompida estiver disponível, use --reported-completion-tokens.")
        return
    if baseline_usage < 0 or interrupted_usage < 0:
        raise ValueError("As contagens de tokens devem ser maiores ou iguais a zero.")
    delta = baseline_usage - interrupted_usage
    print(f"Tokens de saída informados: completa={baseline_usage}, interrompida={interrupted_usage}.")
    print(f"Diferença observada (completa menos interrompida): {delta:+d} tokens.")
    print("Chamadas separadas podem gerar respostas diferentes.")
