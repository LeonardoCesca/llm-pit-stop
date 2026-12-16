"""Review the visible response one line at a time from an interactive prompt."""

import argparse
import asyncio
import hashlib
import os
from collections.abc import Callable
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

from examples.groq_usage import GroqMeasurementAdapter, GroqUsage
from examples.token_reports import compare_reports, save_report, visible_tokens
from llm_pit_stop import (
    Adapter,
    Breakpoint,
    EventStreamAdapter,
    LiteLLMAdapter,
    SessionState,
    TextStream,
    TransportState,
)


DEFAULT_MAX_TOKENS = 1024
GROQ_GPT_OSS_MODELS = {"groq/openai/gpt-oss-20b", "groq/openai/gpt-oss-120b"}


class StepStream:
    """Hold the next local read until the user advances past a completed line."""

    def __init__(self, adapter: Adapter) -> None:
        self._adapter = adapter
        self.ready = asyncio.Event()
        self.advance = asyncio.Event()

    async def open(self, prompt: str) -> TextStream:
        stream = await self._adapter.open(prompt)

        async def chunks():
            async for fragment in stream.chunks:
                for part in fragment.splitlines(keepends=True):
                    yield part
                    if part.endswith("\n"):
                        self.ready.set()
                        await self.advance.wait()
                        self.advance.clear()

        return TextStream(chunks(), stream.close)


def local_adapter() -> Adapter:
    async def events(prompt: str):
        yield {"kind": "start"}
        yield {"text": f"Etapa 1: recebi a pergunta \"{prompt}\".\n"}
        yield {"text": "Etapa 2: "}
        yield {"text": "montei uma resposta de demonstração.\nResposta: teste local concluído."}

    return EventStreamAdapter(events, text_from_event=lambda event: event.get("text"))


def live_adapter(
    max_tokens: int,
    reasoning_effort: str | None,
    on_finish_reason: Callable[[str], None],
    usage: GroqUsage,
    require_groq_usage: bool,
) -> tuple[Adapter, str, str | None]:
    if find_spec("dotenv") is None:
        raise RuntimeError('Instale os extras ".[groq]" para Groq ou ".[test,litellm]" para outros providers.')

    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"), override=False)
    model = os.environ.get("LLM_PIT_STOP_LIVE_MODEL")
    if not model:
        raise RuntimeError("Preencha LLM_PIT_STOP_LIVE_MODEL no .env.")

    key_env = os.environ.get("LLM_PIT_STOP_LIVE_KEY_ENV")
    if key_env and not os.environ.get(key_env):
        raise RuntimeError(f"Preencha {key_env} no .env ou no ambiente.")
    if reasoning_effort is None and model in GROQ_GPT_OSS_MODELS:
        reasoning_effort = "low"
    if model.startswith("groq/") and find_spec("groq") is not None:
        key_env = key_env or "GROQ_API_KEY"
        api_key = os.environ.get(key_env)
        if not api_key:
            raise RuntimeError(f"Preencha {key_env} no .env ou no ambiente.")
        return (
            GroqMeasurementAdapter(
                model,
                api_key=api_key,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                usage=usage,
                on_finish_reason=on_finish_reason,
            ),
            model,
            reasoning_effort,
        )
    if require_groq_usage:
        raise RuntimeError('Para salvar medições, escolha um modelo groq/ e instale ".[groq]".')
    if find_spec("litellm") is None:
        raise RuntimeError('Para os demais providers, instale python -m pip install ".[test,litellm]".')
    return (
        LiteLLMAdapter(
            model,
            max_completion_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            on_finish_reason=on_finish_reason,
        ),
        model,
        reasoning_effort,
    )


async def review_response(adapter: Adapter, prompt: str, finish_reasons: list[str]) -> tuple[str, str]:
    steps = StepStream(adapter)
    session = Breakpoint(steps, cancel_timeout=5)
    shown = ""
    try:
        await session.start(prompt)
        while True:
            async with asyncio.timeout(30):
                while not steps.ready.is_set() and session.status().worker_pending:
                    await asyncio.sleep(0.02)

            snapshot = session.get_response()
            delta = snapshot[len(shown):]
            if delta:
                print(delta, end="" if delta.endswith("\n") else "\n", flush=True)
            shown = snapshot

            if not steps.ready.is_set():
                status = session.status()
                if status.state is SessionState.FAILED:
                    raise RuntimeError(f"A captura falhou: {status.failure}.")
                if not shown.strip():
                    if "length" in finish_reasons:
                        raise RuntimeError(
                            "O limite de tokens foi atingido antes de sair texto visível. "
                            "Aumente --max-tokens e tente novamente."
                        )
                    raise RuntimeError(
                        "O provider encerrou o stream sem texto visível. "
                        "Tente uma pergunta curta ou um modelo com streaming textual."
                    )
                break

            steps.ready.clear()
            if delta.strip():
                try:
                    choice = await asyncio.to_thread(input, "Enter para continuar, q para encerrar: ")
                except EOFError:
                    choice = "q"
                if choice.strip().lower() == "q":
                    await session.pause()
                    print(f"Na pausa final: {session.status().state} / {session.status().transport}")
                    break
            steps.advance.set()
    finally:
        await session.cancel()
        print(f"Após a limpeza: {session.status().state} / {session.status().transport}")

    if session.get_response() != shown:
        raise RuntimeError("O texto capturado mudou após o encerramento.")
    if session.status().transport is not TransportState.CLOSED:
        raise RuntimeError("O fechamento local do transporte ficou sem confirmação.")
    if "length" in finish_reasons:
        print("O limite de tokens foi atingido. A resposta acima pode estar incompleta.")
    print("PASS: texto preservado e transporte encerrado localmente.")
    result = "interrupted" if session.status().state is SessionState.CANCELLED else "complete"
    return shown, result


def main() -> None:
    parser = argparse.ArgumentParser(description="Digite uma pergunta e avance pela resposta com Enter.")
    parser.add_argument("--live", action="store_true", help="Autoriza uma chamada ao modelo do .env.")
    parser.add_argument("--prompt", help="Fornece a pergunta sem digitar no terminal.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Limite de tokens no modo real. Padrão: %(default)s.",
    )
    parser.add_argument("--reasoning-effort", help="Esforço de raciocínio, se o modelo oferecer essa opção.")
    parser.add_argument("--report", type=Path, help="Salva as métricas da chamada Groq em um novo JSON.")
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("COMPLETA", "INTERROMPIDA"),
        help="Compara dois relatórios locais sem chamar o provider.",
    )
    parser.add_argument(
        "--reported-completion-tokens",
        type=int,
        help="Com --compare, preenche o consumo de saída do teste interrompido com o valor do log da Groq.",
    )
    args = parser.parse_args()
    if args.reported_completion_tokens is not None and (
        args.compare is None or args.reported_completion_tokens < 0
    ):
        parser.error("--reported-completion-tokens requer --compare e um valor não negativo.")
    if args.compare:
        if args.live or args.report or args.prompt is not None:
            parser.error("--compare usa apenas relatórios existentes.")
        try:
            compare_reports(*args.compare, args.reported_completion_tokens)
        except (OSError, ValueError) as error:
            parser.exit(1, f"FAIL: {error}\n")
        return
    if args.report:
        if not args.live:
            parser.error("--report requer --live.")
        if args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir():
            parser.error("--report precisa apontar para um arquivo novo em uma pasta existente.")
    if args.max_tokens <= 0:
        parser.error("--max-tokens deve ser maior que zero.")

    try:
        prompt = args.prompt if args.prompt is not None else input("Digite sua pergunta: ")
    except EOFError:
        parser.error("Digite uma pergunta ou informe --prompt.")
    if not prompt.strip():
        parser.error("A pergunta deve conter texto.")

    finish_reasons: list[str] = []
    usage = GroqUsage()
    try:
        if args.live:
            adapter, model, effort = live_adapter(
                args.max_tokens, args.reasoning_effort, finish_reasons.append, usage, bool(args.report)
            )
            print(f"Modo real: {model}, 1 chamada, limite de {args.max_tokens} tokens na geração.")
            prompt = (
                "Responda à pergunta abaixo com uma explicação pública e breve. "
                "Se a pergunta exige dados atuais que você não tem, diga isso sem inventar dados. "
                "Escreva uma ou duas justificativas, cada uma em uma linha que começa "
                "com 'Etapa 1:' ou 'Etapa 2:'. Termine com outra linha que começa "
                f"com 'Resposta:'.\n\nPergunta: {prompt}"
            )
        else:
            adapter = local_adapter()
            print("Modo local com eventos simulados.")
        text, result = asyncio.run(review_response(adapter, prompt, finish_reasons))
        if args.live:
            tokens = visible_tokens(model, text)
            byte_count = len(text.encode("utf-8"))
            if tokens is None:
                print(f"Texto preservado: {byte_count} bytes. Tokenizador indisponível.")
            else:
                print(f"Texto preservado: {tokens} tokens visíveis, {byte_count} bytes.")
            if usage.completion_tokens is None:
                print("Consumo de saída indisponível. Nenhuma economia pode ser calculada com esta chamada.")
            else:
                print(
                    f"Uso informado pela Groq: entrada={usage.prompt_tokens}, "
                    f"saída={usage.completion_tokens}, total={usage.total_tokens}."
                )
            if usage.request_id:
                print(f"ID da requisição Groq: {usage.request_id}")
            if args.report:
                save_report(
                    args.report,
                    {
                        "config": {
                            "model": model,
                            "max_tokens": args.max_tokens,
                            "reasoning_effort": effort,
                            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                        },
                        "result": result,
                        "finish_reason": finish_reasons[-1] if finish_reasons else None,
                        "visible_tokens": tokens,
                        "visible_bytes": byte_count,
                        **asdict(usage),
                    },
                )
                print(f"Relatório salvo em {args.report}.")
    except TimeoutError:
        parser.exit(1, "FAIL: a espera pela próxima etapa excedeu 30 segundos.\n")
    except RuntimeError as error:
        parser.exit(1, f"FAIL: {error}\n")
    except OSError as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
