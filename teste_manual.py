"""Run with python teste_manual.py, or pass --live to make one real request."""

import argparse
import asyncio
import os
from importlib.util import find_spec
from pathlib import Path

from llm_pit_stop import (
    Adapter,
    Breakpoint,
    EventStreamAdapter,
    LiteLLMAdapter,
    SessionState,
    TextStream,
    TransportState,
)


class FirstText:
    """Keep the stream open after the first visible fragment so it can be paused."""

    def __init__(self, adapter: Adapter) -> None:
        self._adapter = adapter

    async def open(self, prompt: str) -> TextStream:
        stream = await self._adapter.open(prompt)

        async def chunks():
            async for fragment in stream.chunks:
                if fragment:
                    yield fragment
                    await asyncio.Future()

        return TextStream(chunks(), stream.close)


def local_adapter() -> Adapter:
    async def events(prompt: str):
        yield {"kind": "start"}
        yield {"text": f"Resposta simulada para {prompt}\n"}
        yield {"text": "Este segundo trecho fica fora da captura."}

    return EventStreamAdapter(events, text_from_event=lambda event: event.get("text"))


def live_adapter() -> tuple[Adapter, str]:
    if find_spec("litellm") is None or find_spec("dotenv") is None:
        raise RuntimeError('Instale os extras com python -m pip install ".[test,litellm]".')

    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"), override=False)
    model = os.environ.get("LLM_PIT_STOP_LIVE_MODEL")
    if not model:
        raise RuntimeError("Preencha LLM_PIT_STOP_LIVE_MODEL no .env.")

    key_env = os.environ.get("LLM_PIT_STOP_LIVE_KEY_ENV")
    if key_env and not os.environ.get(key_env):
        raise RuntimeError(f"Preencha {key_env} no .env ou no ambiente.")
    return LiteLLMAdapter(model, max_completion_tokens=128), model


async def check_partial_response(adapter: Adapter, prompt: str) -> None:
    session = Breakpoint(FirstText(adapter), cancel_timeout=5)
    try:
        await session.start(prompt)
        async with asyncio.timeout(30):
            while session.status().worker_pending and not session.get_response():
                await asyncio.sleep(0.02)

        prefix = session.get_response()
        if not prefix:
            status = session.status()
            raise RuntimeError(f"Nenhum texto recebido. Estado: {status.state}, falha: {status.failure}.")

        await session.pause()
        if session.status().state is not SessionState.PAUSED:
            raise RuntimeError(f"Esperava PAUSED, recebi {session.status().state}.")
        print(f"Resposta parcial: {prefix!r}")
        print(f"Na pausa: {session.status().state} / {session.status().transport}")
    finally:
        await session.cancel()
        print(f"Após a limpeza: {session.status().state} / {session.status().transport}")

    if session.get_response() != prefix:
        raise RuntimeError("O prefixo mudou após a pausa.")
    if session.status().transport is not TransportState.CLOSED:
        raise RuntimeError("O fechamento local do transporte ficou sem confirmação.")
    print("PASS: prefixo preservado e transporte encerrado localmente.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Teste manual de recuperação de texto parcial.")
    parser.add_argument("--live", action="store_true", help="Autoriza uma chamada ao modelo do .env.")
    parser.add_argument("--prompt", default="Responda apenas com a palavra PRONTO.")
    args = parser.parse_args()

    try:
        if args.live:
            adapter, model = live_adapter()
            print(f"Modo real: {model}, 1 chamada, até 128 tokens de saída.")
        else:
            adapter = local_adapter()
            print("Modo local com eventos simulados.")
        asyncio.run(check_partial_response(adapter, args.prompt))
    except TimeoutError:
        parser.exit(1, "FAIL: nenhum texto recebido no prazo de 30 segundos.\n")
    except RuntimeError as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
