# Tutorial do llm-pit-stop

Em poucos minutos você vai instalar a biblioteca pelo PyPI, pausar um stream simulado e recuperar o texto recebido. Depois, pode repetir o teste com a Groq. Use Python 3.11 a 3.14. [Pacote no PyPI](https://pypi.org/project/llm-pit-stop/)

## 1. Instale e rode a demo

Em uma pasta vazia, crie um ambiente virtual.

```sh
python -m venv .venv
```

No Windows com PowerShell, instale e execute a demo com estes comandos.

```powershell
.\.venv\Scripts\python.exe -m pip install llm-pit-stop==0.1.0
.\.venv\Scripts\python.exe -m llm_pit_stop
```

No Linux ou macOS, use o executável na pasta `bin`.

```sh
./.venv/bin/python -m pip install llm-pit-stop==0.1.0
./.venv/bin/python -m llm_pit_stop
```

A demo roda sem chave de API. Procure pela saída abaixo.

```text
Análise
Primeira parte da resposta.
Na pausa: PAUSED / CLOSE_REQUESTED
Após a limpeza: CANCELLED / CLOSED
```

`PAUSED` indica que a captura foi congelada. `CLOSED` indica que o callback de fechamento local foi concluído. O texto recebido até a pausa continua disponível.

## 2. Use a biblioteca no seu código

Salve o código abaixo como `primeiro_teste.py`. Execute `python primeiro_teste.py` no ambiente virtual ou substitua `python` pelo caminho do executável usado acima.

```python
import asyncio

from llm_pit_stop import AsyncIterableAdapter, Breakpoint


async def main():
    primeiro_trecho = asyncio.Event()

    async def stream(prompt):
        yield f"Primeiro trecho sobre {prompt}."
        primeiro_trecho.set()
        await asyncio.Future()  # Simula a espera pelo próximo trecho.

    session = Breakpoint(AsyncIterableAdapter(stream))
    try:
        await session.start("Python")
        await asyncio.wait_for(primeiro_trecho.wait(), timeout=5)
        await session.pause()
        print(session.get_response())
        print(session.status().state)
    finally:
        await session.cancel()


if __name__ == "__main__":
    asyncio.run(main())
```

O resultado será `Primeiro trecho sobre Python.` seguido de `PAUSED`. Em uma aplicação real, o evento que chama `pause()` pode vir de um botão, de um comando no terminal ou de uma regra como o tamanho mínimo do trecho.

## 3. Experimente com a Groq

Instale o extra LiteLLM no mesmo ambiente. Use uma chave da Groq. O GPT-OSS 20B está disponível no plano gratuito dentro da cota da conta. [Criar chave](https://console.groq.com/keys) · [Limites da Groq](https://console.groq.com/docs/rate-limits)

```sh
python -m pip install "llm-pit-stop[litellm]==0.1.0"
```

Salve o exemplo como `teste_groq.py` e execute `python teste_groq.py`. A pergunta é digitada no terminal. A chave pode vir de `GROQ_API_KEY` ou ser digitada em um prompt oculto. O script faz uma chamada real.

```python
import asyncio
import os
from getpass import getpass

from llm_pit_stop import Breakpoint, LiteLLMAdapter


async def main():
    pergunta = input("Digite sua pergunta: ").strip()
    if not pergunta:
        raise SystemExit("Digite uma pergunta para iniciar o teste.")
    chave = (os.environ.get("GROQ_API_KEY") or getpass("Chave da Groq: ")).strip()
    if not chave:
        raise SystemExit("Informe uma chave da Groq para iniciar o teste.")

    adapter = LiteLLMAdapter(
        "groq/openai/gpt-oss-20b",
        api_base="https://api.groq.com/openai/v1",
        api_key=chave,
        max_completion_tokens=1024,
        reasoning_effort="low",
    )
    session = Breakpoint(adapter)
    try:
        await session.start(pergunta)
        async with asyncio.timeout(30):
            while session.status().worker_pending:
                if len(session.get_response()) >= 80:
                    await session.pause()
                    break
                await asyncio.sleep(0.02)
    except TimeoutError:
        await session.pause()
        print("Tempo de espera atingido.")
    finally:
        texto = session.get_response()
        print(f"Texto recebido ({len(texto)} caracteres): {texto}")
        print(f"Estado da captura: {session.status().state}")
        await session.cancel()
        print(f"Transporte após a limpeza: {session.status().transport}")


if __name__ == "__main__":
    asyncio.run(main())
```

Para testar, pergunte **“Explique em três frases por que o céu parece azul.”** O ponto de pausa é aproximado porque a captura aceita fragmentos inteiros. Uma resposta curta pode chegar a `COMPLETED` e aparecer inteira. A pausa controla a captura local. Para avaliar a economia de tokens, use as métricas do provider.

## O que enviar como feedback

Informe o sistema operacional, a versão do Python e o comando executado. Diga se conseguiu recuperar o texto e quais estados apareceram. Se houver erro, envie a mensagem sem chaves de API nem informações privadas.
