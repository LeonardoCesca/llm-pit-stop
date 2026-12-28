# Tutorial do llm-pit-stop

Em poucos minutos você vai instalar a biblioteca pelo PyPI, pausar um stream simulado e recuperar o texto recebido. Depois, pode repetir o teste com a Groq ou a OpenAI. Use Python 3.11 a 3.14. [Pacote no PyPI](https://pypi.org/project/llm-pit-stop/)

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

### Experimente a interrupção automática na 0.2.0

Rode `python -m pip install llm-pit-stop==0.2.0` no mesmo ambiente virtual e execute `python -m llm_pit_stop.guard_demo`. Na fonte de teste, o Guard lê três blocos e entrega dois registros. O terceiro viola a regra `AllowedValues`, então 47 blocos deixam de ser solicitados.

Para escolher o ponto de parada no seu código, veja os exemplos de `Guard.text`, `Guard.jsonl` e `wrap_adapter`. [Regras locais no README da 0.3.0](https://github.com/LeonardoCesca/llm-pit-stop/tree/feat/semantic-jev-0.3.0#local-rules-and-markers)

Na versão candidata 0.3.0, `python -m llm_pit_stop demo-semantic --auto` compara a entrega em `shadow` e `enforce` usando probabilidades simuladas. A avaliação real com Jev usa o extra opcional e um orçamento separado. [Integração com Jev](https://github.com/LeonardoCesca/llm-pit-stop/tree/feat/semantic-jev-0.3.0#evaluate-with-jev)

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

## 3. Experimente com a Groq ou a OpenAI

Instale o extra LiteLLM no mesmo ambiente virtual.

```sh
python -m pip install "llm-pit-stop[litellm]==0.1.0"
```

Escolha um provider para o teste.

| Provider | Modelo | Variável para a chave |
| --- | --- | --- |
| Groq | `groq/openai/gpt-oss-20b` | `GROQ_API_KEY` |
| OpenAI | `openai/gpt-6-luna` | `OPENAI_API_KEY` |

O GPT-OSS 20B está disponível no plano gratuito da Groq, dentro da cota da conta. O exemplo da OpenAI usa a conta da API e está sujeito aos créditos e à cobrança dessa conta. [Limites da Groq](https://console.groq.com/docs/rate-limits) · [Modelo da OpenAI](https://developers.openai.com/api/docs/models/gpt-6-luna) · [Cobrança da OpenAI](https://help.openai.com/en/articles/9039756-managing-billing-for-chatgpt-and-the-api-platform)

Salve o exemplo como `teste_provider.py`. O script pede uma pergunta no terminal e usa a variável de ambiente do provider selecionado. Se ela estiver vazia, o script pede a chave em um prompt oculto. Cada execução faz uma chamada real. [Chaves da Groq](https://console.groq.com/keys) · [Chaves da OpenAI](https://platform.openai.com/api-keys)

```python
import argparse
import asyncio
import os
from getpass import getpass

from llm_pit_stop import Breakpoint, LiteLLMAdapter


PROVIDERS = {
    "groq": {
        "model": "groq/openai/gpt-oss-20b",
        "api_base": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "reasoning_effort": "low",
    },
    "openai": {
        "model": "openai/gpt-6-luna",
        "api_base": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "reasoning_effort": "none",
    },
}


async def main(provider):
    config = PROVIDERS[provider]
    pergunta = input("Digite sua pergunta: ").strip()
    if not pergunta:
        raise SystemExit("Digite uma pergunta para iniciar o teste.")
    key_env = config["key_env"]
    chave = (os.environ.get(key_env) or getpass(f"{key_env}: ")).strip()
    if not chave:
        raise SystemExit(f"Informe {key_env} para iniciar o teste.")

    adapter = LiteLLMAdapter(
        config["model"],
        api_base=config["api_base"],
        api_key=chave,
        max_completion_tokens=1024,
        reasoning_effort=config["reasoning_effort"],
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=PROVIDERS, required=True)
    args = parser.parse_args()
    asyncio.run(main(args.provider))
```

Execute apenas o comando do provider que você quer testar.

```sh
python teste_provider.py --provider groq
python teste_provider.py --provider openai
```

Para testar, pergunte **“Explique em três frases por que o céu parece azul.”** O ponto de pausa é aproximado porque a captura aceita fragmentos inteiros. Uma resposta curta pode chegar a `COMPLETED` e aparecer inteira. A pausa controla a captura local. Para avaliar a economia de tokens, use as métricas do provider.

## O que enviar como feedback

Informe o sistema operacional, a versão do Python e o comando executado. Diga se conseguiu recuperar o texto e quais estados apareceram. Se houver erro, envie a mensagem sem chaves de API nem informações privadas.
