# llm-pit-stop v0.1

Biblioteca Python para iniciar uma geração em streaming, interromper a captura e recuperar o prefixo textual recebido. Requer Python 3.11 a 3.14. O núcleo usa apenas a biblioteca padrão.

## Instalação e demonstração

A partir da raiz do repositório, instale o pacote e rode a demonstração local. Ela usa um stream simulado, pausa depois de um prefixo conhecido e mostra os estados local e do transporte.

```sh
python -m pip install .
python -m examples.demo
```

Use `AsyncIterableAdapter(factory)` quando a aplicação já fornece um iterável assíncrono de strings. A fábrica recebe o prompt e retorna um novo iterável para cada execução, diretamente ou por meio de uma corrotina. Um adapter próprio pode implementar `open(prompt)` e devolver `TextStream(chunks, close)`. O callback assíncrono `close` é opcional e o núcleo o chama uma vez depois que a leitura termina. Até devolver `TextStream`, o adapter é responsável por liberar os recursos que abriu.

Para usar LiteLLM, instale o extra, configure a credencial do provider no ambiente e informe um modelo com streaming textual. O exemplo pausa após observar texto no buffer. Em uma aplicação, o evento que chama `pause()` pode vir do consumidor.

```sh
python -m pip install ".[litellm]"
```

```python
import asyncio
import os

from llm_pit_stop import Breakpoint, LiteLLMAdapter


async def main():
    session = Breakpoint(LiteLLMAdapter(os.environ["LLM_PIT_STOP_LIVE_MODEL"]))
    try:
        await session.start("Liste os meses do ano.")
        async with asyncio.timeout(30):
            while session.status().worker_pending and not session.get_response():
                await asyncio.sleep(0.05)
        await session.pause()
        print(session.get_response())
        print(session.status())
    finally:
        await session.cancel()


asyncio.run(main())
```

O adapter lê `choices[].delta.content` da escolha de índice zero. O prefixo conserva espaços, repetições, quebras de linha e JSON incompleto. O adapter solicita streaming pela API de chat completions do SDK. [Documentação de streaming do LiteLLM](https://docs.litellm.ai/docs/completion/stream)

## API e limites

| Operação | Comportamento |
| --- | --- |
| `await start(prompt)` | Muda de `READY` para `RUNNING` e agenda a captura. Uma segunda chamada gera `RuntimeError`. |
| `await pause()` | Fixa o prefixo de uma sessão `RUNNING` e solicita a limpeza em segundo plano. Em `READY`, gera `RuntimeError`. |
| `get_response()` | Retorna uma string independente de atualizações futuras ao buffer. |
| `status()` | Retorna um snapshot de estado local, transporte, falha, bytes capturados e tarefas pendentes. |
| `await cancel()` | Muda `READY`, `RUNNING` ou `PAUSED` para `CANCELLED`, conserva o texto e aguarda até `cancel_timeout` pela limpeza existente. |

Use a sessão no mesmo event loop e crie outra instância para cada geração. A captura termina no primeiro evento terminal aceito no cliente. Uma sessão `PAUSED` pode passar para `CANCELLED`. Repetir a pausa ou o cancelamento preserva o texto.

O limite padrão de `max_response_bytes` é 1 MiB em UTF-8. Quando um fragmento ultrapassa a capacidade restante, a sessão rejeita o fragmento inteiro e muda para `FAILED` com `BUFFER_LIMIT`. O prefixo aceito permanece disponível. Falhas do adapter também preservam o prefixo e são representadas por códigos, sem mensagem bruta de exceção.

O transporte passa por `NOT_OPENED`, `OPENING`, `OPEN` e `CLOSE_REQUESTED`, conforme a execução. `CLOSED` indica que o callback local de fechamento retornou. `CLOSE_FAILED` indica falha desse callback. `UNKNOWN` indica que o fechamento local ficou indeterminado, por exemplo, quando o adapter falha antes de entregar o stream ou quando o stream não oferece fechamento. `worker_pending` e `close_pending` indicam trabalho que ainda está em andamento.

O prazo de `cancel()` é de um segundo por padrão e pressupõe que o event loop continue a executar. Um adapter que ignore cancelamento pode manter leitura ou limpeza pendente após o prazo. A pausa atua apenas na captura textual local. A interrupção da inferência remota, a economia de cobrança, o acesso ao raciocínio interno e a retomada da mesma geração ficam fora do contrato.

## Testes e build

```sh
python -m pip install ".[test]"
python -m coverage run -m pytest -rs
python -m coverage report --show-missing
python -m coverage report --include="*/session.py" --fail-under=100
python -m build
```

Na validação local em Windows com CPython 3.11, 3.12, 3.13 e 3.14, cada suíte teve 42 testes simulados aprovados e um teste real pulado. O núcleo teve 100% de cobertura de linhas e branches em cada versão. O teste de stress executa 128 sessões concorrentes com streams controlados por eventos.

Um teste adicional usou LiteLLM 1.113.5 com `openai/gpt-4o-mini` contra um endpoint HTTP/SSE simulado em loopback. Uma requisição local confirmou a recuperação do prefixo e o fechamento local.

### Integração real opt-in

Instale os extras com `python -m pip install ".[test,litellm]"`. Para usar o GPT-OSS 20B no plano gratuito da Groq, configure estas duas variáveis no arquivo `.env` na raiz do projeto e preencha a chave após o sinal de igual. As variáveis do ambiente têm prioridade sobre o arquivo. O modelo roda nos servidores da Groq e está sujeito à cota da conta. [Console de chaves da Groq](https://console.groq.com/keys) · [Limites do plano gratuito](https://console.groq.com/docs/rate-limits)

```dotenv
GROQ_API_KEY=
LLM_PIT_STOP_LIVE_MODEL=groq/openai/gpt-oss-20b
```

```powershell
$env:LLM_PIT_STOP_LIVE_CALL_BUDGET = '1'
python -m pytest -m live -rs -s
```

Para usar a API da OpenAI, configure `OPENAI_API_KEY` e use `LLM_PIT_STOP_LIVE_MODEL=openai/<modelo>`.

O teste usa Chat Completions via LiteLLM, solicita até 128 tokens de saída, pausa após o primeiro delta de texto recebido e verifica o prefixo e o fechamento local. A saída identifica provider, modelo, endpoint e versão do SDK quando a integração roda. A validação real permanece pendente até que haja uma credencial do provider selecionado.
