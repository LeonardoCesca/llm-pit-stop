# llm-pit-stop v0.1

Biblioteca Python para capturar e recuperar o prefixo textual de uma geração em streaming. A aplicação escolhe e configura o provider, e o llm-pit-stop controla o buffer, a pausa e a limpeza local. O núcleo usa apenas a biblioteca padrão e requer Python 3.11 a 3.14.

## Instalação e demonstração

A partir da raiz do repositório, instale o pacote e rode a demonstração local. Ela usa um stream simulado, pausa depois de um prefixo conhecido e mostra os estados local e do transporte.

```sh
python -m pip install .
python -m examples.demo
```

## Conectar um provider

| O que a aplicação fornece | API pública |
| --- | --- |
| Um iterável assíncrono de fragmentos de texto | `AsyncIterableAdapter(factory)` |
| Um iterável assíncrono de eventos do SDK | `EventStreamAdapter(factory, text_from_event=extract_text)` |
| Um cliente com abertura e fechamento próprios | Implemente `Adapter.open(prompt)` e retorne `TextStream(chunks, close)`. |

A fábrica recebe o prompt e cria um stream por execução, diretamente ou por meio de uma corrotina. Você configura o cliente, a credencial, o modelo e o endpoint na aplicação. Este exemplo extrai o campo `text_delta` dos eventos do cliente.

```python
from llm_pit_stop import Breakpoint, EventStreamAdapter


def new_session(client):
    adapter = EventStreamAdapter(
        factory=client.stream,
        text_from_event=lambda event: event.get("text_delta"),
    )
    return Breakpoint(adapter)
```

O extrator retorna um fragmento de texto visível ou `None` para ignorar o evento. Os adapters genéricos usam `aclose()` do stream ou do iterador quando disponível. Para um SDK com outra forma de fechamento, passe um callback assíncrono em `TextStream(chunks, close)`. O núcleo chama esse callback no máximo uma vez, após interromper a leitura. Até devolver `TextStream`, o adapter é responsável por liberar os recursos que abriu.

### LiteLLM opcional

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

Na validação local em Windows com CPython 3.11, 3.12, 3.13 e 3.14, cada suíte teve 44 testes simulados aprovados e um teste real pulado. A biblioteca teve 100% de cobertura de linhas e branches em cada versão. O teste de stress executa 128 sessões concorrentes com streams controlados por eventos.

Um teste adicional usou LiteLLM 1.113.5 com `openai/gpt-4o-mini` contra um endpoint HTTP/SSE simulado em loopback. Uma requisição local confirmou a recuperação do prefixo e o fechamento local.

### Integração real opt-in

Instale os extras com `python -m pip install ".[test,litellm]"`. Escolha em `LLM_PIT_STOP_LIVE_MODEL` um modelo com Chat Completions em streaming aceito pelo LiteLLM e configure a autenticação de acordo com o provider. Se o teste precisar verificar uma variável de credencial antes da chamada, informe o **nome** dessa variável em `LLM_PIT_STOP_LIVE_KEY_ENV`. Para os prefixos `groq/` e `openai/`, a verificação usa `GROQ_API_KEY` e `OPENAI_API_KEY` por padrão. As variáveis do ambiente têm prioridade sobre o arquivo `.env` da raiz.

A configuração abaixo é um exemplo de teste com GPT-OSS 20B via Groq. O modelo roda nos servidores da Groq e está sujeito à cota da conta. [Console de chaves da Groq](https://console.groq.com/keys) · [Limites do plano gratuito](https://console.groq.com/docs/rate-limits)

```dotenv
GROQ_API_KEY=
LLM_PIT_STOP_LIVE_MODEL=groq/openai/gpt-oss-20b
LLM_PIT_STOP_LIVE_KEY_ENV=GROQ_API_KEY
```

```powershell
$env:LLM_PIT_STOP_LIVE_CALL_BUDGET = '1'
python -m pytest -m live -rs -s
```

O teste solicita até 128 tokens de saída, pausa após o primeiro delta de texto recebido e verifica o prefixo e o fechamento local. A saída identifica provider, modelo, endpoint e versão do SDK quando a integração roda. Cada combinação de provider, modelo e SDK precisa de validação real própria.
