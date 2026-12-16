# llm-pit-stop

Pause a captura de uma resposta de LLM em streaming e recupere o texto já recebido. A aplicação escolhe o provider. O llm-pit-stop gerencia o buffer e o fechamento local. Requer Python 3.11 a 3.14.

## 1. Instalar

Use este comando quando a versão estiver publicada no PyPI.

```sh
python -m pip install llm-pit-stop
```

Para testar antes da publicação, use uma destas opções.

- Se recebeu o arquivo wheel, rode `python -m pip install ./llm_pit_stop-0.1.0-py3-none-any.whl` na pasta em que ele foi baixado.
- Se clonou o repositório, rode `python -m pip install .` na pasta do `pyproject.toml`.

O nome para instalar é `llm-pit-stop`. No código Python, importe de `llm_pit_stop`.

## 2. Rodar a demo sem chave de API

```sh
python -m llm_pit_stop
```

A demo pausa após receber o primeiro trecho de um stream simulado. Você verá a saída abaixo.

```text
Análise
Primeira parte da resposta.
Na pausa: PAUSED / CLOSE_REQUESTED
Após a limpeza: CANCELLED / CLOSED
```

## 3. Usar a biblioteca no seu código

Salve o exemplo como `primeiro_teste.py` e execute `python primeiro_teste.py` no ambiente em que instalou o pacote.

```python
import asyncio

from llm_pit_stop import AsyncIterableAdapter, Breakpoint


async def main():
    primeiro_trecho = asyncio.Event()

    async def simular_stream(prompt):
        yield f"Primeiro trecho sobre {prompt}."
        primeiro_trecho.set()
        # Simula uma leitura que ainda aguarda a próxima parte.
        await asyncio.Future()

    session = Breakpoint(AsyncIterableAdapter(simular_stream))
    try:
        await session.start("Python")
        await asyncio.wait_for(primeiro_trecho.wait(), timeout=5)
        await session.pause()
        print(session.get_response())
        print(session.status().state)
    finally:
        await session.cancel()


asyncio.run(main())
```

O script imprime `Primeiro trecho sobre Python.` e `PAUSED`. Em uma aplicação, chame `pause()` quando a pessoa pedir para parar e use `get_response()` para exibir ou salvar o texto. O `finally` aguarda a limpeza mesmo quando a aplicação encontra um erro.

## 4. Conectar um provider real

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

### Exemplo com LiteLLM

Para usar o adaptador opcional LiteLLM, instale o extra correspondente à sua forma de instalação.

- Pelo PyPI, use `python -m pip install "llm-pit-stop[litellm]"` após a publicação.
- Com um wheel local, use `python -m pip install "./llm_pit_stop-0.1.0-py3-none-any.whl[litellm]"`.
- Na raiz do repositório, use `python -m pip install ".[litellm]"`.

#### OpenAI, Anthropic ou Groq

Escolha um provider e configure a chave dele no ambiente do terminal. Use o bloco do provider escolhido para selecionar o modelo. Os três blocos usam o mesmo arquivo Python mais abaixo. [Configuração de providers no LiteLLM](https://docs.litellm.ai/docs/providers)

**OpenAI** usa `OPENAI_API_KEY`. [OpenAI no LiteLLM](https://docs.litellm.ai/docs/providers/openai)

```powershell
$env:LLM_PIT_STOP_LIVE_MODEL = 'openai/gpt-6-luna'
```

**Anthropic** usa `ANTHROPIC_API_KEY`. [Anthropic no LiteLLM](https://docs.litellm.ai/docs/providers/anthropic)

```powershell
$env:LLM_PIT_STOP_LIVE_MODEL = 'anthropic/claude-haiku-5-5'
```

**Groq** usa `GROQ_API_KEY`. [Groq no LiteLLM](https://docs.litellm.ai/docs/providers/groq)

```powershell
$env:LLM_PIT_STOP_LIVE_MODEL = 'groq/openai/gpt-oss-20b'
```

Salve como `primeiro_stream.py` e rode `python primeiro_stream.py` no mesmo terminal. O script faz uma chamada real.

```python
import asyncio
import os

from llm_pit_stop import Breakpoint, LiteLLMAdapter


async def main():
    model = os.environ["LLM_PIT_STOP_LIVE_MODEL"]
    session = Breakpoint(LiteLLMAdapter(model, max_completion_tokens=1024))
    try:
        await session.start("Explique em duas frases por que o céu é azul.")
        async with asyncio.timeout(30):
            while session.status().worker_pending and not session.get_response():
                await asyncio.sleep(0.05)
        await session.pause()
        texto = session.get_response()
        print(texto if texto else session.status())
    finally:
        await session.cancel()


asyncio.run(main())
```

#### OpenCode Console

Configure `OPENCODE_API_KEY` com sua chave do OpenCode Console. No arquivo `primeiro_stream.py`, substitua as linhas que leem `model` e criam `session` pelo bloco abaixo, com a mesma indentação dentro de `main()`. Em seguida, rode `python primeiro_stream.py`. O prefixo `openai/` seleciona o formato Chat Completions no LiteLLM, e `api_base` envia a chamada ao OpenCode Console. [API de inferência do OpenCode](https://opencode.ai/docs/console/api/inference/)

```python
    session = Breakpoint(
        LiteLLMAdapter(
            "openai/glm-5.3",
            api_base="https://opencode.ai/inference/openai/v1",
            api_key=os.environ["OPENCODE_API_KEY"],
            max_completion_tokens=1024,
        )
    )
```

O adapter lê `choices[].delta.content` da escolha de índice zero. O prefixo conserva espaços, repetições, quebras de linha e JSON incompleto. O adapter solicita streaming pela API de chat completions do SDK. [Documentação de streaming do LiteLLM](https://docs.litellm.ai/docs/completion/stream)

Na árvore do repositório ou no pacote-fonte, `python teste_manual.py` oferece uma demonstração interativa. Você digita a pergunta e avança com Enter. O modo `python teste_manual.py --live` carrega a configuração do `.env` junto ao script e autoriza uma chamada real.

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

### Comparar consumo na Groq

O teste manual mede os tokens de texto preservado quando o tokenizer está disponível e registra separadamente o consumo informado pela Groq. Ele usa o SDK da Groq para ler os dados enviados pelo provider no stream. Cada execução com `--live` faz uma chamada.

```powershell
python -m pip install ".[groq]"
$pergunta = 'Explique em duas etapas quanto é 6 vezes 7.'
python teste_manual.py --live --prompt $pergunta --report completa.json
python teste_manual.py --live --prompt $pergunta --report interrompida.json
python teste_manual.py --compare completa.json interrompida.json
```

Na primeira execução, pressione Enter até ela terminar. Na segunda, pressione `q` na etapa em que deseja parar. Use o mesmo modelo, limite e esforço de raciocínio. Os relatórios contêm métricas e o identificador da requisição quando disponível. A pergunta é representada por um hash.

Se a interrupção acontecer antes do quadro final de uso da Groq, a comparação deixa a economia como desconhecida. Se você obtiver a contagem de saída nos logs da mesma requisição, passe o valor à comparação com `--reported-completion-tokens N`. A diferença entre duas execuções é uma observação, pois o modelo pode gerar respostas diferentes. [Métricas e logs do projeto na Groq](https://console.groq.com/docs/projects)
