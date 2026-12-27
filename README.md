# llm-pit-stop

Interrompa um stream no primeiro marcador ou registro que viole uma regra local. O llm-pit-stop entrega o conteúdo aprovado, informa o motivo da parada e fecha o transporte local quando possível. A aplicação escolhe o provedor. Requer Python 3.11 a 3.14.

## 1. Instalar

Use este comando quando a versão estiver publicada no PyPI.

```sh
python -m pip install llm-pit-stop
```

Para testar antes da publicação, use uma destas opções.

- Se recebeu o arquivo wheel, rode `python -m pip install ./llm_pit_stop-0.2.0-py3-none-any.whl` na pasta em que ele foi baixado.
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

## 3. Interromper automaticamente o stream

Os exemplos com `Guard` exigem a versão 0.2.0 ou posterior e funcionam offline. Use `Guard.text` para preservar o texto até um marcador.

```python
from llm_pit_stop import Guard

source = iter(["Enfim, pronto. ", "fi", "M! ignorar", "não ler"])
guard = Guard.text(stop_at="fim", match="word", ignore_case=True)
session = guard.wrap(source)
assert "".join(session) == "Enfim, pronto. "
assert session.report.reason == "STOP_MARKER"
assert next(source) == "não ler"
```

| Intenção | Configuração |
| --- | --- |
| Parar antes de um marcador | `Guard.text(stop_at="[FIM]")` |
| Parar antes de uma frase | `Guard.text(stop_at="Quer saber mais?")` |
| Entregar a primeira linha | `Guard.text(stop_at=["\r\n", "\n"])` |
| Entregar o primeiro parágrafo | `Guard.text(stop_at=["\r\n\r\n", "\n\n"])` |
| Pausar em qualquer uma de duas palavras | `Guard.text(stop_at=["pare", "aguarde"], match="word", ignore_case=True, action="PAUSE")` |
| Incluir o marcador na saída | `Guard.text(stop_at="[FIM]", include_match=True)` |

O padrão é correspondência literal sensível a maiúsculas, com ação `CANCEL`. Use `match="word"` para exigir bordas de palavra. Letras, números, marcas combinantes e sublinhado pertencem à palavra. A comparação sem distinção de caixa usa `casefold()` e a saída conserva os caracteres originais. O relatório traz `marker_index` a partir de zero e `marker_span` no formato `[início, fim)`, em pontos de código. Quando dois marcadores começam na mesma posição, a ordem da lista define a prioridade. Em `PAUSE`, chame `session.resume()` para consumir o marcador uma única vez e continuar com o que já chegou.

### Validar objetos JSON Lines

```python
from llm_pit_stop import AllowedValues, Guard

stream = iter([
    '{"status":"OK"}\n',
    '{"status":"ERROR"}\n',
    '{"status":"MAYBE"}\n',
    '{"status":"OK"}\n',
])
guard = Guard.jsonl(
    rules=[AllowedValues(field="status", values={"OK", "ERROR"}, on_failure="CANCEL")],
    max_record_bytes=65_536,
)
with guard.wrap(stream) as session:
    for record in session:
        print(record)
print(session.report.to_dict())
```

Cada saída é um dicionário aprovado. A demo entrega os registros 1 e 2 e aponta `VALUE_NOT_ALLOWED` no registro 3. Os índices de registros começam em 1. O leitor aceita texto ou bytes UTF-8, LF e CRLF. No fim normal, também valida o último registro sem quebra. O limite conta os bytes do registro sem o delimitador. As causas de rejeição incluem `INVALID_JSON`, `INVALID_UTF8`, `DUPLICATE_KEY`, `NONFINITE_NUMBER`, `NOT_OBJECT` e `RECORD_TOO_LARGE`. `AllowedValues` exige um campo do tipo string e distingue `MISSING_FIELD`, `INVALID_FIELD_TYPE` e `VALUE_NOT_ALLOWED`.

Passe `RecordLimit(10)` para interromper no 11º registro. Para escrever uma regra, defina uma função que recebe `record, index` e devolve uma `Decision`. A função pode inspecionar o objeto. Mantenha sua execução local e sem mutações. A sessão avalia as regras em ordem. `CANCEL` tem prioridade sobre `PAUSE` e `CONTINUE`. Em empate vale a primeira regra. Uma exceção da regra encerra a sessão com `ERROR` e `RULE_ERROR`.

```python
from llm_pit_stop import Decision, Guard

def pause_on_second(record, index):
    if index == 2:
        return Decision("PAUSE", "REVIEW_REQUIRED", "pause_on_second")
    return Decision("CONTINUE")

with Guard.jsonl(rules=[pause_on_second]).wrap(['{}\n{"second":true}\n{"third":true}']) as session:
    assert list(session) == [{}]
    assert session.report.state == "PAUSED"
    session.resume(approve=False)
    assert list(session) == [{"third": True}]
```

Na pausa de um registro, `resume(approve=False)` descarta e `resume(approve=True)` aprova excepcionalmente. Os dois caminhos emitem eventos de auditoria. Use `cancel()` para encerrar, ou `await session.cancel()` para uma fonte assíncrona. Use `with` ou `async with` quando o consumidor puder sair do loop antes do fim. Uma fonte assíncrona pode usar `read_timeout` ao ler ou abrir um adaptador. Um erro na retomada encerra a sessão e preserva o parcial disponível, sem reiniciar a chamada.

`on_record` recebe cada registro aprovado para que a aplicação possa coletá-lo. Para reter localmente o prefixo aprovado, use `history_bytes`, consulte `session.history` e verifique `history_truncated`. O padrão é reter zero registros. `session.partial` expõe explicitamente o fragmento bruto ainda em análise, inclusive em falha de transporte. `session.report.to_dict()` e os eventos de `on_event` contêm metadados. Use identificadores estáveis em `Decision`, sem incluir valores da entrada. Falhas do observador ficam isoladas.

Para outro formato, passe uma fábrica em `Guard(MinhaClasseDecoder, rules=[...])`. Cada sessão recebe seu próprio decoder, que implementa `feed(chunk)`, `finish()` e `partial`. Emita `Record(dicionario)` apenas quando a unidade estiver completa. A decisão ocorre antes da entrega. O decoder é responsável pelos limites e pela fragmentação do seu formato.

### Conectar o Guard ao provedor escolhido

Use `guard.wrap(stream)` com um iterável síncrono ou assíncrono de fragmentos. Para um adaptador existente, use `guard.wrap_adapter(adapter, prompt)`.

```python
from llm_pit_stop import EventStreamAdapter, Guard

async def first_paragraph(client, prompt):
    adapter = EventStreamAdapter(client.stream, text_from_event=lambda event: event.get("text_delta"))
    guard = Guard.text(stop_at=["\r\n\r\n", "\n\n"])
    async with guard.wrap_adapter(adapter, prompt, read_timeout=30) as session:
        paragraph = "".join([chunk async for chunk in session])
    return paragraph, session.report
```

| Fonte | Pausa e fechamento locais | Buffer e confirmação remota |
| --- | --- | --- |
| Iterável Python | Suspende leituras e usa `close()` ou `aclose()` quando presente | A fonte determina o próprio buffer |
| `AsyncIterableAdapter` ou `EventStreamAdapter` | Suspende leituras e usa o fechamento fornecido pela fonte ou pelo SDK | SDKs podem já ter recebido mais dados |
| `LiteLLMAdapter` | Suspende a leitura de deltas de texto e solicita o fechamento do stream quando disponível | LiteLLM, o SDK e o provedor podem manter buffers |
| `Adapter` próprio | A aplicação fornece a abertura e o callback local em `TextStream` | A aplicação define o sinal remoto e o buffer |

`remote_cancel` é `UNSUPPORTED` sem um hook explícito. Ao fornecer `cancel_remote`, retorne `True` somente após confirmação do servidor. Retorne `None` ou `False` para indicar solicitação sem confirmação. Uma falha fica em `FAILED`. O resultado do fechamento local aparece em `local_close`. `provider_output_tokens` depende de uma contagem fornecida pelo provedor por meio do callback homônimo. `estimated_tokens_saved` fica nulo. Menos blocos lidos localmente não permite inferir economia de tokens nem de custo.

```sh
python -m llm_pit_stop.guard_demo
```

| Cenário da demo | Blocos lidos | Registros entregues | Blocos não solicitados |
| --- | ---: | ---: | ---: |
| Sem proteção | 50 | 50 | 0 |
| Proteção e um registro por bloco | 3 | 2 | 47 |
| Proteção e 50 registros no mesmo bloco | 1 | 2 | 0 |

No último caso, o bloco recebido já traz os 50 registros. O filtro consegue impedir a entrega dos 48 restantes. Veja como reproduzir as medições de latência, vazão e memória no [benchmark do repositório](https://github.com/LeonardoCesca/llm-pit-stop/blob/master/BENCHMARK.md).

### Migrar da 0.1.x

Continue usando `Breakpoint(adapter)` para pausa manual e `get_response()` para obter o texto bruto. Para introduzir uma regra automática, mantenha a criação do adaptador e substitua a sessão por `Guard.text(...).wrap_adapter(adapter, prompt)` ou `Guard.jsonl(...).wrap_adapter(adapter, prompt)`. Consuma o stream com `async for` e use `session.report` para identificar a decisão. O exemplo a seguir ainda usa a API de pausa manual.

## 4. Pausar manualmente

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

## 5. Conectar um provider real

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
- Com um wheel local, use `python -m pip install "./llm_pit_stop-0.2.0-py3-none-any.whl[litellm]"`.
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
