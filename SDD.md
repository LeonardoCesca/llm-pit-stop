# SDD — llm-pit-stop v0.1: Partial Response Recovery

**Status:** especificação para implementação. Substitui o escopo de inferência local do MVP anterior. Não representa implementação ou certificação realizada.

## 1. Objetivo

Entregar uma biblioteca Python pequena que inicie uma geração em streaming, permita interromper a captura e devolva imediatamente a resposta textual já recebida. Priorizar correção, simplicidade, ausência de dependências desnecessárias e testes reproduzíveis.

Não prometer acesso ao raciocínio interno, pausa computacional remota, redução de cobrança ou retomada da mesma inferência. A compatibilidade depende da disponibilidade de streaming textual e de um adapter funcional.

## 2. Escopo

- `start(prompt)`: iniciar a captura em background e retornar o controle ao consumidor.
- `pause()`: congelar atomicamente a captura e solicitar encerramento do stream, preservando a resposta parcial.
- `get_response()`: retornar snapshot textual imutável dos fragmentos aceitos, na ordem de recebimento.
- `status()`: consultar o estado local de execução e o estado separado do encerramento do transporte.
- `cancel()`: cancelar definitivamente a sessão, preservando o texto já capturado.
- Integração por adapters fornecidos pela aplicação. O núcleo aceita streams assíncronos de texto, inclusive eventos de SDK convertidos por um extrator fornecido pelo consumidor. LiteLLM é uma integração opcional e Groq é um exemplo de teste. Cada combinação de provider, modelo, endpoint e SDK precisa de validação real própria.

Fora do escopo: resume, KV Cache, GPU, modelos locais obrigatórios, interface gráfica, rollback, fork, análise semântica, reconstrução de JSON incompleto e novos pedidos automáticos ao provider.

## 3. API proposta

```python
import asyncio
from llm_pit_stop import Adapter, Breakpoint

async def capture(adapter: Adapter):
    session = Breakpoint(adapter)
    try:
        await session.start("Analise este código")
        await asyncio.sleep(2)  # apenas exemplo; não é condição de prontidão
        await session.pause()
        print(session.get_response())
        print(session.status())
    finally:
        await session.cancel()

```

`start`, `pause` e `cancel` são assíncronos. `get_response` e `status` são leituras síncronas sem I/O. O uso deve ocorrer no mesmo event loop; acesso entre threads não é suportado na v0.1. A API não reinicia uma sessão terminal. Para outra execução, criar nova instância.

## 4. Contrato de execução

Estados locais: `READY`, `RUNNING`, `PAUSED`, `COMPLETED`, `CANCELLED`, `FAILED`.

- `READY -> RUNNING` apenas uma vez, antes de iniciar o worker.
- `RUNNING -> PAUSED`, `COMPLETED`, `CANCELLED` ou `FAILED`, conforme o primeiro evento terminal aceito pelo núcleo.
- `READY -> CANCELLED` é permitido, sem abrir conexão; `PAUSED -> CANCELLED` é permitido sem modificar o texto.
- `pause()` em `PAUSED` e `cancel()` em `CANCELLED` são idempotentes; operações em estados não aplicáveis não reiniciam a execução. `pause()` em `READY` e `start()` fora de `READY` geram erro explícito.
- `pause()` congela a captura antes de aguardar qualquer I/O. Uma tentativa de fechamento do transporte ocorre em tarefa separada e não bloqueia a recuperação da resposta.
- `status()` distingue estado local do transporte (`NOT_OPENED`, `OPENING`, `OPEN`, `CLOSE_REQUESTED`, `CLOSED`, `CLOSE_FAILED` ou `UNKNOWN`). Encerramento local nunca significa confirmação de cancelamento remoto.
- `cancel()` solicita limpeza do worker e do transporte com prazo limitado; erros de fechamento não apagam texto acumulado. Um adapter que não coopere pode deixar atividade pendente; reportar explicitamente sem afirmar encerramento confirmado.
- Fragmentos são aceitos atomicamente somente enquanto `RUNNING`. Não há `await` entre a verificação do estado e a inclusão no buffer. O limite da pausa é definido no cliente, não pelo instante de geração no servidor.
- Exceções do provider geram `FAILED` se a sessão ainda estiver em execução; preservar a resposta parcial. Não expor credenciais nem conteúdo bruto em logs por padrão.
- `get_response()` é a concatenação exata dos fragmentos textuais aceitos. Não remover espaços, não deduplicar por igualdade textual, não reparar JSON e não expor conteúdo interno não disponibilizado como resposta textual.
- Configurar limite explícito e finito de bytes de resposta (default proposto: 1 MiB em UTF-8). Se um fragmento exceder a capacidade restante, rejeitá-lo integralmente, preservar o prefixo e registrar `FAILED` com motivo `BUFFER_LIMIT`; não descartar silenciosamente conteúdo aceito.

## 5. Organização proposta

| Arquivo | Responsabilidade |
|---|---|
| `pyproject.toml` | Metadados, Python suportado e dependências opcionais |
| `llm_pit_stop/__init__.py` | API pública |
| `llm_pit_stop/contracts.py` | Estados, tipos e protocolo de adapter |
| `llm_pit_stop/session.py` | Máquina de estados, buffer e controle de captura |
| `llm_pit_stop/adapters.py` | Adapters para streams de texto, eventos de SDK e LiteLLM opcional |
| `tests/test_session.py` | Testes de estados, integridade e concorrência |
| `tests/test_adapters.py` | Testes do contrato, fechamento e eventos inválidos |
| `examples/demo.py` | Demonstração reproduzível, sem credenciais por padrão |
| `README.md` | Instalação, uso, limitações e evidências |
| `.github/workflows/ci.yml` | Testes e cobertura em ambientes suportados |

Ajustar o plano aos arquivos existentes após inspeção do repositório, evitando refatorações não relacionadas. Não remover alterações anteriores do usuário.

## 6. Testes e critérios de aceite

- Geração completa e interrupção após fragmentos conhecidos; igualdade exata entre prefixo esperado e recuperado.
- Pausa antes do primeiro fragmento, durante leitura bloqueada e no limite do último fragmento.
- Corrida entre pausa, conclusão, erro e cancelamento; nenhum fragmento aceito depois do congelamento.
- Fragmentos idênticos consecutivos, Unicode, espaços, quebras de linha e JSON incompleto, sem alteração.
- Falha ao abrir, ler e fechar o stream; preservação do prefixo e estado coerente.
- Cancelamento antes da abertura e após pausa; idempotência; ausência de chamadas duplicadas.
- Isolamento de sessões concorrentes; limite de memória; resposta acima do limite; adapter lento ou não cooperativo.
- Testes de stress com streams determinísticos e eventos de sincronização, sem depender de `sleep` arbitrário para validar corridas.
- Meta de 100% de cobertura de linhas e branches no núcleo, sem excluir caminhos artificiosamente. Rodar a suíte integral e build ao final. Não confundir cobertura com ausência de bugs.
- Integração real opt-in com orçamento de chamadas explícito; registrar provider, modelo, SDK, resultado e limitações. Ausência de credencial é `SKIPPED/BLOCKED`, nunca `PASS` real.
- Não publicar enquanto houver regressões conhecidas no escopo suportado. Reportar resultados medidos, não estimativas como evidência.

## 7. Regra obrigatória de versionamento — um commit por arquivo

**Cada commit deve conter exatamente um arquivo versionado criado, modificado ou removido.** Aplicar a código-fonte, testes, configurações, documentação e ao próprio SDD, quando versionado. Não agrupar arquivos por feature, pasta ou rodada de testes.

Procedimento obrigatório para cada arquivo:

1. Inspecionar `git status --short` e o diff existente; preservar alterações do usuário. Se o arquivo contiver alterações preexistentes não relacionadas, não incluí-las no commit; resolver o isolamento ou reportar o bloqueio.
2. Implementar somente o objetivo daquele arquivo. Revisar seu diff e executar as validações aplicáveis ao estado incremental (sintaxe, testes específicos ou suíte disponível).
3. Confirmar que não há outros arquivos staged. Não limpar o staging de terceiros automaticamente. Se houver alterações staged alheias, interromper o commit e reportar o bloqueio.
4. Adicionar somente o arquivo alvo: `git add -- caminho/do/arquivo` (para exclusões, usar `git add -u -- caminho/do/arquivo`).
5. Verificar `git diff --cached --name-only` e `git diff --cached --check`. O conjunto de caminhos staged deve ser exatamente o arquivo alvo. Não prosseguir se houver outro caminho ou se não existir diff.
6. Fazer o commit com Conventional Commits e descrição do objetivo específico. Exemplo: `git commit -m "feat(core): preserve partial response on pause"`.
7. Validar o commit recém-criado com `git diff-tree --root --no-commit-id --name-only -r HEAD` e verificar que existe exatamente um caminho. Só então seguir ao próximo arquivo.

Proibido: `git add .`, `git add -A`, `git commit -a`, commits vazios, commits com múltiplos arquivos, squash que agrupe arquivos, force push e alteração de histórico sem autorização. Renomeações que envolvam dois caminhos devem ser evitadas neste escopo; se necessárias, tratar como operações separadas quando seguro ou reportar conflito com a regra. Nunca incluir segredos, `.env`, caches, ambientes virtuais, artefatos temporários ou logs sensíveis.

Planejar dependências para manter o repositório funcional a cada commit sempre que possível (contratos antes dos consumidores; exportações depois das implementações). Quando um teste integral não for executável em um estado intermediário, registrar o motivo e executar a validação assim que suas dependências existirem. Não inventar resultados e não ignorar falhas reais. Se um arquivo precisar de correção depois de já ter sido commitado, criar novo commit exclusivo daquele arquivo; não reescrever o histórico.

### Exemplos de mensagens (sequência ilustrativa, adaptar ao repositório)

| Arquivo | Commit |
|---|---|
| `SDD.md` | `docs(sdd): define partial response recovery and atomic commits` |
| `pyproject.toml` | `build: configure package and optional provider dependency` |
| `llm_pit_stop/contracts.py` | `feat(core): define session states and adapter protocol` |
| `llm_pit_stop/session.py` | `feat(core): preserve streamed text on pause` |
| `llm_pit_stop/adapters.py` | `feat(adapter): normalize provider text deltas` |
| `llm_pit_stop/__init__.py` | `feat(api): expose public session interface` |
| `tests/test_session.py` | `test(core): verify pause recovery and race conditions` |
| `tests/test_adapters.py` | `test(adapter): cover stream errors and closure` |
| `examples/demo.py` | `docs(example): demonstrate partial response recovery` |
| `README.md` | `docs: document usage and runtime limitations` |
| `.github/workflows/ci.yml` | `ci: verify tests and coverage` |

## 8. Entrega final obrigatória

Entregar código funcional, README, demonstração, relatório de testes reais e simulados, cobertura, limitações e tabela contendo hash, mensagem, arquivo e validações de cada commit criado. Auditar todos os commits da rodada em relação ao hash inicial, confirmando exatamente um arquivo por commit. Não efetuar push ou publicação sem solicitação explícita. Não iniciar v0.2.
