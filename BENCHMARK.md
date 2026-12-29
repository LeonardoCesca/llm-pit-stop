# Local streaming benchmarks

The [checkout-only deadline benchmark](benchmarks/README.md) pairs the published 0.3.0 wheel with the maintenance candidate and runs the frozen 1,000-case synthetic corpus. The measurements below describe earlier release comparisons.

## 0.3.0 versus the published 0.2.0

The benchmark ran on Windows 11 build 26300 with Python 3.12.0. A single process alternated the 0.2.0 wheel and 0.3.0 source workloads. Each scenario processed 10,000 valid records with three warmups and 20 measured repetitions. This measures local execution with the semantic engine disabled.

| Path | 0.2.0 median (ms) | 0.2.0 p95 (ms) | 0.3.0 median (ms) | 0.3.0 p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Manual `Breakpoint` | 91.70 | 131.21 | 91.57 | 121.43 |
| `Guard.jsonl()` | 117.28 | 151.43 | 118.87 | 143.37 |
| `Guard.jsonl()` with `AllowedValues` | 126.51 | 187.00 | 126.87 | 171.77 |

In this run the manual median changed by −0.14%, local JSON Lines by +1.36%, and JSON Lines with a rule by +0.28%. Results are specific to the measured environment. The run made zero evaluator requests.

```powershell
$baseline = Join-Path $env:TEMP ('llm-pit-stop-020-' + [guid]::NewGuid())
python -m venv $baseline
& "$baseline/Scripts/python.exe" -m pip install llm-pit-stop==0.2.0
python -m examples.benchmark_guard --published-package "$baseline/Lib/site-packages/llm_pit_stop" --local-only > benchmark-local.json
```

Use the baseline package directory from `site-packages` on your operating system. The JSON includes individual timing samples, throughput and a separately measured allocation peak.

## 0.2.0 versus 0.1.0

Medição local em Windows 11 build 26300, Python 3.12.0 de 64 bits e Intel64 Family 6 Model 142. Foram feitos três aquecimentos e 20 medições por cenário. A ordem dos cenários alternou dentro do mesmo processo. O pico em bytes é medido em uma execução separada com `tracemalloc`. A fonte é preguiçosa e entrega um objeto válido por bloco. O histórico do Guard está desativado.

| Cenário | Registros | Mediana (ms) | p95 (ms) | Registros/s | Pico (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Breakpoint` do wheel 0.1.0 | 10.000 | 75,21 | 81,66 | 132.970 | 591.276 |
| `Breakpoint` da fonte 0.2.0 | 10.000 | 77,36 | 81,91 | 129.268 | 591.020 |
| `Guard.jsonl()` sem regras | 10.000 | 100,18 | 108,28 | 99.825 | 16.283 |
| `Guard.jsonl()` com `AllowedValues` | 10.000 | 106,02 | 121,43 | 94.325 | 16.344 |
| `Guard.jsonl()` com `AllowedValues` | 100.000 | 1.050,64 | 1.108,44 | 95.180 | 16.259 |

As primeiras execuções separadas da 0.1.0 deram medianas de 113,06 ms e 76,90 ms. Para reduzir o efeito da variação do ambiente, repetimos a comparação intercalando o wheel publicado e a fonte local no mesmo processo. A diferença mediana observada nesse ensaio foi de 2,86% no caminho legado. Os arquivos `session.py`, `adapters.py` e `contracts.py` correspondem aos do wheel publicado quando se normalizam as quebras de linha.

O pico de alocação rastreada no Guard permaneceu na faixa de 16 KB entre 10 mil e 100 mil registros, nessas condições. O caminho legado retém a resposta acumulada. O Guard entrega os registros à medida que os aprova. Os picos correspondem a esse cenário sintético, sem retenção de registros pelo consumidor. Um bloco maior, regras personalizadas, histórico, buffers do SDK e um coletor da aplicação podem alterar o consumo.

### Reproduzir

Rode a partir da raiz do repositório. No Windows PowerShell, por exemplo, instale a versão pública em um ambiente virtual separado e passe o diretório do pacote ao ensaio.

```powershell
$baseline = Join-Path $env:TEMP ('llm-pit-stop-baseline-' + [guid]::NewGuid())
python -m venv $baseline
& "$baseline/Scripts/python.exe" -m pip install llm-pit-stop==0.1.0
python -m examples.benchmark_guard --published-package "$baseline/Lib/site-packages/llm_pit_stop" > benchmark.json
```

Em Linux ou macOS, use o executável em `bin/python` e obtenha o diretório instalado com `python -c 'import pathlib, llm_pit_stop; print(pathlib.Path(llm_pit_stop.__file__).parent)'` no ambiente de referência, fora do checkout. O JSON guarda as 20 amostras de cada cenário. Nenhum cenário usa rede durante a medição.
