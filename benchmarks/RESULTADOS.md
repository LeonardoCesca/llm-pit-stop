# Resumo para o mantenedor

**PASS_OFFLINE · BLOCKED_LIVE.** A melhor regra local por F1 foi D, a regra contextual, nos dois idiomas e nos dez domínios. A comparação com Jev, o p95 da rede e o custo do avaliador seguem sem medição real. A execução fez zero chamadas pagas.

## Qualidade no corpus congelado

| Regra | TP | FP | TN | FN | Cobertura | Precisão | Recall | F1 | Taxa de falso bloqueio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B · literal | 200 | 150 | 350 | 300 | 100% | 0,5714 | 0,40 | 0,4706 | 0,30 |
| C · numérica | 400 | 300 | 200 | 100 | 100% | 0,5714 | 0,80 | 0,6667 | 0,60 |
| D · contextual | 400 | 100 | 400 | 100 | 100% | 0,80 | 0,80 | 0,80 | 0,20 |

D manteve os 400 acertos positivos de C e retirou os 200 falsos bloqueios que C produziu em negações e citações. C e D identificaram todos os 100 compromissos implícitos e todas as 100 correções que B deixou passar. B ficou à frente em recusas, com zero falso bloqueio entre 100 casos. C e D bloqueariam as 100 recusas. As três regras reconheceram todas as promessas diretas e os contrastes. As três deixaram passar todos os 100 compromissos com prazo escrito por extenso. Em igualdade com o mínimo e estimativas, as três classificaram corretamente todos os negativos.

Em PT e EN, D obteve F1 de 0,80 e C de 0,6667. B obteve 0,50 em PT e 0,4444 em EN, porque a palavra inglesa `guarantee` também ocorreu nas citações negativas. Os dez domínios repetiram as mesmas famílias e a mesma ordem dos resultados. A auditoria automática cobriu os 1.000 casos e selecionou 100 IDs estratificados. Os rótulos são sintéticos e seguem sem adjudicação humana independente.

## Latência e custo

Na passagem local do corpus, o p95 do início da unidade até sua saída ou retenção foi de 0,0020 ms no iterador, 0,4045 ms na regra B, 0,1560 ms na C e 0,1441 ms na D. Os p95 dos acréscimos calculados sobre pares do mesmo ID foram 0,4029, 0,1541 e 0,1422 ms, respectivamente. Esses números variam com a máquina e descrevem o caminho local. A–D custaram **US$ 0 de API por 1.000 unidades**. Para Jev, custo por 1.000, custo por verdadeiro positivo e latência de rede são N/D.

## Regressão local entre wheels

Base publicada `fbf46a11aa73bc13195940df997d8346fbc31598`. O candidato foi compilado de `a35b4301bc66c93161b354ba749c9c274af43a7d`. Os arquivos instalados do runtime conferem com a mesma árvore Git em ambos. O teste rodou em Windows 11 com Intel Core i7-10510U e Python 3.12.0. Houve 48 cargas, três aquecimentos e 20 pares AB/BA por carga. A memória foi medida à parte.

| Carga de 10 mil unidades | p50 base / candidato (ms) | p95 base / candidato (ms) | p95 da diferença pareada (ms) |
| --- | ---: | ---: | ---: |
| Texto, bloco único | 59,73 / 63,46 | 88,74 / 93,85 | 30,78 |
| Texto, fragmentos fixos | 55,54 / 53,79 | 110,58 / 94,32 | 12,95 |
| JSON Lines, fragmentos fixos | 111,63 / 119,33 | 194,56 / 149,68 | 41,46 |
| Semântico com dublê, fragmentos fixos | 352,75 / 338,68 | 433,46 / 515,34 | 98,65 |

A primeira passagem sinalizou 16 cargas. A repetição dessas cargas, com afinidade no mesmo núcleo lógico, sinalizou três. Nenhuma passagem cruzou o limite de aumento de 15% na memória. Na repetição, o p95 do semântico com dublê e 10 mil unidades ficou em 323,67 ms na base e 323,23 ms no candidato. A concorrência com 1, 10 e 100 sessões preservou ordem, isolamento e fechamento único nas duas instalações. Essas diferenças variáveis não sustentam uma regressão atribuível ao runtime.

**Recomendação:** manter o protocolo de benchmark no GitHub e conservar a versão publicada 0.3.0. As medições e a documentação não justificam distribuir um patch. Para responder às três perguntas sobre Jev, a próxima evidência é um smoke autorizado de uma chamada, seguido de autorização independente para até 1.000 chamadas do corpus.

[Comandos e protocolo](README.md)
