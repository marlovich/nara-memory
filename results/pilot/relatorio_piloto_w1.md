# Relatório do piloto simulado W1

13 dez. 2026. **Tudo é simulação** (Gazebo Harmonic, NARA com Nav2). Nada foi testado na cadeira real.

## 1. Configuração

| Item | Valor |
|---|---|
| Mundo | W1: casa AWS do v2, 5 cômodos, 15 alvos, 21 locais (14 no chão, 7 em tampos) com alcance ≤ 0,6 m |
| Memória | Dias 1 a 3, ronda guiada com o perfil v2: 284 + 260 + 268 = 812 quadros-chave |
| Instruções | 60 do dia 3, 12 por família; sha256 `5c2ebf32…` |
| Pacote do Colab | `tarefas.json`, sha256 `04873be3…` |
| Modelos | Qwen3-4B-Instruct-2507 (interpretação); OpenCLIP ViT-B-32 (C1); Qwen3-VL-Embedding-2B (C3 a C6); Qwen3-VL-Reranker-2B (C5, C6); Molmo3-4B, revisão `652d8f81…` (segmentação em C6, legendas em C2) |
| GPU | NVIDIA T4 no Colab, em float16 (desvio do v2, que usou bfloat16 numa A100) |
| Navegação | Perfil `real_re`: perfil real da cadeira com REEDS_SHEPP e ré de até 0,3 m/s; distância de aproximação de 0,3 m; mundo do dia 3; partida pareada sorteada a ≥ 3 m da meta |
| Critério | Contorno da cadeira a ≤ 0,80 m do contorno do alvo, desvio ≤ 35°, 180 s (mesmo do v2) |

## 2. Ajustes feitos durante o piloto

Ficam congelados para o experimento principal e devem ser declarados no artigo.

1. **Verificação da interpretação** (`nara_memory.schema.guard`). Antes dela, o Qwen3-4B ignorou o prompt:
   - preencheu o cômodo nas 60 instruções, sendo 47 sem cômodo no texto, 41 delas com palpite errado;
   - marcou "usual" em 25 instruções, das quais só 3 eram de hábito.
   - A verificação alterou 47 interpretações.
2. **Perfil `real_re`**, só para a simulação. Com o perfil `real` (DUBIN, sem ré) e 0,5 m, o oráculo fez 7/10, com 2 falhas de planejamento.
3. **Distância de aproximação de 0,3 m**, compatível com a tolerância de chegada de 0,45 m do perfil real.
4. **Fora do lote:** 4 tampos fora do alcance foram excluídos e 2 locais na bancada da cozinha foram incluídos; o Molmo3 foi fixado na revisão do v2; as entradas passaram a float16; o `SMALL_VALUE` foi ajustado.

## 3. Resultados

### 3.1 Meta correta: a meta já satisfaz o critério, antes de navegar (60 instruções)

| Condição | Sem verificação | Com verificação |
|---|---|---|
| OR | 60/60 | 60/60 |
| C1 a C4 | 0/60 | 0/60 |
| C5 | 1/60 | 1/60 |
| C6 | 15/60 | 29/60 |

- Pares discordantes do C6: 14 instruções acertam só com a verificação e nenhuma só sem ela. McNemar exato: p = 0,0001.
- Ressalva: a verificação foi definida depois de ver estes dados, nas mesmas instruções. O efeito tende a ser otimista e precisa ser confirmado no experimento principal, com instruções novas.
- C1 a C5 e C2 mandam a cadeira para a pose do quadro ou para a resposta do agente, que fica a metros do objeto. Por isso ficam em zero por construção.

### 3.2 Recuperação: algum dos 10 primeiros quadros vê o alvo no dia de referência (com verificação)

| Condição | @1 | @10 |
|---|---|---|
| C1 (OpenCLIP) | 3/60 | 13/60 |
| C3 (Qwen3-VL-Embedding) | 5/60 | 19/60 |
| C4 (+ filtros de dia e cômodo) | 5/60 | 26/60 |
| C5 (+ reranker) | 20/60 | 32/60 |

- C4 contra C3: 8 instruções melhoram e 1 piora (p = 0,039, sem correção).
- C5 contra C4: 13 melhoram e 7 pioram (p = 0,26).
- Sem a verificação, C4 e C5 ficam em 21/60 e 16/60 no @10: o filtro de cômodo errado anula o ganho do reranker.

### 3.3 Navegação (perfil `real_re`)

| Condição | Sucesso | IC 95% (Wilson) |
|---|---|---|
| OR | 55/60 | 0,82 a 0,96 |
| C6, com verificação | 28/60 | 0,35 a 0,59 |

- **C6:** das 29 metas corretas, 27 deram sucesso. As 2 falhas foram o haltere (0,87 m) e a caixa vermelha ("Failed to make progress"). Uma meta errada deu sucesso por acaso.
- **Oráculo:** 4 falhas do controlador, todas em dois locais no chão (caixa vermelha na sala e cadeira de escritório na cozinha), e 1 chegada a 0,80 m.
- **C6 por família:**

  | Família | Sucesso |
  |---|---|
  | Atributo | 10/12 |
  | Espaço-temporal | 7/12 |
  | Classe | 6/12 |
  | Espacial | 4/12 |
  | Indireta | 1/12 |

### 3.4 Onde o C6 erra a meta (31 de 60, com verificação)

| Etapa | Erros |
|---|---|
| Busca: nenhum dos 10 candidatos vê o alvo | 24 |
| Ancoragem: ponto a mais de 0,6 m do alvo | 2 |
| Ancoragem: Molmo3 não localizou | 2 |
| Voto de hábito errado | 2 |
| LLM sem alvo | 1 |

- Nas indiretas, o LLM nomeia um objeto que não existe na casa: "pilates mat" para a bola de exercício, "ladle" para os utensílios.

## 4. Discordância e tamanho da amostra

| Contraste | Melhoram | Pioram | ψ | Δ observado |
|---|---|---|---|---|
| Recuperação@10, C4 contra C3 | 8 | 1 | 0,15 | +0,12 |
| Recuperação@10, C5 contra C4 | 13 | 7 | 0,34 | +0,10 |
| Recuperação@10, C3 contra C1 | 10 | 4 | 0,24 | +0,10 |
| C6 (sucesso) contra C5 (recuperação@10) | 2 | 6 | 0,14 | −0,07 |
| OR contra C6 (sucesso) | 28 | 1 | 0,48 | +0,45 |

- McNemar, poder de 0,80 e Δ = 0,15, com Holm para 4 contrastes (α = 0,0125 no pior caso):

  | ψ | n necessário |
  |---|---|
  | 0,15 | 71 |
  | 0,24 | 116 |
  | 0,34 | 166 |

  As **200 instruções** previstas (7 dias × 2 mundos) cobrem o pior caso entre as camadas de memória.
- Para detectar Δ = 0,10 com ψ = 0,34, seriam necessárias cerca de 380 instruções (cálculo à mão). Com 200, um ganho de 10 pontos do reranker pode não ser detectado.

## 5. Implicações para o experimento principal

Decisões do orientador:

1. **Desfecho por condição.** C1 a C5 não produzem meta navegável, e o sucesso deles é zero por construção.
   - Recomendação: comparar C1 a C5 pela recuperação@10 contra a visibilidade geométrica, e só C6, C2 e OR pelo sucesso de navegação.
   - Alternativa: aplicar a ancoragem a cada variante de recuperação.
2. **Instruções indiretas.** São o maior gargalo (1/12). Opções:
   - deixar o LLM ver a lista de objetos já observados na memória;
   - buscar pela frase da instrução, e não pelo nome inferido.
3. **Verificação da interpretação.** Manter como componente do sistema e declarar que foi definida no piloto.
4. **Locais em que o oráculo falha** (caixa vermelha na sala, cadeira na cozinha). Rever esses dois locais, ou mantê-los e relatar como falhas de navegação.

## 6. Ameaças à validade do piloto

- Um único mundo; 3 dias de memória; instruções sintéticas.
- A verificação foi definida depois de ver os dados.
- Meia precisão na T4.
- Ronda de memória com o perfil v2.
- Nenhum ensaio em robô real.
