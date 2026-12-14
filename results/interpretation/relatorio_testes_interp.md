# Testes de interpretação P0 a P5: resultados

13 dez. 2026. Protocolo em `claude/protocolo-testes-interpretacao.md`, fixado antes de rodar.

Execução e conferência:
- GPU NVIDIA T4 no Colab, float16, `transformers` 5.5.3.
- Revisões dos modelos: Qwen3-4B-Instruct-2507 `cdbee75f`, Qwen3-4B-Thinking-2507 `768f209d`.
- O pacote (`08bb0444…`), as instruções (`376ea6e4…`) e a verificação `guard2` (`b1e8cb26…`) conferem com o protocolo.
- Só texto: nada de navegação nem de robô real.

**Desvio do protocolo.** O avaliador parava quando o modelo devolvia um campo com tipo errado, como `"time": "now"` em vez de um objeto. Ele foi corrigido para contar esses casos como JSON inválido, que é o que o esquema define. Nenhuma outra regra mudou.

## 1. Métrica primária: interpretação completa com a guard2 (conjunto de teste, 200 instruções)

| Variante | Acertos | IC 95% | Melhora / piora contra P0 | p (Holm) |
|---|---|---|---|---|
| P0, prompt do piloto | 154 | 0,71 a 0,82 | — | — |
| P1, 6 exemplos | 157 | 0,72 a 0,84 | 3 / 0 | 0,99 |
| P2, inventário da memória | 159 | 0,73 a 0,85 | 7 / 2 | 0,90 |
| P12, exemplos e inventário | 158 | 0,73 a 0,84 | 4 / 0 | 0,75 |
| P3, duas passadas | 155 | 0,71 a 0,83 | 5 / 4 | 1,00 |
| P4, Qwen3-4B-Thinking | 110 | 0,48 a 0,62 | 0 / 44 | < 0,001 |
| P5b, formatação em tópicos | 29 | 0,10 a 0,20 | 0 / 125 | < 0,001 |
| P5c, formatação com tags | 147 | 0,67 a 0,79 | 10 / 17 | 0,99 |
| P5d, formatação curta | 138 | 0,62 a 0,75 | 2 / 18 | 0,003 |
| P5e, formatação reordenada | 153 | 0,70 a 0,82 | 1 / 2 | 1,00 |

- O P2 venceu no conjunto de desenvolvimento, mas não superou o P0 no de teste.
- Nenhuma variante de prompt superou o P0 de forma significativa.
- Pela regra do protocolo, fica o **P0 com a guard2**.
- Com a guard2, cômodo e tempo saem das regras, então a métrica primária mede na prática o alvo. O alvo é o que continua difícil: 154 de 200.

## 2. Métrica secundária: sem a verificação

| Variante | Completa (teste) |
|---|---|
| P0 | 50 |
| P1 | 116 |
| P12 | 121 |
| P3 | 100 |

- Os exemplos ajudam muito quando não há verificação. Do P0 para o P1, 66 instruções melhoram e nenhuma piora (McNemar exato, p < 0,001). O ganho está no cômodo e no tempo: o P0 acerta o cômodo em 68 de 200, e o P1 em 166.
- Mesmo assim, o P0 com a guard2 (154) fica acima do melhor prompt sem ela (121), sem custo de tokens. A engenharia de prompt resolve parte do que as regras resolvem por completo.

## 3. Raciocínio (P4)

- **Truncamento:** 63 de 200 instruções não terminaram o raciocínio em 2 048 tokens.
- **Quando termina:** nas 137 instruções em que terminou, o P4 acertou 110 e o P0 acertou 113.
- **Tempo:** 33,9 s por instrução na T4, contra 0,25 s do P0.
- **Conclusão:** o modo de pensamento não ajuda nesta tarefa e é caro demais para a cadeira. Isso é compatível com Li et al. (2025): raciocinar pode atrapalhar o cumprimento de instruções.

## 4. Formatação (P5)

- A faixa da métrica primária entre P0 e P5b a P5e foi de 29 a 154 de 200.
- Quase toda a perda é de esquema, não de conteúdo:
  - no P5b, 284 de 360 respostas trazem `"time"` como texto;
  - no P5d, 29 trazem `"value"` no lugar de `"k"`.
- Lendo só o campo `target`, o alvo fica entre 147 e 154 de 200 nas cinco formatações. Esta é uma análise exploratória.
- Isso é compatível com Sclar et al. (2023) e Lee et al. (2026): a formatação do pedido mexe na estrutura da saída. A defesa é validar e reparar a saída em código, não confiar no prompt.

## 5. Por família (teste, com a guard2)

| Família | P0 | P2 |
|---|---|---|
| Classe | 34/40 | 34/40 |
| Atributo | 33/40 | 33/40 |
| Espacial | 35/40 | 35/40 |
| Indireta | 17/40 | 23/40 |
| Espaço-temporal | 35/40 | 34/40 |

- O inventário (P2) muda quase só as indiretas. Nas 60 do piloto, elas foram de 3 para 6 de 12.
- O ganho não é significativo com este tamanho de amostra. É o candidato natural a confirmar no encadeamento completo.

## 6. Ligação com o piloto (60 instruções, na T4)

| Variante | Com guard2 | Sem guard2 |
|---|---|---|
| P0 | 45/60 | 11/60 |
| P2 | 47/60 | — |
| P12 | 46/60 | 41/60 |

## 7. Decisões tomadas pelo mestrando (13/12/2026: "siga com as recomendações")

1. **guard2 adotada.** Ela substitui a `guard` do piloto:
   - é a verificação padrão do `decide_w1.py` (`GUARD=2`);
   - o nó `find_and_go` usa a `guard2` mais o `repair`.
2. **Reparo de esquema adotado.** O `nara_memory.schema.repair` converte `"time": "now"` em objeto e `"value"` em `"k"`.
3. **Modo de pensamento (P4) descartado** para a interpretação.
4. **Inventário (P2) em verificação** no encadeamento completo, contra o P0, ambos com a `guard2`, nas 60 instruções do piloto:
   - pacote `pacote_piloto_w1.zip` com `verif2.json`: 29 alvos, 48 combinações de alvo, dia e cômodo;
   - faltam a busca e a reordenação de 2 alvos novos e cerca de 24 segmentações;
   - depois: meta correta e recuperação@10 de C5 e C6, e navegação do C6 nas metas que mudarem.

## 7b. Verificação do inventário no encadeamento completo (14/12/2026)

Simulação. As 60 instruções do piloto, com a memória dos dias 1 a 3 e as interpretações do Colab (T4). P0 e P2 passaram pela `guard2`, e a navegação usou o perfil `real_re` com distância de aproximação de 0,3 m.

| Configuração | C6, meta correta | C6, navegação com sucesso | IC 95% | Indiretas (sucesso) |
|---|---|---|---|---|
| Piloto: interpretação do piloto e verificação antiga | 29/60 | 28/60 | 0,35 a 0,59 | 1/12 |
| P0 + guard2 | 30/60 | 29/60 | 0,36 a 0,61 | 1/12 |
| P2 + guard2 | 32/60 | 31/60 | 0,39 a 0,64 | 3/12 |

- **Diferença entre P2 e P0:** 2 instruções melhoram e nenhuma piora (McNemar exato, p = 0,5). As duas são pedidos indiretos:
  - "medicines" virou "red box";
  - "chargers" virou "blue box".
- **Execução:** dos 60 ensaios de cada configuração, só 7 foram novos. Os outros reaproveitaram ensaios já feitos com a mesma partida e a mesma meta.
- **Leitura:** a direção é a mesma do conjunto de teste (7 melhoram, 2 pioram), mas nenhuma das duas amostras dá significância. O custo é de cerca de 0,15 s a mais por pedido na T4.
- **Recomendação:** usar o P2 + guard2 como configuração fixa do experimento principal e declarar o ganho como não significativo no piloto. O experimento principal, com 200 instruções novas, confirma ou não.
- **Para o orientador:** confirmar essa escolha. A alternativa é manter o P0, mais simples, e tratar o inventário como trabalho futuro.

## 8. Ameaças à validade

- Instruções sintéticas, em inglês, escritas a partir de modelos de frase.
- Uma GPU T4 em float16.
- Uma amostra por instrução no P4.
- O alvo é associado por embedding de texto aos 15 rótulos, não pelas imagens.
- O conjunto de teste usa outros modelos de frase, mas do mesmo autor.
