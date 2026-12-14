# Protocolo dos testes de interpretação (P0 a P5)

Fixado em 13 dez. 2026, **antes de rodar qualquer modelo** nas instruções novas. Base: `05_revisao_prompt_raciocinio.md`. Tudo é texto: nada de navegação nem de robô real.

## Objetivo
Medir quanto a engenharia de prompt muda a interpretação dos pedidos pelo LLM da NARA (alvo, cômodo e tempo), o gargalo apontado pelo piloto W1.

## Instruções (`experiments/interpretation/instrucoes.jsonl`, sha256 `376ea6e4…`)

| Conjunto | Quantidade | Uso |
|---|---|---|
| dev | 100 | Escolher a melhor variante |
| test | 200 | Confirmar |
| piloto | 60 | As mesmas instruções do piloto, para comparar |

- Cada conjunto tem as mesmas 5 famílias de pedido, em quantidades iguais.
- Os modelos de frase de dev e test são diferentes entre si, e nenhuma frase repete o piloto.
- Casos difíceis incluídos:
  - o usuário diz onde ele está ("I'm in the kitchen, take me to...");
  - nome de objeto que contém um cômodo ("kitchen utensils");
  - "the day before yesterday";
  - números por extenso;
  - "usual spot".
- Gabarito do cômodo: o cômodo onde o pedido diz que o **objeto** está.

## Variantes (`interp_batch.py`, sha256 `a7ddb4fd…`)

| Variante | O que muda |
|---|---|
| P0 | Prompt do piloto, sem exemplos |
| P1 | 6 exemplos resolvidos, com objetos que não existem no W1 |
| P2 | Inventário de objetos tirado das 812 legendas da memória pelo próprio LLM |
| P12 | P1 + P2 |
| P3 | Análise livre e, numa segunda passada, só a formatação em JSON |
| P4 | Qwen3-4B-Thinking-2507: amostragem do cartão do modelo, semente 2026, até 2 048 tokens; acima disso conta como falha |
| P5b a P5e | 4 formatações do P0 com o mesmo conteúdo |

Modelo principal: Qwen3-4B-Instruct-2507, decodificação gulosa, `transformers` 5.5.3, em float16 na T4.

## Verificação
- `guard2` (`nara_memory.schema`, sha256 `b1e8cb26…`):
  - o cômodo só vale como local do objeto ("in/at/from/near/to the X" no fim da expressão), não como local do usuário;
  - o tempo é lido do texto: yesterday, the day before yesterday, N days ago (também por extenso), e hábito com usual, normal, typical, habitual, always ou generally, sem "back".
- Com essas regras, a `guard2` acertou cômodo e tempo nas 360 instruções, partindo de interpretações erradas.
- Limitação: as frases saem de modelos de frase escritos por nós; pedidos reais variam mais.
- A `guard` do piloto errava o cômodo em 35 das 360 e o tempo em "the day before yesterday" e "usual spot". Por isso não é usada aqui.

## Métricas (`score_interp.py`, sha256 `b2b529e4…`)
- **Primária:** interpretação completa (alvo, cômodo e tempo certos) com a `guard2`.
- **Alvo certo:** o alvo devolvido, associado pelo Qwen3-Embedding-0.6B ao mais próximo dos 15 rótulos do W1, é o objeto do gabarito.
- **Secundárias:**
  - a mesma conta sem verificação;
  - cada campo separado;
  - JSON válido;
  - truncamento no P4;
  - resultado por família.

## Decisão e análise
- **Escolha:** a variante com mais acertos primários no dev. Em empate, vence o P0 e depois a mais barata.
- **Confirmação:** no test, cada variante contra o P0, com McNemar exato e correção de Holm sobre as 9 comparações.
- **P5:** a faixa de acertos entre P0 e P5b a P5e mede o efeito da formatação. Uma variante só é "melhor" se superar essa faixa e passar no McNemar.
- **Navegação:** a melhor variante volta ao encadeamento completo (recuperação e C6) num passo seguinte.

## Desvio registrado depois da execução
O avaliador parava quando o modelo devolvia um campo com tipo errado, como `"time": "now"` em vez de um objeto. Ele foi corrigido para contar esses casos como JSON inválido, que é o que o esquema define. Nenhuma outra regra mudou.

## Ameaças à validade
- Instruções sintéticas, em inglês, num só mundo.
- O alvo é associado por embedding de texto, não pelas imagens da memória.
- Uma amostra por instrução no P4.
- Meia precisão na T4.
