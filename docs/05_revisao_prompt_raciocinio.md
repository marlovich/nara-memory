# Engenharia de prompt e raciocínio na robótica com LLM

13 dez. 2026. Avaliação para o projeto `nara_memory` (PPGESP/IFBA, GIPAR).

## Conclusão

A engenharia de prompt importa para a robótica, mas o efeito depende do modelo, da tarefa e do componente do prompt. Não é um ganho geral que se obtém pedindo ao modelo para "pensar". Três padrões aparecem nos estudos com ablação:

- **Exemplos ajudam mais que raciocínio.** Exemplos concretos e o contexto do ambiente no prompt trazem os maiores ganhos, sobretudo em modelos menores.
- **Raciocínio ajuda pouco ou atrapalha.** A cadeia de raciocínio (CoT) só ajuda quando os exemplos são muito parecidos com o problema, e pode piorar o cumprimento de restrições simples.
- **O formato custa.** Exigir saída estruturada, como JSON, reduz a precisão de modelos abertos.

Para a NARA, isso é favorável a testar engenharia de prompt: o gargalo que o piloto mostrou foi justamente a interpretação pelo Qwen3-4B, um modelo pequeno e aberto que devolve JSON.

## O que o artigo de referência fez

Glocker et al. ([Glocker 2025](https://doi.org/10.34749/3061-0710.2025.9)) usaram aprendizagem em contexto, um papel de sistema por agente e saída em JSON no agente de planejamento. A cadeia de raciocínio foi aplicada só ao agente de planejamento, sem exemplos publicados e sem ablação com e sem ela. A única ablação do artigo é a do RAG, que elevou a validade das respostas do Qwen2.5-32B de 53,75% para 91,3%. Nenhum modelo de raciocínio foi avaliado. O artigo, portanto, não mostra o peso do raciocínio; mostra o peso da memória recuperada.

## Evidência sobre técnicas de prompt

### Exemplos e contexto do ambiente

Em robótica, os ganhos mais sólidos vêm de exemplos e de informação sobre o ambiente no prompt, e diminuem à medida que o modelo fica mais capaz.

Bode et al. compararam combinações de técnicas num ambiente simulado no formato do RoboCup@Home, com funções expostas por chamada de ferramenta e 50 repetições por condição no GPT-3.5 Turbo ([Bode 2024](https://doi.org/10.48550/arXiv.2410.22997)):

- **Busca simples de objeto (GPT-3.5 Turbo):** o sucesso foi de 0,02 sem técnica, 0,22 só com funções adaptativas e 1,00 ao acrescentar um exemplo resolvido. A CoT sem exemplo chegou a 0,46.
- **GPT-4 Turbo:** já resolvia essa tarefa em todas as condições.
- **Tarefas com laço e contagem:** nenhuma combinação passou de 0,20 no GPT-3.5.
- **Conclusão dos autores:** técnicas mais complexas nem sempre aumentam o sucesso. Não há vencedor claro entre CoT e ReAct, e os melhores resultados vieram de juntar raciocínio com um exemplo resolvido.

O ProgPrompt chegou ao mesmo resultado por outro caminho: o prompt lista as ações e os objetos presentes no ambiente e traz exemplos em forma de programa ([Singh 2023](https://doi.org/10.1109/icra48891.2023.10161317)).

- No VirtualHome, com GPT-3, tirar os comentários em linguagem natural e as asserções de verificação reduziu o sucesso de 0,34 para 0,18.
- O prompt equivalente em texto corrido não teve nenhum sucesso.

### Limites da cadeia de raciocínio

A CoT não ensina um procedimento geral; ela funciona quando o exemplo é quase igual ao problema.

Stechly et al. testaram prompts de especificidade crescente no Blocksworld com GPT-4, Claude-3-Opus e GPT-4 Turbo ([Stechly 2024](https://doi.org/10.52202/079017-0917)):

- Num subconjunto simples, o GPT-4 foi de 3,8% sem exemplos para 59,3% com o prompt mais específico.
- Os prompts mais gerais quase não ajudaram, e o ganho sumiu à medida que a pilha crescia além do tamanho mostrado nos exemplos.
- A autoconsistência, que vota entre várias amostras, piorou o desempenho.

A proposta original da CoT ([Wei 2022](https://doi.org/10.48550/arXiv.2201.11903)) (não lido na íntegra) e o ReAct, que intercala raciocínio e ação ([Yao 2022](https://doi.org/10.48550/arXiv.2210.03629)) (não lido na íntegra), são a base desses testes.

### Raciocínio contra cumprimento de instruções

O raciocínio explícito costuma piorar o cumprimento de restrições do prompt. Li et al. avaliaram 15 modelos no IFEval e no ComplexBench ([Li 2025](https://doi.org/10.48550/arXiv.2505.11423)):

- 13 de 14 modelos caíram no IFEval com CoT, e todos caíram no ComplexBench.
- O Llama-3-8B-Instruct foi de 75,2% para 59,0%.
- Os pares com e sem modo de raciocínio (Claude 3.7 Sonnet e o modo Think; DeepSeek-V3 e R1) também perderam um pouco.

A análise de casos indica onde está o efeito:

- **Onde ajuda:** formato, como produzir JSON válido.
- **Onde atrapalha:** o modelo se concentra no conteúdo e esquece restrições simples, ou acrescenta conteúdo que viola o pedido.
- **Mitigação:** decidir por instrução se vale raciocinar recuperou boa parte da perda.

Esse padrão lembra o que aconteceu no piloto: o Qwen3-4B preencheu o cômodo em 47 instruções que não citavam cômodo, apesar da regra no prompt. Essa ligação é inferência minha, não algo que o estudo testou.

### Sensibilidade ao formato e custo da estrutura

O desempenho de um prompt é uma faixa, não um ponto. Sclar et al. mostraram que mudanças de formatação que preservam o sentido alteram a precisão em até 76 pontos no LLaMA-2-13B, e em cerca de 10 pontos em média em mais de 50 tarefas ([Sclar 2023](https://doi.org/10.48550/arXiv.2310.11324)). A sensibilidade persiste com mais exemplos, modelos maiores e ajuste por instrução. Os autores recomendam relatar o intervalo de desempenho em vários formatos plausíveis.

Lee et al. separaram o custo de pedir estrutura do custo de impô-la na decodificação ([Lee 2026](https://doi.org/10.48550/arXiv.2604.03616)):

- Pedir JSON, XML, LaTeX ou Markdown reduziu a precisão de modelos abertos.
- A maior parte da perda vem do pedido no prompt, não da decodificação restrita.
- Exemplos e descrição do esquema não fecharam a diferença.
- Duas saídas recuperaram a maior parte: gerar a resposta livre e reformatá-la numa segunda passada, ou usar raciocínio estendido.
- Os modelos fechados recentes quase não pagaram esse custo.

### Modelos que pensam antes de agir

Em modelos treinados para a robótica, há relato de ganho grande com o modo de pensamento. No Gemini Robotics 1.5, ativá-lo levou a pontuação de progresso em tarefas de vários passos no ALOHA de 0,26 para 0,55 ([Gemini Robotics Team 2025](https://doi.org/10.48550/arXiv.2510.03342)) (não lido na íntegra). Esse resultado vem de um modelo grande, treinado para pensar com ação, e não se transfere diretamente a um LLM pequeno que só interpreta pedidos.

### Síntese para a NARA

O conjunto aponta para três direções:

1. Exemplos e o inventário de objetos no prompt têm a melhor evidência, sobretudo em modelos pequenos.
2. O raciocínio deve ser testado, não presumido: pode ajudar no JSON e atrapalhar nas restrições.
3. Separar raciocinar de formatar é a correção com melhor evidência para modelos abertos que devolvem JSON.

Fica em aberto se esses efeitos, medidos em planejamento de tarefas e em benchmarks de texto, valem para a interpretação de pedidos espaço-temporais curtos, que é a tarefa da NARA. Não foram identificados, nas fontes consultadas, estudos sobre esse tipo de interpretação em cadeira de rodas.

## Testes propostos para a simulação

**Base comum:**
- **Mundo, memória e modelo:** o W1 e a memória congelada do piloto, com o Qwen3-4B como modelo principal.
- **Medida primária:** a exatidão da interpretação. Alvo, cômodo e tempo são comparados com o gabarito, e isso pode ser medido sem navegar.
- **Medidas secundárias:** a recuperação@10 e a meta correta do C6.
- **Navegação:** só na melhor configuração e na linha de base.
- **Instruções:** 60 instruções não bastam. Para a interpretação, um conjunto maior de instruções sintéticas (300, por exemplo) custa pouco no Colab, porque é só texto.

| Teste | Mudança no prompt ou no modelo | Evidência | Hipótese |
|---|---|---|---|
| P0 | Prompt atual, sem exemplos, saída JSON | Linha de base do piloto | — |
| P1 | 3 a 5 exemplos resolvidos, tirados de modelos de frase fora do conjunto de teste | Bode 2024; Singh 2023 | Reduz os cômodos inventados e o "usual" indevido |
| P2 | Inventário de objetos já vistos na memória (das legendas) no prompt | Singh 2023 | Melhora as instruções indiretas (1/12 no piloto) |
| P3 | Raciocínio livre e, numa segunda passada, só a formatação em JSON | Lee 2026; Li 2025 | Recupera precisão sem perder o JSON |
| P4 | Modo de pensamento (Qwen3-4B-Thinking, `[VERIFICAR]` o cartão do modelo) contra o Instruct | Li 2025; Stechly 2024 | Pode piorar as restrições; testar, não presumir |
| P5 | Cinco formatações equivalentes do prompt P0, relatando o intervalo | Sclar 2023 | O resultado de P0 a P4 precisa superar essa faixa |
| P6 | Cada teste com e sem a verificação determinística | Piloto | A verificação reduz a diferença entre prompts |

**Análise:**
- A comparação é pareada por instrução, com McNemar e correção de Holm.
- A melhor configuração deve ser escolhida no conjunto de desenvolvimento e confirmada num conjunto novo, para não repetir o problema da verificação definida depois de ver os dados.
- A latência e o número de tokens devem ser registrados, porque o raciocínio e a segunda passada aumentam o tempo de resposta na cadeira.

## Referências

- Bode, J., Pätzold, B., Memmesheimer, R., Behnke, S. (2024). A comparison of prompt engineering techniques for task planning and execution in service robotics. arXiv:2410.22997. https://doi.org/10.48550/arXiv.2410.22997
- Gemini Robotics Team et al. (2025). Gemini Robotics 1.5: Pushing the frontier of generalist robots with advanced embodied reasoning, thinking, and motion transfer. arXiv:2510.03342. https://doi.org/10.48550/arXiv.2510.03342
- Glocker, M., Hönig, P., Hirschmanner, M., Vincze, M. (2025). LLM-empowered embodied agent for memory-augmented task planning in household robotics. Proc. ARW. https://doi.org/10.34749/3061-0710.2025.9
- Lee, I. Y., D'Antoni, L., Berg-Kirkpatrick, T. (2026). The format tax. COLM 2026; arXiv:2604.03616. https://doi.org/10.48550/arXiv.2604.03616
- Li, X., Yu, Z., Zhang, Z., Chen, X., Zhang, Z. et al. (2025). When thinking fails: The pitfalls of reasoning for instruction-following in LLMs. NeurIPS 2025; arXiv:2505.11423. https://doi.org/10.48550/arXiv.2505.11423
- Sclar, M., Choi, Y., Tsvetkov, Y., Suhr, A. (2023). Quantifying language models' sensitivity to spurious features in prompt design. ICLR 2024; arXiv:2310.11324. https://doi.org/10.48550/arXiv.2310.11324
- Singh, I. et al. (2023). ProgPrompt: Generating situated robot task plans using large language models. Proc. IEEE ICRA. https://doi.org/10.1109/icra48891.2023.10161317
- Stechly, K., Valmeekam, K., Kambhampati, S. (2024). Chain of thoughtlessness? An analysis of CoT in planning. NeurIPS 2024. https://doi.org/10.52202/079017-0917
- Wei, J. et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. arXiv:2201.11903. https://doi.org/10.48550/arXiv.2201.11903
- Yao, S. et al. (2022). ReAct: Synergizing reasoning and acting in language models. arXiv:2210.03629. https://doi.org/10.48550/arXiv.2210.03629

Coverage: as bases IEEE Xplore, Scopus e Web of Science não foram consultadas; a busca usou o índice Lacuna (IA e aprendizado de máquina) e o arXiv. Os artigos que sustentam a conclusão foram lidos em texto completo, exceto os marcados. O artigo de Glocker et al. foi lido por meio de um resumo automático do texto completo. Confira os números no original antes de reutilizá-los.
