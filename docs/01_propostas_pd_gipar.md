# Três propostas de P&D para o GIPAR a partir de Glocker et al. (2025)

Levantamento de 11 dez. 2026 para o mestrado de Marlovich Vaz Dantas (PPGESP/IFBA), em colaboração com o GIPAR. Citações numéricas no padrão IEEE; lista completa ao final e arquivo `referencias_propostas_gipar.bib`. A marca **(n.l.)** indica trabalho não lido na íntegra (só resumo, página do arXiv ou trecho), que não deve sustentar método ou número no texto final sem leitura completa.

## Resumo e recomendação

A proposta mais promissora é a **A, memória espaço-temporal ancorada para a NARA**. Ela continua diretamente o experimento v2, que já mostrou ganho do RAG ancorado sobre o RAG por pose (38 × 14 sucessos em 72 ensaios, H1 confirmada) e apontou a linguagem e a percepção como gargalo. Ataca, ao mesmo tempo, as duas limitações que o próprio artigo-base admite: dificuldade do RAG com histórias longas e consultas implícitas, e a hipótese de que grafos de cena seriam melhores que memória só textual [1]. A **B** (orquestração por MCP com memória de falhas no Camaro) tem a maior contribuição de engenharia para o grupo, mas depende do robô físico, cuja eletrônica está sendo refeita. A **C** (memória do usuário com salvaguarda) tem o maior apelo social, mas exige estudo com pessoas, aprovação ética e mais prazo.

| Critério | A. Memória ancorada (NARA) | B. Orquestração MCP (Camaro) | C. Memória do usuário (NARA) |
|---|---|---|---|
| Continuidade com v2 | Alta: mesmo pipeline, dados e cadeira | Média: reaproveita Nav2 e agentes | Média: retoma H5, não confirmada |
| Viável só em simulação | Sim (Gazebo + Nav2 + lote em GPU) | Parcial; ganha valor no robô real | Parcial; precisa de usuários |
| Risco ético e de segurança | Baixo em simulação | Médio no robô real | Alto: pessoas, LGPD, CEP |
| Lacuna verificável | Memória espaço-temporal com meta de acoplamento seguro para cadeira | Contrato de validação entre agente LLM e Nav2 com memória de falhas | Rotinas do usuário em assistência à mobilidade |
| Contribuição científica | Comparação controlada de representações de memória | Taxonomia e avaliação de validação de ações | Representação de preferências e rotinas |
| Produto para o GIPAR | Pacote ROS 2 de memória e busca por linguagem | Servidor MCP ROS 2/Nav2 e agente | Módulo de perfil do usuário na IHM |

## 1. Artigo-base e lacunas

Glocker et al. [1] propõem um sistema doméstico com três agentes LLM coordenados (roteamento, planejamento de tarefas e base de conhecimento), aprendizagem em contexto sem treino e geração aumentada por recuperação (RAG) [2] sobre o histórico de conversas. Pelo texto completo: cada fragmento da memória é um par pergunta-resposta com carimbo de tempo, indexado com BGE-M3 no ChromaDB e recuperado com top-k = 5; a percepção combina LLaMA3.2-Vision (lista de objetos) e Grounded SAM. Os testes usaram um ambiente doméstico artificial com cinco locais de destino e três cenários, cinco execuções por modelo. Na validade da base de conhecimento, o RAG elevou o Qwen2.5-32B de 53,75% para 91,3%; no planejamento, o Qwen2.5-32B teve 77,2% (estrito) e o LLaMA3.1-8B foi o melhor roteador (92,5%).

As limitações declaradas pelos autores orientam as propostas: o RAG falha com interações repetidas com o mesmo objeto, histórias longas e consultas implícitas; memória baseada em linguagem pode errar mais que grafos de cena; alguns modelos geraram saídas estruturadas inválidas; faltam estudos com usuários. Como trabalhos futuros, citam validação de esquema com novas tentativas, VLM no orquestrador e melhores representações de conhecimento [1].

Três pontos importam para o GIPAR. Primeiro, o robô do artigo manipula objetos parado; a NARA e o Camaro navegam, e a memória precisa produzir uma pose alcançável no Nav2, não só uma resposta textual. Segundo, a memória do artigo guarda conversas, não observações; o robô só "lembra" o que lhe disseram. Terceiro, o experimento é pequeno e de laboratório, sem comparação de representações de memória.

## 2. Contexto do GIPAR

Do registro do projeto (8 e 10 dez. 2026): NARA com ROS 2 Jazzy, Nav2 (SmacPlannerHybrid + MPPI), ZED 2i, RPLIDAR A2 e Jetson AGX Orin 64 GB documentada; Camaro com cinemática Ackermann e eletrônica sendo refeita com ESP32; repositório `LLM` com interpretação por palavras-chave e cliente `NavigateToPose`; IHM do Camaro com Gemini e destinos fixos. No experimento v2 (simulação, 72 ensaios por condição): RAG-ancorado com Molmo3 38, RAG-pose 14, agente com legendas 5; o Qwen3 errou o objeto em 7 de 12 instruções indiretas; dos 324 ensaios com meta correta, só 18 falharam na navegação. A memória de preferências (H5) não mostrou diferença (12 × 12).

## 3. Proposta A: memória ancorada na NARA (recomendada)

**Problema prático.** O usuário da cadeira pede "leve-me até onde deixei a mochila" ou "vamos à mesa onde estava o notebook ontem". Hoje o GIPAR só atende destinos fixos ou palavras-chave.

**Pergunta de pesquisa.** Uma memória que combina observações visuais com tempo, pose e estrutura de cômodos, recuperada por um pipeline RAG híbrido e ancorada em 3D por um VLM com apontamento, aumenta a taxa de sucesso de navegação por instruções espaço-temporais e indiretas em relação à memória vetorial de legendas?

**Estado da arte e posicionamento.** A linha de memória para navegação começou com sistemas que legendam vídeo e guardam a legenda com pose e tempo num banco vetorial, consultado por um agente LLM: o ReMEmbR legenda trechos de 3 s com VILA, indexa com mxbai-embed-large e foi implantado num Nova Carter com Nav2/AMCL e Jetson Orin 32 GB; os próprios autores relatam que o robô confundiu um bebedouro com máquina de refrigerante por erro do legendador quantizado de 3B, e que a memória acumula informação repetida ao longo do tempo [3]. O Embodied-RAG organiza as observações numa "floresta semântica" hierárquica e supera Naive-RAG, GraphRAG e LightRAG em consultas explícitas e implícitas, empatando com o GraphRAG em consultas globais, mas assume planejador local perfeito e não trata objetos que mudam de lugar [4]. O STAR trata busca no tempo (memória) e no espaço (ação física) como um único laço de decisão; no Tiago real, 54 tarefas, superou a recuperação temporal em parte das famílias e empatou em outras [5]. O STaR [6] (n.l.), a memória retrospectiva de vocabulário aberto [7] (n.l.) e o Affordance RAG, com recuperação multimodal hierárquica para manipulação móvel [8] (n.l.), seguem a mesma direção. A segunda linha usa grafos de cena 3D de vocabulário aberto: ConceptGraphs [9] (n.l.), HOV-SG, com hierarquia andar-cômodo-objeto [10] (n.l.), DovSG, que atualiza o grafo localmente em cenas dinâmicas [11] (n.l.), e SayPlan, que usa o grafo para planejamento em larga escala [12] (n.l.). A Industrial ReMEmbR [13] mostra que gerar legendas a cada escrita é caro e que guardar embeddings de vídeo e decodificar só na consulta reduz o custo, com ganho pequeno de revocação (22,9% para 24,6%).

**Lacuna candidata.** Os estudos [3], [4], [5] avaliam memória em robôs de serviço genéricos (Nova Carter, Tiago, drones e quadrúpedes) com metas dadas como posição do objeto ou da observação; não foram identificados, nas bases e no período consultados, trabalhos que avaliem memória espaço-temporal em cadeira de rodas, em que a meta precisa ser uma pose de aproximação segura para o passageiro, nem que comparem, nas mesmas condições, memória vetorial de legendas, grafo de cena e memória híbrida com ancoragem 3D por VLM. A busca de refutação ("wheelchair" + memória de longo prazo + LLM) retornou trabalhos sobre cadeira com LLM voltados a navegação social [14] (n.l.) e ajuste de parâmetros do planejador [15] (n.l.), sem memória de objetos; em robótica assistiva, o Guide-LLM usa mapa topológico em texto para guiar pessoas com deficiência visual [16] (n.l.). Confirmar nas bases da seção 7 antes de afirmar.

**Solução proposta (artefato).** Pacote ROS 2 `nara_memory` com três camadas: (1) registro contínuo de quadros-chave da ZED 2i com pose (AMCL/SLAM) e tempo; (2) índice híbrido: embeddings multimodais [17] (n.l.) ou de texto [18] (n.l.) com filtros de tempo e região, mais um grafo leve cômodo-móvel-objeto; (3) consulta por agente com ferramentas (buscar por texto, por região, por intervalo de tempo), reordenação [17], [18] e ancoragem 3D do alvo com o Molmo3 (apontamento e profundidade) [19] para gerar a pose de acoplamento enviada ao `NavigateToPose`.

**Hipóteses (fixar antes dos dados).** HA1: memória híbrida > memória vetorial de legendas (estilo [3]) na taxa de sucesso. HA2: a ancoragem 3D com Molmo3 reduz o erro de posição da meta em relação à pose da observação. HA3: a reordenação reduz os erros de objeto em instruções indiretas (o gargalo do v2). HA4: o grafo só traz ganho nas consultas com raciocínio em vários passos, como sugere o GraphRAG-Bench [20].

**Avaliação.** Gazebo com o modelo da NARA, cenas com objetos que mudam de lugar entre "dias" simulados; conjunto de instruções por família (classe, atributo, espacial, espaço-temporal, indireta), congelado antes, em formato inspirado no NaVQA [3] e no STARBench [5]. Métricas: sucesso com o critério já usado (contorno a 0,80 m, desvio ≤ 35°, 180 s), erro de posição da meta, revocação@k da recuperação, latência por consulta e tokens. Linhas de base: sem memória, RAG-pose, réplica estilo ReMEmbR, Embodied-RAG simplificado. Ablação por camada. Estatística pareada por alvo com correção de Holm, como no v2.

**Contribuições.** Aplicada: busca de objetos e lugares por linguagem para a cadeira, integrada ao Nav2 do grupo. Científica: comparação controlada de representações de memória para navegação com meta de acoplamento, com dados e código abertos.

**Riscos.** Diferença sim-real (declarar tudo como simulação); custo de GPU (Colab, como no v2, ou Jetson após medir latência); dependência de um único modelo de apontamento.

## 4. Proposta B: orquestração MCP no Camaro

**Problema prático.** O Camaro faz entregas internas com destinos fixos. Portas fechadas, corredores bloqueados e pedidos ambíguos derrubam a missão, e nada do que aconteceu é reaproveitado na próxima entrega.

**Pergunta de pesquisa.** Um contrato explícito de validação entre o agente LLM e o Nav2 (esquema, pré-condições, verificação do mapa), somado a uma memória episódica de falhas recuperada por RAG, reduz falhas de execução e intervenções humanas em relação a um agente LLM com chamada direta de ferramentas?

**Estado da arte e posicionamento.** As pontes entre LLM e ROS evoluíram de agentes ReAct com ferramentas fixas, como o ROSA [21] (n.l.), para camadas que expõem o grafo ROS 2 como ferramentas MCP, como RoboNeuron [22] (n.l.), ROSClaw [23] (n.l.) e uma integração MCP com SLAM e navegação [24] (n.l.); há ainda servidor MCP para analisar rosbags em linguagem natural [25] (n.l.), útil para diagnosticar falhas. O SAS, publicado em *Robotics and Autonomous Systems*, é o trabalho mais próximo do GIPAR: ROS 2 Jazzy e Nav2 em dois robôs com Raspberry Pi 5, um qwen3.5:4b quantizado via Ollama numa estação, uma cascata que tenta resolver o destino de forma determinística antes de chamar o VLM e uma memória que promove associações instrução-destino recorrentes e as reutiliza noutro robô; em 216 ciclos, 112 foram resolvidos sem o VLM, e num desafio selado de 28 instruções 17 resultados foram aceitáveis [26]. Os autores advertem que a promoção mede estabilidade das respostas, não sua correção, e que o estudo cobre um único ambiente [26]. O MemoGuard [27] (n.l.) mostra o risco de reutilizar memória episódica sem validar a ação no estado atual. Em replanejamento, CoMuRoS [28] (n.l.), REPAIR [29] (n.l.) e InteLiPlan [30] (n.l.) tratam eventos, ajuda humana sob demanda e recuperação de falhas. O artigo-base já registrava saídas estruturadas inválidas como causa de falha [1].

**Lacuna candidata.** Os estudos [22], [23], [24], [26] propõem pontes e contratos, mas não foram identificadas avaliações que isolem, com ablação, o efeito da validação de esquema, das pré-condições e da memória de falhas sobre o sucesso de missões de entrega com Nav2. Confirmar com busca específica (seção 7).

**Solução proposta.** Servidor MCP para ROS 2 com ferramentas tipadas (`navigate_to`, `get_map_region`, `check_door`, `report_failure`), agentes como em [1] (roteador, planejador, memória) e um validador entre agente e Nav2. Memória de falhas: (local, hora, causa, ação de recuperação, resultado), recuperada por similaridade e filtrada por validade atual, na linha do MemoGuard [27]. Primeiro no Gazebo com o modelo do `noblecamaro`; depois no robô, quando a eletrônica estiver pronta.

**Avaliação.** Missões de entrega com perturbações injetadas (porta fechada, corredor bloqueado, destino ambíguo). Métricas: sucesso de missão, intervenções humanas, chamadas inválidas, tempo, tokens e latência. Ablação: sem validador, sem memória, sem cascata determinística.

**Contribuições.** Aplicada: interface única para NARA e Camaro, que substitui as palavras-chave do repositório `LLM`. Científica: medida do efeito de cada camada de validação e da memória de falhas.

**Riscos.** Dependência do robô físico; alto número de variáveis; avaliação com LLM de terceiros pode mudar com versões (fixar versões e sementes).

## 5. Proposta C: memória do usuário

**Problema prático.** Usuários de cadeira têm rotinas e preferências (rota que evita rampa íngreme, lugar habitual na sala de aula, horário da fisioterapia). Repetir tudo a cada comando aumenta a carga.

**Pergunta de pesquisa.** Um perfil do usuário em grafo de conhecimento, separado da memória episódica, melhora a interpretação de pedidos subespecificados que dependem de rotinas, sem aceitar pedidos que violem regras de segurança?

**Estado da arte e posicionamento.** O MEMENTO, aceito no ICLR 2026, mostrou em simulação (Habitat 3.0, 438 episódios) que agentes LLM lembram bem o significado pessoal de objetos mas falham ao aplicar padrões sequenciais do usuário; que recuperar mais memórias piora o desempenho; e que um perfil hierárquico em grafo, separado da memória episódica, melhora os resultados [31]. Isso ajuda a explicar a H5 não confirmada no v2. O TidyBot resume poucos exemplos de preferência em regras gerais com um LLM [32] (n.l.), e o Polar organiza interações em grafo multimodal com memória semântica e episódica [33] (n.l.). Mem0 [34] (n.l.) e A-MEM [35] (n.l.) são gerenciadores de memória de agentes conversacionais, não corporificados. Para segurança, o RoboGuard contextualiza regras de segurança no ambiente e corrige planos inseguros [36] (n.l.).

**Lacuna candidata.** Os estudos [31], [32], [33] avaliam personalização em casas simuladas e com manipulação; não foram identificados trabalhos sobre rotinas de usuários em assistência à mobilidade com salvaguarda explícita.

**Avaliação.** Fase 1 em simulação, com perfis sintéticos e pedidos congelados. Fase 2 com usuários, só após aprovação do comitê de ética e adequação à LGPD: SUS, NASA-TLX, sucesso na tarefa, taxa de pedidos inseguros bloqueados e falsos bloqueios.

**Contribuições.** Aplicada: módulo de perfil na IHM `noblerobotics_hmi`. Científica: representação de rotinas para assistência à mobilidade.

**Riscos.** Prazo do CEP; recrutamento; dados sensíveis de saúde.

## 6. Pipeline RAG e modelos

Escolha por componente, a decidir com o orientador. A regra geral vem do GraphRAG-Bench: o RAG vetorial simples empata ou supera o GraphRAG na recuperação de fatos simples, e os métodos em grafo só compensam em raciocínio complexo e sumarização, com custo de prompt de 10³ (HippoRAG 2) a 4×10⁴ tokens (GraphRAG global) contra cerca de 900 do RAG vetorial [20].

| Componente | Opções | Observação |
|---|---|---|
| Embedding de texto | Qwen3-Embedding 0,6B/4B/8B [18] (n.l.); BGE-M3 (linha de base de [1]) | Apache 2.0; 0,6B cabe com folga na Jetson |
| Embedding multimodal | Qwen3-VL-Embedding [17] (n.l.); ColPali para documentos [37] (n.l.) | Permite indexar imagem sem legenda, como em [13] |
| Reordenação | Qwen3-Reranker [18] (n.l.); Qwen3-VL-Reranker [17] (n.l.) | Candidata para HA3 |
| Estrutura | Vetorial + filtros de tempo/pose [3]; floresta semântica [4]; grafo de cena [9], [10]; HippoRAG 2 [38] (n.l.); LightRAG [39] (n.l.); GraphRAG [40] (n.l.) | Grafo só onde [20] indica ganho |
| Laço de consulta | Agente com ferramentas (ReMEmbR [3], STAR [5]); cascata determinística [26] | O STAR une busca no tempo e no espaço |
| Gerência de memória | Mem0 [34], A-MEM [35], KARMA [41] (n.l.); perfil em grafo [31] | Esquecimento e consolidação são lacunas comuns |
| VLM de ancoragem | Molmo3 4B/8B [19]; Molmo2 [42] (n.l.); Qwen3-VL [43] (n.l.) | Molmo3 já usado no v2 |
| LLM do agente | Qwen3/Qwen3.5 pequenos (o SAS usou qwen3.5:4b [26]); Qwen4-35B-A3B e Gemma 4 [VERIFICAR nos cartões dos modelos] | Testar chamada de ferramentas e JSON |
| Banco vetorial | ChromaDB [1]; Milvus [13] | Milvus se houver frota NARA + Camaro |
| Ponte ROS 2 | MCP [22], [23], [24]; ROSA [21] | MCP facilita trocar o LLM |
| Execução embarcada | Jetson AGX Orin: [44], [45], [46] (n.l.) | Medir latência média e p95 na Orin 64 GB |

Sobre os modelos de linguagem mais recentes: páginas de notícias e blogs informam o lançamento do Qwen4-35B-A3B em 3 ou 4 dez. 2026, sob Apache 2.0, com cerca de 3B parâmetros ativos, e do Gemma 4 em abril de 2026. Não são fontes citáveis; confirmar no cartão do modelo no Hugging Face antes de usar e fixar a revisão, como foi feito com o Molmo3 no v2.

## 7. Strings de busca

Scopus, IEEE Xplore, Web of Science e ACM DL não foram consultadas diretamente. Strings sugeridas (adaptar sintaxe):

- A: `("mobile robot*" OR wheelchair OR "service robot*") AND (memory OR "scene graph*") AND ("retrieval-augmented" OR RAG OR "vector database") AND ("language model*" OR LLM OR VLM) AND (navigation OR "object search")`, 2022–2026.
- B: `("ROS 2" OR ROS2 OR Nav2) AND ("language model*" OR LLM) AND (agent* OR "tool calling" OR "Model Context Protocol" OR MCP) AND (failure OR recovery OR validation OR replanning)`, 2023–2026.
- C: `(wheelchair OR "assistive robot*" OR "mobility aid") AND (personaliz* OR preference* OR routine*) AND (memory OR "knowledge graph") AND ("language model*" OR LLM)`, 2022–2026.
- Brasil: BDTD e SciELO com `cadeira de rodas inteligente AND (linguagem natural OR LLM)`; anais do LARS/SBR, CBA e SBAI.

## Referências

[1] M. Glocker, P. Hönig, M. Hirschmanner, and M. Vincze, "LLM-empowered embodied agent for memory-augmented task planning in household robotics," in *Proc. Austrian Robotics Workshop (ARW)*, 2025, doi: 10.34749/3061-0710.2025.9. [Preprint: arXiv:2504.21716]

[2] P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," 2020, *arXiv:2005.11401*, doi: 10.48550/arXiv.2005.11401. [Nota do arXiv: Accepted at NeurIPS 2020]

[3] A. Anwar, J. Welsh, J. Biswas, S. Pouya, and Y. Chang, "ReMEmbR: Building and reasoning over long-horizon spatio-temporal memory for robot navigation," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2025, doi: 10.1109/ICRA55743.2025.11127706.

[4] Q. Xie *et al.*, "Embodied-RAG: General non-parametric embodied memory for retrieval and generation," 2024, *arXiv:2409.18313*, doi: 10.48550/arXiv.2409.18313. [Nota do arXiv: Web: https://quanting-xie.github.io/Embodied-RAG-web/]

[5] T. Chen, S. Kumar, J. Xu, G. Pavlakos, J. Biswas, and R. Martín-Martín, "Searching in space and time: Unified memory-action loops for open-world object retrieval," 2025, *arXiv:2511.14004*, doi: 10.48550/arXiv.2511.14004.

[6] M. Yuan, H. Zhang, M. Mohammadi, R. Li, J. Shan, and S. L. Waslander, "STaR: Scalable task-conditioned retrieval for long-horizon multimodal robot memory," 2026, *arXiv:2602.09255*, doi: 10.48550/arXiv.2602.09255.

[7] J. Wang, Z. Xue, C. Jizhuo, P. Shiqi, and H. Soh, "Retrospective open-vocabulary memory for long-term object search," 2026, *arXiv:2610.00330*, doi: 10.48550/arXiv.2610.00330. [Nota do arXiv: 25 pages, 5 figures]

[8] R. Korekata, Q. Xie, Y. Bisk, and K. Sugiura, "Affordance RAG: Hierarchical multimodal retrieval with affordance-aware embodied memory for mobile manipulation," 2025, *arXiv:2512.18987*, doi: 10.48550/arXiv.2512.18987. [Nota do arXiv: Accepted to IEEE RA-L, with presentation at ICRA 2026]

[9] Q. Gu *et al.*, "ConceptGraphs: Open-vocabulary 3D scene graphs for perception and planning," 2023, *arXiv:2309.16650*, doi: 10.48550/arXiv.2309.16650.

[10] A. Werby, C. Huang, M. Büchner, A. Valada, and W. Burgard, "Hierarchical open-vocabulary 3D scene graphs for language-grounded robot navigation," in *Proc. Robot.: Sci. Syst. (RSS)*, 2024, doi: 10.15607/RSS.2024.XX.077.

[11] Z. Yan *et al.*, "Dynamic open-vocabulary 3D scene graphs for long-term language-guided mobile manipulation," 2024, *arXiv:2410.11989*, doi: 10.48550/arXiv.2410.11989. [Nota do arXiv: Accepted by IEEE Robotics and Automation Letters (RA-L), 2025]

[12] K. Rana, J. Haviland, S. Garg, J. Abou-Chakra, I. Reid, and N. Suenderhauf, "SayPlan: Grounding large language models using 3D scene graphs for scalable robot task planning," 2023, *arXiv:2307.06135*, doi: 10.48550/arXiv.2307.06135. [Nota do arXiv: Accepted for oral presentation at the Conference on Robot Learning (CoRL), 2023.]

[13] J. Yammine, M. Wahidi, A. Anwar, Y. Chang, M. Acharya, and A. Rizk, "Industrial ReMEmbR: Scaling spatiotemporal memory to robot fleets," 2026, *arXiv:2610.28624*, doi: 10.48550/arXiv.2610.28624.

[14] Y. Zhang, S. Y. Mehra, B. S. Duerstock, and J. P. Wachs, "SAATT Nav: a socially aware autonomous transparent transportation navigation framework for wheelchairs," 2026, *arXiv:2603.13698*, doi: 10.48550/arXiv.2603.13698. [Nota do arXiv: 8 pages, 4 figures, 2 tables, 1 algorithm. Submitted to IROS 2026]

[15] Y. Wang, Z. Fang, L. Zhao, and W. Chen, "Learning to tune like an expert: Interpretable and scene-aware navigation via MLLM reasoning and CVAE-based adaptation," 2025, *arXiv:2507.11001*, doi: 10.48550/arXiv.2507.11001.

[16] S. Song, S. Kodagoda, A. Gunatilake, M. G. Carmichael, K. Thiyagarajan, and J. Martin, "Guide-LLM: An embodied LLM agent and text-based topological map for robotic guidance of people with visual impairments," 2024, *arXiv:2410.20666*, doi: 10.48550/arXiv.2410.20666.

[17] M. Li *et al.*, "Qwen3-VL-Embedding and Qwen3-VL-Reranker: A unified framework for state-of-the-art multimodal retrieval and ranking," 2026, *arXiv:2601.04720*, doi: 10.48550/arXiv.2601.04720.

[18] Y. Zhang *et al.*, "Qwen3 Embedding: Advancing text embedding and reranking through foundation models," 2025, *arXiv:2506.05176*, doi: 10.48550/arXiv.2506.05176.

[19] C. D. Kim *et al.*, "Molmo3: Unifying visual grounding and 3D understanding in a fully open vision-language model," Allen Inst. for AI, tech. rep., Dec. 2026. [VERIFICAR: identificador arXiv e data exata; lido no arquivo do projeto molmo3.PDF]

[20] Z. Xiang *et al.*, "When to use graphs in RAG: A comprehensive analysis for graph retrieval-augmented generation," 2025, *arXiv:2506.05690*, doi: 10.48550/arXiv.2506.05690. [Nota do arXiv: All resources and analyses are collected at https://github.com/GraphRAG-Bench/GraphRAG-Benchmark]

[21] R. Royce *et al.*, "Enabling novel mission operations and interactions with ROSA: The robot operating system agent," 2024, *arXiv:2410.06472*, doi: 10.48550/arXiv.2410.06472. [Nota do arXiv: Preprint. Accepted at IEEE Aerospace Conference 2025, 16 pages, 12 figures]

[22] W. Guan, Q. Hu, H. Xi, C. Zhang, A. Li, and J. Cheng, "RoboNeuron: A middle-layer infrastructure for agent-driven orchestration in embodied AI," 2025, *arXiv:2512.10394*, doi: 10.48550/arXiv.2512.10394.

[23] I. S. Cardenas, M. A. Arnett, N. C. Yeo, L. Sah, and J. Kim, "ROSClaw: An OpenClaw ROS 2 framework for agentic robot control and interaction," 2026, *arXiv:2603.26997*, doi: 10.48550/arXiv.2603.26997.

[24] J. Lee, J. Park, and W. Kim, "Spatial and semantic reasoning for LLM-driven robot navigation via MCP," 2026, *arXiv:2609.27340*, doi: 10.48550/arXiv.2609.27340.

[25] L. Fu, S. Salimpour, L. Militano, H. Edelman, J. P. Queralta, and G. Toffetti, "ROSBag MCP server: Analyzing robot data with LLMs for agentic embodied AI applications," 2025, *arXiv:2511.03497*, doi: 10.48550/arXiv.2511.03497.

[26] B. F. Abaza, A. Staicu, and C. V. Doicin, "A semantic autonomy framework for VLM-integrated indoor mobile robots: Hybrid deterministic reasoning and cross-robot adaptive memory," *Robot. Auton. Syst.*, vol. 207, art. no. 105822, 2027, doi: 10.1016/j.robot.2026.105822.

[27] R. Bhattacharjya, H. Ju, S. Wu, E. Bozorgzadeh, and N. Dutt, "MemoGuard: An adaptive runtime for guarding against memory traps in communication-limited robot navigation," 2026, *arXiv:2607.15589*, doi: 10.48550/arXiv.2607.15589. [Nota do arXiv: Paper accepted at IEEE/ACM ESWEEK (CODES) 2026. Authors' version posted for personal use and not for redistrib]

[28] S. Borate, B. R. B, V. Pardeshi, and M. Vadali, "LLM-based generalizable hierarchical task planning and execution for heterogeneous robot teams with event-driven replanning," 2025, *arXiv:2511.22354*, doi: 10.48550/arXiv.2511.22354. [Nota do arXiv: full version of this short paper is accepted at Frontiers in Robotics and AI Journal]

[29] S. Hasegawa, A. Taniguchi, L. E. Hafi, G. A. G. Ricardez, and T. Taniguchi, "On-demand human assistance for task continuation under physical action failures in LLM-based planning," 2026, *arXiv:2603.28156*, doi: 10.48550/arXiv.2603.28156. [Nota do arXiv: Under review. Project page is https://emergentsystemlabstudent.github.io/REPAIR/]

[30] K. T. Ly, K. Lu, and I. Havoutis, "InteLiPlan: An interactive lightweight LLM-based planner for domestic robot autonomy," 2024, *arXiv:2409.14506*, doi: 10.48550/arXiv.2409.14506.

[31] T. Kwon *et al.*, "Embodied agents meet personalization: Investigating challenges and solutions through the lens of memory utilization," 2025, *arXiv:2505.16348*, doi: 10.48550/arXiv.2505.16348. [Nota do arXiv: Accepted at ICLR 2026]

[32] J. Wu *et al.*, "TidyBot: Personalized robot assistance with large language models," *Auton. Robots*, vol. 47, no. 8, 2023, doi: 10.1007/s10514-023-10139-z.

[33] J. Lee, C. Park, and D. Lee, "Personalizing embodied multimodal large language model agents over long-term user interactions," 2026, *arXiv:2605.26256*, doi: 10.48550/arXiv.2605.26256.

[34] P. Chhikara, D. Khant, S. Aryan, T. Singh, and D. Yadav, "Mem0: Building production-ready AI agents with scalable long-term memory," 2025, *arXiv:2504.19413*, doi: 10.48550/arXiv.2504.19413.

[35] W. Xu, Z. Liang, K. Mei, H. Gao, J. Tan, and Y. Zhang, "A-MEM: Agentic memory for LLM agents," 2025, *arXiv:2502.12110*, doi: 10.48550/arXiv.2502.12110. [Nota do arXiv: Advances in Neural Information Processing Systems (NeurIPS 2025)]

[36] Z. Ravichandran, A. Robey, V. Kumar, G. J. Pappas, and H. Hassani, "Safety guardrails for LLM-enabled robots," 2025, *arXiv:2503.07885*, doi: 10.48550/arXiv.2503.07885.

[37] M. Faysse *et al.*, "ColPali: Efficient document retrieval with vision language models," 2024, *arXiv:2407.01449*, doi: 10.48550/arXiv.2407.01449. [Nota do arXiv: Published as a conference paper at ICLR 2025]

[38] B. J. Gutiérrez, Y. Shu, W. Qi, S. Zhou, and Y. Su, "From RAG to memory: Non-parametric continual learning for large language models," 2025, *arXiv:2502.14802*, doi: 10.48550/arXiv.2502.14802. [Nota do arXiv: ICML 2025. Code and data are available at: https://github.com/OSU-NLP-Group/HippoRAG]

[39] Z. Guo, L. Xia, Y. Yu, T. Ao, and C. Huang, "LightRAG: Simple and fast retrieval-augmented generation," 2024, *arXiv:2410.05779*, doi: 10.48550/arXiv.2410.05779.

[40] D. Edge *et al.*, "From local to global: A graph RAG approach to query-focused summarization," 2024, *arXiv:2404.16130*, doi: 10.48550/arXiv.2404.16130.

[41] Z. Wang *et al.*, "KARMA: Augmenting embodied AI agents with long-and-short term memory systems," 2024, *arXiv:2409.14908*, doi: 10.48550/arXiv.2409.14908.

[42] C. Clark *et al.*, "Molmo2: Open weights and data for vision-language models with video understanding and grounding," 2026, *arXiv:2601.10611*, doi: 10.48550/arXiv.2601.10611. [Nota do arXiv: Updated first authors]

[43] S. Bai *et al.*, "Qwen3-VL technical report," 2025, *arXiv:2511.21631*, doi: 10.48550/arXiv.2511.21631. [Nota do arXiv: 42 pages]

[44] J. Park, P. Kim, and D. Ko, "Real-time open-vocabulary perception for mobile robots on edge devices: A systematic analysis of the accuracy-latency trade-off," *Front. Robot. AI*, 2025, doi: 10.3389/frobt.2025.1693988. [VERIFICAR: volume e número do artigo]

[45] H. Shin, C. Kim, R. Kim, H. Yoo, and J. Kim, "Rethinking small VLM quantization: From component-wise analysis to hardware-aware edge deployment," 2026, *arXiv:2607.08029*, doi: 10.48550/arXiv.2607.08029. [Nota do arXiv: 14 pages. Accepted at the ICML 2026 Workshop on Hypothesis Testing]

[46] J. Williams, K. D. Gupta, R. George, and M. Sarkar, "LiteVLA-Edge: Quantized on-device multimodal control for embedded robotics," 2026, *arXiv:2603.03380*, doi: 10.48550/arXiv.2603.03380.

## Pendências

- Ler na íntegra, antes de redigir, os trabalhos marcados (n.l.) que sustentarem a proposta escolhida; para A, prioritariamente [7], [9], [10], [11], [12], [17], [18]; para B, [22], [23], [24], [27]; para C, [32], [33], [36].
- Confirmar o identificador e a data do relatório do Molmo3 [19] e o volume do artigo [44].
- Confirmar no cartão do modelo os dados do Qwen4-35B-A3B e do Gemma 4 antes de citar.
- Executar as strings da seção 7 nas bases via Portal de Periódicos da CAPES e exportar os resultados para a triagem.
- Decisões do orientador: escolha da proposta; uso da Jetson AGX Orin; se o Nav2 já roda em algum robô físico; para C, submissão ao CEP.
