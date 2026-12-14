# Proposta A: implementações de embodied RAG e plano de desenvolvimento para a NARA

Levantamento de 11 dez. 2026. Continua `propostas_pd_gipar_memoria_rag.md`. Citações IEEE com numeração própria deste documento. Dados de repositórios lidos nas páginas do GitHub, em cópias de out. a dez. 2026; estrelas e datas mudam, confirme antes de citar.

## Conclusão

Nenhuma implementação pronta serve para ser incorporada aos repositórios do GIPAR. A única de ponta a ponta com ROS 2, o ReMEmbR [1], tem licença NVIDIA de uso não comercial, restrita a pesquisa e avaliação; ela serve como **linha de base executada à parte**, não como código a copiar. O Embodied-RAG [2], o mais próximo da proposta em representação, não publicou código ("code coming soon" no site do projeto). O STAR [3] liberou só o benchmark, sem licença declarada. A recomendação é **implementar o pacote `nara_memory` do zero**, em ROS 2 Jazzy, seguindo a arquitetura do ReMEmbR (memória vetorial com pose e tempo + agente que chama ferramentas) com a hierarquia de cômodos do Embodied-RAG, e montar a pilha só com componentes de licença permissiva (MIT, BSD, Apache 2.0), compatíveis com o GPL-3.0 do `noblenara`.

## 1. Implementações encontradas

### 1.1 Memória embarcada com RAG

| Sistema | Código | Licença | ROS | Componentes | Uso para a NARA |
|---|---|---|---|---|---|
| ReMEmbR [1] | NVIDIA-AI-IOT/remembr, 359 estrelas, 13 commits | NVIDIA License, só não comercial (pesquisa e avaliação) | ROS 2 via rclpy, distribuição não indicada; demo com Isaac ROS no Nova Carter | VILA (legendas), Milvus, LangGraph, Ollama, WhisperTRT | Linha de base C2, rodada à parte; não incorporar ao repositório GPL |
| Glocker et al. [4] | marc1198/chat-hsr, 12 estrelas | Não declarada | ROS 1 (`roslaunch`), robô Toyota HSR | Ollama (Llama 3.1, Gemma 2, Qwen2.5); BGE-M3 + ChromaDB no artigo | Referência para prompts e roteamento; sem licença, não copiar código |
| Embodied-RAG [2] | Não publicado | — | — | Grafo topológico + floresta semântica com GPT-4o | Reimplementar a hierarquia a partir do artigo |
| STAR [3] | ut-amrl/STARBench: só o benchmark, 9 commits | Não declarada | Pontes ROS 1 e ROS 2 para o VirtualHome | Ações `navigate_then_observe`, `detect`, `pick`, `open` | Inspiração para as famílias de instruções; agente não publicado |
| Industrial ReMEmbR [5] | Não encontrado | — | — | Cosmos-Embed1, Milvus, Nemotron-3-Nano-4B | Ideia: indexar embeddings de imagem e legendar só na consulta |
| Affordance RAG [6] | Não encontrado | — | — | Memória hierárquica multimodal | Só o artigo |

### 1.2 Grafos de cena 3D de vocabulário aberto

| Sistema | Código | Licença | ROS | Observação |
|---|---|---|---|---|
| ConceptGraphs [7] | concept-graphs/concept-graphs, cerca de 1,0 mil estrelas | MIT | Não no repositório principal; há repositório separado para o Jackal | Processamento em lote de RGB-D com pose; Grounded-SAM, LLaVA e API da OpenAI; ramo `ali-dev` em tempo real |
| HOV-SG [8] | hovsg/HOV-SG, 554 estrelas | "MIT for academic use"; uso comercial exige contato com os autores | Não | Hierarquia andar-cômodo-objeto; offline, a partir de sequência gravada; Habitat, OpenCLIP ViT-H, SAM |
| DovSG [9] | BJHYZJ/DovSG, 176 estrelas | Pasta `license`, tipo não visível | ROS 1, Ubuntu 20.04 | Atualização local em cenas dinâmicas; testado com RTX 4090 |
| Hydra [10] | MIT-SPARK/Hydra-ROS, 96 estrelas | BSD-2-Clause | ROS 2 Iron e **Jazzy** testados; versão ROS 2 declarada instável | Tem guia preliminar para a **ZED 2i**, a câmera da NARA; segmentação semântica por TensorRT |
| Clio [11] | MIT-SPARK/Clio, 263 estrelas | BSD-2-Clause | ROS 1 | Grafo orientado à tarefa com CLIP; autores relatam queda de desempenho em relação ao artigo |

### 1.3 Motores de RAG e frameworks de agente

| Componente | Código | Licença | O que importa |
|---|---|---|---|
| HippoRAG 2 [12] | OSU-NLP-Group/HippoRAG, 4,1 mil estrelas | MIT | Indexação incremental e remoção; ChromaDB, Milvus ou Qdrant; vLLM local ou endpoint compatível com OpenAI |
| LightRAG [13] | HKUDS/LightRAG, cerca de 41 mil estrelas | MIT | Atualização incremental; Ollama; RAG-Anything (multimodal) incorporado em 2026 |
| RAI [14] | RobotecAI/rai, 596 estrelas | Apache 2.0 | Framework multiagente para ROS 2 Humble e Jazzy; a página não menciona Nav2 nem memória |
| Molmo3-4B [15] | allenai/Molmo3-4B | Apache 2.0 [VERIFICAR no cartão] | Servido por vLLM com plugin; Ai2 recomenda GPU de 16 GB [VERIFICAR] |

Os motores em grafo foram feitos para texto, não para observações com pose. O GraphRAG-Bench indica que eles só compensam em raciocínio de vários passos e custam muito mais tokens que a busca vetorial [16]. Para a NARA, entram como **condição experimental opcional** (HA4), não como base.

## 2. Pilha recomendada

| Camada | Escolha | Alternativa | Motivo |
|---|---|---|---|
| Base | ROS 2 Jazzy, Nav2, Gazebo Harmonic | — | Já é a pilha do `noblenara` |
| Pose | AMCL ou slam_toolbox, TF `map → base_link` | — | Pose da cadeira no instante de cada quadro |
| Banco | ChromaDB (embarcado, sem servidor) | Milvus Lite ou Milvus | Chroma é a escolha de [4]; Milvus é a de [1] e [5] |
| Embedding | Qwen3-VL-Embedding-2B (imagem e texto no mesmo espaço) [17] | Qwen3-Embedding-0.6B sobre legendas [18] | Indexar a imagem dispensa legendar tudo, como em [5] |
| Reordenação | Qwen3-VL-Reranker [17] | Qwen3-Reranker [18] | Ataca o erro de objeto em instruções indiretas do v2 |
| Hierarquia | Cômodos como polígonos sobre o mapa do Nav2 (YAML) | Hydra-ROS [10] | Polígonos manuais são simples e reprodutíveis; Hydra fica para depois |
| Agente | LLM pequeno com chamada de ferramentas, saída em JSON validada | — | Mesmo padrão de [1]; validação de esquema atende à falha relatada em [4] |
| Ancoragem | Molmo3-4B: ponto no objeto e profundidade [15]; profundidade da ZED como verificação | — | Já usado no v2 |
| Meta | Pose de aproximação calculada e checada no costmap, enviada a `NavigateToPose` | — | Contribuição específica da cadeira |

## 3. Arquitetura do `nara_memory`

```
ZED 2i (RGB, profundidade) + TF map→base_link
        │
 [memory_writer]  seleciona quadros-chave (distância, giro, tempo)
        │         grava imagem, pose, horário, cômodo
        ▼
 [memory_store]   ChromaDB: id, t, (x, y, θ), cômodo, embedding da imagem,
        │         legenda opcional
        ▼
 [memory_agent]   LLM com ferramentas: buscar_texto, buscar_por_comodo,
        │         filtrar_por_tempo, ver_observacao → candidatos reordenados
        ▼
 [grounding]      Molmo3 aponta o objeto na imagem candidata → ponto 3D no mapa
        ▼
 [approach_pose]  pose a 0,80 m voltada para o alvo, livre no costmap
        ▼
 Nav2 NavigateToPose
```

Interface ROS 2 proposta: ação `FindAndGo` (meta: instrução em texto; retorno parcial: etapa; resultado: pose, sucesso, id da observação usada como evidência) e serviço `QueryMemory` para perguntas sem navegação. A ação expõe a evidência para a IHM `noblerobotics_hmi` mostrar ao usuário a imagem da memória antes de partir.

Dado o computador do mestrando (3,7 GB de RAM), repetir o fluxo do v2: gravar rosbags no Gazebo, construir a memória e rodar os modelos em lote na GPU (Colab), congelar as respostas e executar os ensaios de navegação depois. A execução embarcada na Jetson AGX Orin vira um objetivo específico separado, com medição de latência média e p95.

## 4. Experimento

| Condição | Memória | Hipótese |
|---|---|---|
| C0 | Sem memória | — |
| C1 | RAG-pose do v2 | — |
| C2 | Réplica ReMEmbR: legendas + embedding de texto + agente [1] | Linha de base forte |
| C3 | Embedding de imagem, sem legendas | HA1 parcial |
| C4 | C3 + cômodos | HA1 |
| C5 | C4 + reordenação | HA3 |
| C6 | C5 + ancoragem 3D com Molmo3 (completa) | HA2 |
| C7 (opcional) | C6 + grafo (LightRAG ou HippoRAG 2) | HA4 |

Cenário: mundo Gazebo com a NARA, de 3 a 5 "dias" simulados com objetos trocados de lugar. Instruções por família, inspiradas no STARBench [3]: classe, atributo, espacial, espaço-temporal ("onde estava ontem") e indireta, congeladas antes de rodar. Métricas: sucesso com o critério do v2 (contorno a 0,80 m, desvio ≤ 35°, 180 s), erro de posição da meta em metros, revocação@k da recuperação, latência e tokens por consulta. Análise pareada por instrução com correção de Holm. Ameaça principal: tudo em simulação; declarar e não generalizar para a cadeira real.

## 5. Etapas

1. **Mundo e dados:** cenas com objetos que mudam, rosbags por "dia", gabarito de posições.
2. **Memória mínima (C3):** `memory_writer` + ChromaDB + busca por texto; testes unitários de pose e tempo.
3. **Linha de base C2:** ReMEmbR rodado à parte, sem incorporar o código, só para pesquisa, conforme a licença.
4. **Agente, cômodos e reordenação (C4, C5).**
5. **Ancoragem e pose de aproximação (C6)** a partir do código do v2.
6. **Ensaios, ablação e estatística.**
7. **Medição na Jetson** (opcional, se o orientador liberar).
8. **Pacote, documentação e artigo.**

## 6. Licenças e propriedade intelectual

- GPL-3.0 do `noblenara` aceita dependências MIT, BSD e Apache 2.0. A licença NVIDIA do ReMEmbR proíbe uso comercial; incorporá-la ao código GPL criaria conflito (inferência minha, a confirmar com o núcleo de inovação do IFBA).
- HOV-SG restringe uso comercial; chat-hsr e STARBench não declaram licença, então o código não deve ser copiado.
- Se o grupo considerar patente ou registro de software do `nara_memory`, consultar o núcleo de inovação antes de publicar o repositório ou o artigo.

## Referências

[1] A. Anwar, J. Welsh, J. Biswas, S. Pouya, and Y. Chang, "ReMEmbR: Building and reasoning over long-horizon spatio-temporal memory for robot navigation," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2025, doi: 10.1109/ICRA55743.2025.11127706. Código: https://github.com/NVIDIA-AI-IOT/remembr

[2] Q. Xie *et al.*, "Embodied-RAG: General non-parametric embodied memory for retrieval and generation," 2024, *arXiv:2409.18313*, doi: 10.48550/arXiv.2409.18313.

[3] T. Chen, S. Kumar, J. Xu, G. Pavlakos, J. Biswas, and R. Martín-Martín, "Searching in space and time: Unified memory-action loops for open-world object retrieval," 2025, *arXiv:2511.14004*, doi: 10.48550/arXiv.2511.14004. Benchmark: https://github.com/ut-amrl/STARBench

[4] M. Glocker, P. Hönig, M. Hirschmanner, and M. Vincze, "LLM-empowered embodied agent for memory-augmented task planning in household robotics," in *Proc. Austrian Robotics Workshop (ARW)*, 2025, doi: 10.34749/3061-0710.2025.9. Código: https://github.com/marc1198/chat-hsr

[5] J. Yammine, M. Wahidi, A. Anwar, Y. Chang, M. Acharya, and A. Rizk, "Industrial ReMEmbR: Scaling spatiotemporal memory to robot fleets," 2026, *arXiv:2610.28624*, doi: 10.48550/arXiv.2610.28624.

[6] R. Korekata, Q. Xie, Y. Bisk, and K. Sugiura, "Affordance RAG: Hierarchical multimodal retrieval with affordance-aware embodied memory for mobile manipulation," 2025, *arXiv:2512.18987*, doi: 10.48550/arXiv.2512.18987.

[7] Q. Gu *et al.*, "ConceptGraphs: Open-vocabulary 3D scene graphs for perception and planning," 2023, *arXiv:2309.16650*, doi: 10.48550/arXiv.2309.16650. Código: https://github.com/concept-graphs/concept-graphs

[8] A. Werby, C. Huang, M. Büchner, A. Valada, and W. Burgard, "Hierarchical open-vocabulary 3D scene graphs for language-grounded robot navigation," in *Proc. Robot.: Sci. Syst. (RSS)*, 2024, doi: 10.15607/RSS.2024.XX.077. Código: https://github.com/hovsg/HOV-SG

[9] Z. Yan *et al.*, "Dynamic open-vocabulary 3D scene graphs for long-term language-guided mobile manipulation," 2024, *arXiv:2410.11989*, doi: 10.48550/arXiv.2410.11989. Código: https://github.com/BJHYZJ/DovSG

[10] N. Hughes, Y. Chang, and L. Carlone, "Hydra: A real-time spatial perception system for 3D scene graph construction and optimization," in *Proc. Robot.: Sci. Syst. (RSS)*, 2022, doi: 10.15607/RSS.2022.XVIII.050. Código ROS 2: https://github.com/MIT-SPARK/Hydra-ROS

[11] D. Maggio *et al.*, "Clio: Real-time task-driven open-set 3D scene graphs," *IEEE Robot. Autom. Lett.*, vol. 9, no. 10, pp. 8921–8928, 2024, doi: 10.1109/LRA.2024.3451395. Código: https://github.com/MIT-SPARK/Clio

[12] B. J. Gutiérrez, Y. Shu, W. Qi, S. Zhou, and Y. Su, "From RAG to memory: Non-parametric continual learning for large language models," 2025, *arXiv:2502.14802*, doi: 10.48550/arXiv.2502.14802. Código: https://github.com/OSU-NLP-Group/HippoRAG

[13] Z. Guo, L. Xia, Y. Yu, T. Ao, and C. Huang, "LightRAG: Simple and fast retrieval-augmented generation," 2024, *arXiv:2410.05779*, doi: 10.48550/arXiv.2410.05779. Código: https://github.com/HKUDS/LightRAG

[14] K. Rachwał *et al.*, "RAI: Flexible agent framework for embodied AI," 2025, *arXiv:2505.07532*, doi: 10.48550/arXiv.2505.07532. Código: https://github.com/RobotecAI/rai

[15] C. D. Kim *et al.*, "Molmo3: Unifying visual grounding and 3D understanding in a fully open vision-language model," Allen Inst. for AI, tech. rep., Dec. 2026. [VERIFICAR: identificador arXiv; lido no arquivo do projeto molmo3.PDF]

[16] Z. Xiang *et al.*, "When to use graphs in RAG: A comprehensive analysis for graph retrieval-augmented generation," 2025, *arXiv:2506.05690*, doi: 10.48550/arXiv.2506.05690.

[17] M. Li *et al.*, "Qwen3-VL-Embedding and Qwen3-VL-Reranker: A unified framework for state-of-the-art multimodal retrieval and ranking," 2026, *arXiv:2601.04720*, doi: 10.48550/arXiv.2601.04720.

[18] Y. Zhang *et al.*, "Qwen3 Embedding: Advancing text embedding and reranking through foundation models," 2025, *arXiv:2506.05176*, doi: 10.48550/arXiv.2506.05176.

## Pendências

- Confirmar no cartão do Hugging Face a licença e os requisitos de memória do Molmo3-4B e do Qwen3-VL-Embedding.
- Não li a página do repositório robotmem (limite do serviço de busca); é um nó ROS 2 de memória de experiência, a avaliar.
- Verificar se o Embodied-RAG publicou código depois da consulta.
- Testar o Hydra-ROS com a ZED 2i antes de decidir pelo grafo automático.
- Decisões do orientador: aceitar a reimplementação em vez de reuso; uso da Jetson; número de "dias" e de instruções.
