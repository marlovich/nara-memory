# Proposta A: reaproveitamento para transferir à NARA real e número de dias simulados

Complemento de `proposta_A_implementacoes_embodied_rag.md`, 11 dez. 2026. Cálculos em `tamanho_amostra_mcnemar.csv`.

## Conclusão

Para que o que passar na simulação funcione na cadeira real, o `nara_memory` deve rodar **o mesmo código, com os mesmos tópicos, quadros e parâmetros** nos dois mundos, e a simulação deve ser **uma réplica do laboratório real**. Isso, porém, não basta: a percepção (VLM e embeddings) é a parte que a simulação valida pior, porque a imagem do Gazebo não é a da ZED 2i. Por isso o plano valida essa camada em **rosbags reais da NARA**, gravados com a cadeira empurrada ou teleoperada, sem navegação autônoma. A navegação continua validada no Gazebo e termina com um piloto curto na cadeira real, sem passageiro.

Recomendo **7 dias simulados por mundo, em 2 mundos, com 200 instruções congeladas** (100 por mundo). Os 7 dias vêm das famílias de instruções temporais; as 200 instruções, da análise de poder. Somam-se **2 dias reais** de gravação no laboratório, com cerca de 60 instruções, para medir a diferença entre simulação e realidade.

## 1. O que reaproveitar

| Componente | Origem | Licença | Papel na transferência |
|---|---|---|---|
| Modelo, sensores, Nav2 e *launch* da NARA | `noblenara` (`nara-sim` e `nara-main`) | GPL-3.0 | O mesmo robô e os mesmos parâmetros nos dois mundos |
| Código do v2: ancoragem com Molmo3, pose de aproximação, critério de sucesso, lote no Colab, estatística por alvo | Do mestrando | — | Já testado em simulação; vira os nós `grounding` e `approach_pose` |
| Driver da ZED 2i | Stereolabs `zed_ros2_wrapper` | [VERIFICAR] | Define os nomes de tópico que a simulação deve imitar |
| Localização e segurança | slam_toolbox ou AMCL; *collision monitor* do Nav2 | Pacotes oficiais do ROS 2 | O mapa real gera o mundo simulado e os polígonos de cômodos |
| Banco e modelos | ChromaDB; Qwen3-Embedding [1]; Molmo3 [2] | Apache 2.0 [VERIFICAR Chroma] | Rodam igual em Colab, PC ou Jetson |
| ReMEmbR [3] | NVIDIA-AI-IOT/remembr | Não comercial | Só linha de base, executada à parte |
| Hydra-ROS [4] | MIT-SPARK | BSD-2 | Opcional; tem guia para a ZED 2i |
| Famílias de tarefas | STARBench [5] | Sem licença declarada | Só o desenho das famílias; nenhum código |

### Ajustes obrigatórios para a simulação valer na cadeira

1. **Desfazer as adaptações do v2.** O v2 usou ré permitida, 0,6 m/s, monitor de colisão desligado e obstáculos altos inseridos no mapa. Com isso, um sucesso simulado não diz nada sobre a cadeira real. O novo experimento deve usar os limites de velocidade e aceleração da `nara-main`, o monitor de colisão ligado e obstáculos vistos pelos sensores (camada de obstáculos com RPLIDAR e profundidade da ZED). [VERIFICAR os valores em `doc/Cadeira.md`, que ainda não li.]
2. **Mesma interface.** O nó só consome `sensor_msgs/Image`, `CameraInfo`, profundidade, TF `map → base_link` e a ação `NavigateToPose`. A simulação publica com os mesmos nomes do driver real (por *remap*); a única diferença entre `nara_sim.yaml` e `nara_real.yaml` é `use_sim_time` e o ruído dos sensores.
3. **Mesma câmera.** Resolução e intrínsecos da câmera simulada copiados do `CameraInfo` calibrado da ZED 2i real; ruído na profundidade.
4. **Mesmo lugar.** Construir o mundo W1 a partir do mapa real do laboratório do GIPAR (slam_toolbox), com móveis nas mesmas posições. Polígonos de cômodos e poses de aproximação valem para os dois.
5. **Iluminação variável** por "dia" (manhã e tarde), para não validar o VLM numa luz única.
6. **Quadros-chave por deslocamento e giro**, não por tempo, para não depender da velocidade da cadeira.
7. **Modelos congelados** por revisão e *hash*, como no v2.

## 2. Validação em quatro níveis

| Nível | Onde | O que valida | Tamanho | Tipo de conclusão |
|---|---|---|---|---|
| S1 | Gazebo, mundos W1 e W2 | Memória + navegação; hipóteses HA1 a HA4 | 200 instruções × 8 condições | Teste de hipótese |
| R1 | Rosbags reais da NARA, sem movimento autônomo | Recuperação e ancoragem com imagens reais; diferença sim-real | 2 dias reais, cerca de 60 instruções | Estimativa com IC 95% |
| R2 | Jetson AGX Orin reproduzindo os rosbags | Latência média e p95, memória ocupada | Todas as consultas de R1 | Verificação de requisito |
| R3 | Cadeira real, sem passageiro | Ciclo completo instrução → meta | Cerca de 20 ensaios | Demonstração, não inferência |

R1 é o elo que falta entre simulação e realidade. Com a cadeira empurrada ou teleoperada pelo laboratório, grava-se ZED, RPLIDAR, odometria e TF; as posições dos objetos são medidas com trena ou marcadores. Não é preciso Nav2 na cadeira física, que, segundo a documentação lida, ainda não o tem. Como o W1 replica o laboratório, as mesmas instruções rodam em S1 e em R1, e a diferença entre as duas taxas de acerto da recuperação mede o efeito da imagem real.

R3 exige, **antes**, análise de risco, parada de emergência, limite de velocidade e área isolada. Começar sem ninguém na cadeira (com lastro); um ocupante, mesmo pesquisador, pode exigir avaliação ética.

## 3. Quantas instruções

As condições são comparadas nas mesmas instruções, então o teste adequado é o de McNemar pareado, como no v2. O número necessário depende do efeito que se quer detectar (Δ) e da proporção de instruções em que as duas condições discordam (ψ):

| Δ (diferença de sucesso) | ψ (discordância) | n com α = 0,05 | n com α = 0,0125 (Holm, 4 hipóteses) |
|---|---|---|---|
| 0,10 | 0,30 | 234 | 332 |
| 0,15 | 0,20 | 68 | 97 |
| 0,15 | 0,30 | 103 | 146 |
| 0,15 | 0,40 | 138 | 196 |
| 0,20 | 0,30 | 57 | 81 |

Poder de 80%, fórmula aproximada do McNemar. Conferindo por simulação com o teste exato no ponto Δ = 0,15, ψ = 0,30 e α = 0,0125: o poder foi 0,78 com 150 instruções e 0,92 com 200.

Escolhi Δ = 0,15 como menor efeito de interesse (escolha minha, a confirmar com o orientador): no v2, a diferença Molmo3 × YOLOE foi 0,07 e não teve uso prático claro, enquanto a H1 foi 0,33. Não tenho a discordância por instrução do v2, então ψ = 0,30 é suposição. **200 instruções** cobrem ψ até cerca de 0,40 com a correção de Holm. Como várias instruções usam o mesmo objeto-alvo, a análise deve ser por permutação por alvo, como no v2; isso reduz o tamanho efetivo, e por isso os primeiros 3 dias de W1 servem de piloto para estimar ψ e a correlação dentro do alvo, e ajustar o número antes de congelar o conjunto.

Para R1, que só estima: com 60 instruções e acerto em torno de 60%, o IC 95% de Wilson vai de 0,47 a 0,71 (meia-largura 0,12); com 40, de 0,45 a 0,74; com 80, de 0,49 a 0,70.

## 4. Quantos dias simulados

O número de dias não sai do poder estatístico, e sim do que as instruções temporais exigem:

| Família | Exigência | Dias mínimos |
|---|---|---|
| "Onde estava ontem" | Um dia anterior com estado diferente | 2 |
| "Há k dias" | Variar k para que o agente não decore "ontem" (k de 1 a 5) | 6 |
| Hábito: "onde ela costuma deixar" | Local habitual em pelo menos 3 dias e ao menos 1 desvio | 5 |
| Mudança: "voltou para o lugar de sempre?" | Hábito estabelecido + desvio + retorno | 6 |
| Escala da memória | Medir recuperação e latência com a memória crescendo | 3 pontos de medida |

**Sete dias** atendem a todas as famílias com uma folga e permitem consultar em três momentos (fim dos dias 3, 5 e 7), o que dá a curva de desempenho em função do tamanho da memória. Para referência, o STARBench faz o agente patrulhar de 3 a 6 dias, com 1.200 a 1.500 observações por dia [5]. Mais dias que 7 aumentariam só o volume da memória; esse efeito pode ser testado à parte, duplicando a memória artificialmente, sem rodar mais simulação (inferência minha).

### Roteiro de um mundo

- 15 objetos-alvo, cada um com um local habitual (pelo menos 4 dos 7 dias) e desvios programados; 3 a 5 objetos mudam por dia.
- Distratores parecidos (duas canecas de cores diferentes) para a família de atributo.
- Um "dia" = uma ronda de patrulha fixa por todos os cômodos, mais uma ronda curta em ordem sorteada. A data de cada dia é um deslocamento no carimbo de tempo.
- 100 instruções por mundo, 20 por família (classe, atributo, espacial, espaço-temporal, indireta); as quatro subfamílias temporais da tabela acima dividem as 20 espaço-temporais. Instruções sorteadas entre os estados dos 15 alvos, congeladas antes de qualquer resposta.
- W1: réplica do laboratório do GIPAR. W2: outro ambiente (por exemplo, sala de aula e corredor do IFBA), para testar generalização.

### Custo

200 instruções × 8 condições = 1.600 ensaios de navegação. Como no v2, condições que produzem a mesma meta compartilham uma execução, o que reduz as execuções únicas. Os modelos rodam em lote no Colab sobre os rosbags simulados, e a navegação roda depois com as respostas congeladas.

## Referências

[1] Y. Zhang *et al.*, "Qwen3 Embedding: Advancing text embedding and reranking through foundation models," 2025, *arXiv:2506.05176*, doi: 10.48550/arXiv.2506.05176.

[2] C. D. Kim *et al.*, "Molmo3: Unifying visual grounding and 3D understanding in a fully open vision-language model," Allen Inst. for AI, tech. rep., Dec. 2026. [VERIFICAR: identificador arXiv; lido no arquivo do projeto molmo3.PDF]

[3] A. Anwar, J. Welsh, J. Biswas, S. Pouya, and Y. Chang, "ReMEmbR: Building and reasoning over long-horizon spatio-temporal memory for robot navigation," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2025, doi: 10.1109/ICRA55743.2025.11127706. Código: https://github.com/NVIDIA-AI-IOT/remembr

[4] N. Hughes, Y. Chang, and L. Carlone, "Hydra: A real-time spatial perception system for 3D scene graph construction and optimization," in *Proc. Robot.: Sci. Syst. (RSS)*, 2022, doi: 10.15607/RSS.2022.XVIII.050. Código ROS 2: https://github.com/MIT-SPARK/Hydra-ROS

[5] T. Chen, S. Kumar, J. Xu, G. Pavlakos, J. Biswas, and R. Martín-Martín, "Searching in space and time: Unified memory-action loops for open-world object retrieval," 2025, *arXiv:2511.14004*, doi: 10.48550/arXiv.2511.14004. Benchmark: https://github.com/ut-amrl/STARBench

## Pendências

- Ler `doc/Cadeira.md` e `doc/Simulação.md` do `noblenara` para os limites reais de velocidade, os tópicos da ZED e o estado do SLAM na cadeira.
- Confirmar com o grupo se a cadeira física pode ser empurrada ou teleoperada para gravar rosbags (R1) e quem autoriza R3.
- Confirmar as licenças do `zed_ros2_wrapper` e do ChromaDB.
- Decisões do orientador: Δ = 0,15 como menor efeito de interesse; 2 mundos × 7 dias; se R3 entra na dissertação ou fica como trabalho futuro.
