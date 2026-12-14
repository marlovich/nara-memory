# vla_rag_nav

Navegação por linguagem em ROS 2 com memória recuperada (RAG) e ancoragem visual.
Política hierárquica: **instrução + memória + visão → pose-meta**; o Nav2 executa o movimento. Tudo roda em CPU.

```
instrução ──► LLM (SmolLM2-135M) ──► alvo ──► CLIP + FAISS ──► m quadros ──► YOLOE + profundidade ──► meta ──► Nav2
                                                  ▲
patrulha (Nav2) ──► quadros RGB-D + pose + tempo ─┘
```

| Arquivo | Função |
|---|---|
| `launch/sim.launch.py` | Gazebo Harmonic, ponte ROS–Gazebo, AMCL e Nav2 |
| `vla_rag_nav/tour.py`, `memory_builder.py` | patrulha e gravação dos quadros-chave |
| `vla_rag_nav/memory.py` | banco vetorial; consulta por texto, posição e tempo |
| `vla_rag_nav/models.py` | OpenCLIP, YOLOE e SmolLM2 |
| `vla_rag_nav/policy.py`, `geometry.py` | escolha da meta |
| `vla_rag_nav/agent.py` | nó interativo (`/instruction`) |
| `vla_rag_nav/run_trials.py`, `truth.py` | ensaios e verdade de campo |
| `config/experiment.yaml` | protocolo (alvos, instruções, critério de sucesso) |
| `scripts/analyze.py`, `ablation_offline.py` | estatística, figuras e ablação |

## Instalação (Ubuntu x86-64, cerca de 15 GB livres)

```bash
bash scripts/setup.sh          # cria ~/vla_rag; não altera o ROS do sistema
source ~/vla_rag/env.sh        # em cada terminal
```

O ambiente dos experimentos foi RoboStack com ROS 2 Jazzy e Gazebo Harmonic 8.10, em Ubuntu 24.04, 2 núcleos, 8 GB, sem GPU.
Não foi testado com o ROS instalado por `apt`.

## Demonstração

```bash
# terminal 1 (engine:=ogre para CPU; ogre2 exige GPU)
ros2 launch vla_rag_nav sim.launch.py engine:=ogre gui:=true rviz:=true
# terminal 2: construir a memória (cerca de 5 min)
ros2 run vla_rag_nav memory_builder --ros-args -p use_sim_time:=true -p out:=$VLA_HOME/data/mem1
# terminal 3
ros2 run vla_rag_nav tour 1
# depois da patrulha, encerre o memory_builder e inicie o agente
ros2 run vla_rag_nav agent --ros-args -p memory:=$VLA_HOME/data/mem1 -p method:=rag_ground
ros2 topic pub --once /instruction std_msgs/msg/String "{data: 'I am tired and want to sleep'}"
```

Sem interface gráfica, é preciso um servidor X virtual para o `ogre`: `Xvfb :9 & export DISPLAY=:9`.
As instruções são em inglês, idioma dos modelos usados.

## Reproduzir o experimento

```bash
for s in 1 2 3; do ... patrulha com a semente $s em $VLA_HOME/data/mem$s ...; done
ros2 run vla_rag_nav run_trials $VLA_HOME/data $VLA_HOME/assets/house_models    # 216 ensaios, cerca de 2 h, retomável
python scripts/analyze.py $VLA_HOME/data saida
python scripts/ablation_offline.py $VLA_HOME/data $VLA_HOME/assets/house_models saida/ablacao.json
python -m pytest test
```

Trocar os modelos: `Grounder` só precisa devolver máscara e confiança. É o ponto de entrada para usar o Molmo3-4B numa máquina com GPU.

## Robô NARA (GIPAR)

`export VLA_ROBOT=nara` troca o robô genérico da versão 1 pela cadeira de rodas NARA, do repositório
[GIPAR/noblenara](https://github.com/GIPAR/noblenara) (commit `bc4a602`, GPL-3.0). Sem a variável, vale o robô da versão 1.

**Mantido do GIPAR:** malhas, massas, cinemática diferencial, posição do LiDAR e da ZED 2i, campo e resolução da câmera,
contorno e folga no Nav2, SmacPlannerHybrid (raio 0,40 m), MPPI com 800 trajetórias e pesos dos críticos, filtro de caixa do LiDAR.

**ADAPTACOES_NARA** (nenhuma foi testada na cadeira física):

| Item | Original | Aqui | Motivo |
|---|---|---|---|
| Planejador e MPPI | só para a frente (DUBIN, `vx_min` 0) | aceitam ré (REEDS_SHEPP, −0,3 m/s) | a cadeira não saía de frente de um móvel |
| Velocidade máxima | 1,0 m/s | 0,6 m/s | passagens estreitas |
| MPPI: passos, frequência e crítico | 40 × 0,05 s a 20 Hz | 30 × 0,1 s a 10 Hz, com PathAngleCritic | 2 núcleos de CPU |
| Tolerância da meta | 0,35 m e 0,40 rad | 0,25 m e 0,25 rad | o critério de sucesso é 0,80 m |
| Inflação | 2,0 m | 1,2 m | cômodos pequenos |
| Obstáculos altos | nuvem da ZED (voxel layer) | mapa `map_nav`, projeção de 0,05 a 1,40 m | carga de CPU; cena estática |
| Monitor de colisão | ativo, para a 0,25 m da frente do contorno | ausente | impediria chegar perto do alvo; seria obrigatório na cadeira real |
| Colisão e rodízios | malhas e juntas passivas | caixas e esferas sem atrito | estabilidade e custo da simulação |
| Taxas | LiDAR 20 Hz, câmera 15 Hz | 10 Hz e 2 Hz | renderização em CPU |

Mapas: `scripts/make_maps_nara.py <modelos_da_casa>`. A versão 2 (Molmo3 em GPU) está em `v2/`, com o protocolo em `v2/protocolo.yaml`:
`plan_capture.py` → `capture.sh` → `make_package.py` → notebook → `decide.py` → `run_goals.py`.

Licenças: código MIT, exceto `models/nara*`, `config/nav2_nara.yaml` e as malhas, que derivam do GIPAR/noblenara e seguem a GPL-3.0; mundo da casa, AWS (MIT-0); pesos e bibliotecas, conforme cada projeto (o Ultralytics usa AGPL-3.0).
