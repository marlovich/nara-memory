# nara-memory

**Memory-augmented object search and navigation for an autonomous wheelchair (ROS 2, Nav2, Gazebo)**

- **Authors:** Marlovich Vaz Dantas (20262640020@ifba.edu.br), José Alberto Díaz Amado, João Erivando Soares Marques
- **Affiliation:** Graduate Program in Systems and Products Engineering (PPGESP), Instituto Federal da Bahia (IFBA), Vitória da Conquista, BA, Brazil. Work done with the GIPAR group on the NARA wheelchair.
- **Context:** final project of ESP004 Autonomous Robotic Systems (2026.2) and paper submitted to CROS 2027.
- **Repository:** https://github.com/marlovich/nara-memory (private; the course professors have access)
- **Demo videos:** [`media/demo_real_bt.mp4`](media/demo_real_bt.mp4) (63 s, forward-only profile of the physical chair with the recovery tree) and [`media/demo_w1.mp4`](media/demo_w1.mp4) (59 s, pilot profile with reversing) · online copy: `[LINK DO VÍDEO]`

> **All results come from simulation** (Gazebo Harmonic, ROS 2 Jazzy, Nav2). Nothing has been tested on the physical chair.

---

## 1. Problem and idea

NARA, like most autonomous wheelchairs, navigates to destinations picked from a fixed list. Its users name objects and refer to the past: *"take me to where I left my bag yesterday"*. This project gives the chair a memory of what it has seen, where and when, and turns a request into a goal that Nav2 can reach safely:

1. **Memory:** RGB-D key frames with the chair pose, time and room, recorded on a daily patrol.
2. **Interpretation:** an LLM (Qwen3-4B) extracts the target; rules read the room and the time from the text.
3. **Retrieval:** Qwen3-VL-Embedding with day and room filters, then Qwen3-VL-Reranker.
4. **3D grounding:** Molmo3 segments the target; the mask is back-projected with depth and pose into the map.
5. **Safe goal:** an approach pose that is free for the chair footprint and faces the object, sent to Nav2 (`NavigateToPose`).

It extends the household agent of Glocker et al. (ARW 2025, doi:[10.34749/3061-0710.2025.9](https://doi.org/10.34749/3061-0710.2025.9)) from a memory of *dialogue* to a memory of *observations* connected to navigation.

## 2. ROS 2 integration

```
Gazebo Harmonic (house + NARA model)
   └─ ros_gz_bridge ─► /rgbd/image, /rgbd/depth_image, /rgbd/camera_info, /scan, /odom, /tf, /clock
Nav2 (AMCL, BT Navigator, Smac Hybrid-A*, MPPI, collision monitor) ◄── /scan, /tf ; ──► /cmd_vel ─► Gazebo
memory_builder (node) ◄── RGB-D + tf   ──► memory folder: frames.json + key frames (every 0.5 m or 0.45 rad)
tour (node)            ──► NavigateToPose, one waypoint after another: daily patrol along a predefined route
decision pipeline      ──► goal pose ──► Nav2 action /navigate_to_pose (NavigateToPose)
find_and_go (node)     ◄── /nara_memory/instruction (std_msgs/String) ; ──► /nara_memory/evidence (JSON)
```

In this study the models ran **in batch on a cloud GPU** (Colab T4) and their outputs were frozen; the goals were then executed in Gazebo by `run_goals_w1.py`. The online node `find_and_go` interprets, retrieves and publishes the evidence frame, but the Molmo3 grounding and the goal are not wired into it yet.

## 3. Results (simulation, pilot W1)

World W1: AWS small house, 5 rooms, 15 target objects on 21 locations; memory of days 1–3 (812 key frames); 60 instructions on day 3 (12 per family). One trial per instruction and condition.

| Cond. | Memory and goal | R@10 | Correct goal | Success (95% CI) |
|---|---|---|---|---|
| C1 | CLIP retrieval, goal at frame pose (baseline) | 13 | 0 | not run |
| C3 | Qwen3-VL-Embedding, goal at frame pose | 19 | 0 | not run |
| C4 | C3 + day and room filters | 28 | 0 | not run |
| C5 | C4 + re-ranker | 35 | 2 | not run |
| **C6** | **C5 + 3D grounding + approach pose** | 35 | **32** | **31/60 (0.39–0.64)** |
| OR | true object position (upper bound) | – | 60 | 55/60 (0.82–0.96) |

- Goals at the camera pose never meet the criterion; grounding turns most correct retrievals into correct goals.
- The bottleneck is retrieval: of the 28 wrong C6 goals, 21 had no top-10 frame showing the target.
- Interpretation study (200 test instructions): with the rules, no prompt technique beat the baseline prompt (P0 154, P2 159, reasoning model 110 and 135× slower).

Details: [`results/pilot/relatorio_piloto_w1.md`](results/pilot/relatorio_piloto_w1.md) and [`results/interpretation/relatorio_testes_interp.md`](results/interpretation/relatorio_testes_interp.md) (in Portuguese).

## 3b. Towards the physical chair (in progress, Dec. 2026)

- **Forward-only profile.** All new trials use the navigation parameters of the physical chair (`profile:=real`: DUBIN planner, no reversing). Results: `results/realprofile/`.
- **Recovery behavior tree.** `nara_memory/bt_executor.py` (py_trees, node `bt_executor`) runs a Fallback over candidate approach poses: each candidate is first checked with Nav2's `ComputePathToPose`, then executed with `NavigateToPose`; if all fail, the user is notified. Candidates come from `decide_w1.py` (`NCANDS`, default 5): the best poses around the grounded target and the best pose of other position hypotheses.
  ```
  {o} Fallback
      {-} candidate 1:  path exists? -> navigate
      {-} candidate 2:  path exists? -> navigate
      ...
      --> notify the user
  ```
  Topics: input `/nara_memory/goal_candidates` (JSON list of `[x, y, yaw]`), output `/nara_memory/bt_status` (JSON events).
- **Object memory and hybrid retrieval.** `src/simulation/tools/object_memory.py` (YOLOE, open vocabulary from the memory inventory) and `src/experiments/hybrid/` (grid of retrieval and grounding combinations; GPU package for LLM query expansion, caption retrieval and Molmo3 on more candidates).

**Forward-only results (one run, 60 instructions, `results/realprofile/summary_rep1.json`):**

| Cond. | With reversing (pilot) | Single goal | Recovery tree |
|---|---|---|---|
| OR | 55 | 44 (0.61–0.83) | 53 (0.78–0.94) |
| C6 | 31 | 30 (0.38–0.62) | 29 (0.36–0.61) |

With the tree the oracle gained 11 trials and lost 2 (exact McNemar p = 0.02); 6 of the gains used the path check or a later candidate, 5 were run-to-run variation. C6 is limited by retrieval, not by navigation. A second run is pending.

**Retrieval grid on the development set (`results/hybrid/grid_dev_local.json`, CPU only):** the YOLOE object memory alone reached 11–20 correct goals of 60 and fusion with image retrieval did not improve on the current pipeline (32). The GPU package (`src/experiments/hybrid/`) tests a soft room filter, more Molmo3 candidates, caption retrieval and LLM query expansion.

## 4. Requirements

| Item | Version |
|---|---|
| OS | Ubuntu 24.04, x86-64 (tested in a container, CPU only) |
| ROS 2 | Jazzy, from RoboStack (micromamba), installed by `setup.sh` without touching a system ROS |
| Simulation | Gazebo Harmonic, `ros_gz`, OGRE renderer; RViz2 optional |
| Navigation | Nav2 (`navigation2`, `nav2_bringup`, `nav2_simple_commander`) |
| Python | 3.12 with numpy, opencv, pyyaml, imageio, pillow, pytest, py_trees 2.3 |
| Models (optional) | GPU with ≥ 15 GB (Colab T4 is enough), `transformers`; only to regenerate the model outputs, which are stored in `results/` |

## 5. Installation and build

```bash
git clone https://github.com/marlovich/nara-memory.git && cd nara-memory
bash src/vla_rag_nav/scripts/setup.sh        # ~/vla_rag: ROS 2 Jazzy + Nav2 + Gazebo + AWS house models (≈30 min)
source ~/vla_rag/env.sh
colcon build                                 # builds src/nara_memory and src/vla_rag_nav
source install/setup.bash
(cd src/nara_memory && python -m pytest -q test)   # 13 unit tests (memory, schema, recovery tree)
```

If `~/vla_rag` is elsewhere, export `VLA_HOME` and `HOUSE_MODELS` (house models folder). Runtime data and logs go to `data/` (or `NARA_DATA`).

## 6. Running

**Smoke test** (Gazebo headless + Nav2, one goal):
```bash
bash launch/smoke_test.sh
```

**Demo video** (Gazebo + Nav2, three frozen C6 decisions of the pilot, ≈5 min on CPU):
```bash
bash launch/record_demo.sh media/demo_w1.mp4 d3_009 d3_028 d3_007
```

**Demo with the recovery tree** (forward-only profile):
```bash
bash launch/record_demo_bt.sh media/demo_real_bt.mp4 d3_009:C6 d3_028:C6 d3_022:OR
```

**Forward-only trials:** `PROFILE=real CAMERA=false NOCACHE=1 REP=1 [BT=1] bash launch/run_pilot_nav.sh results/realprofile/goals_cands.json out.jsonl OR,C6`, then `python src/experiments/realprofile/analyze_realprofile.py ...`.

**Experiments of the paper:**

| Result | Command | Needs |
|---|---|---|
| Table II (interpretation) | `python src/experiments/interpretation/score_interp.py src/experiments/interpretation/instrucoes.jsonl results/interpretation/model_outputs.jsonl scores` | CPU only |
| Table III, navigation of C6 and OR | `bash launch/run_pilot_nav.sh results/pilot/goals_P2_guard2.json nav.jsonl C6,OR` | ROS 2 env (frozen goals) |
| Memory of days 1–3 | `bash launch/patrol_day.sh 1` (then 2, 3) | ROS 2 env |
| Model outputs | `src/experiments/pilot/make_package.py` + `notebooks/pilot_colab.ipynb` | GPU |
| Goals per condition | `GUARD=2 PARSE_SRC=results/interpretation/model_outputs.jsonl:P2 python src/experiments/pilot/decide_w1.py config/worlds/W1 data/W1/merged_d1-3 results/pilot/tasks.json results/pilot/model_outputs.jsonl goals.json` | memory images |

The memory images (227 MB) are not in the repository; they can be regenerated with `patrol_day.sh` or published as a release.

**Paper:** `bash paper/cros2027/build.sh` builds `artigo_en.pdf`, `artigo_en_anon.pdf` (double-blind) and `artigo_pt.pdf`.

## 7. Repository layout

```
nara-memory/
├── README.md
├── src/
│   ├── nara_memory/          ROS 2 package (this work): memory store, rooms, time filters, JSON repair + rules, find_and_go node
│   ├── vla_rag_nav/          ROS 2 package (this work, earlier study): sim.launch.py, Nav2 profiles, NARA model,
│   │                         memory_builder and tour nodes, approach-pose geometry, ground truth, setup.sh
│   ├── simulation/           W1 world generator (scenario/) and analysis tools (tools/), incl. record_demo_w1.py
│   └── experiments/          pilot (batch, decision, Nav2 runner) and interpretation study (instructions, batch, scoring)
├── launch/                   shell launchers: smoke_test, patrol_day, run_pilot_nav, run_profile, record_demo
├── config/worlds/W1/         day1–7.sdf, Nav2 maps, rooms, spots, schedule, frozen instructions
├── notebooks/                Colab notebooks for the model batches
├── results/                  raw model outputs, goals, navigation trials, recall, reports (used in the paper)
├── media/                    demo video
├── paper/cros2027/           paper (EN, EN anonymous, PT), figures, references, build.sh
└── docs/                     research documents (pt-BR): proposals, literature, protocol, project status
```

## 8. Own work and third-party code

| Part | Origin | License |
|---|---|---|
| `src/nara_memory`, `src/simulation`, `src/experiments`, `launch/`, `config/worlds/W1`, `notebooks/`, `paper/` | this work | GPL-3.0-only |
| `src/vla_rag_nav` (nodes, launch, geometry, scripts) | this work (earlier study of the same author) | MIT / GPL-3.0-only |
| `src/vla_rag_nav/models/nara_meshes`, `models/nara.sdf`, `config/nav2_nara*.yaml` | derived from [GIPAR/noblenara](https://github.com/GIPAR/noblenara), commit `bc4a602`; changes listed in the files and in `models/nara_meshes/ORIGEM.md` | GPL-3.0 |
| House models (fetched by `setup.sh`, not included) | [aws-robotics/aws-robomaker-small-house-world](https://github.com/aws-robotics/aws-robomaker-small-house-world) | see that repository |
| Model weights (fetched at run time) | Qwen3-4B, Qwen3-VL-Embedding/Reranker-2B, Molmo3-4B (revision `652d8f81`), OpenCLIP | their own licenses |
| ROS 2, Nav2, Gazebo, `ros_gz` | upstream packages | their own licenses |

No ReMEmbR code (NVIDIA non-commercial license) is included; condition C2 reimplements its design.

## 9. Limitations and safety

- Simulation only, one house model, synthetic English instructions, patrol along a predefined route.
- The interpretation rules and the inventory prompt were chosen after inspecting the pilot data, so the pilot is exploratory.
- Reversing (Reeds–Shepp, up to 0.3 m/s) is enabled in simulation only; the physical chair runs forward only.
- Before any trial on the physical chair: risk analysis, emergency stop, speed limits and an isolated area; with an occupant, ethics review.

## 10. Use of AI

Claude (Anthropic) was used to write and debug the simulation, experiment and analysis code, run the simulated trials and analyses, record the demo video, and draft the paper and this README. The authors reviewed the work and are responsible for it.

---

## ESP004 — Sistemas Autônomos Robóticos (resumo em português)

**Tema:** T7 do guia, robô assistente com memória (RAG) que lembra onde estão os objetos e executa pedidos em simulação.

| Requisito | Onde está |
|---|---|
| **R1** conteúdos da disciplina | ROS 2 (nós, tópicos, ações `NavigateToPose` e `ComputePathToPose`, tf2, modelo SDF/URDF), simulação Gazebo, percepção com redes neurais (embeddings multimodais e segmentação com Molmo3), navegação com Nav2 (AMCL, BT Navigator, Hybrid-A*, MPPI) e tomada de decisão com árvore de comportamento (py_trees). Seção 2 e Fig. 1 do artigo |
| **R2** artigo do seminário | [S8] Glocker et al., agente com LLM e memória para tarefas domésticas: **estendido** (memória de observações ligada à navegação) e **comparado** (técnicas de prompt). Seção II do artigo |
| **R3** implementação reprodutível | Seções 5 e 6 deste README; vídeo em `media/demo_w1.mp4` |
| **R4** avaliação quantitativa | Sucesso, meta correta e recuperação@10 contra a linha de base C1 e o oráculo; Tabelas II e III do artigo |
| **R5** contribuição própria | Seção 8 deste README |

**Resultado principal (simulação):** o sistema completo (C6) levou a cadeira ao objeto em 31 de 60 pedidos, contra 55 do oráculo; metas na pose da câmera (C1 a C5) não atenderam ao critério. O gargalo é a busca na memória. No perfil da cadeira real (sem ré), o oráculo caiu para 44 de 60 e a árvore de recuperação (py_trees) o levou a 53.

Documentos da pesquisa em `docs/`; artigo em `paper/cros2027/`.
