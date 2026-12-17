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
- The memory is not the limit: the patrol saw the target on the reference day in all 60 instructions. Region-level retrieval (whole frame plus 2×2 and 3×3 crops) doubled R@10 with OpenCLIP (20 → 41 of 60) but changed little with Qwen3-VL-Embedding (25 → 31). In the full pipeline without uniform crops (C8U), correct goals were 35 and success 57/120 against 52/120 for C6 with the same approach rule (p = 0.40). A first run (C8) was inflated by uniform ceiling and wall crops that scored high for any query. Code and data: `src/experiments/region/`, `results/region/`.
- Interpretation study (200 test instructions): with the rules, no prompt technique beat the baseline prompt (P0 154, P2 159, reasoning model 110 and 135× slower).

Details: [`results/pilot/relatorio_piloto_w1.md`](results/pilot/relatorio_piloto_w1.md) and [`results/interpretation/relatorio_testes_interp.md`](results/interpretation/relatorio_testes_interp.md) (in Portuguese).

## 3b. Towards the physical chair (Dec. 2026)

All results below are from Gazebo, with the navigation parameters of the physical chair (`profile:=real`: DUBIN planner, no reversing), two independent runs, on the same 60 instructions used to tune the system (exploratory).

- **Recovery behavior tree with arrival verification.** `nara_memory/bt_executor.py` (py_trees, node `bt_executor`). The root Fallback tries one Sequence per position hypothesis; each Sequence needs a reachable pose (`ComputePathToPose` on the forward-only profile, then `NavigateToPose`) and, with `verify`, a positive `VerifyTarget`; if no hypothesis is confirmed, the user is notified.
  ```
  {o} Fallback over position hypotheses
      {-} hypothesis 1
          {o} poses: {-} path exists? -> navigate   (pose 1, pose 2)
          --> verify target (Molmo3, conf >= 0.8)
      {-} hypothesis 2 ...
      --> notify the user
  ```
  Topics: input `/nara_memory/goal_candidates`, output `/nara_memory/bt_status`.
- **Frame selection (C7).** `src/experiments/hybrid/`: fusion of image, re-ranking and caption rankings, and selection of the grounded position seen in most frames (`SEL=cluster`). Grid: `results/hybrid/grid_gpu_{max,cluster,oracle}.json`, `grid_gpu_table.csv`.
- **Arrival verification.** `src/experiments/verify/`: Colab package (`make_verify_package.py`, `verify_batch.py`), scoring (`score_verify.py`), outcomes (`verify_outcomes.py`, `round2_summary.py`). Results: `results/verify2/`.

**Navigation (`results/realprofile/summary_rep12.json`):**

| Cond. | Execution | Run 1 | Run 2 | Total (95% CI by location) |
|---|---|---|---|---|
| OR | single goal | 44 | 43 | 87/120 (0.58–0.85) |
| OR | recovery tree | 53 | 45 | 98/120 (0.71–0.91) |
| C6 | recovery tree | 29 | 29 | 58/120 (0.27–0.68) |
| C7 | recovery tree | 31 | 31 | 62/120 (0.32–0.68) |

Tree vs single goal (OR): 17 better, 6 worse, McNemar p = 0.035. C7 vs C6: 13 better, 9 worse, p = 0.52. Correct goals: 32 (C6), 35 (C7), up to 42 with perfect selection; in about 21 instructions no grounded frame shows the target.

**What the chair reports to the user (Molmo3, threshold 0.8, `results/verify2/`):**

| Cond. (trials) | Verification | Success, at object | Success, wrong place (silent failure) | Notified, wrong place | Notified, at object (false alarm) |
|---|---|---|---|---|---|
| C6 (60) | none | 29 | 21 | 10 | 0 |
| C6 (60) | Molmo3 | 20 | 0 | 31 | 9 |
| C7 (120) | none | 62 | 38 | 20 | 0 |
| C7 (120) | Molmo3 | 43 | 12 | 46 | 19 |
| OR (60) | Molmo3 | 21 | 0 | 15 | 24 |

YOLOE (CPU) as verifier: recall 0.42, dropped. A second round (next hypothesis after a rejection) reached a correct hypothesis in 3 of 15 C6 trials, but the verifier rejected all three: it did not help.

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

**Resultado principal (simulação):** o sistema completo (C6) levou a cadeira ao objeto em 31 de 60 pedidos, contra 55 do oráculo; metas na pose da câmera (C1 a C5) não atenderam ao critério. O gargalo é a busca na memória, não a cobertura: a patrulha viu o alvo nas 60 instruções. A busca por regiões dobrou a recuperação com o OpenCLIP, mas no encadeamento completo não mudou significativamente metas nem sucesso. No perfil da cadeira real (sem ré, duas execuções), a árvore de recuperação (py_trees) levou o oráculo de 87 para 98 de 120; a C6 ficou em 58 e a C7 (seleção por consenso entre vistas) em 62 de 120. A verificação ao chegar com o Molmo3 reduziu as falhas silenciosas da C6 de 21 para 0 de 60, ao custo de 9 alarmes falsos.

Documentos da pesquisa em `docs/`; artigo em `paper/cros2027/`.
