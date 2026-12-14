# nara-memory

**Memory-augmented object search and navigation for an autonomous wheelchair**

Repository: https://github.com/marlovich/nara-memory (private; access on request)

This repository holds the code, data and results for the paper *LLM-Empowered Embodied Agent for Memory-Augmented Object Search and Navigation in an Autonomous Wheelchair*. The paper is a professional master's project at PPGESP/IFBA, done with the GIPAR group, on the NARA wheelchair.

> **Status (Dec. 2026):** pilot study and interpretation study done; main experiment pending.
> **All results come from simulation** (Gazebo Harmonic, ROS 2 Jazzy, Nav2). Nothing has been tested on the physical chair yet.

---

## 1. The problem

NARA, like most autonomous wheelchairs, navigates to destinations picked from a fixed list. Its users talk differently: they name objects and refer to the past, as in *"take me to where I left my bag yesterday"*. Answering such a request needs three things:

1. **Memory:** what the chair has seen, where and when.
2. **Grounding:** turning a remembered image into the 3D position of the object.
3. **A safe goal:** an approach pose that is free for the chair's footprint and faces the object, with a person on board.

## 2. Starting point and gap

The paper extends the household agent of Glocker et al. (ARW 2025, doi:[10.34749/3061-0710.2025.9](https://doi.org/10.34749/3061-0710.2025.9)). That agent remembers *conversations* through retrieval-augmented generation (RAG), and its robot acts from a fixed position. Other memory systems store *observations* with pose and time, such as ReMEmbR (ICRA 2025), Embodied-RAG and STAR. They were evaluated on general-purpose service robots, with the goal set at the pose of the retrieved observation, and without comparing memory layers under one protocol.

**Gap:** in the databases and period searched, we found no study of spatio-temporal memory on a wheelchair that:
- treats the goal as a safe approach pose;
- compares retrieval, filtering, re-ranking and 3D grounding layer by layer;
- uses an oracle to separate memory errors from navigation errors.

## 3. Proposed system

```
guided tour ─► key frames (RGB-D + pose + time + room) ─► memory
request ─► LLM (Qwen3-4B, memory inventory in the prompt) ─► repair + guard2 ─► {target, room, time}
           guard2 reads the room (as the object's location) and the time from the text itself;
           the LLM only has to name the target
target ─► Qwen3-VL-Embedding ─► day/room filters ─► Qwen3-VL-Reranker ─► top-10 frames
top-10 ─► Molmo3 segmentation + depth ─► 3D point of the object on the map
3D point ─► approach pose (rotated footprint free, facing the object, 0.3 m stand-off) ─► Nav2 NavigateToPose
```

### Experimental conditions (paired ablation)

| Cond. | Memory and goal |
|---|---|
| C0 | No memory (to be defined) |
| C1 | OpenCLIP retrieval; goal at the frame pose (RAG-pose of the v2 study) |
| C2 | Captions + LLM agent, ReMEmbR-style. Design reimplemented; no ReMEmbR code used |
| C3 | Qwen3-VL-Embedding; goal at the frame pose |
| C4 | C3 + day and room filters |
| C5 | C4 + Qwen3-VL-Reranker |
| C6 | C5 + 3D grounding with Molmo3 (full system) |
| OR | True object position: the navigation upper bound |

**Success criterion:** within 180 s, the chair stops with its footprint contour ≤ 0.80 m from the object's contour, with bearing error ≤ 35°. Conditions are compared on the same instructions and paired start poses, using exact McNemar tests with Holm correction.

## 4. Results so far (simulation)

### Pilot

World W1 (AWS house, 5 rooms, 15 objects); memory of days 1 to 3 (812 key frames); 60 instructions of day 3, 12 per family. The pilot is **exploratory**: the final configuration was chosen with these data.

| Condition | Correct goal | Navigation success | 95% CI |
|---|---|---|---|
| OR (true position) | 60/60 | 55/60 | 0.82–0.96 |
| C1–C4 (frame pose) | 0/60 | — | — |
| C5 (re-ranked frame pose) | 2/60 | not run | — |
| **C6 (full system)** | **32/60** | **31/60** | **0.39–0.64** |

Main findings:
- **Retrieval improves layer by layer.** A frame showing the target is among the top 10 in 13 instructions with C1, 19 with C3, 28 with C4 and 35 with C5.
- **Grounding is what makes the goal reachable.** Every frame-pose condition fails the criterion, while C6 turns most correct retrievals into reachable goals: 32 correct goals, close to the 35 instructions in which C5 retrieved the target. 30 of those 32 goals led to success.
- **The bottleneck is retrieval.** Of the 28 wrong C6 goals, 21 come from retrieval (no top-10 frame shows the target), 5 from grounding and 2 from the vote over days for habit queries. Indirect requests are the weakest family, with 3 successes in 12.

### Interpretation study (prompt engineering)

360 synthetic instructions (100 development, 200 test with different phrasings, plus the 60 pilot instructions). The protocol was fixed before running any model.

| Variant | Complete interpretation (test, with guard2) |
|---|---|
| P0 pilot prompt | 154/200 |
| P1 + 6 solved examples | 157 (3 better / 0 worse vs. P0) |
| P2 + memory inventory | 159 (7 / 2) |
| P3 two-pass (reason, then format) | 155 (5 / 4) |
| P4 Qwen3-4B-Thinking | 110 (0 / 44); 33.9 s per request vs. 0.25 s |
| P5 four reformattings of P0 | 29 to 153 |

Findings:
- **The check does more than prompting.** Few-shot examples raise complete interpretation from 50 to 116 of 200 without the deterministic check, but `guard2` alone reaches 154, at no cost.
- **Explicit reasoning does not pay off.** It is worse and too slow for the chair.
- **The prompt format changes the JSON structure, not the content.** The target stays between 147 and 154 of 200 across formats, so the output is repaired and validated in code.
- **Configuration kept for the main experiment:** P2 + `guard2`. Its gain over P0 is not significant: in the full pilot pipeline, 2 instructions improve and none worsen, p = 0.5.

### Next: main experiment

7 simulated days × 2 worlds, 200 new instructions. With the discordance observed in the pilot, 166 instructions are needed in the worst case (Δ = 0.15, power 0.80, Holm over 4 contrasts).

## 5. Repository contents

```
nara-memory/
├── nara_memory/                 ROS 2 package (this work, GPL-3.0)
│   └── nara_memory/
│       ├── store.py             memory store: frames with pose, time, room; multi-day merge
│       ├── rooms.py             room polygons on the Nav2 map
│       ├── temporal.py          time filters ("yesterday", "k days ago", usual place) and vote over days
│       ├── schema.py            JSON validation, repair() and guard2 (room and time read from the request)
│       ├── find_and_go.py       online node: request -> memory -> evidence (Molmo3 grounding to be wired)
│       └── truth_w1.py          ground truth of the W1 world
├── vla_rag_nav/                 ROS 2 package from the earlier v2 study (simulation and Nav2)
│   ├── launch/sim.launch.py     Gazebo + Nav2; profiles v2 | real (physical chair) | real_re (real + reversing)
│   ├── config/                  Nav2 parameters; nav2_nara_real*.yaml from GIPAR/noblenara (bc4a602)
│   ├── models/                  NARA model
│   └── vla_rag_nav/             memory recording (tour, memory_builder), geometry (approach pose), truth
├── simulation/
│   ├── scenario/                W1 generator: locations filtered by reachability, 7-day schedule, instructions
│   ├── worlds/W1/               day1–7.sdf, maps, rooms, spots, days.json, frozen instructions (with hashes)
│   └── tools/                   patrol recording, navigation runner, recall and failure analysis
├── experiments/
│   ├── pilot/                   pilot_batch.py (Colab GPU), decide_w1.py (goal per condition),
│   │                            run_goals_w1.py (Nav2 trials), pilot_colab.ipynb
│   └── interpretation/          instructions (360), interp_batch.py, score_interp.py, interp_colab.ipynb
├── results/
│   ├── pilot/                   raw model outputs, goals, navigation trials, recall, report (pt-BR)
│   └── interpretation/          raw model outputs, scores, report (pt-BR)
├── paper/                       LaTeX draft (IEEEtran) and references.bib
└── docs/                        research documents (pt-BR): proposals, review, protocol, project status
```

The memory images (227 MB) are not included; they will be published separately.

### Research documents (`docs/`, in Portuguese)

| File | Content |
|---|---|
| `01_propostas_pd_gipar.md` | Three R&D proposals for GIPAR based on Glocker et al. (2025); Proposal A recommended |
| `02_proposta_A_implementacoes_embodied_rag.md` | Survey of embodied-RAG implementations, licenses and the chosen stack |
| `03_proposta_A_simulacao_real_e_dias.md` | Sim-to-real reuse and number of simulated days; sample size table |
| `04_linha_de_argumento_artigo.md` | Argument outline of the paper |
| `05_revisao_prompt_raciocinio.md` | Review of prompt engineering and reasoning for LLM robotics |
| `06_protocolo_testes_interpretacao.md` | Pre-registered protocol of the interpretation study |
| `07_estado_do_projeto.md` | Decisions, pilot results, paper status and open issues |

## 6. How to reproduce

**Install** (Ubuntu 24.04, x86-64):

```bash
bash vla_rag_nav/scripts/setup.sh            # RoboStack env with ROS 2 Jazzy, Nav2, Gazebo Harmonic in ~/vla_rag
source ~/vla_rag/env.sh
mkdir -p ~/vla_rag/ws/src && ln -s "$PWD/vla_rag_nav" "$PWD/nara_memory" ~/vla_rag/ws/src/
cd ~/vla_rag/ws && colcon build && source install/setup.bash
cd - && (cd nara_memory && python -m pytest -q test)   # 8 tests
```

The scripts read three environment variables:
- `VLA_HOME` (default `~/vla_rag`);
- `HOUSE_MODELS` (AWS RoboMaker house models, fetched by `setup.sh`);
- `NARA_SIM` (default `simulation/`).

**Pilot pipeline:**
1. **Memory:** `bash simulation/tools/patrol_day.sh 1` (then 2 and 3). This is a guided tour with the v2 profile.
2. **Model batch:** `experiments/pilot/make_package.py`, then `pilot_colab.ipynb` on Colab.
   - A T4 is enough: Molmo3 runs in float16 with a patched `SMALL_VALUE`.
   - Molmo3 is pinned to revision `652d8f81`.
3. **Goals:**
   ```bash
   GUARD=2 PARSE_SRC=results/interpretation/model_outputs.jsonl:P2 python experiments/pilot/decide_w1.py \
         simulation/worlds/W1 simulation/data/W1/merged_d1-3 results/pilot/tasks.json results/pilot/model_outputs.jsonl goals.json
   ```
4. **Navigation:**
   ```bash
   bash simulation/tools/run_pilot_nav.sh goals.json nav.jsonl C6   # real_re profile, 0.3 m stand-off
   ```

**Interpretation study.** This reproduces the scores from the stored outputs, with no GPU:

```bash
python experiments/interpretation/score_interp.py experiments/interpretation/instrucoes.jsonl \
       results/interpretation/model_outputs.jsonl scores
```

## 7. Models

| Role | Model |
|---|---|
| Interpretation | Qwen3-4B-Instruct-2507 |
| Retrieval | Qwen3-VL-Embedding-2B |
| Re-ranking | Qwen3-VL-Reranker-2B |
| Baseline retrieval | OpenCLIP ViT-B-32 |
| Grounding and captions | Molmo3-4B (revision `652d8f81`) |
| Evaluation only | Qwen3-Embedding-0.6B |

The exact revisions are logged in the `rev|...` lines of each `model_outputs.jsonl`.

## 8. Limitations

- Simulation only, in one house model.
- Synthetic English instructions.
- The memory tour follows a guided route.
- The interpretation check and the inventory prompt were chosen after inspecting pilot data, which is why the pilot is exploratory.
- Models ran in half precision on a T4.
- Before any trial on the physical chair: risk analysis, emergency stop and an isolated area. With an occupant on board, ethics review as well.

## 9. License and acknowledgements

- **License:** GPL-3.0-only, the same as GIPAR/noblenara. Parts of `vla_rag_nav` were first released under MIT, which is compatible.
- **ReMEmbR:** no ReMEmbR code (NVIDIA non-commercial license) is included.
- **Use of AI:** Claude (Anthropic) was used to write and debug code, run the simulated trials and analyses, and draft the paper. The author reviewed the work and is responsible for it.

---

## Resumo em português

**Proposta.** Dar à cadeira de rodas NARA (GIPAR/IFBA) memória do que viu, onde e quando, para atender pedidos como "leve-me até onde deixei a mochila ontem":

- um LLM interpreta o pedido;
- a memória de imagens com pose e tempo é consultada;
- o Molmo3 localiza o objeto em 3D;
- o Nav2 leva a cadeira até uma pose de aproximação segura.

O artigo compara as camadas da memória uma a uma, contra um oráculo de navegação.

**Resultados até agora (simulação):**
- **Piloto:** o sistema completo (C6) levou a cadeira até o objeto em 31 de 60 pedidos, e o oráculo em 55. As condições que mandam a cadeira para a pose do quadro falham por construção. O gargalo é a busca, sobretudo nos pedidos indiretos.
- **Estudo de interpretação:** a verificação em código (`guard2`) supera a engenharia de prompt, e o modelo de raciocínio piorou e ficou lento demais. Fica fixado o inventário no prompt (P2) com a `guard2`.

**Próximo passo:** o experimento principal, com 7 dias, 2 mundos e 200 instruções novas.

Os documentos da pesquisa (propostas, revisão, protocolo e estado do projeto) estão em `docs/`. Os relatórios detalhados estão em `results/pilot/relatorio_piloto_w1.md` e em `results/interpretation/relatorio_testes_interp.md`.
