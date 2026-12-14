# nara-memory

Memory-augmented object search and navigation for the NARA autonomous wheelchair (GIPAR/IFBA), with ROS 2 Jazzy, Nav2 and Gazebo Harmonic.

Repository: https://github.com/marlovich/nara-memory (private; access on request)

This repository accompanies the paper *LLM-Empowered Embodied Agent for Memory-Augmented Object Search and Navigation in an Autonomous Wheelchair*. **All results here were obtained in simulation.** Nothing has been tested on the physical chair yet.

```
guided tour ──► key frames (RGB-D + pose + time + room) ──► memory
request ──► LLM (Qwen3-4B, inventory prompt) ──► guard2 (room and time read from the text) ──► target
target ──► Qwen3-VL-Embedding ──► day/room filters ──► Qwen3-VL-Reranker ──► Molmo3 segmentation ──► 3D point
3D point ──► approach pose on the occupancy map ──► Nav2 NavigateToPose
```

## Contents

| Path | What it is |
|---|---|
| `nara_memory/` | ROS 2 package: memory store, rooms, temporal filters, LLM output validation (`schema.guard2`, `schema.repair`) and the online node `find_and_go` |
| `vla_rag_nav/` | ROS 2 package from the earlier v2 study: simulation launch, NARA model, Nav2 profiles, memory recording and ground truth. Profiles: `v2`, `real` (parameters of the physical chair), `real_re` (real with reversing, simulation only) |
| `simulation/scenario/` | Generator of the W1 world: object locations filtered by reachability, 7-day schedule, instructions |
| `simulation/worlds/W1/` | Generated worlds (`day1.sdf` to `day7.sdf`), maps, rooms, schedule and frozen instructions |
| `simulation/tools/` | Patrol recording, navigation runner, visibility-based recall and failure analysis |
| `experiments/pilot/` | Pilot pipeline: GPU batch for Colab (`pilot_batch.py`), goal decision for each condition (`decide_w1.py`), navigation trials (`run_goals_w1.py`) |
| `experiments/interpretation/` | Prompt-engineering study (variants P0 to P5) with its instructions, Colab batch and scorer |
| `results/` | Raw model outputs, goals, navigation trials and reports. Memory images are not included |

## Installation

Ubuntu 24.04, x86-64.

```bash
bash vla_rag_nav/scripts/setup.sh      # RoboStack environment with ROS 2 Jazzy, Nav2 and Gazebo Harmonic in ~/vla_rag
source ~/vla_rag/env.sh
mkdir -p ~/vla_rag/ws/src && ln -s "$PWD/vla_rag_nav" "$PWD/nara_memory" ~/vla_rag/ws/src/
cd ~/vla_rag/ws && colcon build && source install/setup.bash
```

Environment variables used by the scripts:
- `VLA_HOME` (default `~/vla_rag`);
- `HOUSE_MODELS` (AWS RoboMaker house models, downloaded by `setup.sh`);
- `NARA_SIM` (default `simulation/`).

## Reproducing the pilot

1. **World and schedule:**
   ```bash
   python simulation/scenario/make_w1.py "$HOUSE_MODELS" simulation/worlds/W1
   python simulation/scenario/gen_days.py ...
   ```
   The frozen outputs are already in `simulation/worlds/W1`.
2. **Memory, days 1 to 3:** `bash simulation/tools/patrol_day.sh 1` (then 2 and 3). This uses the `v2` profile, equivalent to a guided tour.
3. **Models:** run `experiments/pilot/make_package.py`, then `pilot_colab.ipynb` on a Colab GPU.
   - A T4 works: Molmo3 runs in float16 with a patched `SMALL_VALUE`.
   - Molmo3 is pinned to revision `652d8f81`.
4. **Goals:**
   ```bash
   GUARD=2 PARSE_SRC=results/interpretation/model_outputs.jsonl:P2 python experiments/pilot/decide_w1.py ...
   ```
5. **Navigation:** `bash simulation/tools/run_pilot_nav.sh <goals.json> <out.jsonl> C6`. This uses the `real_re` profile with a 0.3 m stand-off.

## Reproducing the interpretation study

```bash
python experiments/interpretation/make_interp_package.py experiments/interpretation/instrucoes.jsonl \
       results/pilot/model_outputs.jsonl simulation/scenario/objects_w1.yaml pacote_interp.zip
# run interp_colab.ipynb on Colab, then:
python experiments/interpretation/score_interp.py experiments/interpretation/instrucoes.jsonl \
       results/interpretation/model_outputs.jsonl scores
```

## Models

| Role | Model |
|---|---|
| Interpretation | Qwen3-4B-Instruct-2507 |
| Retrieval | Qwen3-VL-Embedding-2B |
| Re-ranking | Qwen3-VL-Reranker-2B |
| Baseline retrieval | OpenCLIP ViT-B-32 |
| Grounding and captions | Molmo3-4B |
| Evaluation only | Qwen3-Embedding-0.6B |

The exact revisions are recorded in the `rev|...` lines of each `model_outputs.jsonl`.

## License

GPL-3.0-only (see `LICENSE`), the same as GIPAR/noblenara. Parts of `vla_rag_nav` were first released under MIT, and MIT is compatible with GPL-3.0. No code from ReMEmbR (NVIDIA non-commercial license) is included. The ReMEmbR-style condition (C2) is a reimplementation of the design.

## Português

Código da dissertação de mestrado profissional (PPGESP/IFBA) em colaboração com o GIPAR. Todos os resultados vêm de simulação. Os relatórios em português estão em `results/pilot/relatorio_piloto_w1.md` e `results/interpretation/relatorio_testes_interp.md`.
