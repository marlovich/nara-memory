#!/usr/bin/env python3
"""Ablacao fora da malha (EXPLORATORIA, feita depois dos ensaios): avalia a pose-meta contra a verdade de campo.
Uso: ablation_offline.py <pasta_dados> <modelos_da_casa> <saida.json>. Rotulo correto dado (oraculo de linguagem)."""
import sys, os, json, yaml, time, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, R)
from vla_rag_nav import models, memory, geometry, truth, policy
D, H, O = sys.argv[1:4]
cfg = yaml.safe_load(open(f'{R}/config/experiment.yaml'))
clip, gr, fr = models.ClipEncoder(), models.Grounder(), geometry.FreeSpace(f'{R}/maps/map.yaml')
pol = policy.Policy(clip, gr, None, fr, cfg); MS, GATE = (1, 3, 5, 10, 20), (0.10, 0.25, 0.40)
rows = []
for s in cfg['memories']:
    mem = memory.Memory(f'{D}/mem{s}')
    for t, sp in cfg['targets'].items():
        q = truth.footprints(f'{R}/worlds/small_house.sdf', H, sp['models'])
        good = lambda g: bool((lambda d: d[0] <= 1.0 and d[1] <= 35)(truth.score(g, q)))
        hits = mem.by_text(clip.text(f'a photo of a {t}'), max(MS)); c = []; dt = []
        for i, sim in hits:
            f = mem.fr[i]; t0 = time.time(); r = pol.locate(mem.rgb(i), mem.depth(i), f['K'], f['pose'], t); dt.append(time.time() - t0)
            # erro de localizacao do objeto: distancia do ponto estimado ao contorno real mais proximo
            e = None if r is None else min(0.0 if truth.inside(b, r[1]) else float(np.linalg.norm(truth.boundary(b) - r[1], axis=1).min()) for b in q)
            c.append((r[0] if r else 0.0, r[1] if r else None, i, e))
        pose0 = mem.fr[hits[0][0]]['pose']
        row = dict(memory=s, target=t, pose=good(pose0), t_frame=float(np.mean(dt)), cand=[(a, b_, e) for a, _, b_, e in c])
        for m in MS:
            b = max(c[:m], key=lambda v: v[0])
            for g in GATE:
                goal = fr.approach(b[1], mem.fr[b[2]]['pose'][:2], cfg['standoff_m']) if b[0] >= g else pose0
                row[f'm{m}_g{g:.2f}'] = good(goal or pose0)
        rows.append(row); print(s, t, row['pose'], [row[f'm{m}_g0.10'] for m in MS], flush=True)
n = len(rows); out = dict(n=n, pose=sum(r['pose'] for r in rows), t_frame=float(np.mean([r['t_frame'] for r in rows])),
                          grid={f'm{m}_g{g:.2f}': sum(r[f'm{m}_g{g:.2f}'] for r in rows) for m in MS for g in GATE}, rows=rows)
json.dump(out, open(O, 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
