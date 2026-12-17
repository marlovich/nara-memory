"""Refaz as poses de aproximação de um arquivo de metas com a regra do oráculo: cada hipótese de posição do objeto é
abordada pelo lado da partida da cadeira (FREE.approach(xy, partida)), e não pelo lado do quadro em que o objeto foi
visto. Assim, condições que acham o mesmo objeto em quadros diferentes recebem a mesma pose. Cond. de saída: <cond>S.
Uso (ambiente ros): approach_from_start.py <metas.json> <cond> <saida.json>"""
import os, sys, json, runpy
import numpy as np
IN, COND, OUT = sys.argv[1:4]
MEM = os.environ.get('NARA_DATA', '/home/claude/nara_sim/data') + '/W1/merged_d1-3'
sys.argv = ['d', 'config/worlds/W1', MEM, 'results/pilot/tasks.json', 'results/pilot/model_outputs.jsonl', '/tmp/_afs_decide.json']
g = runpy.run_path('src/experiments/pilot/decide_w1.py'); FREE, judge, NC, STANDOFF = g['FREE'], g['judge'], g['NC'], g['STANDOFF']
out = []
for r in json.load(open(IN)):
    if r['cond'] != COND: continue
    r = dict(r); st = np.array(r['start'][:2]); hy = []
    if any('xy' not in h for h in r.get('hyps') or []):   # sem posição do objeto (voto de hábito): mantém as poses
        out.append(dict(r, cond=COND + 'S')); continue
    for h in r.get('hyps') or []:
        xy = np.array(h['xy']); h = dict(h); h['poses'] = FREE.approach(xy, st, STANDOFF, k=2); hy.append(h)
    if hy:
        cc = FREE.approach(np.array(hy[0]['xy']), st, STANDOFF, k=max(1, NC - 2))
        for h in hy[1:]:
            if len(cc) >= NC: break
            cc += h['poses'][:1]
        r['metas'] = cc[:1]; r['cands'] = cc[:NC]
    tday = r['goal_day']
    r['meta_ok'] = bool(r['metas'] and judge(r['metas'][0], r['target'], tday)[2])
    r['cands_ok'] = [judge(c, r['target'], tday)[2] for c in r['cands']]
    r['hyps'] = hy; r['hyps_ok'] = [any(judge(c, r['target'], tday)[2] for c in h['poses']) for h in hy]
    r['cond'] = COND + 'S'; out.append(r)
json.dump(out, open(OUT, 'w'), default=float, indent=1)
print(COND + 'S', 'meta correta', sum(r['meta_ok'] for r in out), 'de', len(out), '| com hipóteses', sum(bool(r['hyps']) for r in out))
