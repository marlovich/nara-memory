import os
"""Onde o C6 falha: busca (nenhum dos 10 candidatos vê o alvo), ancoragem (Molmo3 não localiza ou localiza longe) ou aproximação."""
import json, sys, runpy, numpy as np, collections
sys.argv = ['decide_w1.py', 'config/worlds/W1', os.environ.get('NARA_DATA', 'data') + '/W1/merged_d1-3', 'results/pilot/tasks.json', 'results/pilot/model_outputs.jsonl', '/tmp/decide_diag.json']
g = runpy.run_path('src/experiments/pilot/decide_w1.py')           # reaproveita ranked/locate/QUADS do decide (refaz as decisões em /tmp)
vis = runpy.run_path('src/simulation/tools/vis_check.py', run_name='lib') if False else None
import yaml, cv2
W = 'config/worlds/W1'; S = yaml.safe_load(open(f'{W}/spots.yaml')); D = json.load(open(f'{W}/days.json'))
m = yaml.safe_load(open(f'{W}/maps/map_lidar.yaml')); img = cv2.imread(f'{W}/maps/' + m['image'], 0); res, org = m['resolution'], np.array(m['origin'][:2]); H = img.shape[0]
free = lambda p: img[H - 1 - int((p[1] - org[1]) / res), int((p[0] - org[0]) / res)] > 250
def sees(f, xy):
    x, y, yaw = f['pose'][:3]; v = np.array(xy) - [x, y]; d = np.linalg.norm(v)
    if d > 4 or d < .3 or abs((np.arctan2(v[1], v[0]) - yaw + np.pi) % (2 * np.pi) - np.pi) > np.radians(50): return False
    return all(free(np.array([x, y]) + v * t) for t in np.linspace(.1, 1, int(d / .05)) if (1 - t) * d > .4)
FR, rows = g['FR'], [r for r in json.load(open('results/pilot/goals_P0_guard2.json')) if r['cond'] == 'C6']
P = {r['k'].split('|')[1]: json.loads(r['texto']) for r in map(json.loads, open('results/pilot/model_outputs.jsonl')) if r['k'].startswith('parse|')}
out = collections.Counter(); det = []
for r in rows:
    o = r['llm_target']; inf = r.get('info') or {}
    if not o: out['sem alvo do LLM'] += 1; continue
    if r['meta_ok']: out['acerto'] += 1; continue
    if inf.get('voted') is not None or 'voted' in inf:
        out['habitual (voto entre dias), errou'] += 1; continue
    days = inf.get('days'); room = None
    p = g['parsed'](r['id'])[0]; days = g['days_filter'](p['time'], 3)
    cand = g['ranked'](o, days, p['room'], 'rr')[:10]
    tgt = r['target']; gd = int(r['goal_day'])
    xy_t = np.array(S[D['days'][gd - 1][tgt]]['xy'][:2])
    vis_c = [fi for fi in cand if FR[fi]['day'] == gd and sees(FR[fi], xy_t)]
    L = [(fi, g['locate'](fi, o)) for fi in cand]; L = [(fi, x) for fi, x in L if x]
    if not vis_c: out['busca: nenhum dos 10 candidatos vê o alvo'] += 1; k = 'busca'
    elif not L: out['ancoragem: Molmo3 não localizou'] += 1; k = 'nao_localizou'
    else:
        fi, (c, xy, seen) = max(L, key=lambda t: t[1][0]); e = float(np.linalg.norm(xy - xy_t))
        if e > .6: out['ancoragem: escolheu um ponto a > 0,6 m do alvo'] += 1; k = 'longe'
        else: out['aproximação/critério (ponto certo, meta ruim)'] += 1; k = 'aprox'
    det.append(dict(id=r['id'], family=r['family'], alvo=tgt, llm=o, causa=k))
for k, v in out.most_common(): print(f'{v:3d}  {k}')
print(collections.Counter((d['family'], d['causa']) for d in det).most_common())
json.dump(det, open('results/diag_c6.json', 'w'), indent=1)
