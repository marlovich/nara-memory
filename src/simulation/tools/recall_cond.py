import os
"""Revocação@1 e @10 por condição de recuperação (C1, C3, C4, C5), com e sem a verificação do parse.
Acerto = algum dos k primeiros quadros vê o alvo na posição do dia de referência (campo de visão, até 4 m, sem parede)."""
import json, sys, os, runpy, numpy as np, yaml, cv2
W = 'config/worlds/W1'; S = yaml.safe_load(open(f'{W}/spots.yaml')); D = json.load(open(f'{W}/days.json'))
m = yaml.safe_load(open(f'{W}/maps/map_lidar.yaml')); img = cv2.imread(f'{W}/maps/' + m['image'], 0); res, org = m['resolution'], np.array(m['origin'][:2]); H = img.shape[0]
free = lambda p: img[H - 1 - int((p[1] - org[1]) / res), int((p[0] - org[0]) / res)] > 250
def sees(f, xy):
    x, y, yaw = f['pose'][:3]; v = np.array(xy) - [x, y]; d = np.linalg.norm(v)
    if d > 4 or d < .3 or abs((np.arctan2(v[1], v[0]) - yaw + np.pi) % (2 * np.pi) - np.pi) > np.radians(50): return False
    return all(free(np.array([x, y]) + v * t) for t in np.linspace(.1, 1, int(d / .05)) if (1 - t) * d > .4)
out = {}
for G in (os.environ.get('GUARD', '2'),):   # configuração adotada: guard2 (+ PARSE_SRC=...:P2)
    os.environ['GUARD'] = G
    sys.argv = ['d', W, os.environ.get('NARA_DATA', 'data') + '/W1/merged_d1-3', 'results/pilot/tasks.json', 'results/pilot/model_outputs.jsonl', f'/tmp/rc_{G}.json']
    g = runpy.run_path('src/experiments/pilot/decide_w1.py'); FR = g['FR']; gt = g['gt']
    acc = {c: [0, 0, 0] for c in ('C1', 'C3', 'C4', 'C5')}; per = {c: {} for c in acc}
    for i in g['T']['instrucoes']:
        iid = i['id']; t = gt[iid]; d, _ = g['parsed'](iid); xy = S[D['days'][int(t['goal_day']) - 1][t['target']]]['xy'][:2]
        for c in acc:
            acc[c][2] += 1
            if not d: continue
            o = d['target']; days = g['days_filter'](d['time'], 3)
            L = {'C1': lambda: g['ranked'](o, None, None, 'clip'), 'C3': lambda: g['ranked'](o, None, None, 'vlemb'),
                 'C4': lambda: g['ranked'](o, days, d['room'], 'vlemb'), 'C5': lambda: g['ranked'](o, days, d['room'], 'rr')}[c]()[:10]
            hit = [sees(FR[fi], xy) for fi in L]
            acc[c][0] += bool(hit[:1] and hit[0]); acc[c][1] += any(hit); per[c][iid] = int(any(hit))
    out[G] = dict(acc=acc, per=per)
for G, v in out.items():
    acc = v['acc']
    print(f'GUARD={G}', {c: f'@1 {a}/{n}  @10 {b}/{n}' for c, (a, b, n) in acc.items()})
json.dump(out, open('results/pilot/recall_conditions.json', 'w'))
