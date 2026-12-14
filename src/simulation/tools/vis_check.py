"""Revocação da busca: um quadro 'vê' o alvo se ele está no campo de visão (do K), a <= 4 m e sem parede no meio (map_lidar)."""
import json, sys, yaml, numpy as np, cv2
W, MEM, TJ, RESP = sys.argv[1:5]
T = json.load(open(TJ)); FR = T['quadros']; D = json.load(open(f'{W}/days.json')); S = yaml.safe_load(open(f'{W}/spots.yaml'))
R = {r['k']: r for r in map(json.loads, open(RESP))}
gt = {i['id']: i for i in map(json.loads, open(f'{W}/instructions_day3.jsonl'))}
m = yaml.safe_load(open(f'{W}/maps/map_lidar.yaml')); img = cv2.imread(f'{W}/maps/' + m['image'], 0); res, org = m['resolution'], np.array(m['origin'][:2]); H = img.shape[0]
def free(p):
    c = np.floor((p - org) / res).astype(int); return img[H - 1 - c[1], c[0]] > 250
def sees(f, xy):
    x, y, yaw = f['pose']; v = np.array(xy) - [x, y]; d = np.linalg.norm(v)
    if d > 4 or d < 0.3: return False
    if abs((np.arctan2(v[1], v[0]) - yaw + np.pi) % (2 * np.pi) - np.pi) > np.radians(50): return False
    return all(free(np.array([x, y]) + v * t) for t in np.linspace(0.1, 1, int(d / 0.05)) if (1 - t) * d > 0.4)   # o móvel de apoio não oculta o objeto em cima dele
vis = {}
out = []
for iid, g in gt.items():
    tgt = g['target']; p = json.loads(R[f'parse|{iid}']['texto']); o = p.get('target')
    s = R.get(f'vlemb|{o}'); c = R.get(f'clip|{o}')
    seen = [i for i, f in enumerate(FR) if sees(f, S[D['days'][int(f['day']) - 1][tgt]]['xy'])]
    row = dict(id=iid, alvo=tgt, llm=o, n_vis=len(seen))
    for nm, r in (('vlemb', s), ('clip', c)):
        if r is None: continue
        top = np.array(r['frames']) if 'frames' in r else np.argsort(-np.array(r['sim']))
        row[nm + '@1'] = int(top[0] in seen); row[nm + '@10'] = int(bool(set(top[:10]) & set(seen)))
    out.append(row)
import collections
print('instruções', len(out), '; alvos sem nenhum quadro que o veja:', sum(r['n_vis'] == 0 for r in out))
for k in ['vlemb@1', 'vlemb@10', 'clip@1', 'clip@10']:
    v = [r[k] for r in out if k in r]; print(k, sum(v), '/', len(v))
# aleatório: fração média de quadros que veem o alvo
print('chance @1 ~', round(np.mean([r['n_vis'] / len(FR) for r in out]), 3))
json.dump(out, open('results/revocacao_busca.json', 'w'), indent=1)
