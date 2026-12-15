"""Avalia o verificador do Molmo3 nas imagens de chegada. Rótulos: alvo à vista da pose final (geometria) e ensaio com
sucesso. Uso: score_verify.py <W1> <verificacao.jsonl> <nav.jsonl> [<nav.jsonl> ...] <saida.json>"""
import sys, json, os
import numpy as np, cv2, yaml
W, VER, NAVS, OUT = sys.argv[1], sys.argv[2], sys.argv[3:-1], sys.argv[-1]
S = yaml.safe_load(open(f'{W}/spots.yaml')); D = json.load(open(f'{W}/days.json'))
m = yaml.safe_load(open(f'{W}/maps/map_lidar.yaml')); img = cv2.imread(f'{W}/maps/' + m['image'], 0)
res, org = m['resolution'], np.array(m['origin'][:2]); H = img.shape[0]
free = lambda p: img[H - 1 - int((p[1] - org[1]) / res), int((p[0] - org[0]) / res)] > 250
def sees(pose, xy):
    x, y, yaw = pose[:3]; v = np.array(xy) - [x, y]; d = np.linalg.norm(v)
    if d > 4 or d < .3 or abs((np.arctan2(v[1], v[0]) - yaw + np.pi) % (2 * np.pi) - np.pi) > np.radians(50): return False
    return all(free(np.array([x, y]) + v * t) for t in np.linspace(.1, 1, int(d / .05)) if (1 - t) * d > .4)
ins = {json.loads(l)['id']: json.loads(l) for l in open(f'{W}/instructions_day3.jsonl')}
N = {}
for f in NAVS:
    for l in open(f):
        r = json.loads(l); N[(r['id'], r['cond'], r.get('rep'))] = r
rows = []
for l in open(VER):
    if not l.strip(): continue
    v = json.loads(l); name = v['k'].split('|')[1][:-5]; iid, cond, rep = name.rsplit('_', 2); n = N.get((iid, cond, int(rep[1:])))
    if not n: continue
    t = ins[iid]; xy = S[D['days'][int(t['goal_day']) - 1][t['target']]]['xy'][:2]
    rows.append(dict(id=iid, cond=cond, rep=int(rep[1:]), conf=v.get('conf') or 0.0, visible=bool(sees(n['end'], xy)), success=bool(n['sucesso']), s=v.get('s')))
out = dict(n=len(rows), por_rotulo={})
for lab in ('visible', 'success'):
    y = np.array([r[lab] for r in rows]); c = np.array([r['conf'] for r in rows]); cur = []
    for t in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        p = c >= t; tp, fp, fn, tn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()), int((~p & ~y).sum())
        cur.append(dict(tau=t, tp=tp, fp=fp, fn=fn, tn=tn, precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3),
                        especificidade=round(tn / max(tn + fp, 1), 3)))
    out['por_rotulo'][lab] = dict(positivos=int(y.sum()), curva=cur)
out['tempo_s'] = round(float(np.mean([r['s'] for r in rows if r['s']])), 2); out['imagens'] = rows
json.dump(out, open(OUT, 'w'), indent=1)
print('imagens', len(rows), '| tempo médio por imagem (T4)', out['tempo_s'], 's')
for lab, v in out['por_rotulo'].items():
    print(lab, 'positivos', v['positivos'])
    for e in v['curva']: print('  ', e)
