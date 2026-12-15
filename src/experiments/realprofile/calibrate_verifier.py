"""Calibração do verificador ao chegar (YOLOE em CPU) com as imagens da câmera na pose final dos ensaios.

Rótulo de cada imagem: o alvo está à vista da pose final (campo de visão de 100°, até 4 m, sem parede no caminho),
pela posição real do objeto no dia de referência. O verificador procura o alvo nomeado pelo LLM (como faria na
cadeira) e devolve a maior confiança. Saída: confiança e rótulo por imagem, curva precisão-revocação e limiares.
Uso (ambiente ROS): calibrate_verifier.py <W1> <pasta de imagens> <nav.jsonl> <goals.json> <saida.json>
"""
import os, sys, json, glob
import numpy as np, cv2, yaml
from vla_rag_nav.models import Grounder

W, ARR, NAV, GOALS, OUT = sys.argv[1:6]
S = yaml.safe_load(open(f'{W}/spots.yaml')); D = json.load(open(f'{W}/days.json'))
m = yaml.safe_load(open(f'{W}/maps/map_lidar.yaml')); img = cv2.imread(f'{W}/maps/' + m['image'], 0)
res, org = m['resolution'], np.array(m['origin'][:2]); H = img.shape[0]
free = lambda p: img[H - 1 - int((p[1] - org[1]) / res), int((p[0] - org[0]) / res)] > 250


def sees(pose, xy):
    x, y, yaw = pose[:3]; v = np.array(xy) - [x, y]; d = np.linalg.norm(v)
    if d > 4 or d < .3 or abs((np.arctan2(v[1], v[0]) - yaw + np.pi) % (2 * np.pi) - np.pi) > np.radians(50):
        return False
    return all(free(np.array([x, y]) + v * t) for t in np.linspace(.1, 1, int(d / .05)) if (1 - t) * d > .4)


G = {(r['id'], r['cond']): r for r in json.load(open(GOALS))}
N = {(r['id'], r['cond'], r.get('rep')): r for r in map(json.loads, open(NAV))}
gr = Grounder(); rows = []
for f in sorted(glob.glob(f'{ARR}/*.png')):
    iid, cond, rep = os.path.basename(f)[:-4].rsplit('_', 2); rep = int(rep[1:]); n = N.get((iid, cond, rep)); g = G.get((iid, cond))
    if not n or not g or not g.get('llm_target'):
        continue
    xy = S[D['days'][int(g['goal_day']) - 1][g['target']]]['xy'][:2]
    d = gr(cv2.imread(f), [g['llm_target']], conf=0.05)
    rows.append(dict(id=iid, cond=cond, rep=rep, label=g['llm_target'], visible=bool(sees(n['end'], xy)), success=bool(n['sucesso']),
                     conf=round(max([x['conf'] for x in d], default=0.0), 4)))
y = np.array([r['visible'] for r in rows]); c = np.array([r['conf'] for r in rows]); curve = []
for t in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]:
    p = c >= t; tp = int((p & y).sum()); fp = int((p & ~y).sum()); fn = int((~p & y).sum()); tn = int((~p & ~y).sum())
    curve.append(dict(tau=t, tp=tp, fp=fp, fn=fn, tn=tn, precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3)))
json.dump(dict(n=len(rows), visiveis=int(y.sum()), curva=curve, imagens=rows), open(OUT, 'w'), indent=1)
print('imagens', len(rows), '| alvo visível', int(y.sum()))
for e in curve:
    print(e)
