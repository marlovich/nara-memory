"""2ª rodada: alvo nos 10 primeiros (etapa de embeddings) com OpenCLIP e Qwen3-VL-Embedding, com e sem recortes uniformes."""
import json, sys, zipfile, numpy as np
from math import comb
sys.path.insert(0, 'src/experiments/coverage'); from coverage_diag_vis import visible_frames, FR
H = json.load(zipfile.ZipFile(sys.argv[1]).open('pacote_regioes/region.json'))
U = np.array(H['uniforme'], bool); ALVO = {i['id']: i['alvo'] for i in H['instrucoes']}
cov = json.load(open('results/coverage/coverage_diag.json'))['instrucoes']
z = np.load('results/region/clip_scores.npz'); CQ = {q: k for k, q in enumerate(z['consultas'])}; CS = z['S'].astype(np.float32)
V = {}
for f in ('results/region/respostas_regioes.jsonl', 'results/region/respostas_u.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['k'].startswith(('rvl|', 'rvlu|')): V[r['k']] = r
def mc(a, b):
    x, y = int((b & ~a).sum()), int((a & ~b).sum()); n = x + y
    return x, y, round(min(1, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n), 4) if n else 1.0
def rank(sc, r):
    vis = set(visible_frames(r)); cand = [k for k, f in enumerate(FR) if f['day'] == r['goal_day']]
    o = sorted(cand, key=lambda k: -sc[k]); return min(o.index(k) for k in vis)
out = {}
for r in cov:
    q = ALVO[r['id']]
    if not q: continue
    S = CS[CQ[q]]; Sm = S.copy(); Sm[U] = -9
    v, vu = V[f'rvl|{q}'], V[f'rvlu|{q}']
    for name, sc in (('clip_inteira', S[:, 0]), ('clip_regioes', S[:, 1:].max(1)), ('clip_regioes_sem_unif', Sm[:, 1:].max(1)),
                     ('clip_todas14', S.max(1)), ('qwen_inteira', np.array(v['inteiro'])), ('qwen_regioes', np.array(v['nota'])),
                     ('qwen_regioes_sem_unif', np.array(vu['nota']))):
        out.setdefault(name, []).append(rank(sc, r))
res = {}
for k, v in out.items():
    v = np.array(v); res[k] = dict(top10=int((v < 10).sum()), top50=int((v < 50).sum()), mediana=float(np.median(v)), n=len(v))
    print(f'{k:24s} {res[k]}')
T = {k: np.array(v) < 10 for k, v in out.items()}
for a, b in (('clip_inteira', 'clip_regioes'), ('clip_inteira', 'clip_regioes_sem_unif'), ('clip_regioes', 'clip_regioes_sem_unif'),
             ('qwen_inteira', 'qwen_regioes_sem_unif'), ('qwen_regioes', 'qwen_regioes_sem_unif')):
    res[f'{b}_vs_{a}'] = mc(T[a], T[b]); print(b, 'vs', a, '(melhores, piores, p):', res[f'{b}_vs_{a}'])
json.dump(res, open('results/region/checks/round2_retrieval.json', 'w'), indent=1)
