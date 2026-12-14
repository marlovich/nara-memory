"""Memoria de preferencias (formula do TFM): separa filtro de usuario e contexto. Uso: prefs.py <respostas.jsonl> <saida.json>"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = json.load(open(os.path.expanduser('~/work/v2_nara/pkg/prefs.json'))); M, Q = P['memories'], P['queries']
resp = {r['k']: r for r in map(json.loads, open(sys.argv[1]))}; S = np.array(resp['pref|sim']['sim'])
def top(i, filt, w):
    q = Q[i]; c = np.array([np.mean([q[f] == m[f] for f in ('user_id', 'location', 'task', 'goal')]) for m in M]); s = (1 - w) * S[i] + w * c
    if filt: s = np.where([m['user_id'] == q['user_id'] for m in M], s, -9)
    return M[int(np.argmax(s))]
VAR = dict(A=(False, 0), B=(True, 0), C=(False, .1), D=(True, .1)); out = dict(casos=[])
for i, q in enumerate(Q): out['casos'].append(dict(q, **{v: dict(mem=top(i, *a)['id'], ok=top(i, *a)['room'] == q['preferred_room'] and top(i, *a)['goal'] == q['object']) for v, a in VAR.items()}))
t = [c for c in out['casos'] if c['split'] == 'test']; g = dict(todas=t, muda_com_tarefa=[c for c in t if not c['same_room_for_both_tasks']], sem_pista=[c for c in t if not c['cued']])
out['acertos'] = {n: dict(n=len(x), **{v: sum(c[v]['ok'] for c in x) for v in VAR}) for n, x in g.items()}
out['curva_w'] = {sp: {str(w): int(sum(top(i, True, w)['room'] == q['preferred_room'] and top(i, True, w)['goal'] == q['object'] for i, q in enumerate(Q) if q['split'] == sp)) for w in (0, .05, .1, .2, .3, .5)} for sp in ('dev', 'test')}
json.dump(out, open(sys.argv[2], 'w'), indent=1); print(json.dumps({k: out[k] for k in ('acertos', 'curva_w')}, indent=1))
