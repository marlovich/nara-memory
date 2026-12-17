"""Tabela do perfil real da cadeira (só para a frente): OR e C6, meta única e árvore de recuperação (BT), 2 repetições.

Por variante: sucessos por repetição, total, IC de Wilson e IC por reamostragem agrupada por local do alvo (os ensaios
de um mesmo local não são independentes), McNemar exato pareado (BT contra meta única, por instrução e repetição),
tempo e caminho dos sucessos (média ± desvio-padrão), candidatas usadas pela BT e casos perto do limite do critério.
Uso: analyze_realprofile.py <nav_single.jsonl> <nav_bt.jsonl (OR, C6 e C7)> <instructions_day3.jsonl> <saida.json>
"""
import sys, json, math, random, statistics as st, collections
from math import comb

S, B, INS, OUT = sys.argv[1:5]
ins = {json.loads(l)['id']: json.loads(l) for l in open(INS)}


def load(p):
    try:
        return [json.loads(l) for l in open(p)]
    except FileNotFoundError:
        return []


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def cluster_ci(rows, reps=20000, seed=1):
    by = collections.defaultdict(list)
    for r in rows:
        by[ins[r['id']]['goal_spot']].append(r['sucesso'])
    keys = list(by); rng = random.Random(seed); v = []
    for _ in range(reps):
        s = [by[rng.choice(keys)] for _ in keys]; v.append(sum(map(sum, s)) / sum(map(len, s)))
    v.sort(); return round(v[int(.025 * reps)], 3), round(v[int(.975 * reps)], 3), len(keys)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


out = {}
rows = {'single': load(S), 'bt': load(B)}
for cond in ('OR', 'C6', 'C7', 'C8', 'C6S', 'C8S', 'C8US'):
    for var in ('single', 'bt'):
        R = [r for r in rows[var] if r['cond'] == cond]
        if not R:
            continue
        k = sum(r['sucesso'] for r in R); n = len(R); succ = [r for r in R if r['sucesso']]
        per_rep = {rep: f"{sum(r['sucesso'] for r in R if r.get('rep') == rep)}/{sum(1 for r in R if r.get('rep') == rep)}" for rep in sorted({r.get('rep') for r in R})}
        e = dict(n=n, sucessos=k, por_rep=per_rep, wilson=wilson(k, n), ic_por_local=cluster_ci(R),
                 tempo=(round(st.mean(r['tempo_nav'] for r in succ), 1), round(st.stdev(r['tempo_nav'] for r in succ), 1)) if len(succ) > 1 else None,
                 caminho=(round(st.mean(r['caminho'] for r in succ), 2), round(st.stdev(r['caminho'] for r in succ), 2)) if len(succ) > 1 else None,
                 perto_do_limite=sorted({r['id'] for r in R if (0.7 < r['dist'] <= 0.9) or (30 < r['ang'] <= 40)}),
                 falhas_por_local=dict(collections.Counter(ins[r['id']]['goal_spot'] for r in R if not r['sucesso'])))
        if var == 'bt':
            e['candidata_usada'] = dict(collections.Counter(str(r.get('cand_used')) for r in R))
            e['avisou_usuario'] = sum(1 for r in R if any(ev.get('node') == 'NotifyUser' for ev in r.get('bt_log', [])))
        out[f'{cond}|{var}'] = e
    a = {(r['id'], r.get('rep')): r['sucesso'] for r in rows['single'] if r['cond'] == cond}
    b = {(r['id'], r.get('rep')): r['sucesso'] for r in rows['bt'] if r['cond'] == cond}
    common = sorted(set(a) & set(b))
    if common:
        bb = sum(b[x] and not a[x] for x in common); cc = sum(a[x] and not b[x] for x in common)
        out[f'{cond}|bt_vs_single'] = dict(pares=len(common), bt_melhor=bb, bt_pior=cc, p_mcnemar=round(mcnemar(bb, cc), 4))
bt = {(r['cond'], r['id'], r.get('rep')): r['sucesso'] for r in rows['bt']}
pairs = [k[1:] for k in bt if k[0] == 'C7' and ('C6',) + k[1:] in bt]
if pairs:   # C7 contra C6, ambos com a árvore, pareados por instrução e repetição
    bb = sum(bt[('C7',) + x] and not bt[('C6',) + x] for x in pairs); cc = sum(bt[('C6',) + x] and not bt[('C7',) + x] for x in pairs)
    out['C7_vs_C6|bt'] = dict(pares=len(pairs), c7_melhor=bb, c7_pior=cc, p_mcnemar=round(mcnemar(bb, cc), 4))
for A, Bc in (('C8', 'C6'), ('C8', 'C7'), ('C8S', 'C6S'), ('C8S', 'C7'), ('C6S', 'C6'), ('C8US', 'C6S'), ('C8US', 'C7'), ('C8US', 'C8S')):
    pr = [k[1:] for k in bt if k[0] == A and (Bc,) + k[1:] in bt]
    if pr:
        bb = sum(bt[(A,) + x] and not bt[(Bc,) + x] for x in pr); cc = sum(bt[(Bc,) + x] and not bt[(A,) + x] for x in pr)
        out[f'{A}_vs_{Bc}|bt'] = dict(pares=len(pr), melhor=bb, pior=cc, p_mcnemar=round(mcnemar(bb, cc), 4))
json.dump(out, open(OUT, 'w'), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(k, json.dumps(v, ensure_ascii=False))
