#!/usr/bin/env python3
"""Analise dos ensaios em malha fechada. Uso: analyze.py <pasta_dados> <pasta_saida>
Gera summary.json, trials.csv e as figuras do artigo."""
import sys, os, json, math, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import binomtest
from matplotlib.ticker import FuncFormatter; V = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))

D, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
R = pd.DataFrame([json.loads(l) for l in open(f'{D}/results.jsonl')])
R['label'] = R['info'].map(lambda i: i['label']); R['label_ok'] = R.label == R.target
for k in ('t_llm', 't_ret', 't_gr'):
    R[k] = R['info'].map(lambda i: i[k])
R['fallback'] = R['info'].map(lambda i: i.get('fallback', False))
R['goal_ok'] = (R.goal_dist <= 1.0) & (R.goal_bearing <= 35)
M = ['no_memory', 'rag_pose', 'rag_ground']; N = {'no_memory': 'Sem memória', 'rag_pose': 'RAG-pose', 'rag_ground': 'RAG-ancorado'}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return [c - h, c + h]


def summ(x):
    k, n = int(x.success.sum()), len(x)
    return dict(n=n, k=k, sr=k / n, ci=wilson(k, n), spl=x.spl.mean(), dist_med=x.dist.median(),
                dist_iqr=[x.dist.quantile(.25), x.dist.quantile(.75)], time_med=x.time.median(), dec_med=x.t_decision.median(),
                label_ok=int(x.label_ok.sum()), goal_ok=int(x.goal_ok.sum()), no_goal=int((x.status == 'NO_GOAL').sum()),
                nav_fail=int(((x.status != 'SUCCEEDED') & (x.status != 'NO_GOAL')).sum()), fallback=int(x.fallback.sum()))


S = dict(n_total=len(R), overall={m: summ(R[R.method == m]) for m in M},
         kind={k: {m: summ(R[(R.method == m) & (R.kind == k)]) for m in M} for k in ('explicit', 'indirect')},
         memory={int(k): {m: summ(R[(R.method == m) & (R.memory == k)]) for m in M} for k in sorted(R.memory.unique())},
         target={t: {m: [int(R[(R.method == m) & (R.target == t)].success.sum()), int(((R.method == m) & (R.target == t)).sum())] for m in M}
                 for t in R.target.unique()})
P = R.pivot_table(index=['memory', 'target', 'kind'], columns='method', values='success', aggfunc='first').dropna().astype(int)
S['n_pairs'] = len(P); S['paired'] = {}
rng = np.random.default_rng(0); T = P.index.get_level_values('target'); ts = sorted(set(T))
for a, b in (('rag_ground', 'rag_pose'), ('rag_ground', 'no_memory'), ('rag_pose', 'no_memory')):
    w, l = int(((P[a] == 1) & (P[b] == 0)).sum()), int(((P[a] == 0) & (P[b] == 1)).sum())
    g = {t: (P[a] - P[b])[T == t].values for t in ts}
    bs = [np.concatenate([g[t] for t in rng.choice(ts, len(ts))]).mean() for _ in range(10000)]
    S['paired'][f'{a}-{b}'] = dict(win=w, loss=l, diff=float((P[a] - P[b]).mean()), ci_cluster=np.percentile(bs, [2.5, 97.5]).tolist(),
                                   mcnemar_p=binomtest(w, w + l).pvalue if w + l else 1.0)
# decomposicao das falhas
F = {}
for m in M:
    x = R[(R.method == m) & ~R.success]
    lang = ~x.label_ok; none = x.label_ok & (x.status == 'NO_GOAL'); goal = x.label_ok & ~none & ~x.goal_ok
    F[m] = dict(linguagem=int(lang.sum()), sem_meta=int(none.sum()), meta_errada=int(goal.sum()),
                navegacao=int((x.label_ok & x.goal_ok).sum()), total=len(x))
S['failures'] = F
S['label_by_kind'] = {k: [int(v.label_ok.sum()), len(v)] for k, v in R[R.method == 'rag_ground'].groupby('kind')}
S['wrong_labels'] = R[(R.method == 'rag_ground') & ~R.label_ok].groupby(['target', 'kind']).label.first().reset_index().values.tolist()
g = R[R.method == 'rag_ground']
S['latency'] = {k: dict(med=g[k].median(), p95=g[k].quantile(.95), max=g[k].max()) for k in ('t_llm', 't_ret', 't_gr', 'wall_decision')}
th = np.arange(0.5, 3.01, 0.25)
S['curve'] = dict(th=th.tolist(), **{m: [float(((R.dist <= t) & (R.bearing <= 35))[R.method == m].mean()) for t in th] for m in M})
loc = []
for s in (1, 2, 3):
    p = f'{D}/mem{s}/frames.json'
    if os.path.exists(p):
        loc += [math.hypot(f['pose'][0] - f['gt'][0], f['pose'][1] - f['gt'][1]) for f in json.load(open(p)) if f['gt']]
S['amcl_err'] = dict(n=len(loc), mean=float(np.mean(loc)), p95=float(np.percentile(loc, 95)))
S['frames'] = {s: len(json.load(open(f'{D}/mem{s}/frames.json'))) for s in (1, 2, 3)}
json.dump(S, open(f'{O}/summary.json', 'w'), indent=1, default=float, ensure_ascii=False)
R.drop(columns=['info', 'key']).to_csv(f'{O}/trials.csv', index=False)

plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
C = {'no_memory': '#8c8c8c', 'rag_pose': '#5b8db8', 'rag_ground': '#1b3a5c'}; K = {'no_memory': ':', 'rag_pose': '--', 'rag_ground': '-'}
fig, ax = plt.subplots(figsize=(3.4, 2.1))
for m, mk in zip(M, 'sDo'):
    ax.plot(th, np.array(S['curve'][m]) * 100, K[m], marker=mk, ms=3.5, c=C[m], label=N[m])
ax.axvline(1.0, c='k', lw=.6, ls=(0, (2, 2))); ax.set(xlabel='Limiar de distância ao objeto (m)', ylabel='Taxa de sucesso (%)', ylim=(0, 100))
ax.xaxis.set_major_formatter(V); ax.legend(frameon=False, fontsize=7); fig.tight_layout(pad=.3); fig.savefig(f'{O}/fig_limiar.pdf'); fig.savefig(f'{O}/fig_limiar.png', dpi=200)
fig, ax = plt.subplots(figsize=(3.4, 2.1)); x = np.arange(2)
for i, (m, h) in enumerate(zip(M, ('', '///', ''))):
    v = [S['kind'][k][m] for k in ('explicit', 'indirect')]; y = np.array([a['sr'] for a in v]) * 100
    e = np.abs(np.array([a['ci'] for a in v]).T * 100 - y)
    b = ax.bar(x + (i - 1) * .26, y, .24, yerr=e, color=C[m], hatch=h, edgecolor='white', label=N[m], error_kw=dict(lw=.8, capsize=2))
    for xi, a, yy, up in zip(x, v, y, e[1]):
        ax.text(xi + (i - 1) * .26, yy + up + 2, f"{a['k']}/{a['n']}", ha='center', fontsize=6.5)
ax.set_xticks(x, ['Explícita', 'Indireta']); ax.set(ylabel='Taxa de sucesso (%)', ylim=(0, 112)); ax.legend(frameon=False, fontsize=6.5, ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.18))
fig.tight_layout(pad=.3); fig.savefig(f'{O}/fig_tipo.pdf'); fig.savefig(f'{O}/fig_tipo.png', dpi=200)
print(json.dumps({k: S[k] for k in ('n_total', 'overall', 'paired', 'failures', 'label_by_kind', 'wrong_labels', 'latency', 'amcl_err')}, indent=1, default=float, ensure_ascii=False))
