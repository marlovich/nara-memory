"""Pontua os testes de interpretação. Regras fixadas antes de ver resultados (13 dez. 2026):
- métrica primária: interpretação completa (alvo, cômodo e tempo certos) com a guard2;
- alvo certo: o alvo devolvido, associado pelo Qwen3-Embedding ao mais próximo dos 15 rótulos, é o objeto do gabarito;
- escolha: a variante com mais acertos primários no conjunto dev (empate: P0 vence, depois a mais barata);
- confirmação: no conjunto test, cada variante contra P0, McNemar exato, Holm sobre todas as comparações com P0;
- P5: faixa de acertos entre P0 e P5b-e (mesmo conteúdo, outra formatação).
Uso: score_interp.py <instrucoes.jsonl> <respostas_interp.jsonl> <saida_prefixo>
"""
import json, sys, re, collections, math, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nara_memory'))
from nara_memory.schema import parse, guard2
from scipy.stats import binomtest

GOLD, RESP, OUT = sys.argv[1:4]
G = {i['id']: i for i in map(json.loads, open(GOLD))}
R = {r['k']: r for r in map(json.loads, open(RESP))}
ROOMS = ['bedroom', 'family room', 'living room', 'gym', 'kitchen']
VAR = ['P0', 'P1', 'P2', 'P12', 'P3b', 'P4', 'P5b', 'P5c', 'P5d', 'P5e']
COST = {'P0': 1, 'P5b': 1, 'P5c': 1, 'P5d': 1, 'P5e': 1, 'P1': 2, 'P2': 2, 'P12': 3, 'P3b': 4, 'P4': 10}


def wilson(k, n, z=1.96):
    if not n:
        return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def tnorm(t):
    t = t or {}
    return {'kind': t.get('kind'), **({'k': t.get('k')} if t.get('kind') == 'days_ago' else {})}


def score(v, iid):
    r = R.get(f'{v}|{iid}')
    g = G[iid]['gt']
    out = dict(resposta=r is not None, json=False, alvo=False, comodo=False, tempo=False, completa=False,
               comodo_g=False, tempo_g=False, completa_g=False, truncado=False)
    if r is None:
        return out
    txt = r['texto']
    if v == 'P4':
        if '</think>' not in txt and '"target"' not in txt.split('\n')[-1]:
            out['truncado'] = True
        txt = txt.split('</think>')[-1]
    try:
        d, err = parse(txt, ROOMS)
    except (AttributeError, TypeError):      # desvio do protocolo (13/12): campo com tipo errado, ex. "time": "now" = JSON inválido
        d, err = None, 'tipo'
    if d is None:
        return out
    out['json'] = True
    res = R.get(f"res|{d['target'].strip().lower()}")
    out['alvo'] = bool(res and res['rotulo'] == g['target'])
    out['comodo'] = d.get('room') == g['room']
    out['tempo'] = tnorm(d.get('time')) == tnorm(g['time'])
    out['completa'] = out['alvo'] and out['comodo'] and out['tempo']
    try:
        d2, _, _ = guard2(G[iid]['text'], txt, ROOMS)
    except (AttributeError, TypeError):
        d2 = None
    if d2:
        out['comodo_g'] = d2['room'] == g['room']; out['tempo_g'] = tnorm(d2['time']) == tnorm(g['time'])
        out['completa_g'] = out['alvo'] and out['comodo_g'] and out['tempo_g']
    return out


S = {(v, i): score(v, i) for v in VAR for i in G}
rows = []
for sp in ('dev', 'test', 'piloto'):
    ids = [i for i in G if G[i]['split'] == sp]
    for v in VAR:
        sc = [S[(v, i)] for i in ids]; n = len(ids)
        row = dict(conjunto=sp, variante=v, n=n, respondidas=sum(s['resposta'] for s in sc))
        for m in ('json', 'alvo', 'comodo', 'tempo', 'completa', 'completa_g', 'truncado'):
            row[m] = sum(s[m] for s in sc)
        row['ic_completa_g'] = wilson(row['completa_g'], n)
        rows.append(row)
best = max([r for r in rows if r['conjunto'] == 'dev'], key=lambda r: (r['completa_g'], -COST[r['variante']], r['variante'] == 'P0'))['variante']
test_ids = [i for i in G if G[i]['split'] == 'test']
cmp = []
for v in VAR[1:]:
    b = sum(S[(v, i)]['completa_g'] and not S[('P0', i)]['completa_g'] for i in test_ids)
    c = sum(S[('P0', i)]['completa_g'] and not S[(v, i)]['completa_g'] for i in test_ids)
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    cmp.append(dict(variante=v, melhora=b, piora=c, p=p))
order = sorted(range(len(cmp)), key=lambda j: cmp[j]['p']); m = len(cmp); run_max = 0
for rank, j in enumerate(order):
    run_max = max(run_max, min(1.0, cmp[j]['p'] * (m - rank))); cmp[j]['p_holm'] = round(run_max, 4); cmp[j]['p'] = round(cmp[j]['p'], 4)
fam = collections.defaultdict(dict)
for v in VAR:
    for f in ('class', 'attribute', 'spatial', 'indirect', 'spatiotemporal'):
        ids = [i for i in test_ids if G[i]['family'] == f]
        fam[v][f] = f"{sum(S[(v, i)]['completa_g'] for i in ids)}/{len(ids)}"
p5 = [r['completa_g'] for r in rows if r['conjunto'] == 'test' and r['variante'] in ('P0', 'P5b', 'P5c', 'P5d', 'P5e')]
rep = dict(melhor_no_dev=best, tabela=rows, contra_P0_no_test=cmp, por_familia_test=fam,
           faixa_formatacao_test=[min(p5), max(p5)] if p5 else None)
json.dump(rep, open(OUT + '.json', 'w'), indent=1, ensure_ascii=False)
import csv
with open(OUT + '.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('melhor no dev:', best, '| faixa de formatação no test:', rep['faixa_formatacao_test'])
for r in rows:
    if r['conjunto'] == 'test':
        print(f"{r['variante']:4s} json {r['json']:3d} alvo {r['alvo']:3d} cômodo {r['comodo']:3d} tempo {r['tempo']:3d} "
              f"completa {r['completa']:3d} | com guard2 {r['completa_g']:3d}/{r['n']} {r['ic_completa_g']}")
for c in cmp:
    print(c)
