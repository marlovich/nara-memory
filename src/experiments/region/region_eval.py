"""Condição C8: busca por regiões no encadeamento completo (respostas do lote region_batch.py).
Ordem dos quadros = reordenador aplicado ao recorte da melhor região (rrr); ancoragem 3D com o Molmo3 no recorte
ampliado (segc) ou, se ele não achar, no quadro inteiro (seg). Sem filtro de cômodo na busca; o cômodo pedido passa a
ser aplicado à posição do objeto ancorado (preferência: se alguma posição ancorada cai no cômodo, só essas contam).
Seleção da posição: SEL=max (maior confiança, como a C6) ou SEL=cluster (concordância entre vistas, como a C7).
Saídas: metas por instrução (mesmo formato do decisor, cond C8) e resumo (alvo nos 10 primeiros, meta correta).
Uso (ambiente ros, GUARD=2, PARSE_SRC=...:P2): region_eval.py <respostas_regioes.jsonl> <saida_goals.json>"""
import os, sys, json, runpy, collections
import numpy as np, yaml
RR, OUT = sys.argv[1:3]
SEL = os.environ.get('SEL', 'max')
MEM = os.environ.get('NARA_DATA', '/home/claude/nara_sim/data') + '/W1/merged_d1-3'
sys.argv = ['d', 'config/worlds/W1', MEM, 'results/pilot/tasks.json', 'results/pilot/model_outputs.jsonl', '/tmp/_region_decide.json']
g = runpy.run_path('src/experiments/pilot/decide_w1.py')
FR, T, resp, locate, FREE, judge = g['FR'], g['T'], g['resp'], g['locate'], g['FREE'], g['judge']
STANDOFF, NC, hyps_from, vote_location = g['STANDOFF'], g['NC'], g['hyps_from'], g['vote_location']
for l in open('results/hybrid/colab_respostas.jsonl'):          # segmentações de quadro inteiro do lote híbrido
    r = json.loads(l)
    if r['k'].startswith('seg|'): resp.setdefault(r['k'], r)
R = {r['k']: r for r in map(json.loads, open(RR))}
for k, r in R.items():                                          # segc entra como chave própria para o locate
    if k.startswith('seg|') or k.startswith('segc|'): resp[k] = r
sys.path.insert(0, 'src/experiments/coverage'); from coverage_diag_vis import sees  # noqa
S = yaml.safe_load(open('config/worlds/W1/spots.yaml')); D = json.load(open('config/worlds/W1/days.json'))
ROOMS = yaml.safe_load(open('config/worlds/W1/rooms.yaml'))
def room_of(xy):
    for name, poly in ROOMS.items():
        P = np.array(poly)
        if P[:, 0].min() <= xy[0] <= P[:, 0].max() and P[:, 1].min() <= xy[1] <= P[:, 1].max(): return name
def loc(fi, o, reg):
    fid = FR[fi]['id']; out = None
    if reg:
        resp_key = f'segc|{fid}|{o}|{reg}'
        if resp_key in resp:   # locate lê resp[f'seg|{id}|{o}']: troca temporária
            bak = resp.get(f'seg|{fid}|{o}'); resp[f'seg|{fid}|{o}'] = resp[resp_key]; out = locate(fi, o)
            if bak is None: resp.pop(f'seg|{fid}|{o}')
            else: resp[f'seg|{fid}|{o}'] = bak
    return out or locate(fi, o)
def cluster_pick(L):
    best, bs = None, -1
    for c, xy, sf, rk in L:
        sc = sum(c2 / np.sqrt(rk2 + 1) for c2, xy2, _, rk2 in L if np.linalg.norm(xy2 - xy) < 0.7)
        if sc > bs: best, bs = (c, xy, sf), sc
    return best
gt = g['gt']; rows = []; r10 = 0; fam = collections.Counter(); famok = collections.Counter()
base = {r['id']: r for r in json.load(open('results/realprofile/goals_hyps.json')) if r['cond'] == 'C6'}
for i in T['instrucoes']:
    iid = i['id']; t = gt[iid]; d, _ = g['parsed'](iid); o = d['target'] if d else None
    xy_t = S[D['days'][int(t['goal_day']) - 1][t['target']]]['xy'][:2]
    lists = [r for k, r in R.items() if k.startswith(f'rrr|{iid}|')]
    tops = []
    for r in lists:
        order = list(np.argsort(-np.array(r['score'])))[:T['top_rerank']]
        tops.append([(r['frames'][j], r['regioes'][j], rank) for rank, j in enumerate(order)])
    hit = any(sees(FR[fi], xy_t) for tp in tops for fi, _, _ in tp if FR[fi]['day'] == int(t['goal_day']))
    r10 += hit
    usual = bool(d) and d['time']['kind'] == 'usual'
    goal, hyps, L_all, cc = None, None, [], []
    if o and tops:
        per_list = []
        for tp in tops:
            L = [(x[0], x[1], x[2], rk) for fi, reg, rk in tp for x in [loc(fi, o, reg)] if x]
            if d and d['room']:
                Lr = [x for x in L if room_of(x[1]) == d['room']]; L = Lr or L
            per_list.append(L); L_all += L
        if usual:
            hits = {k: [max(L, key=lambda x: x[0])[1]] for k, L in enumerate(per_list) if L}
            p, _ = vote_location(hits)
            if p is not None:
                goal = FREE.approach(np.asarray(p), np.asarray(p) + 1e-3, STANDOFF)
                hyps = [dict(xy=list(map(float, p)), conf=1.0, label=o, poses=FREE.approach(np.asarray(p), np.asarray(p) + 1e-3, STANDOFF, k=2))]
                cc = FREE.approach(np.asarray(p), np.asarray(p) + 1e-3, STANDOFF, k=NC)
        elif L_all:
            c, xy, sf = cluster_pick(L_all) if SEL == 'cluster' else max(L_all, key=lambda x: x[0])[:3]
            goal = FREE.approach(xy, sf[:2], STANDOFF)
            others = [x[:3] for x in L_all if np.linalg.norm(x[1] - xy) >= 1.0]
            hyps = hyps_from([(9.9, xy, sf)] + others, o)
            # candidatas como na C6: até NC-2 poses da hipótese principal e a melhor de cada outra hipótese (>= 1 m)
            cc = FREE.approach(xy, sf[:2], STANDOFF, k=max(1, NC - 2)); seenh = [xy]
            for c2, xy2, sf2 in sorted(others, key=lambda x: -x[0]):
                if len(cc) >= NC: break
                if all(np.linalg.norm(xy2 - h) >= 1.0 for h in seenh):
                    seenh.append(xy2); cc += FREE.approach(xy2, sf2[:2], STANDOFF, k=1)
    ok = judge(goal, t['target'], int(t['goal_day']))[2] if goal else False
    cands = cc[:NC]
    b = base[iid]
    row = dict(b); row.update(dict(id=iid, cond='C8', family=t['family'], target=t['target'], llm_target=o, start=b['start'], goal_day=int(t['goal_day']),
                     query_day=b['query_day'], metas=[goal] if goal else [], meta_ok=bool(ok), r10=bool(hit), cands=cands,
                     cands_ok=[judge(c, t['target'], int(t['goal_day']))[2] for c in cands], hyps=hyps or [],
                     hyps_ok=[any(judge(c, t['target'], int(t['goal_day']))[2] for c in h['poses']) for h in (hyps or [])], sel=SEL)); rows.append(row)
    fam[t['family']] += 1; famok[t['family']] += bool(ok)
json.dump(rows, open(OUT, 'w'), default=float, indent=1)
print(f'SEL={SEL} | alvo nos 10 primeiros {r10}/60 | meta correta {sum(r["meta_ok"] for r in rows)}/60 | alguma hipótese certa {sum(any(r["hyps_ok"]) for r in rows)}/60')
print({f: f'{famok[f]}/{fam[f]}' for f in fam})
