"""Diagnóstico da falha principal: por que a memória não entrega o alvo?
Para cada instrução (60, piloto W1): quantos quadros da memória veem o alvo no dia de referência (geometria: campo de
visão de 100°, até 4 m, sem parede), em que posição o melhor desses quadros aparece na ordenação da C5 (embedding +
filtros + reordenação) e sem filtros (C3), e se a C6/C7 acertou a meta. Classes:
  nunca_visto    — nenhum quadro do dia de referência vê o alvo (falha de cobertura da patrulha);
  filtrado       — há quadros que veem o alvo, mas nenhum passa pelos filtros de dia/cômodo da interpretação;
  mal_ordenado   — passa pelos filtros, mas o melhor fica fora dos 10 primeiros;
  recuperado     — algum dos 10 primeiros vê o alvo.
Uso (ambiente ROS, GUARD=2, PARSE_SRC=...:P2): coverage_diag.py <saida.json>"""
import os, sys, json, runpy, collections
import numpy as np, yaml, cv2
OUT = sys.argv[1]
W = 'config/worlds/W1'; S = yaml.safe_load(open(f'{W}/spots.yaml')); D = json.load(open(f'{W}/days.json'))
m = yaml.safe_load(open(f'{W}/maps/map_lidar.yaml')); img = cv2.imread(f'{W}/maps/' + m['image'], 0)
res, org = m['resolution'], np.array(m['origin'][:2]); H = img.shape[0]
free = lambda p: img[H - 1 - int((p[1] - org[1]) / res), int((p[0] - org[0]) / res)] > 250
def sees(f, xy, dmax=4.0):
    x, y, yaw = f['pose'][:3]; v = np.array(xy) - [x, y]; d = np.linalg.norm(v)
    if d > dmax or d < .3 or abs((np.arctan2(v[1], v[0]) - yaw + np.pi) % (2 * np.pi) - np.pi) > np.radians(50): return False
    return all(free(np.array([x, y]) + v * t) for t in np.linspace(.1, 1, int(d / .05)) if (1 - t) * d > .4)
MEM = os.environ.get('NARA_DATA', '/home/claude/nara_sim/data') + '/W1/merged_d1-3'
sys.argv = ['d', W, MEM, 'results/pilot/tasks.json', 'results/pilot/model_outputs.jsonl', '/tmp/_cov_decide.json']
g = runpy.run_path('src/experiments/pilot/decide_w1.py'); FR = g['FR']; gt = g['gt']
c6 = {r['id']: r for r in json.load(open('results/realprofile/goals_hyps.json')) if r['cond'] == 'C6'}
c7 = {r['id']: r for r in json.load(open('results/hybrid/goals_C7.json'))}
rows = []
for i in g['T']['instrucoes']:
    iid = i['id']; t = gt[iid]; gd = int(t['goal_day']); xy = S[D['days'][gd - 1][t['target']]]['xy'][:2]
    vis_day = [k for k, f in enumerate(FR) if f.get('day') == gd and sees(f, xy)]
    vis_any = [k for k, f in enumerate(FR) if sees(f, xy)]
    vis_2m = [k for k in vis_day if sees(FR[k], xy, 2.0)]
    d, _ = g['parsed'](iid); r = dict(id=iid, family=i.get('family'), target=t['target'], goal_day=gd, spot=D['days'][gd - 1][t['target']],
                                      n_vis_dia=len(vis_day), n_vis_2m=len(vis_2m), n_vis_qualquer_dia=len(vis_any))
    if d:
        days = g['days_filter'](d['time'], 3)
        L5 = g['ranked'](d['target'], days, d['room'], 'rr'); L3 = g['ranked'](d['target'], None, None, 'vlemb')
        rk = lambda L: min([L.index(k) for k in vis_day if k in L], default=None)
        r.update(llm_target=d['target'], room=d['room'], time=d['time'], rank_c5=rk(L5), rank_c3=rk(L3),
                 n_vis_pos_filtro=sum(k in L5 for k in vis_day), n_cand_c5=len(L5))
    if not vis_day: cls = 'nunca_visto'
    elif not d or r.get('n_vis_pos_filtro', 0) == 0: cls = 'filtrado'
    elif r['rank_c5'] is None or r['rank_c5'] >= 10: cls = 'mal_ordenado'
    else: cls = 'recuperado'
    r.update(classe=cls, c6_ok=bool(c6.get(iid, {}).get('meta_ok')), c7_ok=bool(c7.get(iid, {}).get('meta_ok')))
    rows.append(r)
tab = collections.Counter(r['classe'] for r in rows)
out = dict(resumo={c: dict(n=tab[c], c6_ok=sum(r['c6_ok'] for r in rows if r['classe'] == c), c7_ok=sum(r['c7_ok'] for r in rows if r['classe'] == c))
                   for c in ('nunca_visto', 'filtrado', 'mal_ordenado', 'recuperado')}, instrucoes=rows)
json.dump(out, open(OUT, 'w'), indent=1, ensure_ascii=False)
print(json.dumps(out['resumo'], indent=1))
for c in ('nunca_visto', 'filtrado', 'mal_ordenado'):
    print(c, [(r['id'], r['family'], r['target'], r.get('llm_target'), r['spot'], r['n_vis_dia'], r.get('rank_c5'), r.get('rank_c3')) for r in rows if r['classe'] == c])
