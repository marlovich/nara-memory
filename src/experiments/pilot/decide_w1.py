#!/usr/bin/env python3
"""Respostas do Colab -> metas do Nav2 por condição, com partida pareada por instrução e avaliação da meta.
Uso (ambiente ROS do v2, VLA_ROBOT=nara): python decide_w1.py <W1> <memória mesclada> <pacote/tarefas.json> <respostas.jsonl> <saida.json>

Condições do piloto (C0, sem memória, fica para o experimento completo, que grava as vistas da partida):
  C1 RAG-pose (OpenCLIP), como no v2        C2 agente com legendas, no estilo do ReMEmbR
  C3 Qwen3-VL-Embedding, pose do quadro      C4 C3 + filtros de dia e cômodo vindos do JSON do LLM
  C5 C4 + reordenação (Qwen3-VL-Reranker)    C6 C5 + ancoragem 3D com Molmo3 (completa)
  OR oráculo de navegação: meta calculada a partir da posição real do alvo no dia de referência (limite superior)
"""
import json, os, re, sys, zlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nara_memory'))
from nara_memory.schema import parse, guard, guard2
from nara_memory.temporal import days_filter, vote_location
from nara_memory.truth_w1 import target_quads
from vla_rag_nav import geometry as G, truth

W, MEM, TJ, RESP, OUT = sys.argv[1:6]
H = os.environ.get('HOUSE_MODELS', os.path.expanduser('~/vla_rag/assets/house_models'))
T = json.load(open(TJ)); FR = T['quadros']; resp = {r['k']: r for r in map(json.loads, open(RESP))}
gt = {i['id']: i for i in map(json.loads, open(f'{W}/instructions_day{T["instrucoes"][0]["query_day"]}.jsonl'))}
class Free(G.FreePoses):
    """approach do v2 com custo assimétrico: passar do standoff (ficar longe) custa 3x mais que ficar perto.
    Com o tampo de um móvel entre a cadeira e o alvo, o custo simétrico empatava perto/longe e escolhia longe."""
    def approach(self, target_xy, seen_from, standoff=0.5, max_gap=1.4, k=None, sep=0.4):
        xy = self.cells_xy(); v = np.asarray(target_xy) - xy; d = np.linalg.norm(v, axis=1); sel = (d - self.front <= max_gap) & (d - self.front >= 0.1)
        xy, v, d = xy[sel], v[sel], d[sel]
        if not len(xy):
            return None if k is None else []
        yaw = np.arctan2(v[:, 1], v[:, 0]); r, c = self.cell(xy); free = self.F[self.bin(yaw), r, c]
        if not free.any():
            return None if k is None else []
        xy, v, d, yaw = xy[free], v[free], d[free], yaw[free]
        a = np.asarray(seen_from) - target_xy; a = a / (np.linalg.norm(a) + 1e-9); cosang = (-v @ a) / d
        e = d - self.front - standoff
        J = np.where(e > 0, 3 * e, -e) + 0.5 * (1 - cosang)
        if k is None:
            i = np.argmin(J); return float(xy[i, 0]), float(xy[i, 1]), float(yaw[i])
        out = []                                      # k melhores poses, a pelo menos `sep` m entre si (candidatas para a BT)
        for i in np.argsort(J):
            if all(np.hypot(xy[i, 0] - o[0], xy[i, 1] - o[1]) >= sep for o in out):
                out.append((float(xy[i, 0]), float(xy[i, 1]), float(yaw[i])))
            if len(out) == k:
                break
        return out


FREE = Free(f'{W}/maps/map_nav.yaml', G.ROBOT['footprint'])
frames = json.load(open(f'{MEM}/frames.json')); K = frames[0]['K']
QUADS = {d: target_quads(f'{W}/day{d}.sdf', H) for d in sorted({g['goal_day'] for g in gt.values()} | {g['query_day'] for g in gt.values()})}
MOLMO_MIN, CRIT = 0.5, dict(max_dist_m=0.8, max_bearing_deg=35)   # mesmos valores do protocolo do v2
NC = int(os.environ.get('NCANDS', 5))   # poses candidatas por instrução para a BT de recuperação
STANDOFF = float(os.environ.get('STANDOFF', 0.3))   # 0,3 m na simulação com o perfil real (tolerância de chegada 0,45 m); o v2 usava 0,5 m
MISSING = set()


def pose_goal(fi):
    p = FR[fi]['pose']; return FREE.nearest(tuple(p))


GUARD = os.environ.get('GUARD', '2') in ('1', '2')     # verificação da interpretação contra o texto (ajuste do piloto W1)
TEXT = {i['id']: i['text'] for i in T['instrucoes']}
CHANGES = {}


# PARSE_SRC=<respostas_interp.jsonl>:<variante> lê a interpretação dos testes de interpretação (ids pil_<id>)
PSRC = {}
if os.environ.get('PARSE_SRC'):
    _f, _v = os.environ['PARSE_SRC'].rsplit(':', 1)
    PSRC = {r['k'].split('|', 1)[1][4:]: r['texto'] for r in map(json.loads, open(_f)) if r['k'].startswith(f'{_v}|pil_')}


def parsed(iid):
    raw = PSRC[iid] if PSRC else resp.get(f'parse|{iid}', {}).get('texto', '')
    if not GUARD:
        return parse(raw, T['rooms'])
    fn = guard2 if os.environ.get('GUARD') == '2' else guard      # GUARD=2: verificação adotada em 13/12/2026
    d, err, ch = fn(TEXT[iid], raw, T['rooms']); CHANGES[iid] = ch
    return d, err


def ranked(o, days, room, key='vlemb'):
    if key == 'clip':
        return resp.get(f'clip|{o}', {}).get('frames', [])
    if key == 'rr' and 'frames' in resp.get(f'rr|{o}', {}):
        r = resp[f'rr|{o}']; ix = [r['frames'][j] for j in np.argsort(-np.array(r['score']))]
    else:
        s = np.array(resp.get(f'vlemb|{o}', {}).get('sim', []))
        if not len(s):
            return []
        ix = list(np.argsort(-s))
    return [int(i) for i in ix if (not days or FR[i]['day'] in days) and (room is None or FR[i]['room'] == room)]


def locate(fi, o):
    r = resp.get(f'seg|{FR[fi]["id"]}|{o}')
    if r is None:
        MISSING.add((FR[fi]['id'], o))
    if not r or not r.get('masks') or (r.get('conf') or 0) < MOLMO_MIN:
        return None
    from pycocotools import mask as M
    try:
        m = M.decode(dict(size=r['masks'][0]['size'], counts=r['masks'][0]['counts'].encode())).astype(bool)
    except Exception:
        return None
    dep = np.load(f"{MEM}/{FR[fi]['id']:04d}.npz")['depth'].astype(np.float32); p = FR[fi]['pose']
    P = G.pixels_to_map(m, dep, K, p)
    if len(P) < 30:
        return None
    rr = np.linalg.norm(P[:, :2] - np.array(p[:2]), axis=1)
    return float(r['conf']), np.median(P[np.abs(rr - np.median(rr)) < .5][:, :2], axis=0), p


def judge(pose, target, day):
    if pose is None:
        return None, None, False
    d, a = truth.score_body(pose, [QUADS[day][target]], G.ROBOT['footprint'])
    return d, a, bool(d <= CRIT['max_dist_m'] and a <= CRIT['max_bearing_deg'])


def start_for(iid, goal_xy):
    """Partida pareada: sorteada (semente da instrução) entre células onde cabe o giro, a 3 m ou mais da meta."""
    c = FREE.cells_turn(); c = c[np.linalg.norm(c - np.asarray(goal_xy), axis=1) >= 3.0]
    rng = np.random.default_rng(zlib.crc32(iid.encode())); x, y = c[rng.integers(len(c))]
    return [float(x), float(y), float(rng.uniform(-np.pi, np.pi))]


NH = int(os.environ.get('NHYPS', 3))   # hipóteses de posição para a verificação ao chegar


def hyps_from(L, o, per=2):
    """Hipóteses distintas (>= 1 m entre si), em ordem de confiança, cada uma com até `per` poses de aproximação."""
    out, seen = [], []
    for c, xy, sf in sorted(L, key=lambda x: -x[0]):
        if all(np.linalg.norm(xy - h) >= 1.0 for h in seen):
            seen.append(xy); out.append(dict(xy=[float(xy[0]), float(xy[1])], conf=float(c), label=o,
                                             poses=FREE.approach(xy, sf[:2], STANDOFF, k=per)))
        if len(out) == NH:
            break
    return out


rows = []
for i in T['instrucoes']:
    iid = i['id']; g = gt[iid]; tgt, gday, qday = g['target'], g['goal_day'], g['query_day']
    d, err = parsed(iid); o = d['target'] if d else None
    days = days_filter(d['time'], qday) if d else []
    room = d['room'] if d else None; usual = bool(d) and d['time']['kind'] == 'usual'
    st = start_for(iid, g['goal_xy'])

    def add(cond, goal, info=None, cands=None, hyps=None):
        dd, aa, ok = judge(goal, tgt, gday)
        cands = cands if cands is not None else ([goal] if goal else [])
        rows.append(dict(id=iid, family=g['family'], sub=g['sub'], target=tgt, query_day=qday, goal_day=gday, cond=cond,
                         start=st, metas=[goal] if goal else [], meta_ok=ok, dist=dd, ang=aa, llm_target=o, parse_err=err, info=info,
                         cands=cands, cands_ok=[judge(c, tgt, gday)[2] for c in cands],
                         hyps=hyps if hyps is not None else [dict(poses=cands)] if cands else [],
                         hyps_ok=[any(judge(c, tgt, gday)[2] for c in h['poses']) for h in (hyps or ([dict(poses=cands)] if cands else []))]))

    # OR: posição real do alvo no dia de referência -> pose de aproximação (isola a navegação)
    q = QUADS[gday][tgt]; add('OR', FREE.approach(q.mean(0), st[:2], STANDOFF), cands=FREE.approach(q.mean(0), st[:2], STANDOFF, k=NC))
    # C1 e C3: quadro mais similar em toda a memória, pose do quadro
    for cond, key in (('C1', 'clip'), ('C3', 'vlemb')):
        r = ranked(o, None, None, key) if o else []
        add(cond, pose_goal(r[0]) if r else None, dict(frame=r[0] if r else None))
    # C2: agente com legendas
    a = re.search(r'\{.*\}', resp.get(f'agent|{iid}', {}).get('resposta', ''), re.S)
    try:
        ans = json.loads(a.group(0))['answer']; fi = int(ans.get('memory', -1))
        yaw = FR[fi]['pose'][2] if 0 <= fi < len(FR) else 0.0
        goal = FREE.nearest((float(ans['x']), float(ans['y']), yaw))
    except Exception:
        goal = None
    add('C2', goal)
    # C4 e C5: filtros (e reordenação); "usual": melhor quadro de cada dia e voto da posição
    for cond, key in (('C4', 'vlemb'), ('C5', 'rr')):
        if not o:
            add(cond, None); continue
        if usual:
            best = {dd: ranked(o, [dd], room, key)[:1] for dd in days}
            p, _ = vote_location({dd: [FR[b[0]]['pose'][:2]] for dd, b in best.items() if b})
            fi = next((b[0] for b in best.values() if b and np.allclose(FR[b[0]]['pose'][:2], p)), None) if p is not None else None
        else:
            r = ranked(o, days, room, key); fi = r[0] if r else None
        add(cond, pose_goal(fi) if fi is not None else None, dict(frame=fi, days=days, room=room))
    # C6: ancoragem 3D nos 10 primeiros candidatos de C5; "usual": voto das posições do objeto entre os dias
    if not o:
        add('C6', None)
    else:
        if usual:
            hits = {}
            for dd in days:
                L = [x for x in (locate(fi, o) for fi in ranked(o, [dd], room, 'rr')[:T['top_rerank']]) if x]
                if L:
                    hits[dd] = [max(L, key=lambda x: x[0])[1]]
            p, _ = vote_location(hits)
            goal = FREE.approach(np.asarray(p), np.asarray(p) + 1e-3, STANDOFF) if p is not None else None
            cc = FREE.approach(np.asarray(p), np.asarray(p) + 1e-3, STANDOFF, k=NC) if p is not None else []
            add('C6', goal, dict(days=days, voted=list(map(float, p)) if p is not None else None), cands=cc)
        else:
            cand = ranked(o, days, room, 'rr')[:T['top_rerank']]
            L = [x for x in (locate(fi, o) for fi in cand) if x]
            cc = []
            if L:
                c, xy, seen = max(L, key=lambda x: x[0]); goal = FREE.approach(xy, seen[:2], STANDOFF)
                # candidatas: as melhores poses da hipótese principal e a melhor de outras hipóteses (>= 1 m dela)
                cc = FREE.approach(xy, seen[:2], STANDOFF, k=max(1, NC - 2))
                hyp = [xy]
                for c2, xy2, seen2 in sorted(L, key=lambda x: -x[0]):
                    if len(cc) >= NC: break
                    if all(np.linalg.norm(xy2 - h) >= 1.0 for h in hyp):
                        hyp.append(xy2); cc += FREE.approach(xy2, seen2[:2], STANDOFF, k=1)
            else:
                goal = pose_goal(cand[0]) if cand else None
            add('C6', goal, dict(n_located=len(L)), cands=cc if L else None, hyps=hyps_from(L, o) if L else None)
json.dump(rows, open(OUT, 'w'), default=float)
import collections
c = collections.Counter((r['cond'], r['meta_ok']) for r in rows)
for cond in ['OR', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6']:
    print(cond, 'meta correta', c[(cond, True)], 'de', c[(cond, True)] + c[(cond, False)])
json.dump(dict(faltam_seg=sorted([[i, o] for i, o in MISSING]), mudancas=CHANGES, guard=GUARD, standoff=STANDOFF),
          open(OUT.replace('.json', '_extra.json'), 'w'), indent=1)
print('segmentações que faltam:', len(MISSING), '| instruções alteradas pela verificação:', sum(bool(v) for v in CHANGES.values()))
