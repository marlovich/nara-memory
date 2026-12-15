"""Grade de combinações de busca e ancoragem no conjunto de desenvolvimento (piloto W1, 60 instruções), sem GPU.

Reaproveita o decisor do piloto (decide_w1.py, por runpy) para a interpretação (P2 + guard2), os filtros de dia e cômodo,
os rankings de imagem já gravados (Qwen3-VL-Embedding e Reranker), as máscaras do Molmo3 já calculadas, a pose de
aproximação e o julgamento contra a verdade de campo. Acrescenta:
  - memória por objetos (object_memory.py, YOLOE): cada objeto tem rótulo, dia, cômodo e posição no mapa;
  - casamento do alvo com rótulos e com itens do inventário por similaridade de texto (OpenCLIP, local);
  - fusão de rankings (RRF) entre imagem e objetos;
  - ancoragem pelo Molmo3 (máscaras gravadas) ou direto pela posição do objeto (YOLOE).
Sinais que exigem GPU (legendas com Qwen3-Embedding, expansão pelo LLM, Molmo3 em quadros novos) entram pelo
pacote do Colab (hybrid_batch.py); aqui, um quadro sem máscara gravada conta como não ancorado.

Uso (ambiente ROS, VLA_ROBOT=nara, GUARD=2, PARSE_SRC=...:P2):
  hybrid_eval.py <W1> <memória> <tasks.json> <model_outputs.jsonl> <object_memory.json> <saida.json> [respostas_gpu.jsonl]
"""
import os, sys, json, runpy, itertools, collections
import numpy as np

W, MEM, TJ, RESP, OBJ, OUT = sys.argv[1:7]; GPU = sys.argv[7] if len(sys.argv) > 7 else None
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['decide', W, MEM, TJ, RESP, '/tmp/_decide_hybrid.json']
D = runpy.run_path(os.path.join(here, '..', 'pilot', 'decide_w1.py'))
FR, gt, T = D['FR'], D['gt'], D['T']; FREE, judge, locate, ranked = D['FREE'], D['judge'], D['locate'], D['ranked']
parsed, days_filter, vote_location, STANDOFF = D['parsed'], D['days_filter'], D['vote_location'], D['STANDOFF']
OM = json.load(open(OBJ)); OBJS = OM['objects']
G = {}
if GPU:
    G = {r['k']: r for r in map(json.loads, open(GPU))}

from vla_rag_nav.models import ClipEncoder
clip = ClipEncoder(); _tc = {}


def tv(s):
    if s not in _tc:
        _tc[s] = clip.text(f'a photo of a {s}')
    return _tc[s]


def label_sim(q, label):
    if q == label or q in label.split() or label.endswith(' ' + q):
        return 1.0
    return float(tv(q) @ tv(label))


def queries(iid, o, expand):
    """Alvo do LLM e, com expansão, itens do inventário: do LLM (pacote GPU) se houver, senão os 2 mais próximos (CLIP)."""
    qs = [o]
    if expand == 'auto' and in_inv(o):
        return qs
    if expand:
        e = G.get(f'exp|{iid}', {}).get('itens')
        if e is None:
            inv = OM['vocab']; s = np.array([label_sim(o, x) for x in inv]); e = [inv[i] for i in np.argsort(-s)[:2]]
        qs += [x for x in e if x != o]
    return qs[:3]


def in_inv(o):
    inv = OM['vocab'] if 'inv_full' not in OM else OM['inv_full']
    return any(o == x or o in x.split() or x.endswith(' ' + o) or o.endswith(' ' + x) for x in INV)


INV = next(json.loads(l) for l in open(os.environ.get('INTERP', 'results/interpretation/model_outputs.jsonl')) if json.loads(l)['k'] == 'inventario')['itens']


def obj_rank(q, days, room, tau=0.85):
    c = [(label_sim(q, ob['label']) * ob['conf'] * min(1.0, 0.5 + 0.1 * ob['n']), ob) for ob in OBJS
         if (not days or ob['day'] in days) and (room is None or ob['room'] == room)]
    return [ob for s, ob in sorted(c, key=lambda x: -x[0]) if label_sim(q, ob['label']) >= tau]


def img_rank(q, days, room, src):
    if src == 'cap':
        r = G.get(f'capsim|{q}')
        if not r:
            return []
        s = np.array(r['sim']); ix = list(np.argsort(-s))
        return [int(i) for i in ix if (not days or FR[i]['day'] in days) and (room is None or FR[i]['room'] == room)]
    if f'rr|{q}' not in D['resp'] and f'rr|{q}' in G:
        D['resp'][f'rr|{q}'] = G[f'rr|{q}']; D['resp'][f'vlemb|{q}'] = G.get(f'vlemb|{q}', {})
    return ranked(q, days, room, src)


def rrf(lists, k=60):
    sc = collections.defaultdict(float)
    for L in lists:
        for r, x in enumerate(L):
            sc[x] += 1.0 / (k + r + 1)
    return [x for x, _ in sorted(sc.items(), key=lambda t: -t[1])]


def locate_any(fi, q):
    if f'seg|{FR[fi]["id"]}|{q}' not in D['resp'] and f'seg|{FR[fi]["id"]}|{q}' in G:
        D['resp'][f'seg|{FR[fi]["id"]}|{q}'] = G[f'seg|{FR[fi]["id"]}|{q}']
    return locate(fi, q)


SEL = os.environ.get('SEL', 'max')
LAST = {}


def select(L):
    """Escolhe a posição do alvo entre as ancoragens: 'max' (maior confiança, como no piloto), 'first' (melhor posição
    no ranking) ou 'cluster' (consenso entre vistas: agrupa a < 0,7 m e soma confiança/(posição+1))."""
    L = [x if len(x) == 4 else (*x, 0) for x in L]
    if SEL == 'first':
        return min(L, key=lambda x: x[3])
    if SEL == 'cluster':
        cl = []
        for x in sorted(L, key=lambda x: x[3]):
            for c in cl:
                if np.linalg.norm(c[0][1] - x[1]) < 0.7:
                    c.append(x); break
            else:
                cl.append([x])
        best = max(cl, key=lambda c: sum(e[0] / (e[3] + 1) ** 0.5 for e in c))
        return max(best, key=lambda x: x[0])
    return max(L, key=lambda x: x[0])


def decide(iid, combo):
    index, ground, k, expand, soft = combo
    d, err = parsed(iid)
    if not d:
        return None, dict(why='sem interpretação')
    o = d['target']; qday = gt[iid]['query_day']; days = days_filter(d['time'], qday); room = d['room']
    usual = d['time']['kind'] == 'usual'
    per_day = [[dd] for dd in days] if usual else [days]
    hits = {}
    for dl in per_day:
        L = []   # (confiança, xy, de onde foi visto)
        for q in queries(iid, o, expand):
            frames_img = img_rank(q, dl, room, 'rr') if index in ('img', 'fused', 'fused3') else []
            if soft and room is not None and len(frames_img) < k:   # filtro de cômodo brando: completa com os outros cômodos
                frames_img = frames_img + [f for f in img_rank(q, dl, None, 'rr') if f not in frames_img]
            frames_cap = img_rank(q, dl, room, 'cap') if index in ('cap', 'fused3') else []
            obs = obj_rank(q, dl, room) if index in ('obj', 'fused', 'fused3') else []
            if ground == 'yoloe' and index == 'obj':
                L += [(ob['conf'], np.array(ob['xy']), FR[ob['frames'][0]]['pose']) for ob in obs[:k]]
                continue
            lists = [x for x in (frames_img, frames_cap, [f for ob in obs for f in ob['frames']]) if x]
            cand = rrf(lists)[:k] if len(lists) > 1 else (lists[0][:k] if lists else [])
            if ground == 'molmo':
                for rk, fi in enumerate(cand):
                    x = locate_any(fi, q)
                    if x:
                        L.append((x[0], x[1], x[2], rk + (0 if q == o else 100)))
            else:   # yoloe: objeto do índice visto num dos quadros candidatos
                cs = set(cand)
                L += [(ob['conf'], np.array(ob['xy']), FR[ob['frames'][0]]['pose']) for ob in obs if cs & set(ob['frames'])]
        if L and SEL == 'oracle':   # teto: alguma ancoragem leva a uma meta correta? (só para análise)
            t = gt[iid]; okL = [x for x in L if judge(FREE.approach(x[1], x[2][:2], STANDOFF), t['target'], t['goal_day'])[2]]
            best = okL[0] if okL else max(L, key=lambda x: x[0]); hits[dl[0] if usual else 0] = [best[1]]
        elif L:
            best = select(L)
            hits[dl[0] if usual else 0] = [best[1]]
    LAST['L'] = L if 'L' in dir() else []
    if not hits:   # como no decisor do piloto: sem ancoragem, meta na pose do melhor quadro
        r = img_rank(o, days, room, 'rr') if index != 'obj' else []
        return (D['pose_goal'](r[0]) if r else None), dict(why='nada localizado')
    if usual:
        p, _ = vote_location(hits); return FREE.approach(np.asarray(p), np.asarray(p) + 1e-3, STANDOFF), {}
    c, xy, seen = best[:3]
    return FREE.approach(xy, seen[:2], STANDOFF), {}


ONLY = os.environ.get('ONLY')
COMBOS = [c for c in itertools.product(('img', 'cap', 'fused3', 'obj', 'fused'), ('molmo',), (10, 20), (False, 'auto', True), (False, True))]
if not G:
    COMBOS = [c for c in COMBOS if c[0] not in ('cap', 'fused3')]
if ONLY:
    COMBOS = [c for c in COMBOS if '|'.join(map(str, c)) in ONLY.split(',')]
res = {}
for combo in COMBOS:
    ok = []
    for i in T['instrucoes']:
        iid = i['id']; t = gt[iid]
        goal, info = decide(iid, combo)
        ok.append(bool(judge(goal, t['target'], t['goal_day'])[2]))
    fam = collections.Counter(gt[i['id']]['family'] for i, o in zip(T['instrucoes'], ok) if o)
    key = '|'.join(map(str, combo)); res[key] = dict(correct=int(sum(ok)), per=[int(x) for x in ok], by_family=dict(fam))
    print(f'{key:28s} meta correta {sum(ok):2d}/60  {dict(fam)}', flush=True)
json.dump(dict(combos=res, n=len(T['instrucoes']), gpu=bool(G), sel=SEL), open(OUT, 'w'), indent=1)

if os.environ.get('EXPORT'):   # metas da condição escolhida (C7), no formato de decide_w1.py, com hipóteses para a árvore
    combo = tuple(json.loads(os.environ['EXPORT_COMBO'])); base = {r['id']: r for r in json.load(open(os.environ['BASE_GOALS'])) if r['cond'] == 'C6'}
    rows = []
    for i in T['instrucoes']:
        iid = i['id']; t = gt[iid]; LAST.clear(); goal, info = decide(iid, combo); L = [x if len(x) == 4 else (*x, 0) for x in LAST.get('L', [])]
        cl = []
        for x in sorted(L, key=lambda x: x[3]):
            for c in cl:
                if np.linalg.norm(c[0][1] - x[1]) < 0.7:
                    c.append(x); break
            else:
                cl.append([x])
        cl.sort(key=lambda c: -sum(e[0] / (e[3] + 1) ** 0.5 for e in c))
        hyps = []
        for c in cl[:3]:
            b_ = max(c, key=lambda e: e[0])
            hyps.append(dict(xy=[float(b_[1][0]), float(b_[1][1])], conf=float(b_[0]), label=base[iid]['llm_target'],
                             poses=FREE.approach(b_[1], b_[2][:2], STANDOFF, k=2)))
        if goal is not None and not hyps:
            hyps = [dict(xy=None, conf=0.0, label=base[iid]['llm_target'], poses=[goal])]
        dd, aa, ok = judge(goal, t['target'], t['goal_day'])
        cands = hyps[0]['poses'] + [p_ for h in hyps[1:] for p_ in h['poses'][:1]] if hyps else ([goal] if goal else [])
        rows.append(dict(base[iid], cond='C7', metas=[goal] if goal else [], meta_ok=ok, dist=dd, ang=aa, info=dict(combo=list(combo), sel=SEL),
                         cands=cands, cands_ok=[judge(c, t['target'], t['goal_day'])[2] for c in cands], hyps=hyps,
                         hyps_ok=[any(judge(c, t['target'], t['goal_day'])[2] for c in h['poses']) for h in hyps]))
    json.dump(rows, open(os.environ['EXPORT'], 'w'), default=float)
    print('C7 exportada:', sum(r['meta_ok'] for r in rows), 'metas corretas;', sum(any(r['hyps_ok']) for r in rows), 'com alguma hipótese correta')
