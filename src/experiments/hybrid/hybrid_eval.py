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
    if expand:
        e = G.get(f'exp|{iid}', {}).get('itens')
        if e is None:
            inv = OM['vocab']; s = np.array([label_sim(o, x) for x in inv]); e = [inv[i] for i in np.argsort(-s)[:2]]
        qs += [x for x in e if x != o]
    return qs[:3]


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


def decide(iid, combo):
    index, ground, k, expand = combo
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
            if SOFTROOM and room is not None and len(frames_img) < k:   # filtro de cômodo brando: completa com os outros cômodos
                frames_img = frames_img + [f for f in img_rank(q, dl, None, 'rr') if f not in frames_img]
            frames_cap = img_rank(q, dl, room, 'cap') if index in ('cap', 'fused3') else []
            obs = obj_rank(q, dl, room) if index in ('obj', 'fused', 'fused3') else []
            if ground == 'yoloe' and index == 'obj':
                L += [(ob['conf'], np.array(ob['xy']), FR[ob['frames'][0]]['pose']) for ob in obs[:k]]
                continue
            lists = [x for x in (frames_img, frames_cap, [f for ob in obs for f in ob['frames']]) if x]
            cand = rrf(lists)[:k] if len(lists) > 1 else (lists[0][:k] if lists else [])
            if ground == 'molmo':
                L += [x for x in (locate_any(fi, q) for fi in cand) if x]
            else:   # yoloe: objeto do índice visto num dos quadros candidatos
                cs = set(cand)
                L += [(ob['conf'], np.array(ob['xy']), FR[ob['frames'][0]]['pose']) for ob in obs if cs & set(ob['frames'])]
        if L:
            hits[dl[0] if usual else 0] = [max(L, key=lambda x: x[0])[1]]
            best = max(L, key=lambda x: x[0])
    if not hits:   # como no decisor do piloto: sem ancoragem, meta na pose do melhor quadro
        r = img_rank(o, days, room, 'rr') if index != 'obj' else []
        return (D['pose_goal'](r[0]) if r else None), dict(why='nada localizado')
    if usual:
        p, _ = vote_location(hits); return FREE.approach(np.asarray(p), np.asarray(p) + 1e-3, STANDOFF), {}
    c, xy, seen = best
    return FREE.approach(xy, seen[:2], STANDOFF), {}


SOFTROOM = os.environ.get('SOFTROOM') == '1'
ONLY = os.environ.get('ONLY')
COMBOS = [c for c in itertools.product(('img', 'obj', 'fused', 'cap', 'fused3'), ('molmo', 'yoloe'), (10, 20, 30), (False, True))
          if not (c[0] == 'img' and c[1] == 'yoloe' and False)]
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
json.dump(dict(combos=res, n=len(T['instrucoes']), gpu=bool(G)), open(OUT, 'w'), indent=1)
