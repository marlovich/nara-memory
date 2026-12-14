"""Transforma as respostas (Molmo3, YOLOE ou oraculo) em metas do Nav2 e avalia a meta contra a verdade de campo.
Uso: decide.py <respostas.jsonl | previa> <saida.json>. 'previa': sem GPU, com o alvo correto dado, so YOLOE e oraculo."""
import sys, os, json, yaml, numpy as np, cv2
R = os.path.expanduser('~/work/ws/src/vla_rag_nav'); sys.path.insert(0, R)
from vla_rag_nav import geometry as G, truth, models
W = os.path.expanduser('~/work/v2_nara'); D = os.path.expanduser('~/work/data_nara'); H = os.path.expanduser('~/work/assets/house_models'); SDF = R + '/worlds/small_house.sdf'
pr = yaml.safe_load(open(R + '/v2/protocolo.yaml')); cfg = yaml.safe_load(open(R + '/config/experiment.yaml'))
T = json.load(open(W + '/pkg/tarefas.json')); V = json.load(open(W + '/views.json')); PLAN = json.load(open(W + '/plan.json')); FR = G.free_space(R + '/maps'); CR = pr['criterio']; NV = pr['n_vistas']
K = json.load(open(f'{D}/mem1/frames.json'))[0]['K']; assert abs(K[0] - 320 / np.tan(G.ROBOT['hfov'] / 2)) < 1


def pose_of(n): return V[n]['pose'] if n in V else T['quadros'][n[1]][int(n[3:])]['pose']
def depth_of(n): return np.load(f'{W}/views/{n}.npz' if n in V else f'{D}/mem{n[1]}/{n[3:]}.npz')['depth'].astype(np.float32)
def boxes3d(pats):
    """Caixas orientadas com faixa de altura das instancias do alvo."""
    import xml.etree.ElementTree as ET, trimesh
    out = []; qs = truth.footprints(SDF, H, pats); incs = [i for i in ET.parse(SDF).getroot().iter('include') if any(p in i.find('uri').text for p in pats)]
    for q, i in zip(qs, incs):
        z0 = float(i.find('pose').text.split()[2]); s = ET.parse(f"{H}/{i.find('uri').text.strip().split('//')[1]}/model.sdf").getroot(); lo, hi = 9e9, -9e9
        for v in s.iter('visual'):
            m = v.find('geometry/mesh')
            if m is None: r = float(v.find('geometry/sphere/radius').text); b = (-r, r)
            else: f = f"{H}/{m.find('uri').text.split('//')[1]}"; b = trimesh.load(f, force='scene').bounds[:, 2] * truth.dae_unit(f)
            lo, hi = min(lo, b[0]), max(hi, b[1])
        out.append((q, z0 + lo, z0 + hi))
    return out


class Yoloe:
    def __init__(s): s.g = models.Grounder(); s.c = {}
    def __call__(s, n, o, tgt):
        if (n, o) not in s.c:
            d = s.g(cv2.imread(f'{W}/pkg/img/{n}.webp'), [o], 0.05); s.c[n, o] = (d[0]['conf'], d[0]['mask']) if d else (0.0, None)
        return s.c[n, o]


class Molmo3:
    def __init__(s, resp): s.r = resp
    def __call__(s, n, o, tgt):
        r = s.r.get(f'seg|{n}|{o}')
        if r is None: raise KeyError(f'sem resposta: {n}, {o}')
        if not r.get('masks'): return 0.0, None
        from pycocotools import mask as M
        return float(r['conf'] if r['conf'] is not None else 1.0), M.decode(dict(size=r['masks'][0]['size'], counts=r['masks'][0]['counts'].encode())).astype(bool)


class Oracle:
    """Limite superior: pixels cujo ponto 3D cai na caixa real do alvo. Nao e um modelo de visao."""
    def __init__(s): s.b = {t: boxes3d(sp['models']) for t, sp in cfg['targets'].items()}; s.c = {}
    def __call__(s, n, o, tgt):
        if (n, tgt) not in s.c:
            d = depth_of(n); ok = np.isfinite(d) & (d > .15) & (d < 9.5); P = np.full((*d.shape, 3), np.nan); P[ok] = G.pixels_to_map(ok, d, K, pose_of(n), False); best = (0.0, None)
            for q, z0, z1 in s.b[tgt]:
                c = q.mean(0); u = q[1] - q[0]; v = q[3] - q[0]; lu, lv = np.linalg.norm(u), np.linalg.norm(v); r = P[..., :2] - q[0]
                m = (r @ (u / lu) > -.06) & (r @ (u / lu) < lu + .06) & (r @ (v / lv) > -.06) & (r @ (v / lv) < lv + .06) & (P[..., 2] > max(z0, .03) - .02) & (P[..., 2] < z1 + .06)
                if m.sum() >= 200 and m.sum() / m.size > best[0]: best = (float(m.sum() / m.size), m)
            s.c[n, tgt] = best
        return s.c[n, tgt]


def locate(prov, name, n, o, tgt):
    c, m = prov(n, o, tgt)
    if m is None or c < pr['limiar'][name]: return None
    p = pose_of(n); P = G.pixels_to_map(m, depth_of(n), K, p)
    if len(P) < 30: return None
    r = np.linalg.norm(P[:, :2] - np.array(p[:2]), axis=1); return c, np.median(P[np.abs(r - np.median(r)) < .5][:, :2], axis=0), p, n
def best_goal(prov, name, imgs, o, tgt, room=None):
    L = [x for x in (locate(prov, name, n, o, tgt) for n in imgs) if x and (room is None or room(x[1]))]
    if not L: return None, None
    b = max(L, key=lambda x: x[0]); return FR.approach(b[1], b[2][:2], pr['standoff_m']), dict(conf=b[0], obj=b[1].tolist(), img=b[3])
def snap(xy, yaw): return FR.nearest((*xy, yaw))


def main():
    src, out = sys.argv[1:3]; prev = src == 'previa'
    if prev:
        clip = models.ClipEncoder(); Z = np.load(W + '/pkg/clip_memoria.npz'); resp = {}; rec = {}
        alvo = {i['id']: i['id'].split('|')[0] for i in T['instrucoes']}; P = dict(yoloe=Yoloe(), oraculo=Oracle())
        for o in set(alvo.values()):
            v = clip.text(f'a photo of a {o}')
            for m in T['memorias']: rec[m, o] = np.argsort(-(Z[f'm{m}'] @ v))[:pr['top_m']].tolist()
    else:
        resp = {r['k']: r for r in map(json.loads, open(src))}; alvo = {i['id']: resp[f"alvo|{i['id']}"]['alvo'] for i in T['instrucoes']}
        rec = {(m, o): resp[f'rec|{m}|{o}']['frames'] for m in T['memorias'] for o in set(alvo.values())}; P = dict(yoloe=Yoloe(), molmo3=Molmo3(resp), oraculo=Oracle())
    Q = {t: truth.footprints(SDF, H, sp['models']) for t, sp in cfg['targets'].items()}; rows = []
    for e in T['ensaios']:
        m, ins = e['memoria'], e['instrucao']; tgt = ins.split('|')[0]; o = alvo[ins]; top = rec[m, o]; mem = [f'm{m}_{i:04d}' for i in top]; pose0 = tuple(pose_of(mem[0]))
        pl = T['local_do_quadro'][f'{m}|{top[0]}']; xy1 = PLAN['places'][pl]; st1 = snap(xy1, pose0[2])
        def add(met, pv, wps, info=None):
            d, a = truth.judge(wps[-1], Q[tgt]) if wps else (None, None); ok = bool(wps) and d <= CR['max_dist_m'] and a <= CR['max_bearing_deg']
            rows.append(dict(ensaio=e['id'], memoria=m, alvo=tgt, tipo=ins.split('|')[1], alvo_llm=o, metodo=met, modelo=pv, metas=wps, meta_ok=ok, dist=d, ang=a, info=info))
        add('rag_pose', 'clip', [pose0])
        for n, pv in P.items():
            g, i = best_goal(pv, n, [f"{e['vista_partida']}_{j}" for j in range(NV)], o, tgt); add('sem_memoria', n, [g] if g else [], i)
            g, i = best_goal(pv, n, mem, o, tgt); add('rag_ancorado', n, [g or pose0], i)
            g, i = best_goal(pv, n, [f'p_{pl:03d}_{j}' for j in range(NV)], o, tgt); add('dois_estagios', n, [st1] + ([g] if g else []), i)
        if not prev:
            r = resp.get(f'agente|{m}|{ins}', {}); a = r.get('resposta') or {}
            try:
                i = int(a.get('memory')); yaw = T['quadros'][str(m)][i]['pose'][2]
            except (TypeError, ValueError, IndexError): yaw = 0.0
            try: g = [snap((float(a['x']), float(a['y'])), yaw)]
            except (KeyError, TypeError, ValueError): g = []
            add('agente_legendas', 'molmo3_qwen3', g, dict(resposta=a))
    json.dump(rows, open(out, 'w'), default=float)
    import pandas as pd
    d = pd.DataFrame(rows); d['ok3'] = [x is not None and x <= 2.8 and b <= 35 for x, b in zip(d.dist, d.ang)]
    d['dist'] = d.dist.astype(float); print(d.groupby(['metodo', 'modelo']).agg(n=('meta_ok', 'size'), ok=('meta_ok', 'sum'), ok_2_8m=('ok3', 'sum'), dist_med=('dist', 'median')).round(2).to_string())


if __name__ == '__main__': main()
