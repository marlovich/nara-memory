"""Planeja as capturas com a NARA: partidas pareadas onde cabe o giro completo e locais de chegada agrupados."""
import sys, os, json, zlib, yaml, numpy as np
R = os.path.expanduser('~/work/ws/src/vla_rag_nav'); sys.path.insert(0, R)
from vla_rag_nav import geometry, truth
D = os.path.expanduser('~/work/data_nara'); H = os.path.expanduser('~/work/assets/house_models'); pr = yaml.safe_load(open(R + '/v2/protocolo.yaml'))
cfg = yaml.safe_load(open(R + '/config/experiment.yaml')); fr = geometry.free_space(R + '/maps'); xy = fr.cells_turn(); F = geometry.ROBOT['front']
starts = {}
for ms in pr['memorias']:
    for t, sp in cfg['targets'].items():
        q = truth.footprints(R + '/worlds/small_house.sdf', H, sp['models'])
        for k in ('explicit', 'indirect'):
            rng = np.random.default_rng(zlib.crc32(f'{ms}|{t}|{k}'.encode()))
            while True:
                s = xy[rng.integers(len(xy))]; L = truth.shortest_body(fr, s, q, pr['criterio']['max_dist_m'], F)
                if pr['partida_min_m'] <= L < 100: break
            starts[f'{ms}|{t}|{k}'] = dict(xy=s.tolist(), yaw=float(rng.uniform(-np.pi, np.pi)), shortest=L)
C = []; assign = {}; mv = []
for ms in pr['memorias']:
    for f in json.load(open(f'{D}/mem{ms}/frames.json')):
        p = np.array(fr.nearest(f['pose'], turn=True)[:2]); mv.append(np.linalg.norm(p - f['pose'][:2])); d = [np.linalg.norm(p - c) for c in C]
        if not d or min(d) > 0.4: C.append(p); d.append(0.0)
        assign[f"{ms}|{f['id']}"] = int(np.argmin(d))
json.dump(dict(starts=starts, places=[c.tolist() for c in C], assign=assign), open(os.path.expanduser('~/work/v2_nara/plan.json'), 'w'))
print(len(starts), 'partidas;', len(C), 'locais; deslocamento ate poder girar (m): mediana', round(float(np.median(mv)), 2), 'max', round(float(max(mv)), 2))
