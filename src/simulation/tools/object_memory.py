"""Memória por objetos: detecta, nos quadros-chave, os objetos do inventário (vocabulário aberto, YOLOE-11s-seg em CPU),
retroprojeta cada máscara com a profundidade e a pose do quadro e une as detecções do mesmo rótulo, no mesmo dia,
a menos de 0,6 m entre si.

O vocabulário é o inventário que o próprio LLM tirou das legendas da memória (usado no P2), sem palavras de estrutura
(parede, piso, porta...). Nada aqui usa a verdade de campo.
Uso: object_memory.py <memória mesclada> <model_outputs da interpretação> <saida.json>
"""
import os, sys, json, time
import numpy as np, cv2
from vla_rag_nav.models import Grounder
from vla_rag_nav import geometry as G

MEM, INTERP, OUT = sys.argv[1:4]
STOP = ('wall', 'floor', 'ceiling', 'door', 'window', 'frame', 'trim', 'base', 'legs', 'light', 'room', 'partition',
        'panel', 'doorway', 'curtain', 'shadow', 'reflection', 'scene', 'area', 'space', 'corner', 'surface', 'object',
        'item', 'furniture', 'brick')
inv = next(json.loads(l) for l in open(INTERP) if json.loads(l)['k'] == 'inventario')['itens']
vocab = sorted({x for x in inv if not any(w in x.split()[-1] for w in STOP)})
FR = json.load(open(f'{MEM}/frames.json'))
gr = Grounder(); dets = []; t0 = time.time()
CH = 10 ** 6   # todas as classes numa passada só (o custo do YOLOE quase não cresce com o número de classes)
for n, f in enumerate(FR):
    bgr = cv2.imread(f"{MEM}/{f['id']:04d}.png"); dep = np.load(f"{MEM}/{f['id']:04d}.npz")['depth'].astype(np.float32)
    for c in range(0, len(vocab), CH):
        for d in gr(bgr, vocab[c:c + CH], conf=0.25):
            P = G.pixels_to_map(d['mask'], dep, f['K'], f['pose'])
            if len(P) < 30:
                continue
            rr = np.linalg.norm(P[:, :2] - np.array(f['pose'][:2]), axis=1)
            xy = np.median(P[np.abs(rr - np.median(rr)) < .5][:, :2], axis=0)
            dets.append(dict(label=d['label'], conf=d['conf'], frame=f['id'], day=f['day'], room=f['room'], xy=[float(xy[0]), float(xy[1])],
                             area=int(d['mask'].sum())))
    if n % 50 == 0:
        print(n, len(dets), round(time.time() - t0), 's', flush=True)
# união: mesmo rótulo, mesmo dia, a menos de 0,6 m
objs = []
for d in sorted(dets, key=lambda d: -d['conf']):
    for o in objs:
        if o['label'] == d['label'] and o['day'] == d['day'] and np.hypot(o['xy'][0] - d['xy'][0], o['xy'][1] - d['xy'][1]) < 0.6:
            o['frames'].append(d['frame']); o['n'] += 1; break
    else:
        objs.append(dict(label=d['label'], day=d['day'], room=d['room'], xy=d['xy'], conf=d['conf'], frames=[d['frame']], n=1))
json.dump(dict(vocab=vocab, detections=dets, objects=objs), open(OUT, 'w'))
print('vocabulário', len(vocab), '| detecções', len(dets), '| objetos', len(objs), '|', round(time.time() - t0), 's')
