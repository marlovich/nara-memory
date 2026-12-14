#!/usr/bin/env python3
"""Figuras qualitativas e mapa. Uso: figures.py <dados> <modelos_da_casa> <saida>"""
import sys, os, json, yaml, numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter; V = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, R)
from vla_rag_nav import models, memory, geometry, truth
D, H, O = sys.argv[1:4]; plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
cfg = yaml.safe_load(open(f'{R}/config/experiment.yaml')); fr = geometry.FreeSpace(f'{R}/maps/map.yaml')
res = [json.loads(l) for l in open(f'{D}/results.jsonl')]; get = lambda *k: next(r for r in res if tuple(r['key']) == k)
# mapa: patrulha 1, alvos e poses finais do metodo ancorado
img = cv2.imread(f'{R}/maps/map.pgm', -1); ext = [fr.org[0], fr.org[0] + img.shape[1] * fr.res, fr.org[1], fr.org[1] + img.shape[0] * fr.res]
PT = {'refrigerator': 'geladeira', 'bed': 'cama', 'television': 'TV', 'dining table': 'mesa', 'trash can': 'lixeira', 'exercise ball': 'bola',
      'barbell': 'halter', 'wardrobe': 'armário', 'desk': 'escrivaninha', 'stove': 'fogão', 'nightstand': 'criado-mudo', 'door': 'porta'}
fig, ax = plt.subplots(figsize=(7.1, 3.35)); ax.imshow(np.where(img > 250, 255, np.where(img < 50, 90, 225)), cmap='gray', vmin=0, vmax=255, extent=ext)
f = json.load(open(f'{D}/mem1/frames.json')); p = np.array([x['pose'] for x in f]); ax.plot(p[:, 0], p[:, 1], '-', c='#9ec3e0', lw=1, label='Patrulha 1', zorder=1)
off = {'nightstand': (0, .55), 'bed': (0, 0), 'desk': (0, 0), 'wardrobe': (0, -.75), 'trash can': (.1, .42), 'exercise ball': (0, .55), 'door': (0, -.35), 'television': (0, -.35), 'barbell': (0, -.95)}
for t, s in cfg['targets'].items():
    for q in truth.footprints(f'{R}/worlds/small_house.sdf', H, s['models']):
        ax.add_patch(plt.Polygon(q, fc='#f2d7a6', ec='#7a5a16', lw=.8, zorder=2)); c = q.mean(0) + off.get(t, (0, 0)); ax.text(*c, PT[t], ha='center', va='center', fontsize=5.5 if t == 'desk' else 6.5, rotation=90 if t == 'desk' else 0, zorder=5)
for ok, mk, c, l in ((True, 'o', '#1b3a5c', 'Parada com sucesso'), (False, 'x', '#b5462f', 'Parada sem sucesso')):
    e = np.array([r['end'] for r in res if r['method'] == 'rag_ground' and r['success'] == ok]); ax.scatter(e[:, 0], e[:, 1], s=16, marker=mk, c=c, lw=1, label=l, zorder=4)
ax.set(xlim=(-9.9, 9.9), ylim=(-6.2, 6.1), xlabel='$x$ (m)', ylabel='$y$ (m)'); ax.set_xticks([-8, -4, 0, 4, 8]); ax.xaxis.set_major_formatter(V); ax.legend(loc='upper left', fontsize=7, framealpha=.95); fig.tight_layout(pad=.3)
fig.savefig(f'{O}/fig_mapa.pdf'); fig.savefig(f'{O}/fig_mapa.png', dpi=200)
# qualitativo: memoria ancorada e vista final
gr = models.Grounder(); rows = [('dining table', 'indirect', 1, 'sucesso'), ('refrigerator', 'explicit', 1, 'falha')]
fig, ax = plt.subplots(2, 2, figsize=(3.45, 2.95))
for a, (t, k, m, o) in zip(ax, rows):
    r = get(m, t, k, 'rag_ground'); i = r['info']['frame']; mem = memory.Memory(f'{D}/mem{m}'); im = mem.rgb(i); d = gr(im, [r['label'] if 'label' in r else r['info']['label']], .1)[0]
    v = im.copy(); v[d['mask']] = (0.45 * v[d['mask']] + 0.55 * np.array([60, 110, 255])).astype(np.uint8)
    b = [int(x) for x in d['box']]; cv2.rectangle(v, (b[0], b[1]), (b[2], b[3]), (40, 60, 220), 4)
    e = cv2.imread(f"{D}/final/{m}_{t}_{k}_rag_ground.jpg".replace(' ', '-'))
    a[0].imshow(v[:, :, ::-1]); a[1].imshow(e[:, :, ::-1]); a[0].set_title(f"Memória {i} (conf. {str(round(d['conf'], 2)).replace('.', ',')})", fontsize=7, pad=2)
    a[1].set_title(f'Vista final ({o})', fontsize=7, pad=2); a[0].set_ylabel(f'{PT[t]}', fontsize=7)
for x in ax.flat: x.set_xticks([]); x.set_yticks([])
fig.tight_layout(pad=.3); fig.savefig(f'{O}/fig_quali.pdf', dpi=250); fig.savefig(f'{O}/fig_quali.png', dpi=200)
