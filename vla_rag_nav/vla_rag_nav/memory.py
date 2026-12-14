"""Memoria episodica: banco vetorial (FAISS) sobre quadros com pose e tempo.

As tres consultas seguem o ReMEmbR: por texto, por posicao e por tempo.
"""
import os, json, numpy as np, cv2, faiss
from PIL import Image


class Memory:
    def __init__(self, path):
        self.path = path
        self.fr = json.load(open(f'{path}/frames.json'))
        ix = f'{path}/index.npz'
        self.ready = os.path.exists(ix)
        if self.ready:
            self.E = np.load(ix)['E']; self._mk()

    def _mk(self):
        self.ix = faiss.IndexFlatIP(self.E.shape[1]); self.ix.add(self.E.astype(np.float32))

    def rgb(self, i):
        return cv2.imread(f'{self.path}/{i:04d}.png')

    def depth(self, i):
        return np.load(f'{self.path}/{i:04d}.npz')['depth'].astype(np.float32)

    def build(self, clip):
        self.E = np.stack([clip.image(Image.fromarray(self.rgb(f['id'])[:, :, ::-1])) for f in self.fr])
        np.savez(f'{self.path}/index.npz', E=self.E); self._mk(); self.ready = True

    def by_text(self, v, m=5):
        s, i = self.ix.search(v[None].astype(np.float32), min(m, len(self.fr)))
        return [(int(a), float(b)) for a, b in zip(i[0], s[0])]

    def by_position(self, xy, m=5):
        d = [np.hypot(f['pose'][0] - xy[0], f['pose'][1] - xy[1]) for f in self.fr]
        return [(int(i), float(d[i])) for i in np.argsort(d)[:m]]

    def by_time(self, t, m=5):
        d = [abs(f['t'] - t) for f in self.fr]
        return [(int(i), float(d[i])) for i in np.argsort(d)[:m]]
