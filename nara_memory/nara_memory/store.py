"""Memória espaço-temporal da NARA: quadros-chave com pose, tempo, dia e cômodo, consultados por vetor e filtros.

Formato em disco (o mesmo do memory_builder do v2, mais dois campos):
  <dir>/frames.json  lista de {"id", "t", "pose": [x, y, yaw], "K", "gt", "day", "room"}
  <dir>/<id:04d>.png  imagem RGB; <dir>/<id:04d>.npz  profundidade (float16, m)
  <dir>/emb_<nome>.npy  embeddings L2-normalizados, uma linha por quadro, na ordem de index.json
Os embeddings são calculados fora (Colab, GPU); aqui só se consulta. Busca exata por cosseno: com algumas mil
entradas por mundo, não compensa um índice aproximado. Com ChromaDB instalado, `to_chroma` exporta a mesma coleção.
"""
import json, os
import numpy as np

DAY_S = 86400.0     # um "dia" simulado = deslocamento de 24 h no carimbo de tempo


class MemoryStore:
    def __init__(self, path, emb='qwen3vl'):
        self.path = path
        self.items = json.load(open(os.path.join(path, 'frames.json')))
        f = os.path.join(path, f'emb_{emb}.npy')
        self.E = np.load(f).astype(np.float32) if os.path.exists(f) else None
        if self.E is not None and len(self.E) != len(self.items):
            raise ValueError('embeddings e índice com tamanhos diferentes')

    def __len__(self):
        return len(self.items)

    def mask(self, room=None, day=None, days=None, t_range=None):
        m = np.ones(len(self.items), bool)
        for j, it in enumerate(self.items):
            if room is not None and it.get('room') != room:
                m[j] = False
            if day is not None and it.get('day') != day:
                m[j] = False
            if days is not None and it.get('day') not in days:
                m[j] = False
            if t_range is not None and not (t_range[0] <= it['t'] <= t_range[1]):
                m[j] = False
        return m

    def search(self, qvec, k=10, **filters):
        """Os k quadros mais similares ao vetor de consulta, entre os que passam nos filtros."""
        if self.E is None:
            raise RuntimeError('sem embeddings; rode o notebook do Colab')
        m = self.mask(**filters); s = self.E @ (qvec / np.linalg.norm(qvec))
        s[~m] = -np.inf; idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if np.isfinite(s[i])]

    def by_position(self, xy, k=10, **filters):
        m = self.mask(**filters); P = np.array([it['pose'][:2] for it in self.items])
        d = np.linalg.norm(P - np.asarray(xy), axis=1); d[~m] = np.inf
        return [int(i) for i in np.argsort(d)[:k] if np.isfinite(d[i])]

    def frame(self, i):
        import cv2
        n = self.items[i]['id']
        bgr = cv2.imread(os.path.join(self.path, f'{n:04d}.png'))
        return bgr[:, :, ::-1].copy(), np.load(os.path.join(self.path, f'{n:04d}.npz'))['depth'].astype(np.float32)

    def to_chroma(self, client, name):
        col = client.get_or_create_collection(name, metadata={'hnsw:space': 'cosine'})
        col.add(ids=[str(it['id']) for it in self.items], embeddings=self.E.tolist(),
                metadatas=[dict(t=it['t'], day=it['day'], room=it['room'], x=it['pose'][0], y=it['pose'][1]) for it in self.items])
        return col


def merge_days(day_dirs, out, room_of):
    """Junta as memórias de vários dias numa só, com tempo deslocado em 24 h por dia e o cômodo de cada pose."""
    os.makedirs(out, exist_ok=True); items = []; n = 0
    for d, src in enumerate(day_dirs, start=1):
        for it in json.load(open(os.path.join(src, 'frames.json'))):
            new = dict(it); new['id'] = n; new['t'] = (d - 1) * DAY_S + float(it['t']); new['day'] = d
            new['room'] = room_of(*it['pose'][:2])
            for ext in ('png', 'npz'):
                dst = os.path.join(out, f'{n:04d}.{ext}')
                if not os.path.exists(dst):
                    os.link(os.path.join(src, f"{it['id']:04d}.{ext}"), dst)
            items.append(new); n += 1
    json.dump(items, open(os.path.join(out, 'frames.json'), 'w'))
    return items
