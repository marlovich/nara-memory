"""Politica hierarquica: (instrucao, memoria, visao) -> pose-meta para o Nav2."""
import time, numpy as np
from .geometry import pixels_to_map


class Policy:
    def __init__(self, clip, grounder, llm, free, cfg):
        self.clip, self.gr, self.llm, self.free, self.cfg = clip, grounder, llm, free, cfg

    def target(self, instruction, labels):
        return self.llm(instruction, labels)[0]

    def locate(self, bgr, depth, K, pose, label):
        """Melhor deteccao com profundidade: (confianca, xy do objeto, deteccao)."""
        for d in self.gr(bgr, [label], self.cfg['conf_min']):
            P = pixels_to_map(d['mask'], depth, K, pose)
            if len(P) < 30:
                continue
            r = np.linalg.norm(P[:, :2] - np.array(pose[:2]), axis=1)
            P = P[np.abs(r - np.median(r)) < 0.5]              # descarta fundo vazado na borda da mascara
            return d['conf'], np.median(P[:, :2], axis=0), d
        return None

    def rag(self, instruction, mem, ground=True, m=None):
        """Recupera m quadros. ground=False: vai a pose do quadro mais similar (estilo ReMEmbR)."""
        t0 = time.time(); lab = self.target(instruction, self.cfg['vocabulary']); t1 = time.time()
        hits = mem.by_text(self.clip.text(f'a photo of a {lab}'), m or self.cfg['top_m']); t2 = time.time()
        info = dict(label=lab, hits=hits, t_llm=t1 - t0, t_ret=t2 - t1, t_gr=0.0, fallback=False)
        goal = tuple(mem.fr[hits[0][0]]['pose']); info['frame'] = hits[0][0]
        if ground:
            best = None
            for i, _ in hits:
                f = mem.fr[i]; r = self.locate(mem.rgb(i), mem.depth(i), f['K'], f['pose'], lab)
                if r and (best is None or r[0] > best[0]):
                    best = (*r, i)
            info['t_gr'] = time.time() - t2
            g = self.free.approach(best[1], mem.fr[best[3]]['pose'][:2], self.cfg['standoff_m']) if best else None
            if g:
                goal = g; info.update(frame=best[3], conf=best[0], obj=best[1].tolist(), box=best[2]['box'])
            else:
                info['fallback'] = True                        # sem ancoragem: usa a pose recuperada
        return goal, info

    def from_views(self, instruction, views):
        """Sem memoria: ancora a instrucao nas vistas atuais [(bgr, depth, K, pose)]."""
        t0 = time.time(); lab = self.target(instruction, self.cfg['vocabulary']); t1 = time.time(); best = None
        for v in views:
            r = self.locate(*v, lab)
            if r and (best is None or r[0] > best[0]):
                best = (*r, v[3])
        info = dict(label=lab, t_llm=t1 - t0, t_ret=0.0, t_gr=time.time() - t1, n_views=len(views), fallback=False)
        if not best:
            return None, info
        info.update(conf=best[0], obj=best[1].tolist())
        return self.free.approach(best[1], best[3][:2], self.cfg['standoff_m']), info
