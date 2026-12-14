"""Menor distância alcançável (contorno da cadeira ao ponto do local) em pose livre voltada para ele."""
import sys, yaml, numpy as np
from vla_rag_nav import geometry as G
_F = {}
FP = np.array(G.ROBOT['footprint'], float)


def body_dist(p, yaw, c):
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); P = FP @ R.T + p; best = 9.0
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; t = np.clip((c - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        best = min(best, float(np.linalg.norm(a + t * (b - a) - c)))
    return best


def reach(W, xy, r=2.5):
    F = _F.setdefault(W, G.FreePoses(f'{W}/maps/map_nav.yaml', G.ROBOT['footprint']))
    c = np.array(xy[:2], float); P = F.cells_xy(); P = P[np.linalg.norm(P - c, axis=1) < r]
    yaw = np.arctan2(c[1] - P[:, 1], c[0] - P[:, 0]); rr, cc = F.cell(P); ok = F.F[F.bin(yaw), rr, cc]
    return min([body_dist(p, y, c) for p, y in zip(P[ok], yaw[ok])] or [9.0])


def best_pose(W, xy, r=2.5):
    F = _F.setdefault(W, G.FreePoses(f'{W}/maps/map_nav.yaml', G.ROBOT['footprint']))
    c = np.array(xy[:2], float); P = F.cells_xy(); P = P[np.linalg.norm(P - c, axis=1) < r]
    yaw = np.arctan2(c[1] - P[:, 1], c[0] - P[:, 0]); rr, cc = F.cell(P); ok = F.F[F.bin(yaw), rr, cc]
    if not ok.any():
        return None
    P, yaw = P[ok], yaw[ok]; i = int(np.argmin([body_dist(p, y, c) for p, y in zip(P, yaw)])); return P[i]


def toward_edge(W, xy, inset=0.12, step=0.01):
    """Do centro do tampo em direção à pose livre mais próxima, até a última célula ocupada do map_nav (borda
    do móvel); devolve o ponto recuado `inset` para dentro. None se o centro não estiver em célula ocupada."""
    F = _F.setdefault(W, G.FreePoses(f'{W}/maps/map_nav.yaml', G.ROBOT['footprint']))
    c = np.array(xy[:2], float); p = best_pose(W, xy)
    if p is None:
        return None
    occ = lambda q: _occupied(F, q)
    if not occ(c):
        return None
    u = (p - c) / np.linalg.norm(p - c); t = 0.0
    while occ(c + (t + step) * u) and t < 3:
        t += step
    return c + max(t - inset, 0.0) * u


def _occupied(F, q):
    """Célula ocupada no map_nav (o móvel alto aparece como obstáculo nesse mapa)."""
    r, c = F.cell(np.asarray(q, float)); r, c = int(r), int(c)
    return 0 <= r < F.raw.shape[0] and 0 <= c < F.raw.shape[1] and not F.raw[r, c]

if __name__ == '__main__':
    W = sys.argv[1]
    for n, s in yaml.safe_load(open(f'{W}/spots.yaml')).items():
        print(f"{n:28s} {s['kind']:8s} {reach(W, s['xy']):5.2f}")
