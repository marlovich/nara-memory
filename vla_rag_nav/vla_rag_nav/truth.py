"""Verdade de campo: contorno 2D de cada objeto (malha visual + pose no mundo) e metricas geometricas."""
import os, re, heapq, numpy as np, trimesh
import xml.etree.ElementTree as ET


def dae_unit(f):
    """Metros por unidade do arquivo COLLADA."""
    m = re.search(r'<unit[^>]*meter="([^"]+)"', open(f, errors='ignore').read(20000))
    return float(m.group(1)) if m else 1.0


def footprints(world_sdf, models_dir, patterns):
    """Lista de caixas orientadas (4x2) das instancias cujo modelo casa com algum padrao."""
    out = []
    for inc in ET.parse(world_sdf).getroot().iter('include'):
        uri = inc.find('uri').text.strip()
        if not any(p in uri for p in patterns):
            continue
        p = [float(v) for v in inc.find('pose').text.split()]
        sdf = ET.parse(os.path.join(models_dir, uri.split('//')[1], 'model.sdf')).getroot()
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for v in sdf.iter('visual'):
            mesh = v.find('geometry/mesh')
            if mesh is None:
                r = float(v.find('geometry/sphere/radius').text); b = np.array([[-r] * 3, [r] * 3])
            else:
                f = os.path.join(models_dir, mesh.find('uri').text.split('//')[1])
                b = trimesh.load(f, force='scene').bounds * dae_unit(f)
            lo, hi = np.minimum(lo, b[0]), np.maximum(hi, b[1])
        c, s = np.cos(p[5]), np.sin(p[5])
        q = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        out.append(q @ np.array([[c, s], [-s, c]]) + p[:2])
    return out


def boundary(q, step=0.05):
    P = []
    for a, b in zip(q, np.roll(q, -1, 0)):
        P.append(np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / step))))
    return np.vstack(P)


def inside(q, p):
    s = [(b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) for a, b in zip(q, np.roll(q, -1, 0))]
    return all(v >= 0 for v in s) or all(v <= 0 for v in s)


def score_body(pose, quads, footprint):
    """Como score, mas a distancia e entre o contorno do objeto e o contorno do robo na pose."""
    c, s = np.cos(pose[2]), np.sin(pose[2]); fp = np.array(footprint, float) @ np.array([[c, s], [-s, c]]) + np.array(pose[:2]); E = boundary(fp, 0.05); best = (np.inf, 180.0)
    for q in quads:
        B = boundary(q); d = np.linalg.norm(B[:, None] - E[None], axis=2)
        dist = 0.0 if any(inside(fp, b) for b in B[::2]) or any(inside(q, e) for e in E[::2]) else float(d.min())
        v = B - np.array(pose[:2]); r = np.linalg.norm(v, axis=1); near = v[r <= r.min() + 0.3]
        a = np.abs((np.arctan2(near[:, 1], near[:, 0]) - pose[2] + np.pi) % (2 * np.pi) - np.pi)
        if dist < best[0]:
            best = (dist, float(np.degrees(a.min())))
    return best


def score(pose, quads):
    """(distancia ao contorno mais proximo, menor desvio angular em graus para um ponto desse contorno)."""
    best = (np.inf, 180.0)
    for q in quads:
        B = boundary(q); v = B - np.array(pose[:2]); d = np.linalg.norm(v, axis=1)
        if inside(q, pose[:2]):                 # base sob/entre partes do objeto: alvo alcancado
            return 0.0, 0.0
        dist = float(d.min())
        near = v[d <= d.min() + 0.3]
        a = np.abs((np.arctan2(near[:, 1], near[:, 0]) - pose[2] + np.pi) % (2 * np.pi) - np.pi)
        if dist < best[0]:
            best = (dist, float(np.degrees(a.min())))
    return best


def geodesic(free, src_xy):
    """Distancia geodesica (m) de src a todas as celulas livres (Dijkstra, 8 vizinhos)."""
    D = np.full(free.ok.shape, np.inf); s = free.cell(np.array(src_xy)); s = (int(s[0]), int(s[1])); D[s] = 0
    h = [(0.0, s)]; nb = [(i, j, np.hypot(i, j) * free.res) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    while h:
        d, (r, c) = heapq.heappop(h)
        if d > D[r, c]:
            continue
        for i, j, w in nb:
            n = (r + i, c + j)
            if free.ok[n] and d + w < D[n]:
                D[n] = d + w; heapq.heappush(h, (d + w, n))
    return D


def shortest_to_success(free, start_xy, quads, max_dist=1.0):
    D = geodesic(free, start_xy); xy = free.cells_xy(); r, c = np.nonzero(free.ok)
    d = np.full(len(xy), np.inf)
    for q in quads:
        B = boundary(q, 0.1); d = np.minimum(d, np.min(np.linalg.norm(xy[:, None] - B[None], axis=2), axis=1))
    return float(D[r, c][d <= max_dist].min())


def judge(pose, quads):
    """Avaliacao conforme o robo em uso: centro (generico) ou contorno do corpo (NARA)."""
    from .geometry import ROBOT
    return score_body(pose, quads, ROBOT['footprint']) if ROBOT['footprint'] else score(pose, quads)


def success_cells(free, quads, max_dist, front):
    """Celulas de onde, olhando para o ponto mais proximo do alvo, a pose e livre e satisfaz a distancia."""
    xy = free.cells_xy(); B = np.vstack([boundary(q, 0.1) for q in quads]); D = np.linalg.norm(xy[:, None] - B[None], axis=2); j = D.argmin(1)
    v = B[j] - xy; r, c = np.nonzero(free.ok); return (D.min(1) <= max_dist + front) & free.F[free.bin(np.arctan2(v[:, 1], v[:, 0])), r, c]


def shortest_body(free, start_xy, quads, max_dist, front):
    D = geodesic(free, start_xy); r, c = np.nonzero(free.ok); m = success_cells(free, quads, max_dist, front)
    return float(D[r, c][m].min()) if m.any() else np.inf
