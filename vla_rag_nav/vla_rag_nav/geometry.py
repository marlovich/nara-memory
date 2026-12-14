"""Geometria: camera -> mapa e escolha de pose de aproximacao.

Convencoes: T_a_b leva pontos do referencial b para a. Referencial optico: x direita, y baixo, z frente.
Angulos em rad, distancias em m. Pose 2D = (x, y, yaw) em 'map'.
"""
import numpy as np
import yaml, os, cv2

# Robo escolhido por VLA_ROBOT. 'generico' e o da versao 1; 'nara' e a cadeira de rodas do GIPAR.
ROBOTS = dict(
    generico=dict(model='service_robot', sdf='robot.sdf', base='base_footprint', cam=(0.05, 0.0, 1.0), pitch=0.15, hfov=1.22,
                  footprint=None, map_nav='map', map_loc='map', nav2='nav2.yaml', lidar=('lidar_link', (0.0, 0.0, 0.22)), front=0.0, max_dist=1.0),
    nara=dict(model='nara', sdf='nara.sdf', base='robot_footprint', cam=(-0.15605, 0.0, 1.34), pitch=0.0, hfov=1.91986,
              footprint=[[-0.2, -0.35], [-0.2, 0.35], [0.95, 0.4], [0.95, -0.4]], map_nav='map_nav', map_loc='map_lidar', nav2='nav2_nara.yaml',
              lidar=('hokuyo_link', (0.84395, 0.0, 0.065)), front=0.95, max_dist=0.8))
ROBOT = ROBOTS[os.environ.get('VLA_ROBOT', 'generico')]
CAM_XYZ = np.array(ROBOT['cam'])       # camera no referencial da base
CAM_PITCH = ROBOT['pitch']             # positivo = camera inclinada para baixo
BASE = ROBOT['base']


def T_base_cam():
    c, s = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])   # optico -> corpo da camera
    T = np.eye(4); T[:3, :3] = Ry @ R_opt; T[:3, 3] = CAM_XYZ
    return T


def T_map_base(pose):
    x, y, a = pose
    T = np.eye(4); T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]; T[:2, 3] = x, y
    return T


def backproject(u, v, z, K):
    return np.array([(u - K[2]) * z / K[0], (v - K[5]) * z / K[4], z])


def pixels_to_map(mask, depth, K, pose, drop_self=True):
    """Pontos 3D em 'map' dos pixels da mascara com profundidade valida (Nx3)."""
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0.15) & (depth < 9.5))
    if len(u) == 0:
        return np.empty((0, 3))
    z = depth[v, u]
    P = np.stack([(u - K[2]) * z / K[0], (v - K[5]) * z / K[4], z, np.ones_like(z)])
    B = T_base_cam() @ P
    if ROBOT['footprint']:                                  # a camera ve o proprio robo: descarta esses pontos
        own = (B[0] > -0.3) & (B[0] < 1.0) & (np.abs(B[1]) < 0.45)
        if drop_self:
            B = B[:, ~own]
        else:
            B[:3, own] = np.nan
    return (T_map_base(pose) @ B)[:3].T


class FreeSpace:
    """Espaco livre do mapa erodido pelo raio do robo."""

    def __init__(self, yaml_path, clearance=0.30):
        m = yaml.safe_load(open(yaml_path))
        img = cv2.imread(os.path.join(os.path.dirname(yaml_path), m['image']), cv2.IMREAD_UNCHANGED)
        self.res, self.org = m['resolution'], np.array(m['origin'][:2])
        free = (img > 250).astype(np.uint8)
        self.raw = free.astype(bool)
        self.dist = cv2.distanceTransform(free, cv2.DIST_L2, 5) * self.res
        self.ok = self.dist >= clearance
        # so a componente conexa principal
        n, lab, st, _ = cv2.connectedComponentsWithStats(self.ok.astype(np.uint8))
        self.ok = lab == (1 + np.argmax(st[1:, cv2.CC_STAT_AREA]))
        self.h = img.shape[0]

    def cell(self, xy):
        c = np.floor((np.asarray(xy) - self.org) / self.res).astype(int)
        return self.h - 1 - c[..., 1], c[..., 0]

    def is_free(self, xy):
        r, c = self.cell(xy)
        return bool(0 <= r < self.h and 0 <= c < self.ok.shape[1] and self.ok[r, c])

    def cells_xy(self):
        r, c = np.nonzero(self.ok)
        return np.stack([c + 0.5, self.h - 1 - r + 0.5], 1) * self.res + self.org

    def approach(self, target_xy, seen_from, standoff=0.7, max_r=1.6):
        """Pose livre perto do alvo, voltada para ele, preferindo o lado de onde foi visto."""
        xy = self.cells_xy()
        d = np.linalg.norm(xy - target_xy, axis=1)
        sel = (d <= max_r) & (d >= 0.3)
        if not sel.any():
            return None
        xy, d = xy[sel], d[sel]
        a = np.asarray(seen_from) - target_xy; a = a / (np.linalg.norm(a) + 1e-9)
        cosang = ((xy - target_xy) @ a) / d
        cost = np.abs(d - standoff) + 0.5 * (1 - cosang)
        g = xy[np.argmin(cost)]
        yaw = np.arctan2(target_xy[1] - g[1], target_xy[0] - g[0])
        return float(g[0]), float(g[1]), float(yaw)


class FreePoses(FreeSpace):
    """Espaco livre para contorno nao circular: verifica o poligono (com folga) em N orientacoes."""

    def __init__(self, yaml_path, footprint, pad=0.08, n=72):
        super().__init__(yaml_path, 0.0)
        occ = (~self.raw[::-1]).astype(np.float32)                  # linha 0 = menor y
        fp = np.array(footprint, float); fp = fp + np.sign(fp - fp.mean(0)) * pad; self.n = n; self.front = float(fp[:, 0].max() - pad)
        L = int(np.ceil(np.abs(fp).max() * 1.5 / self.res)); F = []
        for i in range(n):
            a = 2 * np.pi * i / n; q = fp @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) / self.res + L
            k = np.zeros((2 * L + 1,) * 2, np.uint8); cv2.fillPoly(k, [np.round(q).astype(np.int32)], 1)
            F.append((cv2.filter2D(occ, cv2.CV_32F, k.astype(np.float32), borderType=cv2.BORDER_CONSTANT) < 0.5)[::-1])
        from scipy.ndimage import label
        F = np.array(F); lab, _ = label(np.concatenate([F, F[:1]]), np.ones((3, 3, 3)))     # orientacao e circular (aprox.)
        b = np.bincount(lab.ravel()); b[0] = 0; self.F = (lab == b.argmax())[:n]
        self.ok = self.F.any(0); self.turn = self.F.all(0)          # turn: cabe o giro completo no lugar

    def bin(self, yaw):
        return np.round(np.asarray(yaw) / (2 * np.pi) * self.n).astype(int) % self.n

    def cells_turn(self):
        r, c = np.nonzero(self.turn)
        return np.stack([c + 0.5, self.h - 1 - r + 0.5], 1) * self.res + self.org

    def approach(self, target_xy, seen_from, standoff=0.5, max_gap=1.4):
        """Pose livre voltada para o alvo; standoff e contado da frente do robo, nao do centro."""
        xy = self.cells_xy(); v = np.asarray(target_xy) - xy; d = np.linalg.norm(v, axis=1); sel = (d - self.front <= max_gap) & (d - self.front >= 0.1)
        xy, v, d = xy[sel], v[sel], d[sel]
        if not len(xy):
            return None
        yaw = np.arctan2(v[:, 1], v[:, 0]); r, c = self.cell(xy); free = self.F[self.bin(yaw), r, c]
        if not free.any():
            return None
        xy, v, d, yaw = xy[free], v[free], d[free], yaw[free]
        a = np.asarray(seen_from) - target_xy; a = a / (np.linalg.norm(a) + 1e-9); cosang = (-v @ a) / d
        i = np.argmin(np.abs(d - self.front - standoff) + 0.5 * (1 - cosang))
        return float(xy[i, 0]), float(xy[i, 1]), float(yaw[i])

    def nearest(self, pose, turn=False):
        """Pose valida mais proxima; com turn=True, ponto mais proximo onde cabe o giro completo."""
        x, y, a = pose
        if turn:
            c = self.cells_turn(); g = c[np.argmin(np.linalg.norm(c - [x, y], axis=1))]; return float(g[0]), float(g[1]), float(a)
        m = self.F[self.bin(a)]; r, c = np.nonzero(m); P = np.stack([c + 0.5, self.h - 1 - r + 0.5], 1) * self.res + self.org
        g = P[np.argmin(np.linalg.norm(P - [x, y], axis=1))]; return float(g[0]), float(g[1]), float(a)


def free_space(maps_dir):
    p = os.path.join(maps_dir, ROBOT['map_nav'] + '.yaml')
    return FreePoses(p, ROBOT['footprint']) if ROBOT['footprint'] else FreeSpace(p)
