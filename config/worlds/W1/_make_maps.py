#!/usr/bin/env python3
"""Mapas da casa para a NARA, a partir das malhas do mundo simulado.
map_lidar: corte na altura do LiDAR (0,065 m), usado pelo AMCL. map_nav: projecao de tudo entre 0,05 e 1,40 m
(altura da cadeira com a camera), usado no planejamento: o LiDAR baixo nao ve tampos de mesa."""
import sys, os, re, numpy as np, cv2, trimesh, xml.etree.ElementTree as ET
from scipy.ndimage import label
R = os.environ.get('VLA_RAG_NAV', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'vla_rag_nav')); sys.path.insert(0, R)
from vla_rag_nav.truth import dae_unit
H = os.path.expanduser(sys.argv[1]); RES, ORG, N = 0.05, -12.5, 500; ZL, ZN = 0.065, (0.05, 1.40)
lid, nav = np.zeros((N, N), np.uint8), np.zeros((N, N), np.uint8)


def mat(pose):
    p = [float(v) for v in (pose.text if pose is not None and pose.text else '0 0 0 0 0 0').split()]
    T = trimesh.transformations.euler_matrix(*p[3:], axes='sxyz'); T[:3, 3] = p[:3]; return T


def px(P): return np.floor((np.asarray(P)[..., :2] - ORG) / RES).astype(int)


rng = np.random.default_rng(0)
for inc in ET.parse('worlds/W1/w1_base.sdf').getroot().iter('include'):
    uri = inc.find('uri').text.strip().split('//')[1]; sdf = ET.parse(f'{H}/{uri}/model.sdf').getroot(); T0 = mat(inc.find('pose'))
    for link in sdf.iter('link'):
        for v in link.findall('visual'):
            m = v.find('geometry/mesh')
            if m is None:
                g = trimesh.creation.icosphere(radius=float(v.find('geometry/sphere/radius').text))
            else:
                f = f"{H}/{m.find('uri').text.split('//')[1]}"; g = trimesh.load(f, force='scene').to_geometry(); g.apply_scale(dae_unit(f))
                s = m.find('scale'); g.apply_scale([float(x) for x in s.text.split()]) if s is not None else None
            g.apply_transform(T0 @ mat(link.find('pose')) @ mat(v.find('pose')))
            if g.bounds[0, 2] > ZN[1] or g.bounds[1, 2] < ZN[0]: continue
            seg = trimesh.intersections.mesh_plane(g, [0, 0, 1], [0, 0, ZL])
            for s in seg: cv2.line(lid, *[tuple(int(c) for c in q) for q in px(s)], 1)
            # planejamento: fatias horizontais a cada 2 cm e faces horizontais por amostragem
            for z in np.arange(ZN[0], ZN[1], 0.02):
                for s in trimesh.intersections.mesh_plane(g, [0, 0, 1], [0, 0, z]): cv2.line(nav, *[tuple(int(c) for c in q) for q in px(s)], 1)
            P = trimesh.sample.sample_surface(g, int(min(4e5, 2000 * g.area)), seed=0)[0]; P = P[(P[:, 2] > ZN[0]) & (P[:, 2] < ZN[1])]
            q = px(P); q = q[(q >= 0).all(1) & (q < N).all(1)]; nav[q[:, 1], q[:, 0]] = 1
            # caixas fechadas (ex.: interior de armarios) ficam inacessiveis pela componente conexa
c0 = px([-1.0, 0.0])
for name, occ in (('map_lidar', lid), ('map_nav', nav)):
    l, _ = label(occ == 0); inside = l == l[c0[1], c0[0]]
    im = np.where(occ > 0, 0, np.where(inside, 254, 205)).astype(np.uint8)[::-1]
    cv2.imwrite(f'worlds/W1/maps/{name}.pgm', im)
    open(f'worlds/W1/maps/{name}.yaml', 'w').write(f'image: {name}.pgm\nresolution: {RES}\norigin: [{ORG}, {ORG}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    print(name, 'livre m2', inside.sum() * RES ** 2)
