"""Verdade de campo do W1: contorno 2D (caixa orientada 4x2) de cada objeto-alvo num dia, lido do mundo do dia.

Para modelos da casa AWS usa as malhas, como o truth.footprints do v2, mas seleciona pelo nome da instância
(tgt_<alvo>), para não confundir o alvo com o distrator do mesmo modelo (segunda bola, segunda lixeira).
"""
import os, xml.etree.ElementTree as ET
import numpy as np


def _rot(q, x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return q @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def target_quads(day_sdf, models_dir):
    from vla_rag_nav.truth import dae_unit
    import trimesh
    w = ET.parse(day_sdf).getroot().find('world'); out = {}
    for inc in w.findall('include'):
        n = inc.find('name').text
        if not n.startswith('tgt_'):
            continue
        p = [float(v) for v in inc.find('pose').text.split()]
        uri = inc.find('uri').text.strip().split('//')[1]
        sdf = ET.parse(os.path.join(models_dir, uri, 'model.sdf')).getroot()
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for v in sdf.iter('visual'):
            mesh = v.find('geometry/mesh')
            if mesh is None:
                r = float(v.find('geometry/sphere/radius').text); b = np.array([[-r] * 3, [r] * 3])
            else:
                f = os.path.join(models_dir, mesh.find('uri').text.split('//')[1])
                b = trimesh.load(f, force='scene').bounds * dae_unit(f)
            lo, hi = np.minimum(lo, b[0]), np.maximum(hi, b[1])
        q = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        out[n[4:].replace('_', ' ')] = _rot(q, p[0], p[1], p[5])
    for m in w.findall('model'):
        n = m.get('name')
        if not n.startswith('tgt_'):
            continue
        p = [float(v) for v in m.find('pose').text.split()]; g = m.find('link/visual/geometry')
        if g.find('box') is not None:
            sx, sy, _ = [float(v) for v in g.find('box/size').text.split()]
        else:
            sx = sy = 2 * float(g.find('cylinder/radius').text)
        q = np.array([[-sx / 2, -sy / 2], [sx / 2, -sy / 2], [sx / 2, sy / 2], [-sx / 2, sy / 2]])
        out[n[4:].replace('_', ' ')] = _rot(q, p[0], p[1], p[5])
    return out
