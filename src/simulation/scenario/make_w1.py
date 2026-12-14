#!/usr/bin/env python3
"""Mundo W1 (provisório, sobre a casa AWS do v2): mundo-base sem os objetos móveis, mapas da NARA para esse
mundo-base e lista de locais (spots) onde os objetos-alvo podem ficar.

Uso (no ambiente ROS do v2): python make_w1.py <house_models> <saida>
Saída: <saida>/w1_base.sdf, <saida>/maps/{map_lidar,map_nav}.{pgm,yaml}, <saida>/spots.yaml
"""
import os, sys, subprocess, xml.etree.ElementTree as ET
import numpy as np, cv2, yaml
from scipy.ndimage import distance_transform_edt, label

PKG = os.environ.get('VLA_RAG_NAV', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'vla_rag_nav'))
MOVABLE = ['Ball_01_001', 'Trash_01_001', 'Tablet_01_001', 'Vase_01_001', 'SeasoningBox_01_001',
           'Tableware_01_001', 'KitchenUtensils_01_001', 'ChairD_01_003', 'Dumbbell_01_001']
# cômodos da casa AWS por coordenadas (m, referencial do mapa); divisórias das portas sanfonadas em x = -2,46 e 4,7
def room(x, y):
    if x < -2.46:
        return 'bedroom' if y > 0 else 'family room'
    if x > 4.7:
        return 'kitchen'
    return 'gym' if y > 2.4 else 'living room'
# vãos de porta (portas sanfonadas e porta de entrada): nenhum objeto no chão a menos de 1,3 m deles
DOORS = [(-2.46, 1.84), (-2.46, -4.05), (4.67, 2.46), (4.89, -4.85), (6.0, -5.55)]
# superfícies: (nome, x, y, altura do tampo em m), medidas das malhas do mundo
SURFACES = [('coffee table', 1.51, -1.73, 0.32), ('tv cabinet', 0.63, -4.90, 0.51), ('balcony table', -0.56, 4.11, 0.40),
            ('kitchen table A', 6.55, 0.55, 0.80), ('kitchen table B', 6.55, 1.35, 0.80), ('reading desk', -8.99, 2.06, 0.74),
            ('left nightstand', -7.73, 2.86, 0.68), ('right nightstand', -4.41, 2.86, 0.68), ('shoe rack', 4.30, -5.17, 1.14),
            # bancada da cozinha (tampo a 0,90 m, altura do fogão CookingBench_01); 0,15 m para dentro da borda x = 8,70, longe do fogão
            ('kitchen counter left', 8.85, -2.65, 0.90), ('kitchen counter right', 8.85, -4.15, 0.90)]


REACH_MAX = 0.6


def main(H, out):
    os.makedirs(f'{out}/maps', exist_ok=True)
    src = ET.parse(f'{PKG}/worlds/small_house.sdf'); w = src.getroot().find('world'); gone = []
    for inc in list(w.findall('include')):
        if inc.find('name').text in MOVABLE:
            w.remove(inc); gone.append(inc.find('name').text)
    src.write(f'{out}/w1_base.sdf', encoding='utf-8', xml_declaration=True)
    print('removidos', len(gone), 'objetos móveis do mundo-base')
    # mapas: o script do v2 lê o mundo e grava em <pacote>/maps; roda numa cópia que aponta para o mundo-base
    s = open(f'{PKG}/scripts/make_maps_nara.py').read()
    s = s.replace("R + '/worlds/small_house.sdf'", repr(f'{out}/w1_base.sdf'))
    s = s.replace("f'{R}/maps/", f"f'{out}/maps/")
    tmp = f'{out}/_make_maps.py'; open(tmp, 'w').write(s.replace("R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')", f"R = {PKG!r}"))
    if '--skip-maps' not in sys.argv:
        subprocess.run([sys.executable, tmp, H], check=True)
    # locais no chão: livres no map_nav, entre 0,25 e 0,45 m de um obstáculo (junto a parede ou móvel)
    im = cv2.imread(f'{out}/maps/map_nav.pgm', cv2.IMREAD_GRAYSCALE)[::-1]   # linha 0 = y mínimo
    free = im == 254; dist = distance_transform_edt(free) * 0.05
    # a cadeira precisa de área livre perto: distância >= 0,9 m num raio de 1,5 m
    roomy = dist >= 0.9
    near = distance_transform_edt(~roomy) * 0.05 <= 1.5
    cand = np.argwhere(free & (dist >= 0.25) & (dist <= 0.45) & near)
    xy = cand[:, ::-1] * 0.05 - 12.5 + 0.025
    xy = xy[[min(np.hypot(p[0] - dx, p[1] - dy) for dx, dy in DOORS) >= 1.3 for p in xy]]
    xy = xy[(np.abs(xy[:, 0] + 2.46) > 0.5) & (np.abs(xy[:, 0] - 4.7) > 0.5)]   # longe das divisórias entre cômodos
    rng = np.random.default_rng(7); spots = {}
    # um objeto no chão não pode fechar passagens: com um disco de 0,35 m no local, o espaço onde cabe a cadeira
    # (erosão de 0,45 m) deve continuar com uma só componente e perder menos de 2% da área
    base = dist >= 0.45
    lab0, n0 = label(base); main0 = np.bincount(lab0.ravel())[1:].max()
    yy, xx = np.mgrid[0:base.shape[0], 0:base.shape[1]]

    def keeps_passages(p):
        c = ((p + 12.5) / 0.05).astype(int)
        blocked = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= (0.80 / 0.05) ** 2
        lab, n = label(base & ~blocked); sizes = np.bincount(lab.ravel())[1:]
        big = sizes[sizes > 400]          # ignora bolsões pequenos (< 1 m²)
        return len(big) <= 1 and big.max() >= 0.98 * (main0 - blocked[base].sum()) if len(big) else False
    for r in ['bedroom', 'family room', 'living room', 'gym', 'kitchen']:
        P = [p for p in xy if room(*p) == r]
        P = np.array([p for p in P if keeps_passages(p)])
        if len(P) == 0:
            continue
        pick = [P[rng.integers(len(P))]]
        while len(pick) < 3:          # amostragem do ponto mais distante: 3 locais espalhados por cômodo
            d = np.min([np.linalg.norm(P - q, axis=1) for q in pick], axis=0); pick.append(P[np.argmax(d)])
        for i, p in enumerate(pick):
            spots[f'{r} floor {i + 1}'] = dict(kind='floor', room=r, xy=[round(float(p[0]), 2), round(float(p[1]), 2)], z=0.0)
    # só entre locais no chão: dois objetos no chão a menos de 1 m um do outro
    spots = {k: v for i, (k, v) in enumerate(spots.items()) if all(np.hypot(v['xy'][0] - w['xy'][0], v['xy'][1] - w['xy'][1]) >= 1.0 for w in list(spots.values())[:i])}
    for n, x, y, z in SURFACES:
        spots[n] = dict(kind='surface', room=room(x, y), xy=[x, y], z=z)
    # alcance: o contorno da cadeira, em pose livre voltada para o local, precisa chegar a <= REACH_MAX do ponto;
    # 0,2 m de folga sob o critério de sucesso (0,80 m). Tampos largos (mesas da cozinha, escrivaninha) caem aqui.
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
    from reach_spots import reach, toward_edge
    for k in list(spots):
        d = reach(out, spots[k]['xy'])
        if d > REACH_MAX and spots[k]['kind'] == 'surface':
            # tampo largo: o objeto vai para a borda do móvel voltada para o espaço livre, 0,12 m para dentro
            xy = toward_edge(out, spots[k]['xy'], inset=0.12)
            if xy is not None:
                d2 = reach(out, xy); print(f'{k}: centro {d:.2f} m -> borda {d2:.2f} m')
                spots[k]['xy'] = [round(float(xy[0]), 2), round(float(xy[1]), 2)]; d = d2
        if d > REACH_MAX:
            print(f'excluído por alcance: {k} ({d:.2f} m)'); del spots[k]
        else:
            spots[k]['reach'] = round(float(d), 2)
    yaml.safe_dump(spots, open(f'{out}/spots.yaml', 'w'), sort_keys=False, allow_unicode=True)
    print(len(spots), 'locais:', sum(v['kind'] == 'floor' for v in spots.values()), 'no chão,',
          sum(v['kind'] == 'surface' for v in spots.values()), 'em superfícies')


if __name__ == '__main__':
    main(os.path.expanduser(sys.argv[1]), sys.argv[2])
