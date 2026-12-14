#!/usr/bin/env python3
"""Monta o mundo do dia d: mundo-base + objetos-alvo nos locais do roteiro + iluminação do dia.
Uso: python make_day_world.py <W1> <objects.yaml> <dia 1..7> <saida.sdf>
"""
import json, sys, zlib, xml.etree.ElementTree as ET
import numpy as np, yaml

W, OBJ, day, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
plan = json.load(open(f'{W}/days.json')); spots = yaml.safe_load(open(f'{W}/spots.yaml')); objs = yaml.safe_load(open(OBJ))
tree = ET.parse(f'{W}/w1_base.sdf'); w = tree.getroot().find('world')
light = plan['light'][day - 1]
for L in w.findall('light'):           # tarde: luz mais quente e mais fraca que de manhã
    L.find('diffuse').text = '0.6 0.6 0.6 1' if light == 'morning' else '0.55 0.45 0.35 1'
for o, sp in plan['days'][day - 1].items():
    s = spots[sp]; m = objs[o]['model']
    yaw = np.random.default_rng(zlib.crc32(f'{o}|{day}'.encode())).uniform(-np.pi, np.pi)
    x, y = s['xy']; z = s['z'] + 0.005
    name = 'tgt_' + o.replace(' ', '_')
    if isinstance(m, str):
        inc = ET.SubElement(w, 'include')
        ET.SubElement(inc, 'name').text = name
        ET.SubElement(inc, 'uri').text = f'model://aws_robomaker_residential_{m}'
        ET.SubElement(inc, 'static').text = 'true'
        ET.SubElement(inc, 'pose').text = f'{x} {y} {z} 0 0 {yaw:.3f}'
    else:
        c = ' '.join(str(v) for v in m['color']) + ' 1'
        if 'box' in m:
            sx, sy, sz = m['box']; geo = f'<box><size>{sx} {sy} {sz}</size></box>'; h = sz
        else:
            r, h = m['cylinder']; geo = f'<cylinder><radius>{r}</radius><length>{h}</length></cylinder>'
        w.append(ET.fromstring(
            f'<model name="{name}"><static>true</static><pose>{x} {y} {z + h / 2:.3f} 0 0 {yaw:.3f}</pose><link name="l">'
            f'<visual name="v"><geometry>{geo}</geometry><material><ambient>{c}</ambient><diffuse>{c}</diffuse></material></visual>'
            f'<collision name="c"><geometry>{geo}</geometry></collision></link></model>'))
tree.write(out, encoding='utf-8', xml_declaration=True)
print('dia', day, light, len(plan['days'][day - 1]), 'objetos ->', out)
