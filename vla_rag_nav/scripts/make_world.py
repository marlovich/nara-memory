#!/usr/bin/env python3
"""Converte o mundo AWS small-house (Gazebo Classic) para Gazebo Harmonic (SDF 1.9)."""
import sys, xml.etree.ElementTree as ET

src, dst = sys.argv[1], sys.argv[2]
w = ET.parse(src).getroot().find('world')
# removidos: teto (nao visto pela camera) e lustres, para aliviar a renderizacao em CPU
SKIP = ('RoomCeiling', 'Chandelier', 'LightC')
root = ET.Element('sdf', version='1.9')
W = ET.SubElement(root, 'world', name='small_house')
W.append(ET.fromstring('<physics name="p" type="ignored"><max_step_size>0.004</max_step_size>'
                       '<real_time_factor>1.0</real_time_factor></physics>'))
for fn, nm in (('physics', 'Physics'), ('user-commands', 'UserCommands'),
               ('scene-broadcaster', 'SceneBroadcaster')):
    ET.SubElement(W, 'plugin', filename=f'gz-sim-{fn}-system', name=f'gz::sim::systems::{nm}')
W.append(ET.fromstring('<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">'
                       '<render_engine>ogre2</render_engine></plugin>'))
W.append(ET.fromstring('<scene><ambient>0.75 0.75 0.75 1</ambient><background>0.7 0.7 0.7 1</background>'
                       '<shadows>false</shadows><grid>false</grid></scene>'))
for i, d in enumerate(('-0.4 0.3 -0.9', '0.5 -0.4 -0.6')):
    W.append(ET.fromstring(f'<light name="sun{i}" type="directional"><pose>0 0 10 0 0 0</pose>'
        f'<cast_shadows>false</cast_shadows><diffuse>0.6 0.6 0.6 1</diffuse>'
        f'<specular>0.1 0.1 0.1 1</specular><direction>{d}</direction></light>'))
n = 0
for m in w.findall('model'):
    uri = m.find('include/uri').text.strip()
    if any(s in uri for s in SKIP):
        continue
    inc = ET.SubElement(W, 'include')
    ET.SubElement(inc, 'name').text = m.get('name')
    ET.SubElement(inc, 'uri').text = uri
    ET.SubElement(inc, 'static').text = 'true'
    ET.SubElement(inc, 'pose').text = m.find('pose').text.strip()
    n += 1
ET.indent(root)
ET.ElementTree(root).write(dst, encoding='utf-8', xml_declaration=True)
print(n, 'modelos ->', dst)
