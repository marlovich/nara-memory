#!/usr/bin/env python3
"""Grava um video de demonstracao (camera + mapa). Uso: record_demo.py <memoria> <saida.mp4> "instrucao" ["instrucao" ...]"""
import sys, time, threading, textwrap, numpy as np, cv2, rclpy, imageio.v2 as iio
from nav2_simple_commander.robot_navigator import BasicNavigator
from vla_rag_nav.sensors import Sensors, spin_background
from vla_rag_nav.agent import load_policy
from vla_rag_nav.tour import pose
from vla_rag_nav.memory_builder import img_np
from vla_rag_nav import memory
rclpy.init(); sens = Sensors(); nav = BasicNavigator(); nav.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
pol = load_policy(); mem = memory.Memory(sys.argv[1]); spin_background(sens); time.sleep(3)
F = pol.free; S = 2; y0, y1 = int(F.cell((0, 6.3))[0]), int(F.cell((0, -6.3))[0]); x0, x1 = int(F.cell((-10, 0))[1]), int(F.cell((10, 0))[1])
base = cv2.cvtColor(np.where(F.raw, 255, 170).astype(np.uint8)[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR); base = cv2.resize(base, None, fx=1.6, fy=1.6, interpolation=0)
def px(p): r, c = F.cell(np.array(p[:2])); return int((c - x0) * 1.6), int((r - y0) * 1.6)
w = iio.get_writer(sys.argv[2], fps=12, quality=7, macro_block_size=8); trail = []
def frame(title, sub, left=None, goal=None, obj=None, n=1):
    C = np.full((600, 1296, 3), 250, np.uint8); m = base.copy()
    for a, b in zip(trail[:-1], trail[1:]): cv2.line(m, px(a), px(b), (200, 140, 60), 2, cv2.LINE_AA)
    if obj is not None: cv2.circle(m, px(obj), 8, (40, 60, 220), -1, cv2.LINE_AA)
    if goal: cv2.drawMarker(m, px(goal), (40, 140, 40), cv2.MARKER_CROSS, 16, 3)
    g = sens.gt; a = px(g); cv2.circle(m, a, 7, (92, 58, 27), -1, cv2.LINE_AA)
    cv2.line(m, a, px((g[0] + .7 * np.cos(g[2]), g[1] + .7 * np.sin(g[2]))), (92, 58, 27), 3, cv2.LINE_AA)
    v = left if left is not None else img_np(sens.raw[-1][0])[:, :, ::-1]; v = cv2.resize(v, (624, 468)); C[110:578, 8:632] = v
    h, ww = m.shape[:2]; k = min(640 / ww, 468 / h); m = cv2.resize(m, None, fx=k, fy=k); C[110:110 + m.shape[0], 648:648 + m.shape[1]] = m
    cv2.putText(C, title, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 40, 20), 2, cv2.LINE_AA); cv2.putText(C, sub, (12, 84), cv2.FONT_HERSHEY_SIMPLEX, .75, (90, 90, 90), 1, cv2.LINE_AA)
    for _ in range(n): w.append_data(C[:, :, ::-1])
for ins in sys.argv[3:]:
    trail = [sens.gt]; t = f'"{ins}"'; frame(t, 'instrucao recebida', n=24)
    goal, i = pol.rag(ins, mem, True); im = mem.rgb(i['frame']); d = pol.gr(im, [i['label']], .1)
    if d:
        im[d[0]['mask']] = (.5 * im[d[0]['mask']] + .5 * np.array([60, 110, 255])).astype(np.uint8)
    frame(t, f"alvo: {i['label']}  |  memoria recuperada {i['frame']}, conf. {i.get('conf', 0):.2f}", left=im, goal=goal, obj=i.get('obj'), n=48)
    nav.goToPose(pose(nav, *goal)); last = 0
    while not nav.isTaskComplete():
        if sens.now() - last > .33:
            last = sens.now(); trail.append(sens.gt); frame(t, 'Nav2 executando (4x)', goal=goal, obj=i.get('obj'))
    time.sleep(1.5); frame(t, f'resultado do Nav2: {nav.getResult().name}', goal=goal, obj=i.get('obj'), n=36); print(ins, i['label'], goal, sens.gt, flush=True)
w.close(); rclpy.shutdown()
