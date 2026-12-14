#!/usr/bin/env python3
"""Gera config/nav2_nara_real.yaml: o arquivo do v2 com os valores da cadeira real (nara-main, noblenara bc4a602).

Restaurados da nara-main: contorno, só para a frente (DUBIN, vx_min 0), vx_max 1,0 m/s, wz_max 0,8 rad/s,
tolerâncias da meta 0,45 m e 0,5 rad, controlador a 20 Hz com 40 passos de 0,05 s, e o monitor de colisão
(SlowDown r = 0,6 m, razão 0,8; Stop r = 0,4 m; mínimo de 4 pontos do LiDAR filtrado).
Mantido do v2, por ser reproduzível na cadeira real: camada estática com mapa de navegação prévio, que projeta
móveis altos (o LiDAR fica a 0,065 m do chão e não vê tampos de mesa).
"""
import sys, yaml

src, dst, real = sys.argv[1], sys.argv[2], sys.argv[3]
c = yaml.safe_load(open(src)); r = yaml.safe_load(open(real))
fp = r['local_costmap']['local_costmap']['ros__parameters']['footprint']
for k in ('local_costmap', 'global_costmap'):
    c[k][k]['ros__parameters']['footprint'] = fp
cs = c['controller_server']['ros__parameters']; rs = r['controller_server']['ros__parameters']
cs['controller_frequency'] = rs['controller_frequency']
for k in ('xy_goal_tolerance', 'yaw_goal_tolerance'):
    cs['general_goal_checker'][k] = rs['goal_checker'][k]
cs['FollowPath'] = rs['FollowPath']          # MPPI inteiro da cadeira real: lote 300, críticos e pesos
cs['progress_checker'] = rs['progress_checker']
c['planner_server']['ros__parameters']['GridBased']['motion_model_for_search'] = 'DUBIN'
cm = r['collision_monitor']['ros__parameters']
cm.update(use_sim_time=True, cmd_vel_in_topic='/cmd_vel_raw', cmd_vel_out_topic='/cmd_vel')
cm['scan']['topic'] = '/scan_filtered'
c['collision_monitor'] = {'ros__parameters': cm}
yaml.safe_dump(c, open(dst, 'w'), sort_keys=False)
print('footprint', fp, '| vx', cs['FollowPath']['vx_min'], cs['FollowPath']['vx_max'],
      '| tol', cs['general_goal_checker']['xy_goal_tolerance'], '| freq', cs['controller_frequency'])
