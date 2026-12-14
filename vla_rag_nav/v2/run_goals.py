"""Executa no Nav2 as metas ja decididas (decide.py), com partida pareada. Retomavel.
Uso: run_goals.py <metas.json> <resultados.jsonl> [filtro: metodo/modelo,metodo/modelo]"""
import os, sys, json, time, numpy as np, rclpy, zlib
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from vla_rag_nav.sensors import Sensors, spin_background
from vla_rag_nav.run_trials import teleport
from vla_rag_nav.tour import pose
from vla_rag_nav import truth
import yaml
R = os.path.expanduser('~/work/ws/src/vla_rag_nav'); H = os.path.expanduser('~/work/assets/house_models'); W = os.path.expanduser('~/work/v2_nara')
cfg = yaml.safe_load(open(R + '/config/experiment.yaml')); S = yaml.safe_load(open(R + '/v2/protocolo.yaml'))['criterio']; starts = json.load(open(W + '/plan.json'))['starts']
rows = json.load(open(sys.argv[1])); out = sys.argv[2]; flt = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None
done = {tuple(json.loads(l)['key']) for l in open(out)} if os.path.exists(out) else set()
rclpy.init(); sens = Sensors(); nav = BasicNavigator(); nav.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
pub = sens.create_publisher(PoseWithCovarianceStamped, '/initialpose', 5); spin_background(sens); time.sleep(3)
Q = {t: truth.footprints(R + '/worlds/small_house.sdf', H, s['models']) for t, s in cfg['targets'].items()}
for r in rows:
    key = (r['ensaio'], r['metodo'], r['modelo'])
    if key in done or (flt and f"{r['metodo']}/{r['modelo']}" not in flt): continue
    st = starts[r['ensaio']]; s, yaw = st['xy'], st['yaw']; L = st['shortest']; nz = np.random.default_rng(zlib.crc32(r['ensaio'].encode()) + 1).normal(0, [.1, .1, .05])
    if not r['metas']: status, T, path, end = 'NO_GOAL', 0.0, 0.0, (*s, yaw)
    else:
        teleport(*s, yaw); time.sleep(1.0); p = PoseWithCovarianceStamped(); q = pose(nav, s[0] + nz[0], s[1] + nz[1], yaw + nz[2]); p.header = q.header; p.pose.pose = q.pose
        p.pose.covariance[0] = p.pose.covariance[7] = .04; p.pose.covariance[35] = .01; pub.publish(p); time.sleep(1.5); nav.clearAllCostmaps(); time.sleep(1.0)
        sens.path = 0.0; t0 = sens.now(); status = None
        for g in r['metas']:
            nav.goToPose(pose(nav, *g))
            while not nav.isTaskComplete():
                if sens.now() - t0 > S['timeout_s']: nav.cancelTask(); break
            while not nav.isTaskComplete(): pass
            x = nav.getResult(); status = x.name if isinstance(x, TaskResult) else str(x)
            if status != 'SUCCEEDED': break
        T = sens.now() - t0; time.sleep(.5); end, path = sens.gt, sens.path
    d, a = truth.judge(end, Q[r['alvo']]); ok = bool(status != 'NO_GOAL' and d <= S['max_dist_m'] and a <= S['max_bearing_deg'] and T <= S['timeout_s'] + 5)
    with open(out, 'a') as f: f.write(json.dumps(dict(key=key, **{k: r[k] for k in ('memoria', 'alvo', 'tipo', 'metodo', 'modelo', 'meta_ok')}, status=status, sucesso=ok, dist=d, ang=a, tempo_nav=T, caminho=path, spl=ok * L / max(L, path, 1e-6)), default=float) + '\n')
    print(key, status, ok, round(d, 2), round(T), flush=True)
print('FIM', flush=True)
