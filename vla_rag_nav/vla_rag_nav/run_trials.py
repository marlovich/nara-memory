"""Executa os ensaios em malha fechada. Retomavel: pula ensaios ja gravados em results.jsonl.

Uso: run_trials <pasta_dados> <pasta_modelos_da_casa> [experimento.yaml]
"""
import os, sys, json, math, time, zlib, subprocess, numpy as np, cv2, rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from .sensors import Sensors, spin_background
from .agent import load_policy, decide
from .tour import pose
from . import memory, truth
from .geometry import ROBOT


def teleport(x, y, yaw):
    r = (f'name: "{ROBOT["model"]}", position: {{x: {x}, y: {y}, z: 0.02}}, '
         f'orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}')
    subprocess.run(['gz', 'service', '-s', '/world/small_house/set_pose', '--reqtype', 'gz.msgs.Pose', '--reptype',
                    'gz.msgs.Boolean', '--timeout', '3000', '--req', r], capture_output=True, timeout=20)


def main():
    data, house = (os.path.expanduser(a) for a in sys.argv[1:3])
    out = f'{data}/results.jsonl'; os.makedirs(f'{data}/final', exist_ok=True)
    done = {tuple(json.loads(l)['key']) for l in open(out)} if os.path.exists(out) else set()
    rclpy.init(); sens = Sensors()
    nav = BasicNavigator(); nav.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
    pub = sens.create_publisher(PoseWithCovarianceStamped, '/initialpose', 5)
    pol = load_policy(sys.argv[3] if len(sys.argv) > 3 else None); cfg = pol.cfg
    spin_background(sens)
    world = get_package_share_directory('vla_rag_nav') + '/worlds/small_house.sdf'
    S = cfg['success']; xy = pol.free.cells_xy()
    for ms in cfg['memories']:
        mem = memory.Memory(f'{data}/mem{ms}')
        if not mem.ready:
            mem.build(pol.clip)
        for tgt, spec in cfg['targets'].items():
            quads = truth.footprints(world, house, spec['models'])
            for kind in ('explicit', 'indirect'):
                # partida pareada entre metodos: sorteada por (memoria, alvo, tipo)
                rng = np.random.default_rng(zlib.crc32(f'{ms}|{tgt}|{kind}'.encode()))
                while True:
                    s = xy[rng.integers(len(xy))]; L = truth.shortest_to_success(pol.free, s, quads, S['max_dist_m'])
                    if cfg['min_start_geodesic_m'] <= L < 100:
                        break
                syaw = rng.uniform(-np.pi, np.pi); noise = rng.normal(0, [0.1, 0.1, 0.05])
                for method in cfg['methods']:
                    key = (ms, tgt, kind, method)
                    if key in done:
                        continue
                    teleport(*s, syaw); time.sleep(1.0)
                    p = PoseWithCovarianceStamped(); q = pose(nav, s[0] + noise[0], s[1] + noise[1], syaw + noise[2])
                    p.header = q.header; p.pose.pose = q.pose
                    p.pose.covariance[0] = p.pose.covariance[7] = 0.04; p.pose.covariance[35] = 0.01
                    pub.publish(p); time.sleep(1.5); nav.clearAllCostmaps(); time.sleep(1.0)
                    start_gt = sens.gt; sens.path = 0.0; t0 = sens.now(); w0 = time.time()
                    goal, info = decide(pol, method, spec[kind], mem, nav, sens)
                    t_dec = sens.now() - t0; w_dec = time.time() - w0; status = 'NO_GOAL'
                    if goal:
                        nav.goToPose(pose(nav, *goal))
                        while not nav.isTaskComplete():
                            if sens.now() - t0 > S['timeout_s']:
                                nav.cancelTask(); break
                        while not nav.isTaskComplete():
                            pass
                        r = nav.getResult(); status = r.name if isinstance(r, TaskResult) else str(r)
                    T = sens.now() - t0; time.sleep(0.5); end = sens.gt
                    d, a = truth.score(end, quads)
                    dg, ag = truth.score(goal, quads) if goal else (None, None)
                    ok = bool(d <= S['max_dist_m'] and a <= S['max_bearing_deg'] and T <= S['timeout_s'] + 5)
                    rec = dict(key=key, memory=ms, target=tgt, kind=kind, method=method, instruction=spec[kind],
                               start=start_gt, goal=goal, end=end, status=status, success=ok, dist=d, bearing=a,
                               goal_dist=dg, goal_bearing=ag, time=T, t_decision=t_dec, wall_decision=w_dec,
                               path=sens.path, shortest=L, spl=ok * L / max(L, sens.path), info=info)
                    with open(out, 'a') as f:
                        f.write(json.dumps(rec, default=float) + '\n')
                    v = sens.raw[-1:]
                    if v:
                        from .memory_builder import img_np
                        cv2.imwrite(f'{data}/final/{ms}_{tgt}_{kind}_{method}.jpg'.replace(' ', '-'), img_np(v[0][0])[:, :, ::-1])
                    print(f'{len(done)} {key} alvo={info["label"]} {status} ok={ok} d={d:.2f} a={a:.0f} T={T:.0f}s', flush=True)
                    done.add(key)
    print('FIM', flush=True); rclpy.shutdown()


if __name__ == '__main__':
    main()
