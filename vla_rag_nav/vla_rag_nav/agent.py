"""No interativo: recebe /instruction (std_msgs/String), gera a meta e a envia ao Nav2.

Parametros: memory (pasta), method (rag_ground | rag_pose | no_memory), config (experiment.yaml), map (map.yaml).
"""
import os, json, yaml, time, rclpy
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import String
from nav2_simple_commander.robot_navigator import BasicNavigator
from .sensors import Sensors, spin_background
from .tour import pose, wait
from . import models, memory, geometry, policy


def load_policy(cfg_path=None, map_path=None):
    sh = get_package_share_directory('vla_rag_nav')
    cfg = yaml.safe_load(open(cfg_path or f'{sh}/config/experiment.yaml'))
    clip = models.ClipEncoder()
    return policy.Policy(clip, models.Grounder(), models.TargetLLM(clip),
                         geometry.FreeSpace(map_path or f'{sh}/maps/map.yaml'), cfg)


def decide(pol, method, instruction, mem, nav, sens):
    """Devolve (meta ou None, informacoes). no_memory gira 360 graus para observar."""
    if method == 'no_memory':
        sens.raw = []; sens.keep = True
        nav.spin(spin_dist=6.28, time_allowance=40); wait(nav)
        v = sens.views(); sens.keep = False
        return pol.from_views(instruction, v)
    return pol.rag(instruction, mem, ground=method == 'rag_ground')


def main():
    rclpy.init(); sens = Sensors()
    nav = BasicNavigator(); nav.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
    mem_dir = os.path.expanduser(sens.declare_parameter('memory', '~/memory').value)
    method = sens.declare_parameter('method', 'rag_ground').value
    pol = load_policy(); mem = memory.Memory(mem_dir)
    if not mem.ready:
        sens.get_logger().info('indexando a memoria...'); mem.build(pol.clip)
    q = []; pub = sens.create_publisher(String, '/decision', 5)
    sens.create_subscription(String, '/instruction', lambda m: q.append(m.data), 5)
    spin_background(sens)
    sens.get_logger().info('pronto: publique em /instruction')
    while rclpy.ok():
        if not q:
            time.sleep(0.1); continue
        ins = q.pop(0); goal, info = decide(pol, method, ins, mem, nav, sens)
        sens.get_logger().info(f'"{ins}" -> alvo={info["label"]} meta={goal}')
        pub.publish(String(data=json.dumps(dict(instruction=ins, goal=goal, **info), default=float)))
        if goal:
            nav.goToPose(pose(nav, *goal)); sens.get_logger().info(f'resultado: {wait(nav).name}')


if __name__ == '__main__':
    main()
