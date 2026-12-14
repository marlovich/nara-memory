"""Patrulha para construir a memoria: percorre pontos de visita e gira 360 graus em cada um."""
import sys, random, math, rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator
from ament_index_python.packages import get_package_share_directory
from .geometry import ROBOT, free_space

# pontos livres que cobrem quarto, sala, varanda/academia e cozinha
WP = {'quarto_n': (-5.2, 0.0), 'quarto_s': (-6.0, -3.2), 'sala_o': (-1.9, -2.0), 'sala_s': (1.5, -3.9),
      'varanda': (0.6, 2.4), 'academia': (2.4, 4.6), 'sala_l': (3.6, -1.0), 'cozinha': (6.6, -2.2), 'jantar': (5.2, 1.2)}

# NARA: pontos com espaco para o giro completo da cadeira; nos demais ('passa'), ela so passa e filma com a camera de 110 graus
WP_NARA = {'quarto_n': (-4.2, 0.3), 'quarto_s': (-4.8, -3.4), 'corredor': (-2.4, -1.0), 'varanda': (-0.2, 1.8), 'sala_l': (4.3, -1.0),
           'sala_s': (3.0, -3.2), 'cozinha': (6.6, -2.6), 'jantar': (4.0, 0.9)}
PASSA_NARA = {'academia': (1.3, 4.3, 0.0), 'quarto_o': (-7.2, 0.0, 2.4), 'quarto_so': (-7.6, -2.6, -1.2)}


def pose(nav, x, y, yaw=0.0):
    p = PoseStamped(); p.header.frame_id = 'map'; p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x, p.pose.position.y = float(x), float(y)
    p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return p


def wait(nav, limit=float(__import__('os').environ.get('TOUR_TIMEOUT', '0'))):
    """Espera o fim da tarefa; com TOUR_TIMEOUT > 0 (s, relógio de parede), cancela e segue para o próximo ponto."""
    import time
    t0 = time.time()
    while not nav.isTaskComplete():
        if limit and time.time() - t0 > limit:
            nav.cancelTask()
            while not nav.isTaskComplete():
                pass
            break
        time.sleep(0.05)
    return nav.getResult()


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    rng = random.Random(seed)
    rclpy.init(); nav = BasicNavigator()
    nav.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
    nav._waitForNodeToActivate('bt_navigator')
    nara = ROBOT['footprint'] is not None; W = {**WP_NARA, **PASSA_NARA} if nara else WP
    fr = free_space(get_package_share_directory('vla_rag_nav') + '/maps') if nara else None
    names = list(W); rng.shuffle(names)
    for n in names:
        x, y = (c + rng.uniform(-0.25, 0.25) for c in W[n][:2])     # perturbacao por semente
        yaw = rng.uniform(-3.1, 3.1)
        if nara:
            gira = n in WP_NARA; x, y, yaw = fr.nearest((x, y, yaw if gira else W[n][2] + rng.uniform(-0.15, 0.15)), turn=gira)
        nav.goToPose(pose(nav, x, y, yaw))
        r = wait(nav)
        if nara and not gira:
            print(f'[tour {seed}] {n} ({x:.2f}, {y:.2f}) ir={r.name}', flush=True); continue
        nav.spin(spin_dist=6.28, time_allowance=60); s = wait(nav)
        if nara and s.name != 'SUCCEEDED':                        # encostou no limite de folga: completa pelo outro lado
            nav.spin(spin_dist=-6.28, time_allowance=60); s = wait(nav)
        print(f'[tour {seed}] {n} ({x:.2f}, {y:.2f}) ir={r.name} girar={s.name}', flush=True)
    rclpy.shutdown()
