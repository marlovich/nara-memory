"""Árvore de comportamento de recuperação para executar uma busca de objeto no Nav2 (py_trees).

Estrutura (memory=True: um filho que falha passa a vez ao seguinte e não é repetido):

    Selector "chegar ao objeto"
    ├── Sequence "candidata 1": PathExists(1) -> NavigateTo(1)
    ├── Sequence "candidata 2": PathExists(2) -> NavigateTo(2)
    ├── ...
    └── NotifyUser: avisa que não conseguiu (termina em FAILURE)

PathExists usa a ação ComputePathToPose do Nav2 (BasicNavigator.getPath) a partir da pose atual, com o perfil de
navegação em uso (na cadeira real: só para a frente, DUBIN), e descarta a candidata se não houver caminho.
NavigateTo envia NavigateToPose e falha se o Nav2 falhar ou se o tempo total da missão acabar.
As candidatas vêm do decisor (poses de aproximação ordenadas por custo e, na C6, outras hipóteses de posição).

O módulo não importa rclpy: recebe um objeto com a interface do BasicNavigator (goToPose, isTaskComplete, getResult,
cancelTask, getPath) e uma função `make_pose(x, y, yaw)`, para poder ser testado sem ROS.
"""
import time
import py_trees
from py_trees.common import Status


class Mission:
    """Estado compartilhado entre os nós: relógio, orçamento de tempo e registro do que aconteceu."""

    def __init__(self, nav, make_pose, budget_s=180.0, now=time.monotonic, on_event=None):
        self.nav, self.make_pose, self.budget, self.now = nav, make_pose, budget_s, now
        self.t0 = now(); self.log = []; self.on_event = on_event or (lambda e: None)

    def left(self):
        return self.budget - (self.now() - self.t0)

    def event(self, **e):
        e['t'] = round(self.now() - self.t0, 2); self.log.append(e); self.on_event(e)


class PathExists(py_trees.behaviour.Behaviour):
    def __init__(self, m, i, goal):
        super().__init__(f'caminho até candidata {i}'); self.m, self.i, self.goal = m, i, goal

    def update(self):
        g = self.m.make_pose(*self.goal); err = None
        try:   # use_start=False: o Nav2 parte da pose atual; o argumento start precisa ser uma pose válida mesmo assim
            path = self.m.nav.getPath(g, g, use_start=False)
        except Exception as e:
            path, err = None, repr(e)[:120]
        ok = path is not None and len(getattr(path, 'poses', [1])) > 0
        self.m.event(node='PathExists', cand=self.i, ok=bool(ok), **({'err': err} if err else {}))
        return Status.SUCCESS if ok else Status.FAILURE


class NavigateTo(py_trees.behaviour.Behaviour):
    def __init__(self, m, i, goal):
        super().__init__(f'navegar até candidata {i}'); self.m, self.i, self.goal, self.sent = m, i, goal, False

    def initialise(self):
        self.sent = False

    def update(self):
        if self.m.left() <= 0:
            if self.sent:
                self.m.nav.cancelTask()
            self.m.event(node='NavigateTo', cand=self.i, result='TIMEOUT'); return Status.FAILURE
        if not self.sent:
            self.m.nav.goToPose(self.m.make_pose(*self.goal)); self.sent = True
            self.m.event(node='NavigateTo', cand=self.i, result='SENT'); return Status.RUNNING
        if not self.m.nav.isTaskComplete():
            return Status.RUNNING
        res = self.m.nav.getResult(); name = getattr(res, 'name', str(res))
        self.m.event(node='NavigateTo', cand=self.i, result=name)
        return Status.SUCCESS if name == 'SUCCEEDED' else Status.FAILURE


class VerifyTarget(py_trees.behaviour.Behaviour):
    """Ao chegar: confere na imagem ao vivo se o alvo está à vista (verify(h) -> (bool, confiança))."""

    def __init__(self, m, h, verify):
        super().__init__(f'conferir o objeto (hipótese {h})'); self.m, self.h, self.verify = m, h, verify

    def update(self):
        try:
            ok, conf = self.verify(self.h)
        except Exception as e:
            ok, conf = False, None; self.m.event(node='VerifyTarget', hyp=self.h, err=repr(e)[:120])
        self.m.event(node='VerifyTarget', hyp=self.h, ok=bool(ok), conf=None if conf is None else round(float(conf), 3))
        return Status.SUCCESS if ok else Status.FAILURE


class NotifyUser(py_trees.behaviour.Behaviour):
    def __init__(self, m):
        super().__init__('avisar o usuário'); self.m = m

    def update(self):
        self.m.event(node='NotifyUser', msg='não consegui chegar ao objeto; peço ajuda ao usuário')
        return Status.FAILURE


def groups_of(candidates):
    """Aceita poses soltas [[x, y, yaw], ...] (cada uma é uma hipótese) ou hipóteses [{'poses': [...]}, ...]."""
    return [c['poses'] if isinstance(c, dict) else [c] for c in candidates]


def build_tree(m, candidates, verify=None):
    """Sem verificação e com poses soltas: Fallback[Sequence(caminho, navegar) por pose, avisar].
    Com hipóteses: Fallback[Sequence(Fallback[poses da hipótese], conferir) por hipótese, avisar]."""
    root = py_trees.composites.Selector('chegar ao objeto', memory=True); n = 0
    for h, poses in enumerate(groups_of(candidates), 1):
        alts = []
        for g in poses:
            n += 1; seq = py_trees.composites.Sequence(f'candidata {n}', memory=True)
            seq.add_children([PathExists(m, n, g), NavigateTo(m, n, g)]); alts.append(seq)
        if verify is None and len(alts) == 1:
            root.add_child(alts[0]); continue
        sel = py_trees.composites.Selector(f'poses da hipótese {h}', memory=True); sel.add_children(alts)
        if verify is None:
            root.add_child(sel); continue
        hs = py_trees.composites.Sequence(f'hipótese {h}', memory=True); hs.add_children([sel, VerifyTarget(m, h, verify)])
        root.add_child(hs)
    root.add_child(NotifyUser(m))
    return root


def run(nav, make_pose, candidates, budget_s=180.0, period=0.05, now=time.monotonic, sleep=time.sleep, on_event=None, verify=None):
    """Executa a árvore até terminar. Devolve (sucesso, índice global da pose usada ou None, registro)."""
    m = Mission(nav, make_pose, budget_s, now, on_event)
    tree = build_tree(m, candidates, verify)
    while True:
        tree.tick_once()
        if tree.status != Status.RUNNING:
            break
        sleep(period)
    used = next((e['cand'] for e in reversed(m.log) if e['node'] == 'NavigateTo' and e['result'] == 'SUCCEEDED'), None)
    return tree.status == Status.SUCCESS, used, m.log


def ascii_tree(n=3, verify=False):
    """Desenho da árvore (para o README e os slides)."""
    class _N:
        def getPath(self, *a, **k): return None
    c = [dict(poses=[(0, 0, 0)] * 2) for _ in range(n)] if verify else [(0, 0, 0)] * n
    return py_trees.display.unicode_tree(build_tree(Mission(_N(), lambda *a: a), c, (lambda h: (True, 1.0)) if verify else None))


def main():
    """Nó ROS 2: recebe candidatas em /nara_memory/goal_candidates (JSON [[x, y, yaw], ...]) e publica o progresso
    em /nara_memory/bt_status (JSON por evento)."""
    import json, threading, rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    from nav2_simple_commander.robot_navigator import BasicNavigator
    from geometry_msgs.msg import PoseStamped
    import math

    rclpy.init(); node = Node('bt_executor'); nav = BasicNavigator()
    pub = node.create_publisher(String, '/nara_memory/bt_status', 10)

    def make_pose(x, y, yaw):
        p = PoseStamped(); p.header.frame_id = 'map'; p.header.stamp = nav.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2); return p

    busy = threading.Lock()

    def on_cands(msg):
        if not busy.acquire(blocking=False):
            node.get_logger().warn('missão em andamento; candidatas ignoradas'); return
        def work():
            try:
                c = json.loads(msg.data)
                ok, used, _ = run(nav, make_pose, c, on_event=lambda e: pub.publish(String(data=json.dumps(e))))
                pub.publish(String(data=json.dumps(dict(node='done', success=ok, cand=used))))
            finally:
                busy.release()
        threading.Thread(target=work, daemon=True).start()

    node.create_subscription(String, '/nara_memory/goal_candidates', on_cands, 5)
    node.get_logger().info('bt_executor pronto')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
