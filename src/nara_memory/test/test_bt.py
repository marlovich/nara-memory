"""Testes da árvore de recuperação com um navegador falso (sem ROS)."""
from nara_memory.bt_executor import run


class FakeNav:
    """getPath: None para candidatas em `no_path`; navegação termina com o resultado de `results` após `steps` ticks."""

    def __init__(self, no_path=(), results=None, steps=3):
        self.no_path, self.results, self.steps = set(no_path), results or {}, steps
        self.sent = []; self.cancelled = 0; self._left = 0; self._goal = None

    def getPath(self, start, goal, use_start=False):
        return None if goal[0] in self.no_path else type('P', (), {'poses': [1, 2]})()

    def goToPose(self, goal):
        self.sent.append(goal[0]); self._goal = goal; self._left = self.steps

    def isTaskComplete(self):
        self._left -= 1; return self._left <= 0

    def getResult(self):
        return type('R', (), {'name': self.results.get(self._goal[0], 'SUCCEEDED')})()

    def cancelTask(self):
        self.cancelled += 1


class Clock:
    def __init__(self): self.t = 0.0
    def now(self): return self.t
    def sleep(self, d): self.t += d


def go(nav, cands, budget=180.0, period=1.0):
    c = Clock()
    return run(nav, lambda *g: g, cands, budget_s=budget, period=period, now=c.now, sleep=c.sleep)


def test_first_candidate():
    nav = FakeNav(); ok, used, _ = go(nav, [(1, 0, 0), (2, 0, 0)])
    assert ok and used == 1 and nav.sent == [1]


def test_skip_unreachable_and_failed():
    nav = FakeNav(no_path={1}, results={2: 'FAILED'}); ok, used, log = go(nav, [(1, 0, 0), (2, 0, 0), (3, 0, 0)])
    assert ok and used == 3 and nav.sent == [2, 3]
    assert [e['node'] for e in log].count('PathExists') == 3


def test_all_fail_notifies_user():
    nav = FakeNav(results={1: 'FAILED', 2: 'FAILED'}); ok, used, log = go(nav, [(1, 0, 0), (2, 0, 0)])
    assert not ok and used is None and log[-1]['node'] == 'NotifyUser'


def test_timeout_cancels():
    nav = FakeNav(steps=10 ** 6); ok, used, log = go(nav, [(1, 0, 0)], budget=5.0)
    assert not ok and nav.cancelled == 1 and any(e.get('result') == 'TIMEOUT' for e in log)


def test_no_candidates():
    ok, used, log = go(FakeNav(), [])
    assert not ok and log[-1]['node'] == 'NotifyUser'


def test_verify_rejects_first_hypothesis():
    nav = FakeNav(); seen = []
    def verify(h):
        seen.append(h); return (h == 2), 0.9
    c = Clock()
    from nara_memory.bt_executor import run as run_v
    ok, used, log = run_v(nav, lambda *g: g, [dict(poses=[(1, 0, 0), (2, 0, 0)]), dict(poses=[(3, 0, 0)])],
                          period=1.0, now=c.now, sleep=c.sleep, verify=verify)
    assert ok and seen == [1, 2] and nav.sent == [1, 3] and used == 3


def test_verify_all_rejected_notifies():
    nav = FakeNav(); c = Clock()
    from nara_memory.bt_executor import run as run_v
    ok, used, log = run_v(nav, lambda *g: g, [dict(poses=[(1, 0, 0)]), dict(poses=[(2, 0, 0)])],
                          period=1.0, now=c.now, sleep=c.sleep, verify=lambda h: (False, 0.1))
    assert not ok and log[-1]['node'] == 'NotifyUser' and nav.sent == [1, 2]


def test_second_pose_of_hypothesis_when_first_unreachable():
    nav = FakeNav(no_path={1}); c = Clock()
    from nara_memory.bt_executor import run as run_v
    ok, used, log = run_v(nav, lambda *g: g, [dict(poses=[(1, 0, 0), (2, 0, 0)])],
                          period=1.0, now=c.now, sleep=c.sleep, verify=lambda h: (True, 0.8))
    assert ok and used == 2
