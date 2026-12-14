import os, numpy as np, pytest
from vla_rag_nav import geometry as g, truth

MAP = os.path.join(os.path.dirname(__file__), '..', 'maps', 'map.yaml')
gen = pytest.mark.skipif(os.environ.get('VLA_ROBOT', 'generico') != 'generico', reason='teste do robo generico')
nara = pytest.mark.skipif(os.environ.get('VLA_ROBOT') != 'nara', reason='teste da NARA')
K = [457.85, 0, 320, 0, 457.85, 240, 0, 0, 1]


@gen
def test_center_pixel_points_forward_and_down():
    p = (g.T_map_base((1, 2, np.pi / 2)) @ g.T_base_cam() @ np.append(g.backproject(320, 240, 2.0, K), 1))[:3]
    assert np.allclose(p, [1, 2 + 0.05 + 2 * np.cos(0.15), 1 - 2 * np.sin(0.15)], atol=1e-6)


def test_right_pixel_is_to_the_right():
    p = (g.T_base_cam() @ np.append(g.backproject(600, 240, 2.0, K), 1))[:3]
    assert p[1] < 0


def test_map_cells_round_trip():
    f = g.FreeSpace(MAP)
    xy = f.cells_xy()
    assert all(f.is_free(p) for p in xy[::997])


def test_approach_faces_target():
    f = g.FreeSpace(MAP); t = np.array([8.3, -1.0]); x, y, a = f.approach(t, (6.8, -2.2))
    assert f.is_free((x, y)) and abs(np.arctan2(t[1] - y, t[0] - x) - a) < 1e-9


def test_score_inside_and_outside():
    q = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    assert truth.score((0.5, 0.5, 0), [q])[0] == 0
    d, a = truth.score((2, 0.5, np.pi), [q]); assert abs(d - 1) < 1e-3 and a < 2
    assert truth.score((2, 0.5, 0), [q])[1] > 150


@nara
def test_nara_poses_are_collision_free():
    f = g.free_space(os.path.dirname(MAP)); t = np.array([8.3, -1.0]); p = f.approach(t, (4, -1)); r, c = f.cell(np.array(p[:2]))
    assert f.F[f.bin(p[2]), r, c] and 0.1 <= np.hypot(*(t - p[:2])) - 0.95 <= 1.4
    fp = np.array(g.ROBOT['footprint']); R = np.array([[np.cos(p[2]), -np.sin(p[2])], [np.sin(p[2]), np.cos(p[2])]])
    for q in truth.boundary(fp @ R.T + np.array(p[:2]), 0.05):
        assert f.raw[f.cell(q)]


@nara
def test_nara_body_distance():
    q = np.array([[2.0, -.5], [3, -.5], [3, .5], [2, .5]]); d, a = truth.score_body((0, 0, 0), [q], g.ROBOT['footprint'])
    assert abs(d - 1.05) < 1e-6 and a < 5
    assert truth.score_body((1.5, 0, 0), [q], g.ROBOT['footprint'])[0] == 0


@nara
def test_nara_camera_drops_own_body():
    k = [224.07, 0, 320, 0, 224.07, 240, 0, 0, 1]; D = np.full((480, 640), 0.5, np.float32); D[:, :320] = 4.0
    P = g.pixels_to_map(np.ones_like(D, bool), D, k, (0, 0, 0)); assert P[:, 0].min() > 1.0 or np.abs(P[P[:, 0] < 1.0][:, 1]).min() > 0.44
