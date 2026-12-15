"""Quadros da memória que veem o alvo no dia de referência (mesma geometria de coverage_diag.py)."""
import json, numpy as np, yaml, cv2
W = 'config/worlds/W1'; S = yaml.safe_load(open(f'{W}/spots.yaml'))
m = yaml.safe_load(open(f'{W}/maps/map_lidar.yaml')); img = cv2.imread(f'{W}/maps/' + m['image'], 0)
res, org = m['resolution'], np.array(m['origin'][:2]); H = img.shape[0]
free = lambda p: img[H - 1 - int((p[1] - org[1]) / res), int((p[0] - org[0]) / res)] > 250
FR = json.load(open('/home/claude/nara_sim/data/W1/merged_d1-3/frames.json'))
def sees(f, xy, dmax=4.0):
    x, y, yaw = f['pose'][:3]; v = np.array(xy) - [x, y]; d = np.linalg.norm(v)
    if d > dmax or d < .3 or abs((np.arctan2(v[1], v[0]) - yaw + np.pi) % (2 * np.pi) - np.pi) > np.radians(50): return False
    return all(free(np.array([x, y]) + v * t) for t in np.linspace(.1, 1, int(d / .05)) if (1 - t) * d > .4)
def visible_frames(r):
    xy = S[r['spot']]['xy'][:2]
    return [k for k, f in enumerate(FR) if f['day'] == r['goal_day'] and sees(f, xy)]
