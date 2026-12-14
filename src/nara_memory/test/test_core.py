import json, os
import numpy as np
import pytest
from nara_memory.rooms import Rooms
from nara_memory.temporal import days_filter, vote_location
from nara_memory.schema import parse
from nara_memory.store import MemoryStore, merge_days, DAY_S

ROOMS = Rooms({'a': [[0, 0], [2, 0], [2, 2], [0, 2]], 'b': [[2, 0], [4, 0], [4, 2], [2, 2]]})


def test_rooms():
    assert ROOMS.of(1, 1) == 'a' and ROOMS.of(3, 1) == 'b' and ROOMS.of(9, 9) == 'unknown'


def test_days_filter():
    assert days_filter({'kind': 'now'}, 3) == [3]
    assert days_filter({'kind': 'yesterday'}, 3) == [2]
    assert days_filter({'kind': 'yesterday'}, 1) == []
    assert days_filter({'kind': 'days_ago', 'k': 2}, 3) == [1]
    assert days_filter({'kind': 'days_ago', 'k': 5}, 3) == []
    assert days_filter({'kind': 'usual'}, 3) == [1, 2, 3]
    with pytest.raises(ValueError):
        days_filter({'kind': 'tomorrow'}, 3)


def test_vote_location():
    p, n = vote_location({1: [(0, 0)], 2: [(0.2, 0.1)], 3: [(5, 5)]})
    assert n == 2 and np.hypot(*p) < 0.5


def test_schema():
    ok, err = parse('Sure: {"target": "Red Box", "room": "a", "time": {"kind": "days_ago", "k": 2}}', ROOMS.names())
    assert err is None and ok['target'] == 'red box' and ok['time']['k'] == 2
    assert parse('{"target": "x", "room": "garage"}', ROOMS.names())[1] == 'room'
    assert parse('{"target": "x", "time": {"kind": "days_ago", "k": 0}}', ROOMS.names())[1] == 'k'
    assert parse('no json here', ROOMS.names())[1] == 'json'


def _fake_day(d, n, t0):
    os.makedirs(d, exist_ok=True); fr = []
    for i in range(n):
        import cv2
        cv2.imwrite(f'{d}/{i:04d}.png', np.zeros((4, 4, 3), np.uint8))
        np.savez_compressed(f'{d}/{i:04d}.npz', depth=np.ones((4, 4), np.float16))
        fr.append(dict(id=i, t=t0 + i, pose=[0.5 + 2 * i, 1.0, 0.0], K=[1] * 9, gt=None))
    json.dump(fr, open(f'{d}/frames.json', 'w'))


def test_merge_and_search(tmp_path):
    a, b = tmp_path / 'd1', tmp_path / 'd2'
    _fake_day(str(a), 2, 10.0); _fake_day(str(b), 2, 20.0)
    items = merge_days([str(a), str(b)], str(tmp_path / 'm'), ROOMS.of)
    assert [it['day'] for it in items] == [1, 1, 2, 2]
    assert items[2]['t'] == pytest.approx(DAY_S + 20.0)
    assert [it['room'] for it in items] == ['a', 'b', 'a', 'b']
    E = np.eye(4, dtype=np.float32); np.save(tmp_path / 'm' / 'emb_test.npy', E)
    st = MemoryStore(str(tmp_path / 'm'), emb='test')
    assert st.search(np.array([0, 0, 1, 0.]), k=1)[0][0] == 2
    assert st.search(np.array([0, 0, 1, 0.]), k=1, days=[1])[0][0] != 2
    assert all(i in (0, 2) for i, _ in st.search(np.ones(4), k=4, room='a'))
    rgb, dep = st.frame(3); assert rgb.shape == (4, 4, 3) and dep.dtype == np.float32


def test_guard():
    from nara_memory.schema import guard
    R = ['bedroom', 'kitchen', 'living room', 'gym', 'family room']
    d, e, ch = guard('Take me to the spice box', '{"target":"spice box","room":"kitchen","time":{"kind":"usual"}}', R)
    assert d['room'] is None and d['time'] == {'kind': 'now'} and len(ch) == 2
    d, _, _ = guard('Take me to the vase in the kitchen', '{"target":"vase","room":null,"time":{"kind":"now"}}', R)
    assert d['room'] == 'kitchen'
    d, _, _ = guard('Take me to where the tablet was 2 days ago', '{"target":"tablet","room":"gym","time":{"kind":"usual"}}', R)
    assert d['time'] == {'kind': 'days_ago', 'k': 2} and d['room'] is None
    d, _, _ = guard('Is the vase back in its usual place? Take me there', '{"target":"vase","time":{"kind":"usual"}}', R)
    assert d['time'] == {'kind': 'now'}
    d, _, _ = guard('Take me to where the green bottle is usually kept', '{"target":"green bottle","room":"gyms","time":{"kind":"now"}}', R)
    assert d['time'] == {'kind': 'usual'} and d['room'] is None


def test_guard2():
    from nara_memory.schema import guard2
    R = ['bedroom', 'kitchen', 'living room', 'gym', 'family room']
    d, _, _ = guard2("I'm in the kitchen, take me to the vase", '{"target":"vase","room":"kitchen","time":{"kind":"now"}}', R)
    assert d['room'] is None
    d, _, _ = guard2('Take me to the kitchen utensils', '{"target":"kitchen utensils","room":"kitchen","time":{"kind":"now"}}', R)
    assert d['room'] is None
    d, _, _ = guard2('Find the vase inside the living room', '{"target":"vase","room":null,"time":{"kind":"now"}}', R)
    assert d['room'] == 'living room'
    d, _, _ = guard2('Drive to the gym and find the barbell', '{"target":"barbell","room":null,"time":{"kind":"now"}}', R)
    assert d['room'] == 'gym'


def test_repair():
    from nara_memory.schema import repair, parse
    R = ['bedroom', 'kitchen', 'living room', 'gym', 'family room']
    d, e = parse(repair('{"target": "vase", "room": null, "time": "now"}'), R)
    assert e is None and d['time']['kind'] == 'now'
    d, e = parse(repair('{"target": "vase", "room": null, "time": {"kind": "days_ago", "value": 2}}'), R)
    assert e is None and d['time']['k'] == 2
