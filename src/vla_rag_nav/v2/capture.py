"""Captura 6 vistas (a cada 60 graus) em cada partida e local, com camera identica a do robo. Retomavel."""
import os, json, math, time, numpy as np, cv2, rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from ros_gz_interfaces.srv import SetEntityPose
from ros_gz_interfaces.msg import Entity
from rclpy.executors import SingleThreadedExecutor
W = os.path.expanduser('~/work/v2_nara'); P = json.load(open(W + '/plan.json')); O = W + '/views'; os.makedirs(O, exist_ok=True)
rclpy.init(); n = Node('cap'); last = {}
def cb(k): return lambda m: last.__setitem__(k, (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m))
n.create_subscription(Image, '/rgbd/image', cb('rgb'), 5); n.create_subscription(Image, '/rgbd/depth_image', cb('dep'), 5)
c = n.create_client(SetEntityPose, '/world/small_house/set_pose'); c.wait_for_service(30)
ex = SingleThreadedExecutor(); ex.add_node(n)
L = [(f"s_{i:03d}", k, v['xy'], v['yaw']) for i, (k, v) in enumerate(P['starts'].items())] + [(f"p_{i:03d}", f'place{i}', x, 0.0) for i, x in enumerate(P['places'])]
idx = {}; t0 = time.time()
for name, key, (x, y), yaw0 in L:
    for j in range(6):
        a = yaw0 + j * math.pi / 3; f = f'{name}_{j}'; idx[f] = dict(key=key, pose=[x, y, a])
        if os.path.exists(f'{O}/{f}.npz'): continue
        r = SetEntityPose.Request(); r.entity.name = 'cam_rig'; r.entity.type = Entity.MODEL
        r.pose.position.x, r.pose.position.y = float(x), float(y); r.pose.orientation.z, r.pose.orientation.w = math.sin(a / 2), math.cos(a / 2)
        fu = c.call_async(r); ex.spin_until_future_complete(fu, 10); assert fu.result().success
        ex.spin_once(0.05); s0 = last['rgb'][0] if 'rgb' in last else 0
        # exige dois quadros novos depois do movimento, com RGB e profundidade do mesmo instante
        while True:
            ex.spin_once(1.0)
            if 'rgb' in last and 'dep' in last and last['rgb'][0] == last['dep'][0] and last['rgb'][0] >= s0 + 0.45: break
        m, d = last['rgb'][1], last['dep'][1]
        cv2.imwrite(f'{O}/{f}.png', np.frombuffer(m.data, np.uint8).reshape(480, 640, 3)[:, :, ::-1])
        np.savez_compressed(f'{O}/{f}.npz', depth=np.frombuffer(d.data, np.float32).reshape(480, 640).astype(np.float16))
    json.dump(idx, open(W + '/views.json', 'w')); print(name, round(time.time() - t0), flush=True)
print('FIM', flush=True)
