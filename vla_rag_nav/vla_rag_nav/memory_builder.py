"""Fase de construcao da memoria: grava quadros-chave RGB-D com pose (AMCL) e tempo.

A indexacao (embeddings) e feita por memory.py; assim, a fase de patrulha nao depende dos modelos.
"""
import os, json, numpy as np, cv2, rclpy, message_filters
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from tf2_ros import Buffer, TransformListener
from .geometry import BASE


def yaw_of(q):
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)))


def img_np(m):
    if m.encoding == '32FC1':
        return np.frombuffer(m.data, np.float32).reshape(m.height, m.width)
    return np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)


class MemoryBuilder(Node):
    def __init__(self):
        super().__init__('memory_builder')
        self.out = os.path.expanduser(self.declare_parameter('out', '~/memory').value)
        self.dd = self.declare_parameter('min_dist', 0.5).value
        self.da = self.declare_parameter('min_angle', 0.45).value
        os.makedirs(self.out, exist_ok=True)
        self.buf = Buffer(cache_time=Duration(seconds=30)); TransformListener(self.buf, self)
        self.K = None; self.last = None; self.gts = []; self.pending = []; self.rec = []
        self.create_subscription(CameraInfo, '/rgbd/camera_info', self.on_info, 5)
        self.create_subscription(Odometry, '/ground_truth', self.on_gt, 50)
        s = message_filters.ApproximateTimeSynchronizer(
            [message_filters.Subscriber(self, Image, '/rgbd/image'),
             message_filters.Subscriber(self, Image, '/rgbd/depth_image')], 10, 0.02)
        s.registerCallback(lambda a, b: self.pending.append((a, b)))
        self.create_timer(0.2, self.flush)

    def on_info(self, m):
        self.K = list(m.k)

    def on_gt(self, m):
        self.gts = self.gts[-300:] + [(Time.from_msg(m.header.stamp).nanoseconds, m.pose.pose)]

    def flush(self):
        while self.pending and self.K:
            rgb, dep = self.pending[0]
            t = Time.from_msg(rgb.header.stamp)
            if not self.buf.can_transform('map', BASE, t):
                if len(self.pending) > 8:
                    self.pending.pop(0)
                return
            self.pending.pop(0)
            tf = self.buf.lookup_transform('map', BASE, t).transform
            p = (tf.translation.x, tf.translation.y, yaw_of(tf.rotation))
            if self.last is not None:
                a = abs((p[2] - self.last[2] + np.pi) % (2 * np.pi) - np.pi)
                if np.hypot(p[0] - self.last[0], p[1] - self.last[1]) < self.dd and a < self.da:
                    continue
            self.last = p; i = len(self.rec)
            cv2.imwrite(f'{self.out}/{i:04d}.png', img_np(rgb)[:, :, ::-1])
            np.savez_compressed(f'{self.out}/{i:04d}.npz', depth=img_np(dep).astype(np.float16))
            g = min(self.gts, key=lambda e: abs(e[0] - t.nanoseconds))[1] if self.gts else None   # so para avaliacao
            self.rec.append(dict(id=i, t=t.nanoseconds / 1e9, pose=p, K=self.K,
                                 gt=(g.position.x, g.position.y, yaw_of(g.orientation)) if g else None))
            json.dump(self.rec, open(f'{self.out}/frames.json', 'w'))
            self.get_logger().info(f'quadro {i} em ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})')


def main():
    rclpy.init(); n = MemoryBuilder()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
