"""Leitura sincronizada de RGB-D com pose em 'map', relogio simulado e verdade de campo."""
import threading, numpy as np, message_filters
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from tf2_ros import Buffer, TransformListener
from .geometry import BASE
from .memory_builder import yaw_of, img_np


class Sensors(Node):
    def __init__(self):
        super().__init__('vla_sensors', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.buf = Buffer(cache_time=Duration(seconds=30)); TransformListener(self.buf, self)
        self.K = None; self.gt = None; self.path = 0.0; self.raw = []; self.keep = False
        self.create_subscription(CameraInfo, '/rgbd/camera_info', lambda m: setattr(self, 'K', list(m.k)), 5)
        self.create_subscription(Odometry, '/ground_truth', self.on_gt, 20)
        s = message_filters.ApproximateTimeSynchronizer(
            [message_filters.Subscriber(self, Image, '/rgbd/image'),
             message_filters.Subscriber(self, Image, '/rgbd/depth_image')], 10, 0.02)
        s.registerCallback(self.on_rgbd)

    def on_gt(self, m):
        p = m.pose.pose; g = (p.position.x, p.position.y, yaw_of(p.orientation))
        if self.gt:
            d = np.hypot(g[0] - self.gt[0], g[1] - self.gt[1])
            self.path += d if d < 0.5 else 0.0          # ignora teletransporte
        self.gt = g

    def on_rgbd(self, a, b):
        self.raw = (self.raw if self.keep else self.raw[-1:]) + [(a, b)]

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def views(self):
        """Vistas acumuladas como (bgr, profundidade, K, pose)."""
        out = []
        for a, b in self.raw:
            t = Time.from_msg(a.header.stamp)
            if self.K and self.buf.can_transform('map', BASE, t):
                f = self.buf.lookup_transform('map', BASE, t).transform
                out.append((img_np(a)[:, :, ::-1].copy(), img_np(b).copy(), self.K,
                            (f.translation.x, f.translation.y, yaw_of(f.rotation))))
        return out


def spin_background(node):
    """Executor proprio: o BasicNavigator ja usa o executor global do rclpy."""
    ex = SingleThreadedExecutor(); ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
