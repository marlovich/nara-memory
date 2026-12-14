"""Remove do LiDAR os pontos dentro do corpo da NARA (mesma caixa do laser_filter.yaml do GIPAR)."""
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from .geometry import ROBOT


class ScanFilter(Node):
    def __init__(self):
        super().__init__('scan_filter'); self.p = self.create_publisher(LaserScan, '/scan_filtered', 5); self.c = None
        self.create_subscription(LaserScan, '/scan', self.cb, 5)

    def cb(self, m):
        r = np.array(m.ranges, np.float32)
        if self.c is None:
            a = m.angle_min + np.arange(len(r)) * m.angle_increment; self.c = np.cos(a), np.sin(a)
        x, y = ROBOT['lidar'][1][0] + r * self.c[0], r * self.c[1]
        r[(x > -0.20) & (x < 0.85) & (np.abs(y) < 0.35)] = np.nan
        m.ranges = r.tolist(); self.p.publish(m)


def main():
    rclpy.init()
    try:
        rclpy.spin(ScanFilter())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
