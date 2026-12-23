"""Simulador 2D rapido del TurtleBot 4 para validar la politica.

Ofrece la misma interfaz ROS que Gazebo + AMCL para `policy_node`:
  - /clock (tiempo simulado, `speed` veces mas rapido que el real)
  - /scan  LaserScan en `rplidar_link`, 640 haces en [-pi, pi], girado +90 grados
  - TF     map -> odom -> base_link -> rplidar_link
  - /map   OccupancyGrid (transient local)
  - /odom, /hazard_detection (BUMP al chocar, como el Create 3)
  - /cmd_vel (TwistStamped o Twist) con limites de aceleracion
  - /initialpose teletransporta el robot (tambien desde "2D Pose Estimate" de RViz)

Modelo: unicycle cinematico con limites de velocidad/aceleracion; el robot es un
circulo de radio `robot_radius`. Si un paso lo acercaria a un obstaculo por debajo
de ese radio, se bloquea la traslacion (puede seguir girando) y se marca BUMP.
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import (PoseWithCovarianceStamped, TransformStamped, Twist,
                               TwistStamped)
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .maptools import GridMap, wrap

try:
    from irobot_create_msgs.msg import HazardDetection, HazardDetectionVector
except ImportError:  # pragma: no cover
    HazardDetection = HazardDetectionVector = None


def _stamp(t):
    # Con nanosegundos enteros: redondear solo la parte decimal podia dar
    # (11 s, 0 ns) para t = 11.9999999997, un salto de 1 s hacia atras que hace que
    # RViz se reinicie y borre el mapa.
    sec, nsec = divmod(int(round(t * 1e9)), 1000000000)
    return sec, nsec


def _yaw_quat(yaw):
    return 0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)


class Sim2D(Node):
    def __init__(self):
        super().__init__('sim2d')
        p = {
            'map_yaml': '',
            'speed': 3.0,
            'tick_rate': 100.0,
            'physics_dt': 0.01,
            'scan_rate': 15.0,
            'start_x': 0.0,
            'start_y': 0.0,
            'start_yaw': 0.0,
            'robot_radius': 0.17,
            'lidar_x': -0.04,
            'lidar_yaw': math.pi / 2.0,
            'lidar_beams': 640,
            'range_min': 0.164,
            'range_max': 12.0,
            'max_linear': 0.306,
            'max_angular': 1.9,
            'linear_accel': 1.0,
            'angular_accel': 4.0,
            'cmd_timeout': 0.5,
            'cmd_vel_topic': '/cmd_vel',
            'cmd_vel_stamped': True,
            'map_frame': 'map',
            'odom_frame': 'odom',
            'base_frame': 'base_link',
            'lidar_frame': 'rplidar_link',
        }
        for k, v in p.items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.cfg = {k: g(k) for k in p}
        c = self.cfg
        if not c['map_yaml']:
            raise RuntimeError('sim2d necesita el parametro map_yaml')
        self.map = GridMap.from_yaml(c['map_yaml'])
        self.speed = max(0.05, float(c['speed']))
        self.dt = float(c['physics_dt'])
        self.t = 0.0
        self.x, self.y, self.yaw = float(c['start_x']), float(c['start_y']), float(c['start_yaw'])
        self.v = self.w = 0.0
        self.cmd = (0.0, 0.0)
        self.cmd_time = -1e9
        self.bump_until = -1.0
        self.next_scan = 0.0
        self.scan_period = 1.0 / float(c['scan_rate'])
        n = int(c['lidar_beams'])
        self.angle_min = -math.pi
        self.angle_inc = 2.0 * math.pi / (n - 1)  # 640 muestras en [-pi, pi] como gz
        self.beam_angles = self.angle_min + np.arange(n) * self.angle_inc
        self.wall_start = time.monotonic()
        self.sim_start = 0.0
        self.last_report = time.monotonic()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.clock_pub = self.create_publisher(Clock, '/clock', 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', latched)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.hazard_pub = (self.create_publisher(HazardDetectionVector, '/hazard_detection',
                                                 qos_profile_sensor_data)
                           if HazardDetectionVector else None)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        msg_type = TwistStamped if c['cmd_vel_stamped'] else Twist
        self.create_subscription(msg_type, c['cmd_vel_topic'], self.on_cmd, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_initialpose, 10)

        self.publish_static()
        # /map se publica una vez (transient local), como map_server: cualquier
        # suscriptor que llegue despues (RViz) lo recibe al conectarse.
        self.publish_map()
        self.create_timer(1.0 / float(c['tick_rate']), self.tick)
        self.get_logger().info(
            f'sim2d: mapa {c["map_yaml"]} ({self.map.width_m:.1f} x {self.map.height_m:.1f} m), '
            f'velocidad x{self.speed:g}, inicio ({self.x:.2f}, {self.y:.2f}, {self.yaw:.2f})'
        )
        if self.map.clearance(self.x, self.y) < c['robot_radius']:
            self.get_logger().warning('la pose inicial esta dentro o pegada a un obstaculo')

    # -------------------------------------------------------------- entradas
    def on_cmd(self, msg):
        tw = msg.twist if hasattr(msg, 'twist') else msg
        self.cmd = (float(tw.linear.x), float(tw.angular.z))
        self.cmd_time = self.t

    def on_initialpose(self, msg):
        p = msg.pose.pose
        q = p.orientation
        self.x, self.y = float(p.position.x), float(p.position.y)
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.v = self.w = 0.0
        self.cmd = (0.0, 0.0)
        self.cmd_time = -1e9
        self.bump_until = -1.0
        self.get_logger().info(f'teletransporte a ({self.x:.2f}, {self.y:.2f}, {self.yaw:.2f})')
        if self.map.clearance(self.x, self.y) < self.cfg['robot_radius']:
            self.get_logger().warning('la nueva pose esta dentro o pegada a un obstaculo')

    # ---------------------------------------------------------------- bucle
    def tick(self):
        target = self.speed * (1.0 / float(self.cfg['tick_rate']))
        steps = max(1, int(round(target / self.dt)))
        for _ in range(steps):
            self.step(self.dt)
            self.t += self.dt
            if self.t + 1e-9 >= self.next_scan:
                self.publish_scan()
                self.next_scan += self.scan_period
        self.publish_clock()
        self.publish_odom()
        now = time.monotonic()
        if now - self.last_report > 15.0:
            rtf = (self.t - self.sim_start) / max(now - self.last_report, 1e-6)
            self.get_logger().info(f't_sim={self.t:.1f}s  velocidad real x{rtf:.1f}')
            self.last_report, self.sim_start = now, self.t

    def step(self, dt):
        c = self.cfg
        tv, tw = self.cmd if self.t - self.cmd_time <= c['cmd_timeout'] else (0.0, 0.0)
        tv = float(np.clip(tv, -c['max_linear'], c['max_linear']))
        tw = float(np.clip(tw, -c['max_angular'], c['max_angular']))
        dv, dw = c['linear_accel'] * dt, c['angular_accel'] * dt
        self.v += float(np.clip(tv - self.v, -dv, dv))
        self.w += float(np.clip(tw - self.w, -dw, dw))
        nx = self.x + self.v * math.cos(self.yaw) * dt
        ny = self.y + self.v * math.sin(self.yaw) * dt
        self.yaw = wrap(self.yaw + self.w * dt)
        radius = c['robot_radius']
        new_cl = self.map.clearance(nx, ny)
        if new_cl < radius and new_cl < self.map.clearance(self.x, self.y) + 1e-6:
            self.v = 0.0
            self.bump_until = self.t + 0.3
        else:
            self.x, self.y = nx, ny

    # -------------------------------------------------------------- salidas
    def _header(self, msg, frame):
        msg.header.frame_id = frame
        msg.header.stamp.sec, msg.header.stamp.nanosec = _stamp(self.t)

    def publish_clock(self):
        msg = Clock()
        msg.clock.sec, msg.clock.nanosec = _stamp(self.t)
        self.clock_pub.publish(msg)

    def publish_static(self):
        c = self.cfg
        a = TransformStamped()
        a.header.frame_id, a.child_frame_id = c['map_frame'], c['odom_frame']
        a.transform.rotation.w = 1.0
        b = TransformStamped()
        b.header.frame_id, b.child_frame_id = c['base_frame'], c['lidar_frame']
        b.transform.translation.x = float(c['lidar_x'])
        q = _yaw_quat(float(c['lidar_yaw']))
        (b.transform.rotation.x, b.transform.rotation.y,
         b.transform.rotation.z, b.transform.rotation.w) = q
        self.static_tf.sendTransform([a, b])

    def publish_map(self):
        msg = OccupancyGrid()
        self._header(msg, self.cfg['map_frame'])
        msg.info.resolution = self.map.res
        msg.info.width, msg.info.height = self.map.w, self.map.h
        msg.info.origin.position.x, msg.info.origin.position.y = self.map.ox, self.map.oy
        msg.info.origin.orientation.w = 1.0
        msg.data = self.map.state.ravel().astype(np.int8).tolist()
        self.map_pub.publish(msg)

    def publish_odom(self):
        c = self.cfg
        q = _yaw_quat(self.yaw)
        tf = TransformStamped()
        self._header(tf, c['odom_frame'])
        tf.child_frame_id = c['base_frame']
        tf.transform.translation.x, tf.transform.translation.y = self.x, self.y
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = q
        self.tf.sendTransform(tf)
        od = Odometry()
        self._header(od, c['odom_frame'])
        od.child_frame_id = c['base_frame']
        od.pose.pose.position.x, od.pose.pose.position.y = self.x, self.y
        (od.pose.pose.orientation.x, od.pose.pose.orientation.y,
         od.pose.pose.orientation.z, od.pose.pose.orientation.w) = q
        od.twist.twist.linear.x, od.twist.twist.angular.z = self.v, self.w
        self.odom_pub.publish(od)

    def publish_scan(self):
        c = self.cfg
        lx = self.x + c['lidar_x'] * math.cos(self.yaw)
        ly = self.y + c['lidar_x'] * math.sin(self.yaw)
        heading = self.yaw + c['lidar_yaw']
        ranges = self.map.raycast(lx, ly, heading + self.beam_angles, c['range_max'])
        ranges[ranges < c['range_min']] = -np.inf  # como gz: por debajo del minimo
        msg = LaserScan()
        self._header(msg, c['lidar_frame'])
        msg.angle_min = self.angle_min
        msg.angle_max = self.angle_min + self.angle_inc * (self.beam_angles.size - 1)
        msg.angle_increment = self.angle_inc
        msg.scan_time = self.scan_period
        msg.range_min, msg.range_max = float(c['range_min']), float(c['range_max'])
        msg.ranges = ranges.astype(np.float32).tolist()
        self.scan_pub.publish(msg)
        if self.hazard_pub is not None and self.t <= self.bump_until:
            hz = HazardDetectionVector()
            self._header(hz, c['base_frame'])
            d = HazardDetection()
            self._header(d, c['base_frame'])
            d.type = HazardDetection.BUMP
            hz.detections = [d]
            self.hazard_pub.publish(hz)


def main(args=None):
    rclpy.init(args=args)
    node = Sim2D()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
