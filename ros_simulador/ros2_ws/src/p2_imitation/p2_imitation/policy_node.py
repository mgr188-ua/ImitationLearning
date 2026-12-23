import math
import os
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import (PoseStamped, PoseWithCovarianceStamped, Twist,
                               TwistStamped)
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_geometry_msgs import do_transform_pose
from tf2_ros import Buffer, TransformListener

from .observation import features, front_indices, lidar_resample, yaw_from_quat
from .policies import build_policy

try:
    from irobot_create_msgs.action import Undock
except ImportError:
    Undock = None


class PolicyNode(Node):
    def __init__(self):
        # use_sim_time comes from config/policy.yaml or the launch file.
        # With `ros2 run` pass `--ros-args -p use_sim_time:=true`.
        super().__init__('policy_node')
        self._declare_parameters()
        self._read_parameters()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.scan = None
        self.scan_time = None
        self.goal = None
        self.goal_reached = False
        self.started = False
        self.ready_time = None
        self.initial_pose_start = None
        self.initial_pose_done = not self.publish_initial_pose
        self.lidar_yaw = None
        self.lidar_frame = None
        # Undock sequence: idle -> running -> done (or 'done' if disabled).
        self.undock_state = 'idle' if self.undock_on_start else 'done'
        self.undock_wait_start = None
        self.undock_client = None
        if self.undock_on_start:
            if Undock is None:
                self.get_logger().error('irobot_create_msgs not available; skipping undock')
                self.undock_state = 'done'
            else:
                self.undock_client = ActionClient(self, Undock, self.undock_action)
        self.last_logs = {}
        if self.goal_source == 'params':
            self.goal = (self.goal_x, self.goal_y)
        policy_config = {
            'max_linear_speed': self.max_linear_speed,
            'max_angular_speed': self.max_angular_speed,
            'stop_distance': self.goal_tolerance,
            'slow_angle': self.reactive_slow_angle,
            'k_theta': self.reactive_k_theta,
            'lidar_beams': self.lidar_beams,
            'front_beams': self.front_beams,
            'min_front_range': self.emergency_stop_distance,
            'lidar_max_range': self.lidar_max_range,
            'device': self.device,
            'torch_num_threads': self.torch_num_threads,
        }
        self.policy = build_policy(
            self.policy_type,
            self.model_path,
            policy_config,
            self.fallback_to_reactive,
            self.get_logger(),
        )
        self.create_subscription(
            LaserScan, self.scan_topic, self.on_scan, qos_profile_sensor_data
        )
        self.create_subscription(PoseStamped, self.goal_topic, self.on_goal, 10)
        if self.cmd_vel_stamped:
            self.cmd_pub = self.create_publisher(TwistStamped, self.cmd_vel_topic, 10)
        else:
            self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.initial_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, self.initial_pose_topic, 10
        )
        self.create_timer(1.0 / max(self.control_rate, 1.0), self.control_step)
        if self.publish_initial_pose:
            self.create_timer(1.0, self.publish_initial_pose_callback)
        self.create_timer(10.0, self.log_status)
        self.get_logger().info(
            f'policy_node ready: scan={self.scan_topic} goal={self.goal_topic} '
            f'cmd_vel={self.cmd_vel_topic} stamped={self.cmd_vel_stamped}'
        )

    def _declare_parameters(self):
        defaults = {
            'scan_topic': '/scan',
            'goal_topic': '/goal_pose',
            'cmd_vel_topic': '/cmd_vel',
            'cmd_vel_stamped': True,
            'map_frame': 'map',
            'base_frame': 'base_link',
            'control_rate': 10.0,
            'lidar_beams': 180,
            'lidar_max_range': 8.0,
            'goal_source': 'topic',
            'goal_x': 0.0,
            'goal_y': 0.0,
            'goal_tolerance': 0.15,
            'scan_timeout': 0.5,
            'pose_timeout': 1.0,
            'start_delay': 0.0,
            'undock_on_start': True,
            'undock_action': '/undock',
            'undock_timeout': 90.0,
            'publish_initial_pose': True,
            'initial_pose_topic': '/initialpose',
            'initial_x': 0.0,
            'initial_y': 0.0,
            'initial_yaw': 0.0,
            'initial_pose_timeout': 30.0,
            'policy_type': 'auto',
            'model_path': 'models/policy.pt',
            'fallback_to_reactive': True,
            'device': 'cpu',
            'torch_num_threads': 1,
            'max_linear_speed': 0.26,
            'min_linear_speed': -0.1,
            'max_angular_speed': 1.0,
            'emergency_stop': True,
            'emergency_stop_distance': 0.20,
            'front_beams': 31,
            'stop_at_goal': True,
            'publish_zero_on_stale': True,
            'reactive_k_theta': 1.0,
            'reactive_slow_angle': 0.6,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _read_parameters(self):
        get = self.get_parameter
        self.scan_topic = str(get('scan_topic').value)
        self.goal_topic = str(get('goal_topic').value)
        self.cmd_vel_topic = str(get('cmd_vel_topic').value)
        self.cmd_vel_stamped = bool(get('cmd_vel_stamped').value)
        self.map_frame = str(get('map_frame').value)
        self.base_frame = str(get('base_frame').value)
        self.control_rate = float(get('control_rate').value)
        self.lidar_beams = int(get('lidar_beams').value)
        self.lidar_max_range = float(get('lidar_max_range').value)
        self.goal_source = str(get('goal_source').value).lower()
        self.goal_x = float(get('goal_x').value)
        self.goal_y = float(get('goal_y').value)
        self.goal_tolerance = float(get('goal_tolerance').value)
        self.scan_timeout = float(get('scan_timeout').value)
        self.pose_timeout = float(get('pose_timeout').value)
        self.start_delay = float(get('start_delay').value)
        self.undock_on_start = bool(get('undock_on_start').value)
        self.undock_action = str(get('undock_action').value)
        self.undock_timeout = float(get('undock_timeout').value)
        self.publish_initial_pose = bool(get('publish_initial_pose').value)
        self.initial_pose_topic = str(get('initial_pose_topic').value)
        self.initial_x = float(get('initial_x').value)
        self.initial_y = float(get('initial_y').value)
        self.initial_yaw = float(get('initial_yaw').value)
        self.initial_pose_timeout = float(get('initial_pose_timeout').value)
        self.policy_type = str(get('policy_type').value)
        self.fallback_to_reactive = bool(get('fallback_to_reactive').value)
        self.device = str(get('device').value)
        self.torch_num_threads = int(get('torch_num_threads').value)
        self.max_linear_speed = float(get('max_linear_speed').value)
        self.min_linear_speed = float(get('min_linear_speed').value)
        self.max_angular_speed = float(get('max_angular_speed').value)
        self.emergency_stop = bool(get('emergency_stop').value)
        self.emergency_stop_distance = float(get('emergency_stop_distance').value)
        self.front_beams = int(get('front_beams').value)
        self.stop_at_goal = bool(get('stop_at_goal').value)
        self.publish_zero_on_stale = bool(get('publish_zero_on_stale').value)
        self.reactive_k_theta = float(get('reactive_k_theta').value)
        self.reactive_slow_angle = float(get('reactive_slow_angle').value)
        model_path = str(get('model_path').value)
        if model_path and not os.path.isabs(model_path):
            model_path = os.path.join(
                get_package_share_directory('p2_imitation'), model_path
            )
        self.model_path = model_path

    def on_scan(self, msg):
        self.scan = msg
        self.scan_time = self.get_clock().now()

    def on_goal(self, msg):
        pose = msg.pose
        if msg.header.frame_id and msg.header.frame_id != self.map_frame:
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.map_frame, msg.header.frame_id, Time()
                )
                pose = do_transform_pose(pose, transform)
            except Exception as exc:
                self._warn_throttled(f'goal transform failed: {exc}')
                return
        self.goal = (float(pose.position.x), float(pose.position.y))
        self.goal_reached = False
        self.policy.reset()
        self.get_logger().info(
            f'goal received: x={self.goal[0]:.3f} y={self.goal[1]:.3f} frame={self.map_frame}'
        )

    def get_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, Time()
            )
        except Exception:
            return None
        stamp = transform.header.stamp.sec + transform.header.stamp.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - stamp > self.pose_timeout:
            return None
        tr = transform.transform
        return (
            float(tr.translation.x),
            float(tr.translation.y),
            yaw_from_quat(tr.rotation),
        )

    def publish_initial_pose_callback(self):
        if self.initial_pose_done:
            return
        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return  # /clock not received yet
        if self.initial_pose_start is None:
            self.initial_pose_start = now
        if self.get_pose() is not None:
            self.initial_pose_done = True
            self.get_logger().info('localization ready; initial pose publisher stopped')
            return
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = self.initial_x
        msg.pose.pose.position.y = self.initial_y
        msg.pose.pose.orientation.z = math.sin(self.initial_yaw * 0.5)
        msg.pose.pose.orientation.w = math.cos(self.initial_yaw * 0.5)
        covariance = [0.0] * 36
        covariance[0] = 0.25
        covariance[7] = 0.25
        covariance[35] = 0.068
        msg.pose.covariance = covariance
        self.initial_pose_pub.publish(msg)
        elapsed = (now - self.initial_pose_start).nanoseconds * 1e-9
        if elapsed > self.initial_pose_timeout:
            self.initial_pose_done = True
            self._warn_throttled('initial pose timeout: no map->base_link transform')

    def _ready_to_start(self):
        """Localization -> undock -> start_delay. Nothing is published before."""
        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return False  # /clock not received yet
        if self.undock_state != 'done':
            self._undock_step()
            return False
        if self.ready_time is None:
            self.ready_time = now
        return (now - self.ready_time).nanoseconds * 1e-9 >= self.start_delay

    def _undock_step(self):
        if self.undock_state != 'idle':
            return
        # Undock after AMCL is localized so that odometry tracks the manoeuvre.
        if not self.initial_pose_done and self.get_pose() is None:
            self._info_throttled('waiting for localization before undock')
            return
        if self.undock_wait_start is None:
            self.undock_wait_start = time.monotonic()
        if not self.undock_client.server_is_ready():
            if time.monotonic() - self.undock_wait_start > self.undock_timeout:
                self.get_logger().error('undock action server not available; starting anyway')
                self.undock_state = 'done'
            else:
                self._info_throttled(f'waiting for {self.undock_action} action server')
            return
        self.undock_state = 'running'
        self.get_logger().info('sending undock goal')
        future = self.undock_client.send_goal_async(Undock.Goal())
        future.add_done_callback(self._on_undock_goal)

    def _on_undock_goal(self, future):
        try:
            handle = future.result()
        except Exception as exc:
            self.get_logger().error(f'undock goal failed: {exc}')
            self.undock_state = 'done'
            return
        if handle is None or not handle.accepted:
            self.get_logger().error('undock goal rejected; starting anyway')
            self.undock_state = 'done'
            return
        handle.get_result_async().add_done_callback(self._on_undock_result)

    def _on_undock_result(self, future):
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().error(f'undock result failed: {exc}')
            self.undock_state = 'done'
            return
        if response.status == GoalStatus.STATUS_SUCCEEDED and not response.result.is_docked:
            self.get_logger().info('undock succeeded')
        else:
            self.get_logger().error(
                f'undock finished with status={response.status} '
                f'is_docked={response.result.is_docked}; starting anyway'
            )
        self.undock_state = 'done'

    def _update_lidar_yaw(self):
        frame = self.scan.header.frame_id
        if self.lidar_yaw is not None and frame == self.lidar_frame:
            return True
        if not frame:
            self.lidar_yaw, self.lidar_frame = 0.0, frame
            return True
        try:
            transform = self.tf_buffer.lookup_transform(self.base_frame, frame, Time())
        except Exception as exc:
            self._warn_throttled(f'waiting for TF {self.base_frame}->{frame}: {exc}')
            return False
        self.lidar_yaw = yaw_from_quat(transform.transform.rotation)
        self.lidar_frame = frame
        self.get_logger().info(
            f'lidar frame {frame}: yaw={math.degrees(self.lidar_yaw):.1f} deg '
            f'w.r.t. {self.base_frame}'
        )
        return True

    def control_step(self):
        if not self.started:
            if not self._ready_to_start():
                return
            self.started = True
            self.get_logger().info('control loop started')
        if self.scan is None:
            self._stop('waiting for scan')
            return
        now = self.get_clock().now()
        if (now - self.scan_time).nanoseconds * 1e-9 > self.scan_timeout:
            self._stop('scan timeout')
            return
        pose = self.get_pose()
        if pose is None:
            self._stop('waiting for map->base_link')
            return
        if self.goal is None:
            self._stop('waiting for goal')
            return
        if not self._update_lidar_yaw():
            self._stop('waiting for lidar transform')
            return
        ranges, angles = lidar_resample(
            self.scan.ranges,
            self.scan.angle_min,
            self.scan.angle_increment,
            self.lidar_beams,
            self.lidar_max_range,
        )
        if ranges is None:
            self._stop('invalid lidar scan')
            return
        front = front_indices(angles, self.lidar_yaw, self.front_beams)
        self.policy.set_front_indices(front)
        front_min = float(np.min(ranges[front]))
        observation = features(ranges, pose, self.goal)
        distance = float(observation[-2])
        if self.stop_at_goal and distance <= self.goal_tolerance:
            if not self.goal_reached:
                self.goal_reached = True
                self.get_logger().info(f'goal reached: distance={distance:.3f} m')
            self._publish_cmd(0.0, 0.0)
            return
        if self.goal_reached:
            self.goal_reached = False
        try:
            linear, angular = self.policy.act(observation)
        except Exception as exc:
            self._stop(f'policy inference failed: {exc}')
            return
        if not math.isfinite(linear) or not math.isfinite(angular):
            self._stop('policy returned non-finite action')
            return
        linear = float(np.clip(linear, self.min_linear_speed, self.max_linear_speed))
        angular = float(np.clip(angular, -self.max_angular_speed, self.max_angular_speed))
        if self.emergency_stop and front_min < self.emergency_stop_distance and linear > 0.0:
            # Block forward motion only; turning (and reversing) can free the robot.
            linear = 0.0
            self._warn_throttled('emergency stop: obstacle in front')
        self._publish_cmd(linear, angular)

    def _publish_cmd(self, linear, angular):
        if self.cmd_vel_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.base_frame
            msg.twist.linear.x = float(linear)
            msg.twist.angular.z = float(angular)
        else:
            msg = Twist()
            msg.linear.x = float(linear)
            msg.angular.z = float(angular)
        self.cmd_pub.publish(msg)

    def _stop(self, reason):
        if self.publish_zero_on_stale:
            self._publish_cmd(0.0, 0.0)
        self._warn_throttled(reason)

    def _throttled(self, message):
        now = time.monotonic()
        if now - self.last_logs.get(message, 0.0) >= 5.0:
            self.last_logs[message] = now
            return True
        return False

    def _warn_throttled(self, message):
        if self._throttled(message):
            self.get_logger().warning(message)

    def _info_throttled(self, message):
        if self._throttled(message):
            self.get_logger().info(message)

    def log_status(self):
        pose = self.get_pose()
        self.get_logger().info(
            f'status scan={"ok" if self.scan is not None else "missing"} '
            f'pose={"ok" if pose is not None else "missing"} '
            f'undock={self.undock_state} started={self.started} '
            f'goal={self.goal}'
        )


def main(args=None):
    rclpy.init(args=args)
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._publish_cmd(0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()
