#!/usr/bin/env python3
import argparse
import csv
import math
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import tf2_ros
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist, TwistStamped
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan

from dataset_core import (FreeSpace, features, image_to_array, lidar_resample, save_npz,
                          scan_dir, yaw_from_quat)

try:
    from irobot_create_msgs.action import Undock
except ImportError:
    Undock = None

KEYS = ('X', 'Y', 'stamps', 'pose', 'score', 'I')
RESTART = 3


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', default='data/episodes')
    p.add_argument('--target-samples', type=int, default=0)
    p.add_argument('--episodes', type=int, default=0)
    p.add_argument('--max-seconds', type=float, default=0)
    p.add_argument('--rate', type=float, default=10.0)
    p.add_argument('--beams', type=int, default=180)
    p.add_argument('--range-cap', type=float, default=8.0)
    p.add_argument('--min-goal-dist', type=float, default=2.0)
    p.add_argument('--max-goal-dist', type=float, default=14.0)
    p.add_argument('--min-path', type=float, default=2.0)
    p.add_argument('--max-path', type=float, default=30.0)
    p.add_argument('--clearance', type=float, default=0.45)
    p.add_argument('--cell', type=float, default=0.1)
    p.add_argument('--goal-attempts', type=int, default=25)
    p.add_argument('--nav-timeout', type=float, default=240.0)
    p.add_argument('--wall-timeout', type=float, default=3600.0)
    p.add_argument('--max-consec-fail', type=int, default=8)
    p.add_argument('--min-samples', type=int, default=30)
    p.add_argument('--idle-keep-dist', type=float, default=0.6)
    p.add_argument('--cmd-tolerance', type=float, default=0.25)
    p.add_argument('--min-loc-score', type=float, default=0.0)
    p.add_argument('--min-start-score', type=float, default=0.2)
    p.add_argument('--cmd-topic', default='/cmd_vel')
    p.add_argument('--scan-topic', default='/scan')
    p.add_argument('--image-topic', default='/oakd/rgb/preview/image_raw')
    p.add_argument('--images', action='store_true')
    p.add_argument('--image-size', type=int, default=64)
    p.add_argument('--map-frame', default='map')
    p.add_argument('--base-frame', default='base_link')
    p.add_argument('--init-x', type=float, default=0.0)
    p.add_argument('--init-y', type=float, default=0.0)
    p.add_argument('--init-yaw', type=float, default=0.0)
    p.add_argument('--no-undock', action='store_true')
    p.add_argument('--no-balance', action='store_true')
    p.add_argument('--keep-failed', action='store_true')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--perturb-prob', type=float, default=0.0)
    p.add_argument('--perturb-time', type=float, default=1.5)
    p.add_argument('--max-perturb', type=int, default=3)
    return p.parse_args()


class Collector(Node):
    def __init__(self, a):
        super().__init__('dataset_collector',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.a = a
        self.lock = threading.Lock()
        self.scan = self.cmd = self.image = self.map = None
        self.cmd_stamped = False
        self.cmd_pub = None
        self.scan_wall = time.monotonic()
        self.recording = False
        self.stop = False
        self.goal = None
        self.buf = None
        self.skip = None
        self.space = None
        self.lidar_tf = (0.0, 0.0, 0.0)
        self.rng = np.random.default_rng(a.seed)
        self.tfbuf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfbuf, self)
        self.create_subscription(LaserScan, a.scan_topic, self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            OccupancyGrid, '/map', self.on_map,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE))
        if a.images:
            self.create_subscription(Image, a.image_topic, self.on_image, qos_profile_sensor_data)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.plan = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.undock = ActionClient(self, Undock, 'undock') if Undock else None
        self.clear = [self.create_client(ClearEntireCostmap, n) for n in (
            '/global_costmap/clear_entirely_global_costmap',
            '/local_costmap/clear_entirely_local_costmap')]
        self.create_timer(1.0 / a.rate, self.on_tick)

    def log(self, msg):
        self.get_logger().info(msg)

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_scan(self, m):
        self.scan = (self.now_s(), m)
        self.scan_wall = time.monotonic()

    def on_map(self, m):
        self.map = m

    def on_image(self, m):
        self.image = (self.now_s(), m)

    def on_cmd(self, m):
        t = m.twist if self.cmd_stamped else m
        self.cmd = (self.now_s(), float(t.linear.x), float(t.angular.z))

    def get_pose(self):
        try:
            t = self.tfbuf.lookup_transform(self.a.map_frame, self.a.base_frame, Time())
        except Exception:
            return None
        if self.now_s() - (t.header.stamp.sec + t.header.stamp.nanosec * 1e-9) > 1.0:
            return None
        tr = t.transform
        return (tr.translation.x, tr.translation.y, yaw_from_quat(tr.rotation))

    def pose_msg(self, x, y, yaw):
        m = PoseStamped()
        m.header.frame_id = self.a.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = x, y
        m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return m

    def wait_future(self, fut, timeout):
        t0 = time.monotonic()
        while not fut.done():
            if self.stop or time.monotonic() - t0 > timeout:
                return None
            time.sleep(0.05)
        return fut.result()

    def wait_until(self, cond, timeout, what):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.stop:
                return False
            if cond():
                return True
            time.sleep(0.3)
        self.get_logger().error(f'timeout waiting for {what}')
        return False

    def wait_active(self, names, timeout):
        clients = {n: self.create_client(GetState, f'/{n}/get_state') for n in names}
        pending = set(names)
        t0 = last = time.monotonic()
        while pending and time.monotonic() - t0 < timeout and not self.stop:
            if time.monotonic() - last > 30:
                last = time.monotonic()
                self.log(f'still waiting for: {sorted(pending)}')
            for n in list(pending):
                if clients[n].service_is_ready():
                    r = self.wait_future(clients[n].call_async(GetState.Request()), 3.0)
                    if r is not None and r.current_state.id == 3:
                        pending.discard(n)
            time.sleep(1.0)
        if pending:
            self.get_logger().error(f'nodes not active: {sorted(pending)}')
        return not pending

    def setup_cmd(self, timeout):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout and not self.stop:
            types = dict(self.get_topic_names_and_types()).get(self.a.cmd_topic)
            cls = {'geometry_msgs/msg/TwistStamped': TwistStamped,
                   'geometry_msgs/msg/Twist': Twist}.get(types[0]) if types else None
            if cls:
                self.cmd_stamped = cls is TwistStamped
                self.create_subscription(cls, self.a.cmd_topic, self.on_cmd, qos_profile_sensor_data)
                self.cmd_pub = self.create_publisher(cls, self.a.cmd_topic, 10)
                self.log(f'cmd topic {self.a.cmd_topic} type {types[0]}')
                return True
            time.sleep(1.0)
        self.get_logger().error(f'topic {self.a.cmd_topic} not found')
        return False

    def init_localization(self):
        a = self.a
        m = PoseWithCovarianceStamped()
        m.header.frame_id = a.map_frame
        m.pose.pose.position.x, m.pose.pose.position.y = a.init_x, a.init_y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(a.init_yaw / 2), math.cos(a.init_yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.25
        cov[35] = 0.068
        m.pose.covariance = cov
        t0 = time.monotonic()
        first = True
        while time.monotonic() - t0 < 90 and not self.stop:
            m.header.stamp = self.get_clock().now().to_msg()
            self.init_pub.publish(m)
            time.sleep(1.5)
            if not first and self.get_pose() is not None:
                return True
            first = False
        return False

    def do_undock(self):
        if self.undock is None or self.a.no_undock or not self.undock.wait_for_server(timeout_sec=5.0):
            return
        gh = self.wait_future(self.undock.send_goal_async(Undock.Goal()), 15)
        if gh is not None and gh.accepted:
            self.wait_future(gh.get_result_async(), 60)
        time.sleep(2.0)

    def clear_costmaps(self):
        for c in self.clear:
            if c.service_is_ready():
                self.wait_future(c.call_async(ClearEntireCostmap.Request()), 5)

    def plan_path(self, x, y):
        if not self.plan.wait_for_server(timeout_sec=2.0):
            return None
        g = ComputePathToPose.Goal()
        g.goal = self.pose_msg(x, y, 0.0)
        g.use_start = False
        gh = self.wait_future(self.plan.send_goal_async(g), 10)
        if gh is None or not gh.accepted:
            return None
        r = self.wait_future(gh.get_result_async(), 30)
        if r is None or r.status != GoalStatus.STATUS_SUCCEEDED or len(r.result.path.poses) < 2:
            return None
        pts = np.array([[p.pose.position.x, p.pose.position.y] for p in r.result.path.poses])
        seg = np.diff(pts, axis=0)
        k = max(0, len(pts) - 1 - min(len(pts) - 1, 5))
        yaw = math.atan2(pts[-1, 1] - pts[k, 1], pts[-1, 0] - pts[k, 0])
        return float(np.hypot(seg[:, 0], seg[:, 1]).sum()), yaw

    def pick_goal(self, pose):
        a = self.a
        for _ in range(a.goal_attempts):
            g = self.space.sample(self.rng, pose[0], pose[1], a.min_goal_dist, a.max_goal_dist, not a.no_balance)
            if g is None:
                return None
            r = self.plan_path(*g)
            if r is not None and a.min_path <= r[0] <= a.max_path:
                return g[0], g[1], r[0], r[1]
        return None

    def on_tick(self):
        with self.lock:
            if not self.recording or self.scan is None or self.cmd is None:
                return
            a = self.a
            now = self.now_s()
            ts, scan = self.scan
            tc, v, w = self.cmd
            if now - ts > 0.3 or now - tc > a.cmd_tolerance:
                self.skip['stale'] += 1
                return
            pose = self.get_pose()
            if pose is None:
                self.skip['pose'] += 1
                return
            dist = math.hypot(self.goal[0] - pose[0], self.goal[1] - pose[1])
            if abs(v) < 1e-3 and abs(w) < 1e-3 and dist > a.idle_keep_dist:
                self.skip['idle'] += 1
                return
            ranges, ang = lidar_resample(scan.ranges, scan.angle_min, scan.angle_increment, a.beams, a.range_cap)
            if ranges is None:
                self.skip['lidar'] += 1
                return
            img = None
            if a.images:
                if self.image is None or now - self.image[0] > 0.5:
                    self.skip['image'] += 1
                    return
                img = image_to_array(self.image[1], a.image_size)
                if img is None:
                    self.skip['image'] += 1
                    return
                self.buf['I'].append(img)
            self.buf['X'].append(features(ranges, pose, self.goal))
            self.buf['Y'].append(np.array([v, w], dtype=np.float32))
            self.buf['stamps'].append(now)
            self.buf['pose'].append(np.array(pose, dtype=np.float32))
            self.buf['score'].append(self.space.score(ranges, ang, pose, a.range_cap, self.lidar_tf))
            self.space.mark(pose[0], pose[1])

    def can_perturb(self, gx, gy):
        p = self.get_pose()
        if p is None or self.scan is None or math.hypot(gx - p[0], gy - p[1]) < 1.5:
            return False
        m = self.scan[1]
        r = np.array(m.ranges, dtype=np.float32)
        ang = m.angle_min + np.arange(r.size) * m.angle_increment + self.lidar_tf[2]
        ok = np.isfinite(r) & (r > m.range_min)
        front = ok & (np.abs(np.arctan2(np.sin(ang), np.cos(ang))) < 0.6)
        return ok.any() and r[ok].min() > 0.4 and (not front.any() or r[front].min() > 0.8)

    def send_cmd(self, v, w):
        msg = TwistStamped() if self.cmd_stamped else Twist()
        t = msg.twist if self.cmd_stamped else msg
        if self.cmd_stamped:
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.a.base_frame
        t.linear.x, t.angular.z = float(v), float(w)
        self.cmd_pub.publish(msg)

    def perturb(self):
        a = self.a
        v = self.rng.uniform(0.0, 0.15)
        w = self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.5, 1.2)
        t0 = self.now_s()
        while self.now_s() - t0 < a.perturb_time and not self.stop:
            self.send_cmd(v, w)
            time.sleep(0.05)
        for _ in range(3):
            self.send_cmd(0.0, 0.0)
            time.sleep(0.05)
        return v, w

    def navigate(self, gx, gy, gyaw):
        a = self.a
        goal = NavigateToPose.Goal()
        goal.pose = self.pose_msg(gx, gy, gyaw)
        gh = self.wait_future(self.nav.send_goal_async(goal), 20)
        if gh is None or not gh.accepted:
            return 'rejected'
        rf = gh.get_result_async()
        t0s, t0w = self.now_s(), time.monotonic()
        t_log = t_pert = t0w
        n_pert = 0
        status = None
        while not rf.done():
            if self.stop:
                status = 'interrupted'
            elif time.monotonic() - self.scan_wall > 60:
                status = 'sim_stalled'
            elif self.now_s() - t0s > a.nav_timeout:
                status = 'timeout'
            elif time.monotonic() - t0w > a.wall_timeout:
                status = 'wall_timeout'
            if status:
                gh.cancel_goal_async()
                t1 = time.monotonic()
                while not rf.done() and time.monotonic() - t1 < 15:
                    time.sleep(0.1)
                return status
            if (a.perturb_prob > 0 and self.cmd_pub is not None and n_pert < a.max_perturb
                    and time.monotonic() - t_pert > 1.0):
                t_pert = time.monotonic()
                if self.rng.random() < a.perturb_prob and self.can_perturb(gx, gy):
                    with self.lock:
                        self.recording = False
                    gh.cancel_goal_async()
                    t1 = time.monotonic()
                    while not rf.done() and time.monotonic() - t1 < 5:
                        time.sleep(0.05)
                    v, w = self.perturb()
                    n_pert += 1
                    self.log(f'perturbation {n_pert}: v={v:.2f} w={w:.2f}')
                    gh = self.wait_future(self.nav.send_goal_async(goal), 20)
                    if gh is None or not gh.accepted:
                        return 'rejected'
                    rf = gh.get_result_async()
                    with self.lock:
                        self.cmd = None
                        self.recording = True
                    t_pert = time.monotonic()
                    continue
            if time.monotonic() - t_log > 30:
                t_log = time.monotonic()
                p = self.get_pose()
                d = math.hypot(gx - p[0], gy - p[1]) if p else -1.0
                sim_t, wall_t = self.now_s() - t0s, t_log - t0w
                self.log(f'navigating: sim={sim_t:.0f}s wall={wall_t:.0f}s rtf={sim_t / wall_t:.2f} '
                         f'dist_to_goal={d:.1f}m samples={len(self.buf["X"])}')
            time.sleep(0.1)
        st = rf.result().status
        return {GoalStatus.STATUS_SUCCEEDED: 'success', GoalStatus.STATUS_ABORTED: 'aborted',
                GoalStatus.STATUS_CANCELED: 'canceled'}.get(st, f'status_{st}')

    def run_episode(self, idx):
        pose = self.get_pose()
        if pose is None:
            return 'no_pose', None
        g = self.pick_goal(pose)
        if g is None:
            return 'no_goal', None
        gx, gy, plan_len, gyaw = g
        with self.lock:
            self.goal = (gx, gy)
            self.buf = {k: [] for k in KEYS}
            self.skip = dict.fromkeys(('stale', 'pose', 'idle', 'lidar', 'image'), 0)
            self.recording = True
        t0 = self.now_s()
        status = self.navigate(gx, gy, gyaw)
        with self.lock:
            self.recording = False
            buf, skip = self.buf, self.skip
        return status, dict(eid=f'ep_{idx:05d}', goal=(gx, gy), plan_len=plan_len, start=pose,
                            buf=buf, skip=skip, dur=self.now_s() - t0)

    def save(self, status, info):
        a = self.a
        out = Path(a.out_dir)
        buf = info['buf']
        n = len(buf['X'])
        score = float(np.mean(buf['score'])) if n else 0.0
        if status == 'success' and n >= a.min_samples and score < a.min_loc_score:
            status = 'bad_localization'
        saved = status == 'success' and n >= a.min_samples
        if status == 'success' and not saved:
            status = 'too_short'
        if n and (saved or a.keep_failed):
            d = out if saved else out / 'failed'
            d.mkdir(parents=True, exist_ok=True)
            arrays = dict(
                X=np.asarray(buf['X'], dtype=np.float32), Y=np.asarray(buf['Y'], dtype=np.float32),
                stamps=np.asarray(buf['stamps'], dtype=np.float64), pose=np.asarray(buf['pose'], dtype=np.float32),
                goal=np.tile(np.asarray(info['goal'], dtype=np.float32), (n, 1)),
                episode_id=np.asarray([info['eid']] * n),
                lidar_beams=np.int32(self.a.beams), lidar_max_range=np.float32(self.a.range_cap),
                loc_score=np.float32(score))
            if a.images:
                arrays['I'] = np.asarray(buf['I'], dtype=np.uint8)
            save_npz(d / f"{info['eid']}.npz", **arrays)
        out.mkdir(parents=True, exist_ok=True)
        csv_path = out / 'objetivos.csv'
        new = not csv_path.exists()
        with open(csv_path, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['recorrido', 'goal_x', 'goal_y', 'resultado', 'muestras', 'duracion_sim_s',
                            'plan_m', 'loc_score', 'start_x', 'start_y'])
            w.writerow([info['eid'], f"{info['goal'][0]:.3f}", f"{info['goal'][1]:.3f}", status, n,
                        f"{info['dur']:.1f}", f"{info['plan_len']:.2f}", f'{score:.3f}',
                        f"{info['start'][0]:.3f}", f"{info['start'][1]:.3f}"])
        self.log(f"{info['eid']} {status} n={n} plan={info['plan_len']:.1f}m dur={info['dur']:.0f}s "
                 f"goal=({info['goal'][0]:.2f},{info['goal'][1]:.2f}) loc={score:.2f} skip={info['skip']}")
        return status, (n if saved else 0)

    def startup(self):
        a = self.a
        self.log('waiting for /clock')
        if not self.wait_until(lambda: self.now_s() > 0.5, 180, '/clock'):
            return False
        self.log('waiting for /map')
        if not self.wait_until(lambda: self.map is not None, 180, '/map'):
            return False
        self.log('waiting for amcl')
        if not self.wait_active(['amcl'], 300):
            return False
        self.log(f'waiting for {a.scan_topic}')
        if not self.wait_until(lambda: self.scan is not None, 120, a.scan_topic):
            return False
        self.log('setting initial pose')
        if not self.init_localization():
            self.get_logger().error('no map->base TF after initial pose')
            return False
        self.log('waiting for nav2 lifecycle nodes')
        if not self.wait_active(['planner_server', 'controller_server', 'bt_navigator'], 300):
            return False
        if not self.setup_cmd(120):
            return False
        self.log('waiting for navigate_to_pose')
        if not self.nav.wait_for_server(timeout_sec=60):
            return False
        self.log('undocking')
        self.do_undock()
        if not self.wait_until(lambda: self.get_pose() is not None, 60, 'pose'):
            return False
        try:
            t = self.tfbuf.lookup_transform(a.base_frame, self.scan[1].header.frame_id, Time())
            self.lidar_tf = (t.transform.translation.x, t.transform.translation.y, yaw_from_quat(t.transform.rotation))
        except Exception:
            self.get_logger().warn('lidar TF unavailable, assuming aligned with base')
        m = self.map
        self.space = FreeSpace(m.data, m.info.width, m.info.height, m.info.resolution,
                               m.info.origin.position.x, m.info.origin.position.y, a.cell, a.clearance)
        pose = self.get_pose()
        d, reach, safe = self.space.set_start(pose[0], pose[1])
        self.log(f'start pose=({pose[0]:.2f},{pose[1]:.2f},{pose[2]:.2f}) seed_dist={d:.2f}m reachable_cells={reach}/{safe}')
        time.sleep(2.0)
        ranges, ang = lidar_resample(self.scan[1].ranges, self.scan[1].angle_min, self.scan[1].angle_increment,
                                     a.beams, a.range_cap)
        if ranges is not None:
            s = self.space.score(ranges, ang, pose, a.range_cap, self.lidar_tf)
            self.log(f'scan-map alignment score at start: {s:.2f}')
            if a.min_start_score > 0 and s < a.min_start_score:
                self.get_logger().error('poor scan/map alignment: check --init-x/--init-y/--init-yaw, world and map')
                return None
        return True

    def run(self):
        a = self.a
        t_start = time.monotonic()
        ok = self.startup()
        if ok is None:
            return 1
        if not ok:
            return 0 if self.stop else RESTART
        idx, existing = scan_dir(a.out_dir)
        total, eps, consec = existing, 0, 0
        self.log(f'collecting: next_episode={idx} existing_samples={existing}')
        while not self.stop:
            if a.target_samples and total >= a.target_samples:
                break
            if a.episodes and eps >= a.episodes:
                break
            if a.max_seconds and time.monotonic() - t_start > a.max_seconds:
                break
            if time.monotonic() - self.scan_wall > 60:
                self.get_logger().error('no scans for 60 s: simulation seems dead')
                return RESTART
            status, info = self.run_episode(idx)
            if info is not None and status == 'sim_stalled':
                self.get_logger().error('simulation stalled during an episode')
                return RESTART
            if info is None:
                self.get_logger().warn(f'episode not started: {status}')
                consec += 1
                self.clear_costmaps()
            else:
                if status == 'interrupted':
                    break
                status, n = self.save(info=info, status=status)
                idx += 1
                eps += 1
                total += n
                consec = 0 if n else consec + 1
                if not n:
                    self.clear_costmaps()
            if consec >= a.max_consec_fail:
                self.get_logger().error(f'{consec} consecutive failures')
                return RESTART
        self.log(f'finished: episodes={eps} total_samples={total}')
        return 0


def main():
    a = parse()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Collector(a)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()

    def on_signal(*_):
        node.stop = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    try:
        code = node.run()
    except Exception as e:
        node.get_logger().error(f'unexpected error: {e!r}')
        code = 1
    ex.shutdown()
    node.destroy_node()
    rclpy.try_shutdown()
    th.join(timeout=3)
    sys.exit(code)


if __name__ == '__main__':
    main()
