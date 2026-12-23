"""Evaluador de episodios comun a la simulacion 2D y 3D.

- Ejecuta una lista de escenarios (origen -> meta). En 2D teletransporta el robot
  con /initialpose; en 3D usa la pose de aparicion (un unico escenario).
- Publica la meta en /goal_pose, que es lo unico que recibe policy_node.
- Decide el resultado: exito, colision (BUMP en /hazard_detection), atascado,
  parado_cerca o tiempo_agotado, y lo escribe en el log.
- Publica marcadores para RViz: mapa, inicio, meta, recorrido, robot y estado.
- Las metas enviadas desde RViz ("2D Goal Pose") crean episodios interactivos.
"""
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import ColorRGBA
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

try:
    from irobot_create_msgs.msg import HazardDetection, HazardDetectionVector
except ImportError:  # pragma: no cover
    HazardDetection = HazardDetectionVector = None


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _rgba(r, g, b, a=1.0):
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


class Evaluator(Node):
    def __init__(self):
        super().__init__('evaluator')
        defaults = {
            'scenarios_json': '[]',
            'map_name': 'mapa',
            'sim_label': '2d',
            'teleport': True,
            'exit_when_done': True,
            'close_delay': 3.0,
            'rate': 10.0,
            'goal_tolerance': 0.25,
            'near_distance': 1.0,
            'stuck_window': 20.0,
            'stuck_distance': 0.15,
            'stop_on_collision': True,
            'pause_between': 1.5,
            'robot_radius': 0.17,
            'cmd_vel_topic': '/cmd_vel',
            'cmd_vel_stamped': True,
            'map_frame': 'map',
            'base_frame': 'base_link',
            'startup_timeout': 900.0,
            'marker_scale': 1.0,
            'view_angle': 0.0,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.c = {k: g(k) for k in defaults}
        self.scenarios = json.loads(self.c['scenarios_json'])
        self.tol = float(self.c['goal_tolerance'])
        self.rate = float(self.c['rate'])

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
        cmd_type = TwistStamped if self.c['cmd_vel_stamped'] else Twist
        self.create_subscription(cmd_type, self.c['cmd_vel_topic'], self.on_cmd, 10)
        if HazardDetectionVector is not None:
            self.create_subscription(HazardDetectionVector, '/hazard_detection', self.on_hazard,
                                     qos_profile_sensor_data)
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/p2/markers', 10)
        # El display Map de RViz no se dibuja en este entorno (WSL); el mapa se publica
        # tambien como marcadores: suelo claro y paredes en bloques oscuros.
        self.map_marker_pub = self.create_publisher(MarkerArray, '/p2/map_markers', latched)

        self.map_info = None
        self.cmd = (0.0, 0.0)
        self.cmd_count = 0
        self.bumped = False
        self.own_goals = set()
        self.queue = list(range(len(self.scenarios)))
        self.episode = None
        self.state = 'init'
        self.state_time = None
        self.results = []
        self.finished = False
        self.wall_start = time.monotonic()
        self.interactive = 0
        self.summarized = True
        self.close_at = None
        self.map_markers = None
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(
            f'evaluador: {len(self.scenarios)} escenario(s) en "{self.c["map_name"]}" '
            f'({self.c["sim_label"]})'
        )

    # -------------------------------------------------------------- entradas
    def on_map(self, msg):
        state = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        first = self.map_info is None
        self.map_info = {
            'state': state, 'res': msg.info.resolution,
            'ox': msg.info.origin.position.x, 'oy': msg.info.origin.position.y,
        }
        if first:
            self.publish_map_markers()

    def publish_map_markers(self):
        info = self.map_info
        state, res = info['state'], info['res']
        f = max(1, int(round(0.05 / res)))
        h, w = (state.shape[0] // f) * f, (state.shape[1] // f) * f
        blocks = (state[:h, :w] >= 50).reshape(h // f, f, w // f, f).any(axis=(1, 3))
        cell = f * res
        rows, cols = np.nonzero(blocks)
        floor = self._marker(0, Marker.CUBE, _rgba(0.93, 0.93, 0.93), ns='p2_mapa')
        floor.pose.position.x = info['ox'] + state.shape[1] * res / 2
        floor.pose.position.y = info['oy'] + state.shape[0] * res / 2
        floor.pose.position.z = -0.03
        floor.scale.x, floor.scale.y, floor.scale.z = state.shape[1] * res, state.shape[0] * res, 0.02
        walls = self._marker(1, Marker.CUBE_LIST, _rgba(0.18, 0.18, 0.2), ns='p2_mapa')
        walls.scale.x = walls.scale.y = cell
        walls.scale.z = 0.25
        xs = info['ox'] + (cols + 0.5) * cell
        ys = info['oy'] + (rows + 0.5) * cell
        walls.points = [Point(x=float(x), y=float(y), z=0.125) for x, y in zip(xs, ys)]
        self.map_markers = MarkerArray(markers=[floor, walls])
        self.map_marker_pub.publish(self.map_markers)

    def on_cmd(self, msg):
        tw = msg.twist if hasattr(msg, 'twist') else msg
        self.cmd = (float(tw.linear.x), float(tw.angular.z))
        self.cmd_count += 1

    def on_hazard(self, msg):
        if any(d.type == HazardDetection.BUMP for d in msg.detections):
            self.bumped = True

    def on_goal(self, msg):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if key in self.own_goals:
            return
        # Meta enviada por el usuario (RViz o ros2 topic pub): episodio interactivo.
        pose = self.get_pose()
        if pose is None:
            return
        if self.episode is not None and self.state in ('starting', 'running'):
            self.finish('interrumpido')
        self.interactive += 1
        goal = [float(msg.pose.position.x), float(msg.pose.position.y)]
        straight = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        scenario = {
            'name': f'rviz_{self.interactive}', 'description': 'meta enviada desde RViz',
            'start': list(pose), 'goal': goal, 'ref_length': straight,
            'timeout': 40.0 + 4.5 * straight / 0.26,
        }
        self.get_logger().info(f'meta interactiva: ({goal[0]:.2f}, {goal[1]:.2f})')
        self.begin(scenario, publish_goal=False, teleport=False)

    # -------------------------------------------------------------- utilidades
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def get_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.c['map_frame'], self.c['base_frame'], Time())
        except Exception:
            return None
        t = tf.transform
        return (t.translation.x, t.translation.y, _yaw(t.rotation))

    def publish_goal(self, goal):
        msg = PoseStamped()
        msg.header.frame_id = self.c['map_frame']
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = float(goal[0]), float(goal[1])
        msg.pose.orientation.w = 1.0
        self.own_goals.add((msg.header.stamp.sec, msg.header.stamp.nanosec))
        self.goal_pub.publish(msg)

    def teleport(self, start):
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = self.c['map_frame']
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x, msg.pose.pose.position.y = start[0], start[1]
        msg.pose.pose.orientation.z = math.sin(start[2] / 2.0)
        msg.pose.pose.orientation.w = math.cos(start[2] / 2.0)
        self.init_pub.publish(msg)

    # ----------------------------------------------------------- episodios
    def begin(self, scenario, publish_goal=True, teleport=None):
        teleport = self.c['teleport'] if teleport is None else teleport
        self.episode = {
            **scenario, 'samples': [], 'collisions': 0, 'travel': 0.0, 'teleport': teleport,
            'index': len(self.results) + 1, 'own_goal': publish_goal,
        }
        # Nuevo escenario: se borra todo lo dibujado (recorrido, inicio y meta anteriores)
        clear = Marker()
        clear.header.frame_id = self.c['map_frame']
        clear.action = Marker.DELETEALL
        self.marker_pub.publish(MarkerArray(markers=[clear]))
        if teleport:
            self.teleport(scenario['start'])
        if publish_goal:
            self.publish_goal(scenario['goal'])
        self.cmd_at_goal = self.cmd_count
        self.state = 'starting'
        self.state_time = self.resend_time = self.now()
        self.get_logger().info(
            f'[{self.episode["index"]}] {scenario["name"]}: '
            f'({scenario["start"][0]:.2f}, {scenario["start"][1]:.2f}) -> '
            f'({scenario["goal"][0]:.2f}, {scenario["goal"][1]:.2f})'
            + (f'  {scenario["description"]}' if scenario.get('description') else '')
        )

    def tick(self):
        now = self.now()
        if now <= 0.0:
            return
        if self.state == 'init':
            # Espera al mapa, a la TF y a que policy_node este suscrito a /goal_pose.
            policy_ready = any(i.node_name == 'policy_node'
                               for i in self.get_subscriptions_info_by_topic('/goal_pose'))
            if self.map_info is None or self.get_pose() is None or not policy_ready:
                if time.monotonic() - self.wall_start > self.c['startup_timeout']:
                    self.get_logger().error('no llega /map o TF map->base_link; abandono')
                    self.state = 'done'
                    self.finished = True
                    self.close_at = time.monotonic()
                return
            self.state = 'idle'
        pose = self.get_pose()
        if self.state == 'idle':
            if self.queue:
                self.begin(self.scenarios[self.queue.pop(0)])
            elif not self.summarized:
                self.finish_all()
        elif self.state == 'starting' and pose is not None:
            ep = self.episode
            near = math.hypot(pose[0] - ep['start'][0], pose[1] - ep['start'][1]) < 0.05
            # Arranca cuando policy_node manda un comando de movimiento tras recibir la meta.
            moving = abs(self.cmd[0]) > 1e-3 or abs(self.cmd[1]) > 1e-3
            ready = (self.cmd_count > self.cmd_at_goal and moving
                     and (near or not ep['teleport']))
            if not ready and now - self.resend_time > 3.0 and ep.get('own_goal', True):
                # Reenvio por si el primer mensaje se perdio durante el arranque.
                self.resend_time = now
                if ep['teleport'] and not near:
                    self.teleport(ep['start'])
                self.publish_goal(ep['goal'])
                self.cmd_at_goal = self.cmd_count
            if ready:
                if not ep['teleport']:
                    ep['start'] = list(pose)
                ep['t0'] = now
                self.bumped = False
                self.state = 'running'
        elif self.state == 'running' and pose is not None:
            self.run_step(pose, now)
        elif self.state == 'pause' and now - self.state_time >= self.c['pause_between']:
            self.state = 'idle'
        self.publish_markers(pose)

    def run_step(self, pose, now):
        ep = self.episode
        t = now - ep['t0']
        dist = math.hypot(ep['goal'][0] - pose[0], ep['goal'][1] - pose[1])
        if ep['samples']:
            last = ep['samples'][-1]
            ep['travel'] += math.hypot(pose[0] - last['x'], pose[1] - last['y'])
        ep['samples'].append({'t': t, 'x': pose[0], 'y': pose[1], 'yaw': pose[2],
                              'dist': dist})
        if self.bumped:
            ep['collisions'] += 1
            self.bumped = False
            if self.c['stop_on_collision']:
                return self.finish('colision')
        if dist <= self.tol:
            return self.finish('exito')
        if t > ep['timeout']:
            return self.finish('tiempo_agotado')
        window = self.c['stuck_window']
        if t > window:
            k = max(0, len(ep['samples']) - 1 - int(window * self.rate))
            old = ep['samples'][k]
            moved = max(math.hypot(s['x'] - old['x'], s['y'] - old['y'])
                        for s in ep['samples'][k:])
            if moved < self.c['stuck_distance']:
                near = dist <= self.c['near_distance']
                return self.finish('parado_cerca' if near else 'atascado')

    def finish(self, result):
        ep = self.episode
        samples = ep['samples']
        ep['result'] = result
        ep['time'] = samples[-1]['t'] if samples else 0.0
        ep['final_dist'] = samples[-1]['dist'] if samples else float('nan')
        self.results.append(ep)
        self.summarized = False
        self.get_logger().info(
            f'[{ep["index"]}] {ep["name"]}: {result.upper()}  t={ep["time"]:.1f}s  '
            f'recorrido={ep["travel"]:.2f}m  d_final={ep["final_dist"]:.2f}m  '
            f'colisiones={ep["collisions"]}'
        )
        self.state = 'pause'
        self.state_time = self.now()

    def finish_all(self):
        self.summarized = True
        if self.c['exit_when_done']:
            self.finished = True
            self.close_at = time.monotonic() + max(0.0, float(self.c['close_delay']))
            if self.c['close_delay'] > 0:
                self.get_logger().info(
                    f'todos los escenarios terminados: cierre en {self.c["close_delay"]:g} s')
        if not self.results:
            return
        ok = sum(1 for ep in self.results if ep['result'] == 'exito')
        self.get_logger().info(f'FIN: {ok}/{len(self.results)} escenarios con exito')
        for ep in self.results:
            self.get_logger().info(f'  {ep["index"]}. {ep["name"]}: {ep["result"]} '
                                   f'({ep["time"]:.1f} s)')

    # -------------------------------------------------------------- RViz
    def _marker(self, mid, mtype, color, ns='p2'):
        m = Marker()
        m.header.frame_id = self.c['map_frame']
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.color = color
        return m

    def publish_markers(self, pose):
        arr = MarkerArray()
        ep = self.episode
        r = self.c['robot_radius']
        k = max(1.0, float(self.c['marker_scale']))  # mapas grandes: marcadores legibles
        up = float(self.c['view_angle']) + math.pi / 2   # direccion que se ve "hacia arriba"
        ux, uy = math.cos(up), math.sin(up)
        if ep is not None:
            s = self._marker(0, Marker.SPHERE, _rgba(0.2, 0.75, 0.2))
            s.pose.position.x, s.pose.position.y = ep['start'][0], ep['start'][1]
            s.scale.x = s.scale.y = s.scale.z = 0.25 * k
            g = self._marker(1, Marker.CYLINDER, _rgba(0.9, 0.15, 0.15, 0.45))
            g.pose.position.x, g.pose.position.y = ep['goal'][0], ep['goal'][1]
            g.scale.x = g.scale.y = 2.0 * self.tol
            g.scale.z = 0.02
            flag = self._marker(2, Marker.CYLINDER, _rgba(0.9, 0.15, 0.15))
            flag.pose.position.x, flag.pose.position.y = ep['goal'][0], ep['goal'][1]
            flag.pose.position.z = 0.25
            flag.scale.x = flag.scale.y = 0.06 * k
            flag.scale.z = 0.5
            path = self._marker(3, Marker.LINE_STRIP, _rgba(0.1, 0.45, 0.9))
            path.scale.x = 0.05 * k
            path.points = [Point(x=sm['x'], y=sm['y'], z=0.02) for sm in ep['samples'][::2]]
            arr.markers += [s, g, flag]
            if len(path.points) < 2:
                path.action = Marker.DELETE
            arr.markers.append(path)
            for mid, text, xy, color in ((4, 'INICIO', ep['start'], _rgba(0.2, 0.75, 0.2)),
                                         (5, 'META', ep['goal'], _rgba(0.9, 0.15, 0.15))):
                t = self._marker(mid, Marker.TEXT_VIEW_FACING, color)
                t.pose.position.x, t.pose.position.y, t.pose.position.z = (
                    xy[0] + 0.4 * k * ux, xy[1] + 0.4 * k * uy, 0.6)
                t.scale.z = 0.3 * k
                t.text = text
                arr.markers.append(t)
        if pose is not None:
            body = self._marker(6, Marker.CYLINDER, _rgba(1.0, 0.8, 0.0, 0.9))
            body.pose.position.x, body.pose.position.y, body.pose.position.z = pose[0], pose[1], 0.1
            body.scale.x = body.scale.y = 2 * r
            body.scale.z = 0.2
            head = self._marker(7, Marker.ARROW, _rgba(0.3, 0.2, 0.0))
            head.points = [Point(x=pose[0], y=pose[1], z=0.22),
                           Point(x=pose[0] + 0.3 * math.cos(pose[2]),
                                 y=pose[1] + 0.3 * math.sin(pose[2]), z=0.22)]
            head.scale.x, head.scale.y, head.scale.z = 0.05, 0.1, 0.1
            info = self._marker(8, Marker.TEXT_VIEW_FACING, _rgba(0.1, 0.1, 0.15))
            info.pose.position.x, info.pose.position.y, info.pose.position.z = (
                pose[0] - 0.5 * k * ux, pose[1] - 0.5 * k * uy, 0.6)
            info.scale.z = 0.22 * k
            info.text = self.status_text(pose)
            arr.markers += [body, head, info]
            if k > 1.0:
                halo = self._marker(9, Marker.CYLINDER, _rgba(1.0, 0.8, 0.0, 0.35))
                halo.pose.position.x, halo.pose.position.y, halo.pose.position.z = (
                    pose[0], pose[1], 0.05)
                halo.scale.x = halo.scale.y = 2 * r * k
                halo.scale.z = 0.05
                arr.markers.append(halo)
        self.marker_pub.publish(arr)

    def status_text(self, pose):
        ep = self.episode
        if ep is None:
            return 'esperando escenario'
        total = len(self.scenarios) if not ep['name'].startswith('rviz_') else ep['index']
        head = f'{ep["index"]}/{max(total, ep["index"])} {ep["name"]}'
        if self.state == 'running' and ep['samples']:
            s = ep['samples'][-1]
            return f'{head} | t={s["t"]:.1f}s | d={s["dist"]:.2f}m'
        if self.state == 'starting':
            return f'{head} | arrancando...'
        if ep.get('result'):
            return f'{head} | {ep["result"].upper()}'
        return head


def main(args=None):
    rclpy.init(args=args)
    node = Evaluator()
    try:
        while rclpy.ok() and not (node.finished and node.close_at is not None
                                  and time.monotonic() >= node.close_at):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
