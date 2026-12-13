"""One bounded forward path via the mux/bridge; BT owns the parked latch."""
import collections
import copy
import math
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid, Path
from nav2_msgs.action import FollowPath
from parking_interfaces.action import PullIn
from parking_interfaces.msg import ParkingSlotArray
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import Bool, String, Header
from tf2_ros import Buffer, TransformListener

from pull_in.pull_in_geometry import inside_distance, planar_yaw
from pull_in.parking_path import generate_path, pose_valid, local


class PullInServer(Node):
    def __init__(self, node_name='pull_in_server', action_name='/parking/pull_in'):
        super().__init__(node_name)
        defaults = dict(max_width=6.5, min_confidence=0.6, slot_timeout=2.0,
                        robot_front=0.50, robot_rear=0.50, robot_half_width=0.48,
                        clearance=0.15, xy_tolerance=0.08, yaw_tolerance=0.08,
                        stage_timeout=90.0, handoff_timeout=10.0, stop_timeout=5.0,
                        stopped_speed=0.03, stopped_yaw_rate=0.03, stopped_duration=0.5,
                        robot_frame='link_base', odom_topic='/odom',
                        follow_action='/parking/follow_path', costmap_topic='/local_costmap/costmap',
                        minimum_turning_radius=1.5, approach_corridor_width=3.0,
                        path_spacing=0.03, max_tracking_error=0.20, costmap_timeout=1.0,
                        robot_tilt_tolerance=0.15,
                        # function test / robustness additions
                        target_side='any', allow_partial=True, min_partial_depth=2.5,
                        partial_min_confidence=0.30, slot_median_samples=5, stop_margin=0.40)
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.group = ReentrantCallbackGroup()
        # Sensors, heartbeat and the (slow) readiness check get their own groups so planning can never starve
        # odometry / TF / slot callbacks (everything used to share ONE mutually-exclusive default group).
        self.sensor_group = ReentrantCallbackGroup()
        self.beat_group = MutuallyExclusiveCallbackGroup()
        self.ready_group = MutuallyExclusiveCallbackGroup()
        self.lock = threading.Lock()
        self.busy = False
        self.phase = 'IDLE'
        self.lease_live = False
        self.costmap = None
        self.costmap_time = 0.0
        self.slots = None
        self.slot_time = 0.0
        self.idle = False
        self.idle_time = 0.0
        self.odom = None
        self.slot_hist = {}
        self.hist_lock = threading.Lock()
        self.odom_clock_warned = False
        self.odom_time = 0.0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self, spin_thread=True)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.gate = self.create_publisher(Bool, '/lane_follow/enable', qos)
        self.safe = self.create_publisher(Bool, '/parking/safe_to_reset', 1)
        self.ready = self.create_publisher(Bool, '/parking/available', 1)
        self.create_subscription(ParkingSlotArray, '/parking/tracked_slots', self.on_slots, 5,
                                 callback_group=self.sensor_group)
        self.create_subscription(Bool, '/lane_follow/idle', self.on_idle, 1, callback_group=self.sensor_group)
        self.create_subscription(Odometry, self.p('odom_topic'), self.on_odom, qos_profile_sensor_data,
                                 callback_group=self.sensor_group)
        # Nav2 versions publish this as either volatile or transient-local.
        # A volatile reader matches BOTH; a transient-local reader silently
        # fails to match a volatile publisher, leaving parking unavailable.
        self.create_subscription(OccupancyGrid, self.p('costmap_topic'), self.on_costmap,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.VOLATILE),
                                 callback_group=self.sensor_group)
        self.path_pub = self.create_publisher(Path, '/parking/path', qos)
        self.preview_pub = self.create_publisher(Path, '/parking/preview_path', qos)
        self.status_pub = self.create_publisher(String, '/parking/status', qos)
        self.heartbeat = self.create_publisher(Bool, '/parking/heartbeat', 1)
        self.create_timer(0.1, lambda: self.heartbeat.publish(Bool(data=self.lease_live)),
                          callback_group=self.beat_group)
        self.nav = ActionClient(self, FollowPath, self.p('follow_action'), callback_group=self.group)
        self.server = ActionServer(self, PullIn, action_name, self.execute,
                                   goal_callback=self.accept, cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=self.group)
        self.create_timer(0.25, self.publish_ready, callback_group=self.ready_group)

    def p(self, key):
        return self.get_parameter(key).value

    def on_slots(self, msg):
        self.slots, self.slot_time = msg, time.monotonic()
        n = max(int(self.p('slot_median_samples')), 1)
        with self.hist_lock:
            live = set()
            for s in msg.slots:
                live.add(s.id)
                q = s.entrance.orientation
                yaw = math.atan2(2*q.w*q.z, 1-2*q.z*q.z)
                hist = self.slot_hist.setdefault(s.id, collections.deque(maxlen=n))
                hist.append((s.entrance.position.x, s.entrance.position.y, yaw, s.width, s.depth))
            for key in list(self.slot_hist):
                if key not in live:
                    del self.slot_hist[key]

    def smooth(self, slot):
        """Median of the last few detections of this slot id: removes frame-to-frame jitter before planning."""
        with self.hist_lock:
            h = list(self.slot_hist.get(slot.id, ()))
        if len(h) < 3:
            return slot
        med = lambda i: sorted(v[i] for v in h)[len(h)//2]
        yaw = math.atan2(sum(math.sin(v[2]) for v in h), sum(math.cos(v[2]) for v in h))
        out = copy.deepcopy(slot)
        out.entrance.position.x, out.entrance.position.y = med(0), med(1)
        out.entrance.orientation.z, out.entrance.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        out.width, out.depth = med(3), med(4)
        return out

    def on_idle(self, msg):
        self.idle, self.idle_time = msg.data, time.monotonic()

    def on_odom(self, msg):
        self.odom, self.odom_time = msg, time.monotonic()

    def on_costmap(self, msg):
        self.costmap, self.costmap_time = msg, time.monotonic()

    @staticmethod
    def planar(pose, max_tilt=0.002, source='pose'):
        q = pose.orientation
        if not all(math.isfinite(v) for v in (pose.position.x, pose.position.y)):
            raise ValueError(source + ': non-finite position')
        try:
            yaw = planar_yaw((q.x,q.y,q.z,q.w), max_tilt)
        except ValueError as error:
            raise ValueError(source + ': ' + str(error)) from error
        return pose.position.x, pose.position.y, yaw

    def robot_pose(self):
        tf = self.tf.lookup_transform('odom', self.p('robot_frame'), Time())
        now = self.get_clock().now().nanoseconds
        age = (now - Time.from_msg(tf.header.stamp).nanoseconds) / 1e9
        if not -1.0 <= age <= 2.0:
            raise RuntimeError(f'stale robot TF during parking (age={age:.2f}s)')
        pose = PoseStamped().pose
        pose.position.x = tf.transform.translation.x
        pose.position.y = tf.transform.translation.y
        pose.orientation = tf.transform.rotation
        return self.planar(pose, self.p('robot_tilt_tolerance'), 'robot TF')

    def grid(self):
        msg = self.costmap
        if msg is None:
            raise RuntimeError('no local costmap received on ' + self.p('costmap_topic') +
                               '; check controller activation, topic and publisher QoS')
        receive_age = time.monotonic()-self.costmap_time
        if receive_age > self.p('costmap_timeout'):
            raise RuntimeError(f'no fresh local costmap: last full grid received {receive_age:.2f}s ago; '
                               'check publish_frequency and always_send_full_costmap')
        age = (self.get_clock().now().nanoseconds-Time.from_msg(msg.header.stamp).nanoseconds)/1e9
        if msg.header.frame_id != 'odom' or not -.1 <= age <= self.p('costmap_timeout'):
            raise RuntimeError('costmap must be fresh and in odom')
        return (msg.info.resolution, msg.info.width, msg.info.height,
                self.planar(msg.info.origin, source='costmap origin'), msg.data)

    def make_path(self, slot, inside, publish=True):
        start = self.robot_pose()
        target = (self.planar(slot.entrance, source=f'slot {slot.id} entrance'), slot.width, slot.depth)
        dimensions = tuple(self.p(k) for k in ('robot_front', 'robot_rear', 'robot_half_width'))
        other_slots = []
        for other in copy.deepcopy(self.slots.slots):
            if (other.id != slot.id and other.width > 0 and other.depth > 0 and
                    other.back_seen and other.confidence >= self.p('min_confidence')):
                pose = self.planar(other.entrance, source=f'neighbour slot {other.id} entrance')
                cx = pose[0] + other.depth/2*math.cos(pose[2])
                cy = pose[1] + other.depth/2*math.sin(pose[2])
                lx, ly = local((cx, cy), target[0])
                if 0 < lx < target[2] and abs(ly) < target[1]/2:
                    continue        # centre lies inside the target slot: a duplicate of it, not a neighbour
                other_slots.append((pose, other.width, other.depth))
        inset = local((inside.pose.position.x, inside.pose.position.y), target[0])[0]
        samples = generate_path(start, target, inset, dimensions, self.p('clearance'),
            self.p('minimum_turning_radius'), self.p('approach_corridor_width'),
            self.p('path_spacing'), other_slots, self.grid())
        path = Path(header=copy.deepcopy(inside.header))
        path.header.stamp = self.get_clock().now().to_msg()
        for x, y, yaw in samples:
            pose = PoseStamped(header=copy.deepcopy(path.header))
            pose.pose.position.x, pose.pose.position.y = x, y
            pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
            path.poses.append(pose)
        if publish:
            self.maneuver = (samples, target, start, other_slots, dimensions)
            self.path_pub.publish(path)
        return path

    def monitor(self):
        samples, target, start, others, dimensions = self.maneuver
        actual = self.robot_pose()
        if min(math.hypot(actual[0]-p[0], actual[1]-p[1]) for p in samples) > self.p('max_tracking_error'):
            raise RuntimeError('parking path tracking error; canceling')
        if local(actual, target[0])[0] > local(samples[-1], target[0])[0] + self.p('xy_tolerance'):
            raise RuntimeError('parking endpoint overshoot; canceling')
        if not pose_valid(actual, target, start, others, dimensions, self.p('clearance'),
                          self.p('approach_corridor_width'), self.grid()):
            raise RuntimeError('parking footprint leaves corridor or encounters obstacle; canceling')

    def select(self, slot_id=-1, with_slot=False, require_path=False):
        msg = self.slots
        if msg is None or time.monotonic() - self.slot_time > self.p('slot_timeout'):
            raise ValueError('no fresh slots')
        if msg.header.frame_id != 'odom':
            raise ValueError('parking slots must be in odom')
        stamp_age = (self.get_clock().now().nanoseconds -
                     Time.from_msg(msg.header.stamp).nanoseconds) / 1e9
        if stamp_age < -0.1 or stamp_age > self.p('slot_timeout'):
            raise ValueError('stale slot timestamp')
        transform = self.tf.lookup_transform(msg.header.frame_id, self.p('robot_frame'), Time())
        robot = transform.transform.translation
        rq = transform.transform.rotation
        robot_yaw = math.atan2(2*(rq.w*rq.z + rq.x*rq.y), 1-2*(rq.y*rq.y + rq.z*rq.z))
        side = str(self.p('target_side')).lower()
        candidates = []
        for slot in (self.smooth(s) for s in msg.slots):
            if slot_id >= 0 and slot.id != slot_id:
                continue
            if slot.back_seen:
                confident = slot.confidence >= self.p('min_confidence')
            else:   # pull-in only needs the two sides and an open mouth; depth is a lower bound
                confident = (self.p('allow_partial') and slot.depth >= self.p('min_partial_depth')
                             and slot.confidence >= self.p('partial_min_confidence'))
            if not (0 < slot.width <= self.p('max_width') and confident):
                continue
            if side in ('left', 'right'):   # judge-selected direction, relative to the robot heading
                dx = slot.entrance.position.x - robot.x
                dy = slot.entrance.position.y - robot.y
                lateral = -math.sin(robot_yaw)*dx + math.cos(robot_yaw)*dy      # + = left of the robot
                if (side == 'left' and lateral < 0.3) or (side == 'right' and lateral > -0.3):
                    continue
            try:
                distance = inside_distance(slot.width, slot.depth, *[self.p(k) for k in
                    ('robot_front', 'robot_rear', 'robot_half_width', 'clearance', 'xy_tolerance', 'yaw_tolerance')])
            except ValueError:
                continue

             # stop short of the back line; never less than the robot's rear + a little, so it is fully inside the mouth
            distance = max(distance - self.p('stop_margin'), self.p('robot_rear') + 0.3)
            pose = slot.entrance
            q = pose.orientation
            if not all(math.isfinite(v) for v in (pose.position.x, pose.position.y, q.x, q.y, q.z, q.w)):
                continue
            if abs(q.x) > 1e-3 or abs(q.y) > 1e-3 or abs(q.z*q.z + q.w*q.w - 1) > 0.01:
                continue
            candidates.append((math.hypot(pose.position.x-robot.x, pose.position.y-robot.y), slot, distance))
        
                # Same bay reported twice (cut at a cross-line): keep the deepest version
        def same_bay(a, b):
            q = a.entrance.orientation
            yaw = math.atan2(2*q.w*q.z, 1-2*q.z*q.z)
            dx = b.entrance.position.x - a.entrance.position.x
            dy = b.entrance.position.y - a.entrance.position.y
            lateral = -math.sin(yaw)*dx + math.cos(yaw)*dy
            return abs(lateral) < 0.5*min(a.width, b.width)

        candidates = [c for c in candidates
                      if not any(o[1].id != c[1].id and same_bay(c[1], o[1])
                                 and o[1].depth > c[1].depth + 0.5 for o in candidates)]
        
        
        if not candidates:
            raise ValueError(f'no eligible slot (side={side}, width<={self.p("max_width"):g} m, '
                             f'full conf>={self.p("min_confidence"):g} or partial depth>={self.p("min_partial_depth"):g} '
                             f'conf>={self.p("partial_min_confidence"):g}); '
                             f'{len(msg.slots)} tracked slots: ' + ', '.join(
                                 f'id={s.id} width={s.width:.2f} depth={s.depth:.2f} '
                                 f'confidence={s.confidence:.2f} back_seen={s.back_seen}'
                                 for s in msg.slots))
        rejected = []
        for _, slot, distance in sorted(candidates, key=lambda candidate: candidate[0]):
            entrance = PoseStamped(header=copy.deepcopy(msg.header), pose=copy.deepcopy(slot.entrance))
            inside = copy.deepcopy(entrance)
            q = entrance.pose.orientation
            yaw = math.atan2(2*q.w*q.z, 1-2*q.z*q.z)
            inside.pose.position.x += distance * math.cos(yaw)
            inside.pose.position.y += distance * math.sin(yaw)
            if require_path:
                try:
                    preview = self.make_path(slot, inside, publish=False)
                except (ValueError, RuntimeError) as error:
                    rejected.append(f'slot {slot.id}: {error}')
                    continue
                self.preview_pub.publish(preview)
            return (entrance, inside, copy.deepcopy(slot)) if with_slot else (entrance, inside)
        raise ValueError('no reachable eligible slot; ' + '; '.join(rejected))

    def publish_ready(self):
        self.safe.publish(Bool(data=not self.busy and self.is_stopped()))
        if self.busy:
            self.ready.publish(Bool(data=False))
            return
        try:
            ok, why = self.odometry_status()
            if not ok:
                raise RuntimeError('no fresh odometry on ' + self.p('odom_topic') + ': ' + why)
            entrance, inside, slot = self.select(with_slot=True, require_path=True)
            available = not self.busy
            self.status_pub.publish(String(data=f'READY slot={slot.id}'))
        except Exception as error:
            available = False
            self.preview_pub.publish(Path(header=Header(frame_id='odom')))
            self.status_pub.publish(String(data='NOT_READY: ' + str(error)))
            self.get_logger().info('Parking not ready: ' + str(error), throttle_duration_sec=5.)
        self.ready.publish(Bool(data=available))

    def accept(self, request):
        with self.lock:
            if self.busy:
                return GoalResponse.REJECT
            self.busy = True
        return GoalResponse.ACCEPT

    def wait(self, predicate, timeout, goal=None):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            if goal is not None and goal.is_cancel_requested:
                raise RuntimeError('pull-in canceled')
            if predicate():
                return
            time.sleep(0.02)
        odom = self.odom
        speed = math.hypot(odom.twist.twist.linear.x, odom.twist.twist.linear.y) if odom else float('nan')
        raise RuntimeError(f'timeout in {self.phase}: lane_idle={self.idle}, '
                           f'idle_age={time.monotonic()-self.idle_time:.2f}s, '
                           f'odom_age={time.monotonic()-self.odom_time:.2f}s, speed={speed:.3f}m/s')

    def feedback(self, goal, phase, distance=0.0):
        if phase != self.phase:
            self.get_logger().info('Parking phase: ' + phase)
        self.phase = phase
        self.status_pub.publish(String(data=phase))
        goal.publish_feedback(PullIn.Feedback(status='RUNNING', phase=phase, distance_remaining=float(distance)))

    def odometry_status(self):
        """(ok, reason): says exactly WHICH freshness test failed."""
        topic = self.p('odom_topic')
        if self.odom is None:
            return False, f'no message ever received on {topic} (topic missing, wrong type or QoS?)'
        wall = time.monotonic()-self.odom_time
        if wall > .5:
            return False, f'last message {wall:.2f}s ago (> 0.5s): publisher stopped or executor starved'
        # Freshness = RECEIVE time only. The Gazebo drive plugin stamps /odom with wall-clock time while TF and
        # /clock use sim time, so comparing the header stamp with this node's clock can never pass in simulation.
        now = self.get_clock().now().nanoseconds/1e9
        stamp = Time.from_msg(self.odom.header.stamp).nanoseconds/1e9
        if not -.1 <= now-stamp <= .5 and not self.odom_clock_warned:
            self.odom_clock_warned = True
            self.get_logger().warn(f'{topic} header stamps ({stamp:.1f}s) are not on this node\'s clock ({now:.1f}s); '
                                   'using message receive time for odometry freshness')
        return True, ''

    def odometry_fresh(self):
        return self.odometry_status()[0]

    def is_stopped(self):
        if not PullInServer.odometry_fresh(self):
            return False
        v = self.odom.twist.twist
        return (all(math.isfinite(n) for n in (v.linear.x, v.linear.y, v.angular.z)) and
                math.hypot(v.linear.x, v.linear.y) <= self.p('stopped_speed') and
                abs(v.angular.z) <= self.p('stopped_yaw_rate'))

    def wait_stopped(self, goal, monitor=False):
        still_since = None
        def stopped():
            nonlocal still_since
            if monitor:
                self.monitor()
            if not self.is_stopped():
                still_since = None
                return False
            still_since = still_since or time.monotonic()
            return time.monotonic()-still_since >= self.p('stopped_duration')
        self.wait(stopped, self.p('stop_timeout'), goal)

    def execute(self, goal):
        result = PullIn.Result(code=PullIn.Result.FAILED)
        handle = None
        pending = None
        cleanup_confirmed = True
        try:
            poses = self.select(goal.request.slot_id, with_slot=True, require_path=True)  # freeze target geometry
            self.gate.publish(Bool(data=False))
            requested = time.monotonic()
            self.feedback(goal, 'HANDOFF')
            self.wait(lambda: self.idle and self.idle_time > requested and
                      time.monotonic()-self.idle_time < 1.0, self.p('handoff_timeout'), goal)
            self.feedback(goal, 'WAITING_FOR_STOP')
            self.wait_stopped(goal)
            self.feedback(goal, 'BUILDING_PATH')
            path = self.make_path(poses[2], poses[1])
            # Keep a heartbeat through planning/execution/stop verification. Both
            # relays cancel if this server dies or loses its executor.
            self.lease_live = True
            self.feedback(goal, 'WAITING_FOR_MUX')
            self.wait(self.nav.server_is_ready, self.p('handoff_timeout'), goal)
            # Relays must have received at least one fresh heartbeat before acceptance.
            self.heartbeat.publish(Bool(data=True))
            time.sleep(0.15)
            self.monitor()  # recheck TF/costmap after path construction
            self.feedback(goal, 'SENDING_PATH')
            pending = self.nav.send_goal_async(
                FollowPath.Goal(path=path, controller_id='ParkingFollowPath',
                                goal_checker_id='parking_goal_checker'),
                feedback_callback=lambda msg: self.feedback(
                    goal, 'FOLLOWING_PARKING_PATH', msg.feedback.distance_to_goal))
            self.wait(pending.done, self.p('handoff_timeout'), goal)
            handle = pending.result()
            pending = None
            if handle is None or not handle.accepted:
                raise RuntimeError('parking mux/bridge rejected path; check idle state and controller availability')
            self.feedback(goal, 'FOLLOWING_PARKING_PATH')
            completed = handle.get_result_async()

            def progress():
                self.monitor()
                return completed.done()

            self.wait(progress, self.p('stage_timeout'), goal)
            response = completed.result()
            handle = None
            if response.status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError('parking path execution failed; inspect mux/bridge/controller logs')
            self.feedback(goal, 'STOPPING')
            self.wait_stopped(goal, monitor=True)
            # Verify the actual stopped footprint, not just Nav2's terminal status.
            tf = self.tf.lookup_transform(poses[0].header.frame_id, self.p('robot_frame'), Time())
            age = (self.get_clock().now().nanoseconds - Time.from_msg(tf.header.stamp).nanoseconds) / 1e9
            if age > 1.0 or age < -0.1:
                raise RuntimeError('robot transform is stale at completion')
            actual = tf.transform
            target = poses[1].pose
            q = actual.rotation
            if not all(math.isfinite(n) for n in (actual.translation.x, actual.translation.y,
                                                  q.x, q.y, q.z, q.w)):
                raise RuntimeError('invalid robot transform at completion')
            yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
            tq = target.orientation
            target_yaw = math.atan2(2*tq.w*tq.z, 1-2*tq.z*tq.z)
            error_yaw = abs(math.atan2(math.sin(yaw-target_yaw), math.cos(yaw-target_yaw)))
            if (math.hypot(actual.translation.x-target.position.x,
                           actual.translation.y-target.position.y) > self.p('xy_tolerance') or
                    error_yaw > self.p('yaw_tolerance')):
                raise RuntimeError('stopped pose outside parking clearance tolerances')
            self.status_pub.publish(String(data='PARKED'))
            result.code, result.message = PullIn.Result.SUCCESS, 'Parked; BT holds until /parking/reset'
            goal.succeed()
        except Exception as error:
            result.message = str(error)
            self.status_pub.publish(String(data='FAILED: ' + result.message))
            # A goal response can arrive after timeout/cancel. Cancel it when it arrives.
            if pending is not None:
                cleanup_confirmed = False
                def cancel_late(future):
                    late = future.result()
                    if late is not None and late.accepted:
                        late.cancel_goal_async()
                pending.add_done_callback(cancel_late)
            if handle is not None and handle.accepted:
                try:
                    canceled = handle.cancel_goal_async()
                    self.wait(canceled.done, self.p('handoff_timeout'))
                    terminal = handle.get_result_async()
                    self.wait(terminal.done, self.p('handoff_timeout'))
                except Exception as cancel_error:
                    cleanup_confirmed = False
                    result.message += '; cancellation unconfirmed: ' + str(cancel_error)
            if goal.is_cancel_requested:
                goal.canceled()
            else:
                goal.abort()
            self.get_logger().error(result.message)
        finally:
            self.lease_live = False
            self.gate.publish(Bool(data=False))
            with self.lock:
                self.busy = not cleanup_confirmed
        return result


def main(args=None):
    rclpy.init(args=args)
    node = PullInServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()