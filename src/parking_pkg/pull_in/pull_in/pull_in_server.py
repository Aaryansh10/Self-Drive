"""One bounded forward path via the mux/bridge; BT owns the parked latch."""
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
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener

from pull_in.pull_in_geometry import inside_distance
from pull_in.parking_path import generate_path, pose_valid, local


class PullInServer(Node):
    def __init__(self):
        super().__init__('pull_in_server')
        defaults = dict(max_width=4.0, min_confidence=0.6, slot_timeout=2.0,
                        robot_front=0.50, robot_rear=0.50, robot_half_width=0.48,
                        clearance=0.15, xy_tolerance=0.08, yaw_tolerance=0.08,
                        stage_timeout=90.0, handoff_timeout=10.0, stop_timeout=5.0,
                        stopped_speed=0.03, stopped_yaw_rate=0.03, stopped_duration=0.5,
                        robot_frame='link_base', odom_topic='/odometry/local',
                        follow_action='/parking/follow_path', costmap_topic='/local_costmap/costmap',
                        minimum_turning_radius=1.5, approach_corridor_width=3.0,
                        path_spacing=0.03, max_tracking_error=0.20, costmap_timeout=1.0)
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.group = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.busy = False
        self.lease_live = False
        self.costmap = None
        self.costmap_time = 0.0
        self.slots = None
        self.slot_time = 0.0
        self.idle = False
        self.idle_time = 0.0
        self.odom = None
        self.odom_time = 0.0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.gate = self.create_publisher(Bool, '/lane_follow/enable', qos)
        self.safe = self.create_publisher(Bool, '/parking/safe_to_reset', 1)
        self.ready = self.create_publisher(Bool, '/parking/available', 1)
        self.create_subscription(ParkingSlotArray, '/parking/tracked_slots', self.on_slots, 5)
        self.create_subscription(Bool, '/lane_follow/idle', self.on_idle, 1)
        self.create_subscription(Odometry, self.p('odom_topic'), self.on_odom, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, self.p('costmap_topic'), self.on_costmap,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.path_pub = self.create_publisher(Path, '/parking/path', qos)
        self.heartbeat = self.create_publisher(Bool, '/parking/heartbeat', 1)
        self.create_timer(0.1, lambda: self.heartbeat.publish(Bool(data=self.lease_live)))
        self.nav = ActionClient(self, FollowPath, self.p('follow_action'), callback_group=self.group)
        self.server = ActionServer(self, PullIn, '/parking/pull_in', self.execute,
                                   goal_callback=self.accept, cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=self.group)
        self.create_timer(0.2, self.publish_ready)

    def p(self, key):
        return self.get_parameter(key).value

    def on_slots(self, msg):
        self.slots, self.slot_time = msg, time.monotonic()

    def on_idle(self, msg):
        self.idle, self.idle_time = msg.data, time.monotonic()

    def on_odom(self, msg):
        self.odom, self.odom_time = msg, time.monotonic()

    def on_costmap(self, msg):
        self.costmap, self.costmap_time = msg, time.monotonic()

    @staticmethod
    def planar(pose):
        q = pose.orientation
        values = (pose.position.x, pose.position.y, q.x, q.y, q.z, q.w)
        if (not all(math.isfinite(v) for v in values) or abs(q.x) > 1e-3 or
                abs(q.y) > 1e-3 or abs(q.z*q.z+q.w*q.w-1.) > .01):
            raise ValueError('invalid planar pose')
        return pose.position.x, pose.position.y, math.atan2(2*q.w*q.z, 1-2*q.z*q.z)

    def robot_pose(self):
        tf = self.tf.lookup_transform('odom', self.p('robot_frame'), Time())
        age = (self.get_clock().now().nanoseconds-Time.from_msg(tf.header.stamp).nanoseconds)/1e9
        if not -.1 <= age <= .5:
            raise RuntimeError('stale robot TF during parking')
        pose = PoseStamped().pose
        pose.position.x = tf.transform.translation.x
        pose.position.y = tf.transform.translation.y
        pose.orientation = tf.transform.rotation
        return self.planar(pose)

    def grid(self):
        msg = self.costmap
        if msg is None or time.monotonic()-self.costmap_time > self.p('costmap_timeout'):
            raise RuntimeError('no fresh local costmap; enable always_send_full_costmap')
        age = (self.get_clock().now().nanoseconds-Time.from_msg(msg.header.stamp).nanoseconds)/1e9
        if msg.header.frame_id != 'odom' or not -.1 <= age <= self.p('costmap_timeout'):
            raise RuntimeError('costmap must be fresh and in odom')
        return (msg.info.resolution, msg.info.width, msg.info.height,
                self.planar(msg.info.origin), msg.data)

    def make_path(self, slot, inside, publish=True):
        start = self.robot_pose()
        target = (self.planar(slot.entrance), slot.width, slot.depth)
        dimensions = tuple(self.p(k) for k in ('robot_front', 'robot_rear', 'robot_half_width'))
        other_slots = []
        for other in copy.deepcopy(self.slots.slots):
            if other.id != slot.id and other.width > 0 and other.depth > 0:
                other_slots.append((self.planar(other.entrance), other.width, other.depth))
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

    def select(self, slot_id=-1, with_slot=False):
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
        candidates = []
        for slot in msg.slots:
            if (slot_id >= 0 and slot.id != slot_id) or not slot.back_seen:
                continue
            if not (0 < slot.width <= self.p('max_width') and slot.confidence >= self.p('min_confidence')):
                continue
            try:
                distance = inside_distance(slot.width, slot.depth, *[self.p(k) for k in
                    ('robot_front', 'robot_rear', 'robot_half_width', 'clearance', 'xy_tolerance', 'yaw_tolerance')])
            except ValueError:
                continue
            pose = slot.entrance
            q = pose.orientation
            if not all(math.isfinite(v) for v in (pose.position.x, pose.position.y, q.x, q.y, q.z, q.w)):
                continue
            if abs(q.x) > 1e-3 or abs(q.y) > 1e-3 or abs(q.z*q.z + q.w*q.w - 1) > 0.01:
                continue
            candidates.append((math.hypot(pose.position.x-robot.x, pose.position.y-robot.y), slot, distance))
        if not candidates:
            raise ValueError('no complete slot <= 4 m with sufficient clearance')
        _, slot, distance = min(candidates, key=lambda x: x[0])
        entrance = PoseStamped(header=copy.deepcopy(msg.header), pose=copy.deepcopy(slot.entrance))
        inside = copy.deepcopy(entrance)
        q = entrance.pose.orientation
        yaw = math.atan2(2*q.w*q.z, 1-2*q.z*q.z)
        inside.pose.position.x += distance * math.cos(yaw)
        inside.pose.position.y += distance * math.sin(yaw)
        return (entrance, inside, copy.deepcopy(slot)) if with_slot else (entrance, inside)

    def publish_ready(self):
        self.safe.publish(Bool(data=not self.busy and self.is_stopped()))
        if self.busy:
            self.ready.publish(Bool(data=False))
            return
        try:
            entrance, inside, slot = self.select(with_slot=True)
            # Do not trigger the BT while too far away, past the entrance, or
            # unable to make this turn. Recompute after stopping for execution.
            self.make_path(slot, inside, publish=False)
            available = not self.busy
        except Exception as error:
            available = False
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
        raise RuntimeError('timed out waiting for navigation or stopped motion')

    def feedback(self, goal, phase, distance=0.0):
        goal.publish_feedback(PullIn.Feedback(status='RUNNING', phase=phase, distance_remaining=float(distance)))

    def is_stopped(self):
        if self.odom is None or time.monotonic()-self.odom_time > .5:
            return False
        age = (self.get_clock().now().nanoseconds-Time.from_msg(self.odom.header.stamp).nanoseconds)/1e9
        if not -.1 <= age <= .5:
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
            poses = self.select(goal.request.slot_id, with_slot=True)  # freeze target geometry
            self.gate.publish(Bool(data=False))
            requested = time.monotonic()
            self.feedback(goal, 'HANDOFF')
            self.wait(lambda: self.idle and self.idle_time > requested and
                      time.monotonic()-self.idle_time < 1.0, self.p('handoff_timeout'), goal)
            self.wait_stopped(goal)
            path = self.make_path(poses[2], poses[1])
            # Keep a heartbeat through planning/execution/stop verification. Both
            # relays cancel if this server dies or loses its executor.
            self.lease_live = True
            self.wait(self.nav.server_is_ready, self.p('handoff_timeout'), goal)
            # Relays must have received at least one fresh heartbeat before acceptance.
            self.heartbeat.publish(Bool(data=True))
            time.sleep(0.15)
            self.monitor()  # recheck TF/costmap after path construction
            self.feedback(goal, 'FOLLOWING_PARKING_PATH')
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
            result.code, result.message = PullIn.Result.SUCCESS, 'Parked; BT holds until /parking/reset'
            goal.succeed()
        except Exception as error:
            result.message = str(error)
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
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
