"""Two-pose pull-in action. BT owns triggering and the persistent parked latch."""
import copy
import math
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose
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


class PullInServer(Node):
    def __init__(self):
        super().__init__('pull_in_server')
        defaults = dict(max_width=4.0, min_confidence=0.6, slot_timeout=2.0,
                        robot_front=0.50, robot_rear=0.50, robot_half_width=0.48,
                        clearance=0.15, xy_tolerance=0.2, yaw_tolerance=0.1,
                        stage_timeout=90.0, handoff_timeout=10.0, stop_timeout=5.0,
                        stopped_speed=0.03, stopped_yaw_rate=0.03, stopped_duration=0.5,
                        robot_frame='link_base', odom_topic='/odometry/local',
                        navigate_action='navigate_to_pose', behavior_tree='')
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.group = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.busy = False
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
        self.nav = ActionClient(self, NavigateToPose, self.p('navigate_action'), callback_group=self.group)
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

    def select(self, slot_id=-1):
        msg = self.slots
        if msg is None or time.monotonic() - self.slot_time > self.p('slot_timeout'):
            raise ValueError('no fresh slots')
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
        # Offset positions inward first; vehicle headings face the open end.
        outward_yaw = yaw + math.pi
        for target in (entrance, inside):
            target.pose.orientation.x = 0.0
            target.pose.orientation.y = 0.0
            target.pose.orientation.z = math.sin(outward_yaw / 2)
            target.pose.orientation.w = math.cos(outward_yaw / 2)
        return entrance, inside

    def publish_ready(self):
        self.safe.publish(Bool(data=not self.busy))
        try:
            self.select()
            available = not self.busy
        except Exception:
            available = False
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

    def execute(self, goal):
        result = PullIn.Result(code=PullIn.Result.FAILED)
        handle = None
        pending = None
        cleanup_confirmed = True
        try:
            poses = self.select(goal.request.slot_id)  # freeze geometry for this maneuver
            self.gate.publish(Bool(data=False))
            requested = time.monotonic()
            self.feedback(goal, 'HANDOFF')
            self.wait(lambda: self.idle and self.idle_time > requested and
                      time.monotonic()-self.idle_time < 1.0, self.p('handoff_timeout'), goal)
            self.wait(self.nav.server_is_ready, self.p('handoff_timeout'), goal)
            for phase, pose in zip(('APPROACHING_ENTRANCE', 'ENTERING'), poses):
                pose.header.stamp = self.get_clock().now().to_msg()
                self.feedback(goal, phase)
                pending = self.nav.send_goal_async(
                    NavigateToPose.Goal(pose=pose, behavior_tree=self.p('behavior_tree')),
                    feedback_callback=lambda msg, phase=phase: self.feedback(goal, phase, msg.feedback.distance_remaining))
                self.wait(pending.done, self.p('handoff_timeout'), goal)
                handle = pending.result()
                pending = None
                if handle is None or not handle.accepted:
                    raise RuntimeError('Nav2 rejected ' + phase)
                completed = handle.get_result_async()
                self.wait(completed.done, self.p('stage_timeout'), goal)
                response = completed.result()
                handle = None
                if response.status != GoalStatus.STATUS_SUCCEEDED:
                    raise RuntimeError('Nav2 failed ' + phase)
            self.feedback(goal, 'STOPPING')
            still_since = None

            def stopped():
                nonlocal still_since
                if self.odom is None or time.monotonic()-self.odom_time > 0.5:
                    still_since = None
                    return False
                v = self.odom.twist.twist
                if not all(math.isfinite(n) for n in (v.linear.x, v.linear.y, v.angular.z)):
                    still_since = None
                    return False
                if math.hypot(v.linear.x, v.linear.y) > self.p('stopped_speed') or abs(v.angular.z) > self.p('stopped_yaw_rate'):
                    still_since = None
                    return False
                still_since = still_since or time.monotonic()
                return time.monotonic()-still_since >= self.p('stopped_duration')

            self.wait(stopped, self.p('stop_timeout'), goal)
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
