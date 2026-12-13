"""Pull-out server (FIV.1): robot starts stopped inside the slot, facing the road.
Same PullIn action type as pull-in, served on /parking/pull_out, so the existing BT nodes work unchanged.
Path: straight out, one 90 degree arc (left/right = target_side), straight in the lane, stop short of Barrel 2.
No slot detector needed: walls/lines come from /lane_map/white, obstacles from the local costmap."""
import copy
import math
import time
import types

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from nav2_msgs.action import FollowPath
from parking_interfaces.action import PullIn
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import Bool, String

from pull_in.pull_in_server import PullInServer
from pull_in.pull_out_path import plan_pull_out


class PullOutServer(PullInServer):
    def __init__(self):
        super().__init__('pull_out_server', '/parking/pull_out')
        extra = dict(lane_map_topic='/lane_map/white', lane_threshold=65, pull_out_max_straight=8.0,
                     pull_out_exit_max=4.0, pull_out_exit_margin=0.25,
                     final_xy_tolerance=0.5, final_yaw_tolerance=0.3)
        for key, value in extra.items():
            self.declare_parameter(key, value)
        if not self.has_parameter('require_lane_idle'):
            self.declare_parameter('require_lane_idle', False)   # no lane follower in the function test
        self.lane_map = None
        self.create_subscription(OccupancyGrid, self.p('lane_map_topic'), self.on_lane,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.VOLATILE),
                                 callback_group=self.sensor_group)

    def on_lane(self, msg):
        self.lane_map = msg

    def lane_grid(self):
        msg = self.lane_map
        if msg is None:
            raise RuntimeError('no map received on ' + self.p('lane_map_topic'))
        if msg.header.frame_id != 'odom':
            raise RuntimeError('line map must be in odom')
        return (msg.info.resolution, msg.info.width, msg.info.height,
                self.planar(msg.info.origin, source='line map origin'), msg.data)

    def plan(self):
        start = self.robot_pose()
        side = str(self.p('target_side')).lower()
        signs = (1, -1) if side == 'any' else ((1,) if side == 'left' else (-1,))
        samples, info = plan_pull_out(
            start, tuple(self.p(k) for k in ('robot_front', 'robot_rear', 'robot_half_width')),
            self.p('clearance'), self.p('minimum_turning_radius'), signs, self.grid(), self.lane_grid(),
            max_straight=self.p('pull_out_max_straight'), exit_max=self.p('pull_out_exit_max'),
            exit_margin=self.p('pull_out_exit_margin'), lane_threshold=self.p('lane_threshold'),
            spacing=self.p('path_spacing'))
        self.plan_info = info
        return samples

    def to_path(self, samples):
        path = Path()
        path.header.frame_id = 'odom'
        path.header.stamp = self.get_clock().now().to_msg()
        for x, y, yaw in samples:
            pose = PoseStamped(header=copy.deepcopy(path.header))
            pose.pose.position.x, pose.pose.position.y = x, y
            pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
            path.poses.append(pose)
        return path

    def select(self, slot_id=-1, with_slot=False, require_path=False):
        """Used by the parent's readiness check: 'ready' = a clear pull-out path exists right now."""
        try:
            path = self.to_path(self.plan())
        except ValueError as error:
            raise ValueError(str(error)) from error
        self.preview_pub.publish(path)
        end = PoseStamped(header=copy.deepcopy(path.header), pose=copy.deepcopy(path.poses[-1].pose))
        return (end, end, types.SimpleNamespace(id=0)) if with_slot else (end, end)

    def monitor(self):
        samples = self.maneuver[0]
        actual = self.robot_pose()
        if min(math.hypot(actual[0]-p[0], actual[1]-p[1]) for p in samples) > self.p('max_tracking_error'):
            raise RuntimeError('pull-out path tracking error; canceling')

    def execute(self, goal):
        result = PullIn.Result(code=PullIn.Result.FAILED)
        handle = None
        pending = None
        cleanup_confirmed = True
        try:
            self.plan()                                   # fail fast if no clear exit exists
            self.gate.publish(Bool(data=False))
            requested = time.monotonic()
            self.feedback(goal, 'HANDOFF')
            if self.p('require_lane_idle'):
                self.wait(lambda: self.idle and self.idle_time > requested and
                          time.monotonic()-self.idle_time < 1.0, self.p('handoff_timeout'), goal)
            self.feedback(goal, 'WAITING_FOR_STOP')
            self.wait_stopped(goal)
            self.feedback(goal, 'BUILDING_PATH')
            samples = self.plan()                         # plan again from the settled pose
            self.get_logger().info('pull-out plan: ' + ', '.join(
                f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}' for k, v in self.plan_info.items()))
            path = self.to_path(samples)
            self.maneuver = (samples,)
            self.path_pub.publish(path)
            self.lease_live = True
            self.feedback(goal, 'WAITING_FOR_MUX')
            self.wait(self.nav.server_is_ready, self.p('handoff_timeout'), goal)
            self.heartbeat.publish(Bool(data=True))
            time.sleep(0.15)
            self.monitor()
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
                raise RuntimeError('pull-out path execution failed; inspect mux/bridge/controller logs')
            self.feedback(goal, 'STOPPING')
            self.wait_stopped(goal, monitor=True)
            ax, ay, ayaw = self.robot_pose()
            gx, gy, gyaw = samples[-1]
            err_yaw = abs(math.atan2(math.sin(ayaw-gyaw), math.cos(ayaw-gyaw)))
            if (math.hypot(ax-gx, ay-gy) > self.p('final_xy_tolerance') or err_yaw > self.p('final_yaw_tolerance')):
                raise RuntimeError('stopped pose too far from the pull-out end point')
            self.status_pub.publish(String(data='PULLED_OUT'))
            result.code, result.message = PullIn.Result.SUCCESS, 'Pulled out; BT holds until /parking/reset'
            goal.succeed()
        except Exception as error:
            result.message = str(error)
            self.status_pub.publish(String(data='FAILED: ' + result.message))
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
    node = PullOutServer()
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
