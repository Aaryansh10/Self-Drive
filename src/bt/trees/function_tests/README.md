# IGVC maneuver entry trees

Use `ros2 launch bt function_test.launch.py test:=NAME` with one of:

| Name | Self-Drive rule | Route | Stop-sign stop |
|---|---|---|---|
| `turn_left` | Q.3, p. 25 | Left | No |
| `turn_right` | Q.4, p. 26 | Right | No |
| `intersection_lane_keeping` | FIII.1, p. 31 | Straight | Yes |
| `intersection_left_turn` | FIII.2, p. 32 | Left | Yes |
| `intersection_right_turn` | FIII.3, p. 33 | Right | Yes |

Rules refer to the supplied IGVC 2027 version 7 July 26 rulebook. Each entry
shares `subtrees/maneuver_test.xml`: approach, optional sign stop, one maneuver,
exit-lane following, finish-barrel stop and persistent hold. The maximum reported
bumper gaps are 0.30 m at the white line and 0.9144 m at Barrel 2. The finish
server holds zero after success until restarted. Failures stop the test; they
never retry the maneuver or fall through to driving.

Build the relevant packages, then source the workspace. Start the simulator and
robot first, followed by perception, lane and navigation, in separate terminals.
The test launch alone starts only the BT, stop and intersection servers; it
cannot move the vehicle without the remaining stack. First start perception:

```bash
ros2 launch bt function_test_perception.launch.py
```

This runs vision, lidar processing, depth fusion, lane filtering and obstacle
tracking. Set the model path and camera parameters in `vision_cpp/config/vision.yaml`
(or pass `vision_config:=/absolute/path/to/vision.yaml`). Check that the vision
process stays running and publishes `/pc_whitelane`, `/pc_yellowlane` and
`/pc_stopline`. Then apply the speed profile when starting navigation:

```bash
ros2 launch mapping_cpp mapping.launch.py \
  nav_profile:="$(ros2 pkg prefix --share bt)/config/function_tests/maneuver.yaml"
ros2 launch lane_change lane_system.launch.py
ros2 run mapping_cpp path_bridge --ros-args -p use_sim_time:=true
```

In a separate terminal, at the judge's start signal:

```bash
ros2 launch bt function_test.launch.py test:=intersection_left_turn
ros2 topic echo /function_test/result --qos-durability transient_local
```

The test launch owns the BT, stop and intersection servers. Do not combine it
with `bt.launch.py` or `steve_description/stack.launch.py`. The latter still
bypasses the stop command chain. Use the modular launch, with the stop server
as the sole `/cmd_vel` publisher and navigation entering `/cmd_vel_drive`.

Configure `use_sim_time`, `road_width`, `sensor_to_front_offset` and `timeout_ms`
for the fixture. Defaults are `true`, 7.4 m, 0.5 m and 120000 ms. The 0.5 m
offset matches the simulated navigation footprint's front edge relative to
`link_base`; measure it for another vehicle. Road width and distance estimates
must also be calibrated. The entry fixes the turn, regardless of the full-course
route queue.

`completed` reports action completion, not competition acceptance. `failed`
reports entry into the failure branch, before braking necessarily finishes.
Observe physical speed, lane boundaries, turn/exit lane, standstill and bumper
gaps independently. The navigation target and smoother limit use the original
1 m/s settings. This is below the speeds listed in the rulebook; controller
regulation can reduce actual speed further.

FIII uses the known stop-sign test fixture and always stops at a confirmed
transverse line before turning, even if the sign is not detected. This test
does not verify real-versus-fake sign recognition. The current vision pipeline
does not populate the authenticity fields needed for general sign handling.
These isolated trees do not add pedestrian preemption during the maneuver.
For intersection lane keeping, the stop server steers toward the forward
normal of the detected stop line during the approach. It refuses to start the
crossing if the stopped heading differs by more than 0.15 radians or no line
heading was available. The turn tests retain their previous approach-heading
hold. The configured stop-sign dwell is 1.5 seconds.
The stop-line profile targets a 0.40 m estimated bumper gap to compensate for
observed braking lag; the reported final gap must still be at most 0.30 m.
Navigation commands ramp up after the dwell to reduce the departure jerk.
During the stop-line approach, the path bridge extends the end of a valid lane
path by up to 1 m along its observed tangent to avoid stopping at a short path
endpoint. Nav2 continues collision checking; this assumes a straight approach.
The stop server holds the vehicle during intersection planning; it releases
only after Nav2 accepts the maneuver path and its dwell and clearance conditions
are satisfied. The test profile starts the path from the robot's stopped pose
and heading instead of first steering toward an inferred lane center. The maneuver
is rejected if more than 20% of the path is near
occupied lane-map cells. This map contains painted lines, so an unsafe-path
rejection requires inspecting the map and planned geometry; it is not a proof
of a physical collision. An obstacle detected during the maneuver causes the
test to stop rather than continue into it. The finish stage also monitors
filtered `/obstacle_cloud`: three nearby returns in the forward corridor,
confirmed over two clouds, can trigger a stop before a barrel is tracked.
Detection remains dependent on LiDAR coverage, TF, timing, and calibration;
it cannot guarantee detection of every obstacle.

The finish-stop profile targets 0.825 m from the tracked barrel (before
tracking/braking error), within the rulebook's 0.9144 m limit. Measure the
actual bumper clearance; tracked position and odometry estimates can be biased.

The repository's remaining perception/frame/path integration limitations still
apply. Restart fixture-owned state, including the stop server, for another run.

Validation: `test_function_tests` loads all five XML files with action stubs;
`src/bt/test/test_function_tests_ros.py` exercises the real executor and stop
server with synthetic inputs and a mock intersection server on an isolated ROS
domain. The existing `test_decision` suite has three pre-existing failures.
For the full local setup and observer checklist, see
[IGVC_MANEUVER_FUNCTION_TESTS.md](../../../../docs/IGVC_MANEUVER_FUNCTION_TESTS.md).
