# Stop function tests on the main navigation stack

The navigation baseline is `origin/main` commit `7e8e4d5`, which contains
`intersection_ft` commit `6722c11`. Every existing file in that main baseline is
unchanged except `stop_action/src/stop_action.cpp`: four small additions support
`finish_pedestrian`, using the pedestrian braking profile and the existing terminal
hold used by `finish_barrel`. `Stop.action` uses main's original goal format again;
rebuild all clients/servers after switching branches. The former `terminal_stop`
field and tracked-stop-sign authorization path have been removed.

The extra stop-only runner lives in this package so it does not modify main's
`bt_executor`, tree registration, launch files, decision rules or function-test
nodes. It compiles against `../bt/include` in this monorepo and uses the main
`LaneFollowing`, `HoldFunctionTest` and retry implementations directly. The XMLs
remain under `src/bt/trees/function_tests`; main's existing install rule installs
those additional files without any CMake change to the bt package.

## Build and run

Build the changed baseline components and the separate runner:

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select stop_interfaces stop_action bt mapping_cpp intersection_cpp lidar_cam_fusion vision_cpp stop_function_tests --executor sequential
source install/setup.bash
```

Normal course behavior uses main's launch unchanged:

```bash
ros2 launch bt bt.launch.py
```

Use main's intersection test directly, including its stop-line alignment and
Nav2 path-readiness handoff:

```bash
ros2 launch bt function_test.launch.py test:=intersection_lane_keeping
```

Run the additional stop tests through the separate package:

```bash
ros2 launch stop_function_tests function_test.launch.py test:=fv_2_dynamic_pedestrian
```

Its FIII aliases (`fiii_1_lane_keeping`, `fiii_2_left_turn`, `fiii_3_right_turn`)
delegate to main's launch, rather than implementing a second stop/turn path.
The default front-bumper offset is main's simulated 0.5 m; override
`sensor_to_front_offset` for the actual vehicle. Do not start two BT executors or
two stop servers together. Perception, mapping/Nav2, path_bridge and the lane system
remain separate, as on main. Lane-change cases require the lane-change server.

| Test name | Behavior |
|---|---|
| `fii_1_stop_sign_detection` | Stationary hold while the existing perception GUI classifies signs |
| `fv_1_static_pedestrian` | Stop at 5–7 ft and hold with the mannequin still present |
| `fv_2_dynamic_pedestrian` | Stop, wait for continuous fresh lane clearance, resume, finish at barrel |
| `fv_3_pedestrian_lane_change` | Bypass the designated stationary mannequin, finish at a different barrel |
| `fv_4_obstacle_lane_change` | Bypass first barrel, finish at a different barrel |
| `fvi_1_curved_lane_keeping` | Follow selected lane to terminal barrel |
| `fvi_2_curved_lane_change` | Bypass first barrel on selected curve, finish at a different barrel |
| `fvii_1_pothole` | Bypass pothole, finish at barrel |

The three `fiv_*_stop_tail.xml` files are integration tails, not standalone parking
implementations. Invoke them with the stop-only executor's node registry after the
parking maneuver succeeds. Parking implementations remain on their own branch.

Stop-only tests keep lane following enabled through approach, as main's maneuver
test does; the stop server owns braking. They use fresh confirmed tracked targets,
ignore completed bypass targets by ID and fixed position, and use a bounded test
timeout. Any action failure enters main's held `finish_barrel` zero-distance stop
and publishes `failed`. Unexpected pedestrians during a bypass also enter that
failure stop, except the explicitly stationary FV.3 fixture. Terminal success
publishes `completed` and keeps the lane gate off. Restart the launch for a new run.

These tests do not enable the straight-stop heading override or wait for an
intersection path. Those options belong to main's intersection fixture. The dynamic
pedestrian test uses the in-lane endpoint barrel from the rulebook setup; its script
inconsistently refers to the adjacent occluding barrel by number.

This is not an automatic course score: GUI classification, cruise speed, lane-change
completion windows and physical stopping accuracy still require course validation.
Navigation speeds remain exactly main's defaults. The stop test profile specifies
pedestrian gaps of 1.524–2.1336 m and barrel targeting of 0.75–0.90 m; actual reported
terminal barrel clearance must be positive and at most 0.9144 m.

## Checks

```bash
ctest --test-dir build/bt -R '^(stop_line_geometry|test_decision|test_intersection|test_function_tests)$' --output-on-failure
ROS_DOMAIN_ID=91 python3 src/bt/test/test_path_bridge_ready_ros.py
ROS_DOMAIN_ID=92 python3 src/bt/test/test_function_tests_ros.py
python3 src/stop_action_ws/stop_action/test/check_stop_server.py
ROS_DOMAIN_ID=93 python3 src/stop_function_tests/test/check_stop_trees_ros.py
```

Use isolated ROS domains with no robot connected. The ROS tests use synthetic
perception/odometry and mock action servers, and do not establish physical driving
performance. The main-owned tests remain unchanged.

## Main compatibility and local verification

Run `python3 src/stop_function_tests/test/check_main_baseline.py` to compare the
working tree with the fetched `origin/main`. Only `stop_action.cpp` is allowed to
differ. A temporary-index three-way merge preview against `7e8e4d5` found conflicts
only in that stop action implementation; the actual branch/index were not changed
by the preview. Future main changes need a fresh audit.

Local verification passed the 12 main maneuver ROS scenarios, the 12 additional
stop-runner scenarios, the main stop-server regression, the path-bridge readiness
test, stop-line geometry, intersection BT, maneuver-tree, and intersection planner
C++ tests. These exercise real ROS nodes with synthetic inputs/mock action servers.

Two limitations remain outside the permitted edits: `vision_cpp` cannot build on
this machine because `nvcc` is absent, and main's `test_decision` fails three existing
assertions (lines 134, 148, 170). The same failures were reproduced by compiling
untouched `origin/main` decision/shared-state headers and its test in `/tmp`.
Those main-owned files were deliberately left unchanged.
