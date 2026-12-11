# Intersection planning and execution: a developer's guide

This guide describes the source in this checkout, reviewed on 11 December 2026. Commands start at the `Self-Drive` workspace root unless stated otherwise. Examples are operating instructions, not a claim that a complete simulated or physical course has been validated.


## Contents

- [1. What this directory does](#1-what-this-directory-does)
- [2. File map and reading order](#2-file-map-and-reading-order)
- [3. Coordinates and inputs](#3-coordinates-and-inputs)
- [4. Planner algorithm, step by step](#4-planner-algorithm-step-by-step)
- [5. Execution lifecycle](#5-execution-lifecycle)
- [6. Parameter reference](#6-parameter-reference)
- [7. Dependencies and build](#7-dependencies-and-build)
- [8. Testing and troubleshooting](#8-testing-and-troubleshooting)

## 1. What this directory does

An intersection breaks the assumptions of ordinary lane following: lane markings may disappear or several roads may be visible at once. This subsystem constructs a deliberate straight, left, or right maneuver through that region and monitors the vehicle until it reaches the end.

`intersection_ws` is a grouping directory containing **two ROS packages**, not a package named `intersection_ws`:

- `intersection_interfaces_cpp` defines the request/result/feedback format.
- `intersection_cpp` builds the `intersection_server` executable and its geometric planner.

A ROS **action** is a cancellable operation with a goal, progress feedback, and a terminal result. The behavior tree is the action **client**; this executable is the **server**. Sending a goal requests a maneuver. It does not bypass perception, localization, or the motion controller.

The server publishes a path, not velocity commands. A path is an ordered list of positions/orientations. The separate `mapping_cpp/path_bridge` submits it to Nav2's FollowPath action. Nav2 computes velocities; the vehicle moves; TF supplies the changing vehicle pose back to this server.

```text
camera lane evidence -> mapping_cpp -> /lane_map/white
                                            |
BT or test client -> /intersection action -> geometric planner
                                            |
                                 /intersection_path (odom)
                                            |
                                       path_bridge
                                            |
                                 Nav2 /follow_path action
                                            |
                                  velocity chain -> vehicle
                                            |
                                 odometry/TF -> progress monitor
```

Read [mapping](../mapping_cpp/DOCUMENTATION.md), [path generation](../path_generation_cpp/DOCUMENTATION.md), and the [BT implementation guide](../../docs/BEHAVIOR_TREE_FUNCTION_TEST_GUIDE.md) for the adjacent layers.

## 2. File map and reading order

| File | Responsibility |
|---|---|
| `intersection_interfaces_cpp/action/Intersection.action` | Wire contract: turn, road width, result, progress |
| `intersection_interfaces_cpp/CMakeLists.txt` | Generates C++/Python action bindings with rosidl |
| `intersection_interfaces_cpp/package.xml` | Declares the interface package and ROS dependencies |
| `intersection_cpp/include/intersection_cpp/intersection_planner.hpp` | Public geometry types, planner settings, diagnostic/result structures |
| `intersection_cpp/src/intersection_planner.cpp` | Grid transforms, line fitting, intersection inference, path construction, clearance diagnostics |
| `intersection_cpp/src/IntersectionServer.cpp` | ROS parameters, action lifecycle, map subscription, TF, execution thread and progress monitor |
| `intersection_cpp/CMakeLists.txt` | Compiles planner/server into one executable; installs executable and headers |
| `intersection_cpp/package.xml` | Package metadata and dependencies |

Read the action, header, planner, then server. Neither package currently supplies its own launch/config directory or a planner regression suite. The BT and simulation launches elsewhere start the server.

## 3. Coordinates and inputs

A **frame** gives coordinates meaning. `link_base` is robot-relative: x forward, y left, z up. `odom` is the locally continuous world frame. **TF** supplies transforms between frames over time. A coordinate of x=3 means something different in the robot frame and the world frame.

| Interface | Type/default | Contract |
|---|---|---|
| Input map | `nav_msgs/msg/OccupancyGrid`, `/lane_map/white` | Resolution, dimensions, origin pose, frame, timestamp, row-major cell data |
| Robot pose | TF from `link_base` to map/global frame | Needed at planning and during execution |
| Action | `intersection_interfaces_cpp/action/Intersection`, relative name `intersection` | One accepted maneuver at a time |
| Output path | `nav_msgs/msg/Path`, relative name `intersection_path` | Reliable/transient-local, depth 1; nonempty activates maneuver, empty releases it |

With no namespace the relative action/path names resolve to `/intersection` and `/intersection_path`. Remapping or namespacing changes that; keep the bridge and BT consistent.

An occupancy grid is a flat array indexed as `j * width + i`. Its origin position/orientation and cell resolution locate cell centers in the map frame. Here occupied cells are primarily painted white lane markings, **not a complete obstacle map**. The planner uses occupied cells at or above `planner.occupied_threshold`; default 100 matches the mapper's occupied output. Unknown space does not constitute a verified obstacle-free corridor.

The map subscription uses ordinary reliable depth-1 QoS, not transient-local durability. A late-starting server may need the mapper to publish another update before it has a map. Its output path is transient-local so a compatible late bridge can receive the current maneuver.

### Action fields

| Part | Field | Meaning |
|---|---|---|
| Goal | `turn_direction: uint8` | 0 straight, 1 left, 2 right; use generated constants in code |
| Goal | `road_width: float32` | Total modeled road width in meters, not one lane's width |
| Result | `success: bool` | Application-level completion |
| Result | `message: string` | Completion/failure explanation |
| Feedback | `progress: float32` | Fraction of cumulative path length reached by monotonic closest-point tracking |
| Feedback | `current_state: string` | Human-readable stage, not a stable enum |

The client must inspect the ROS terminal state as well as result.success. A path appearing on a topic is not completed execution.

## 4. Planner algorithm, step by step

### 4.1 Validate and collect road evidence

`IntersectionPlanner::plan()` rejects nonpositive road width and malformed/empty grid geometry. It converts occupied cell centers into robot coordinates using the map origin and robot pose. A **region of interest (ROI)** limits which points are relevant: a longitudinal window plus road-width-dependent lateral limits.

Only nearby forward points, up to `fit_x_front`, seed boundary fitting. This reduces the influence of crossing roads farther into the intersection. A lateral split derived from lane-center ratio and road width divides left/right candidates.

### 4.2 Fit road boundaries

**RANSAC** repeatedly proposes a line from a small random sample and counts nearby supporting points called **inliers**. It tolerates clutter better than fitting every point indiscriminately. The implementation prefers lines roughly aligned with the vehicle's forward direction and then refines their direction using **PCA/total least squares**, which estimates the dominant axis of the supporting points.

At least one usable boundary is required. If both are found but their measured separation disagrees with the requested road width beyond tolerance, the left fit is discarded and a warning is included in the plan result. The remaining boundary and requested width estimate the lane center.

The default `lane_center_ratio=0.25` describes a lane center a quarter of the total road width inward from the right boundary. This is a geometric convention, not dynamic lane selection from `/lane_change/selected_lane`: this server does not subscribe to that topic. Check compatibility with the actual entry lane.

### 4.3 Estimate the intersection entrance

The planner projects boundary-supporting points along the fitted road direction and looks for a sufficiently large gap or a visible end. If the end cannot be established, it uses `fallback_distance_to_inters` and reports that fallback in diagnostics.

This is a geometric estimate from lane markings. It is separate from the BT's validated stop-line trigger. The server does not classify traffic signs or independently decide whether stopping is required.

### 4.4 Construct a maneuver

For straight travel, the path continues through the estimated entrance, one road width, and an exit segment. For a turn, it creates an approach segment, a 90-degree circular arc, and an exit segment. A smooth polynomial blends the robot's current lateral offset into the nominal lane center during approach.

Natural turn radius depends on road width and lane-center ratio. The planner compares it with `min_turning_radius`. **If the entrance is too close, it can reduce the radius below that configured minimum and emit a warning.** Thus that setting is not an absolute enforced vehicle-kinematics constraint. A physically infeasible turn needs explicit rejection or a better planner; lowering controller limits cannot repair geometry.

Path points are transformed back to the map frame, and orientations come from local path tangents. The server converts the entire path once to `global_frame`, so it stays fixed as the robot moves.

### 4.5 Clearance diagnostics

For each sampled pose the planner checks whether occupied cell centers lie within `robot_radius`. The fraction of blocked poses is reported. By default this is diagnostic: painted stop/cross lines can count as occupied, so treating this map as an ordinary obstacle map would reject otherwise intended crossings.

`abort_if_blocked=true` makes the server reject plans above `blocked_abort_fraction`. This still is not full collision checking: it uses the supplied map, a circular radius, sampled poses, and current geometry. Nav2's physical-obstacle costmap remains necessary.

## 5. Execution lifecycle

The server rejects an invalid turn, nonpositive road width, missing map, or a second concurrent goal. `busy_` is acquired atomically; execution runs on its own thread so ROS callbacks can continue. A mutex protects the latest map, and a scope guard releases busy state on exit.

At acceptance it copies the current map, looks up the robot pose, plans once, and publishes the maneuver. It does not continuously replan from updated maps.

At each monitor cycle it checks cancellation and timeout, retrieves the latest robot pose, and searches forward through at most 60 subsequent path samples for the closest point. Progress therefore does not move backward. Excessive deviation aborts. Position within `goal_tolerance` of the final point succeeds; there is no separate final-heading or standstill test.

Success, explicit cancel, and ordinary abort paths publish an empty path. The final shutdown path aborts an active goal but does not explicitly publish an empty path in that branch. Test shutdown cleanup and downstream command behavior separately.

TF lookup attempts the requested timestamp and then the latest available transform. There is no bounded skew check here or explicit maximum map age. That can hide timestamp problems. The server also does not consume FollowPath results directly: a controller abort may become an intersection timeout/deviation rather than an immediate propagated failure.

## 6. Parameter reference

Parameters are read at construction. Restart after changes; setting a ROS parameter does not automatically update copied planner settings.

| Server parameter | Default | Effect |
|---|---|---|
| `path_topic` | `intersection_path` | Published maneuver topic |
| `base_frame`, `global_frame` | `link_base`, `odom` | Robot frame and fixed execution frame |
| `costmap_topic` | `/lane_map/white` | Input lane-evidence grid |
| `control_rate` | 20.0 Hz | Monitor frequency; execution clamps to at least 1 Hz |
| `goal_tolerance` | 0.5 m | Endpoint positional success threshold |
| `max_path_deviation` | 1.5 m | Abort distance from searched path samples |
| `timeout` | 60.0 s | ROS-time execution deadline |
| `tf_timeout` | 0.2 s | Each TF lookup wait |
| `abort_if_blocked` | false | Enable grid-clearance rejection |
| `blocked_abort_fraction` | 0.2 | Rejection threshold when enabled |

Every following key is prefixed `planner.`:

| Parameter | Default | Meaning/tuning consequence |
|---|---|---|
| `occupied_threshold` | 100 | Minimum occupied-cell value |
| `lane_center_ratio` | 0.25 | Road-width fraction from right boundary |
| `width_mismatch_tolerance` | 0.30 | Allowed relative width disagreement before dropping left line |
| `min_line_pts` | 15 | Required line-support count |
| `ransac_iters` | 150 | Candidate trials; more work may improve robust fitting |
| `max_heading_error` | 0.6 rad | Maximum accepted boundary heading error |
| `line_inlier_tol` | 0.12 m | Point-to-line support tolerance |
| `roi_back`, `roi_front` | 4.0, 10.0 m | Evidence window behind/ahead |
| `fit_x_front` | 2.0 m | Forward limit for initial line fitting |
| `max_line_gap` | 1.0 m | Gap interpreted as boundary ending |
| `fallback_distance_to_inters` | 1.0 m | Entrance estimate when no visible end |
| `min_turning_radius` | 0.5 m | Preferred minimum; see exception above |
| `exit_length` | 5.0 m | Travel beyond crossing/arc |
| `merge_length` | 2.0 m | Lateral approach blend length |
| `path_resolution` | 0.1 m | Sampling; internally bounded below by 0.02 m |
| `robot_radius` | 0.3 m | Circular clearance diagnostic footprint |

All ROS nodes also support `use_sim_time`. In Gazebo use true and a live `/clock`; fixtures without simulation generally use false. A paused simulation can prevent timeout progress.

## 7. Dependencies and build

Declared server dependencies: `ament_cmake`, `rclcpp`, `rclcpp_action`, `intersection_interfaces_cpp`, `tf2_ros`. Source additionally directly uses `nav_msgs` and `geometry_msgs`. The server CMake omits an explicit `find_package(ament_cmake REQUIRED)` and explicit direct message dependencies; an existing build may work through transitive imports, but those declarations should be corrected for a clean portable package.

The interface CMake finds `rosidl_default_generators`, `nav_msgs`, `geometry_msgs`, and `action_msgs`; its manifest omits the geometry dependency found by CMake. These are packaging gaps, not instructions to manually edit generated headers. `rosidl_default_runtime` is the generated-interface runtime dependency.

Runtime integration needs mapping/TF, `path_bridge`, a configured/active Nav2 controller and velocity chain, and the BT if testing autonomous triggering. No GPU is required by these two packages themselves.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to intersection_cpp
source install/setup.bash
ros2 interface show intersection_interfaces_cpp/action/Intersection
ros2 pkg executables intersection_cpp
ros2 run intersection_cpp intersection_server --ros-args -p use_sim_time:=true
```

Run from the outer workspace; colcon discovers the two nested packages. If dependencies are not installed, use the repository's ROS environment and dependency tooling; inspect the gaps above if a clean build fails. No package named `intersection_ws` can be selected for building.

With map/TF and motion dependencies already ready, an isolated simulation goal is:

```bash
ros2 action send_goal /intersection \
  intersection_interfaces_cpp/action/Intersection \
  '{turn_direction: 1, road_width: 7.4}' --feedback
```

Do not send a manual goal while a BT is owning the same action. For a planner-only fixture, observe the path without starting a vehicle controller; expect no physical completion unless the fixture advances pose.

## 8. Testing and troubleshooting

Start with a synthetic map containing two parallel boundaries with a known end. Give the robot a known map pose. Verify straight/left/right geometry, returned headings, entrance estimate, path spacing, diagnostics, and invalid-map rejection. Add one-boundary, wrong-width, missing-boundary, noisy, rotated-origin, and too-close-turn cases. These are proposed coverage items; this directory has no registered algorithm test suite today.

Next test the ROS server with controlled TF/map publication: no map rejects, busy rejects, cancellation clears the path, timeout aborts, deviation aborts, endpoint proximity succeeds, and startup ordering works. Then use the real bridge/controller in simulation. Measure actual exit lane and clearance; action success only proves the server's endpoint condition.

Related existing tests live in `src/bt/test/test_intersection.cpp` and `test_intersection_ros.py`. They test BT/ROS integration, largely using stubs/mock action servers; they are not substitutes for validating this geometric planner or the actual vehicle.

```bash
ros2 topic info /lane_map/white -v
ros2 topic echo /intersection_path --once --qos-durability transient_local
ros2 run tf2_ros tf2_echo odom link_base
ros2 action info /intersection
ros2 action info /follow_path
ros2 lifecycle get /controller_server
```

| Symptom | Likely investigation |
|---|---|
| No map after startup | Map QoS/delivery; server may need a new publication |
| No boundary found | Grid threshold, map geometry, fit ROI, heading, line support |
| Wrong exit side | Turn constant, coordinate conventions, entry lane, lane-center ratio |
| Path exists but vehicle is stationary | Bridge, lifecycle, controller collision/progress failure, velocity routing |
| Turn times out | Robot pose not advancing, FollowPath abort, TF gaps |
| Planner reports OK with warnings | Inspect message/debug fields; success does not enforce all geometric limits |

For changes, first modify/test the pure planner, then its action contract, then BT priority and route advancement. Preserve empty-path release semantics and single motion ownership. Record map, TF, goal, generated path, action feedback, controller results, odometry, and parameters for every regression scenario.
