# Path generation: turning mapped road markings into lane centerlines

Reviewed against this checkout on 11 December 2026. This package produces geometric paths; it does not send steering/velocity commands or decide whether to change lanes.


## Contents

- [1. Role in the stack](#1-role-in-the-stack)
- [2. Basic vocabulary](#2-basic-vocabulary)
- [3. File map](#3-file-map)
- [4. Input/output contract](#4-inputoutput-contract)
- [5. Algorithm walkthrough](#5-algorithm-walkthrough)
- [6. Complete ROS parameter reference](#6-complete-ros-parameter-reference)
- [7. Dependencies and build](#7-dependencies-and-build)
- [8. Testing and replay](#8-testing-and-replay)
- [9. Debugging and extension workflow](#9-debugging-and-extension-workflow)

## 1. Role in the stack

The camera detects markings, `mapping_cpp` accumulates them, and the skeleton node reduces them to thin branches. This package selects branches belonging to the road the robot is following, estimates lane centers, smooths them, and publishes one candidate path for each lane.

```text
/lane_map/white_skeleton ----+
                            + exact timestamps -> map-to-robot geometry
/lane_map/yellow_skeleton ---+                          |
TF: map <- link_base ---------------------------------+
/lane_change/selected_lane -> road association/reacquisition
                                                       |
                                              centerline generator
                                                       |
                                  /path/left_centerline + /path/right_centerline
                                                       |
                           lane_change/lane_path_mux -> selected path -> bridge -> Nav2
```

The distinction matters at intersections: markings from several roads may appear in the same rolling map. Simply averaging every white/yellow point could aim the robot into a crossing road. `RoadTracker` maintains a world-frame reference to associate the intended boundaries first.

## 2. Basic vocabulary

- **Centerline:** a sampled curve through the middle of a lane.
- **Skeleton branch:** an ordered segment traced through thin occupied cells; branch IDs preserve connectivity at junctions.
- **Tangent/normal:** direction along a curve and perpendicular to it. Offsetting a boundary along its inward normal estimates a lane center.
- **Resampling:** placing points at more regular spatial intervals so dense parts do not dominate processing.
- **EMA:** exponential moving average, combining new data with previous estimates. Larger alpha responds faster, smaller alpha smooths more.
- **Savitzky–Golay smoothing:** fitting local low-degree polynomials to estimate smooth positions/derivatives while retaining curve shape.
- **Bézier curve:** a smooth curve controlled by endpoints and handles, used here to blend into a laterally offset path.
- **TF:** timestamped coordinate transforms. A stored world path must be re-expressed at the current robot pose before being published robot-relative.

Distances are meters, angles radians. Robot coordinates are x forward, y left. Lane numbering is 1 right, 2 left. A path message's header/frame and every pose must agree with its actual coordinates.

## 3. File map

| File | Responsibility |
|---|---|
| `include/path_generation_cpp/skeleton_map.hpp` | Validate grids, convert cell centers with origin rotation, trace connected skeleton branches, transform/filter points |
| `include/path_generation_cpp/centerline_generator.hpp` | ROS-free point/path/result types, generator parameters, public API |
| `src/centerline_generator.cpp` | Split/label markings, width estimation, inward offsets, candidate fusion, smoothing, origin anchoring |
| `include/path_generation_cpp/road_tracker.hpp` | World-reference/fallback policy, tracker parameters |
| `src/road_tracker.cpp` | Associate current road, resolve competing branches, reconnect fragments, reacquire, cache/recover paths |
| `src/centerline_node.cpp` | ROS parameters, exact map pairing, TF lookup, selected-lane input, Path publication |
| `test/test_skeleton_map.cpp` | Pure geometry/skeleton-map conversion regression tests |
| `test/test_road_tracker.cpp` | Road association and fallback regression tests |
| `test/test_centerline_tf_startup.py` | ROS fixture for transient-local maps and TF startup behavior |
| `test/bench_centerline.cpp` | Standalone replay/performance tool for the generator |
| `CMakeLists.txt` | C++17 static library, node, benchmark and test targets |
| `package.xml` | ROS dependencies |

The static library is used internally. CMake installs the node and benchmark executables, but does not export/install a reusable public library/header package for external consumers. Add proper export/install rules if another package should link it as a supported API.

## 4. Input/output contract

| Interface | Type/default | Notes |
|---|---|---|
| White skeleton | OccupancyGrid `/lane_map/white_skeleton` | Reliable/transient-local; exact timestamp pairing |
| Yellow skeleton | OccupancyGrid `/lane_map/yellow_skeleton` | Same nonempty frame as white |
| Selected lane | Int32 `/lane_change/selected_lane` | Reliable/transient-local depth 1; only 1 or 2 accepted |
| TF | map frame ← `link_base` | Latest pose used, bounded against map timestamp |
| Left/right outputs | Path `/path/left_centerline`, `/path/right_centerline` | Reliable depth 1, robot frame by default |

The node's internal default name is `centerline`; a launch may rename it to `centerline_node`. YAML's top-level key must match the actual node name. Check `ros2 node list` before applying a profile.

Grid metadata must be valid: dimensions must match data size, resolution positive, frame/origin meaningful. A rolling origin may translate or rotate; never treat grid indices directly as meters. Cell centers, not corners, are used for geometry.

The node uses **latest TF** for current planning because the map is already world-relative and a latched map can predate the node's TF buffer. If dynamic TF timestamp differs from map timestamp by more than `max_map_tf_skew`, it rejects the pair. Static TF with zero timestamp is exempt. Output timestamp follows the pose used for generation when available.

On TF/malformed-map failure it publishes empty paths. With no new paired map callback, it does not run a periodic output watchdog. Consumers still need their own freshness/cancellation policy.

## 5. Algorithm walkthrough

### 5.1 Grid to ordered local branches

The skeleton helper converts occupied cell centers into the map frame using resolution/origin pose, then transforms them into the robot frame. It crops to the forward/lateral planning area and traces connectivity to assign segment IDs. Explicit IDs let the generator distinguish unrelated crossing branches even when their points are spatially close.

### 5.2 Road association

The tracker maintains a reference center/direction in the world frame. It predicts where the outer white boundaries and yellow divider of that road should appear now. Distance-dependent lateral tolerance allows some curvature and map noise. Branch direction/forward span tests reject inappropriate transverse or very short branches.

If two branches compete in one distance bin, the closer match to the tracked road wins. Compatible short fragments on a boundary are reconnected before generation so dashed or junction-split markings are not discarded as isolated tiny curves.

Without a reference, the selected lane places the expected yellow divider a quarter road width to one side of the robot. This assumes the selected lane meaningfully describes the vehicle's current lane. A lane selection switch occurs before physical completion in the current lane-change server; test transition effects rather than assuming instantaneous lateral motion.

A reference expires on age, translation, or heading change. Reacquisition requires mutually consistent markings when the selected lane/current road no longer fits; a lone foreign line should not redefine the corridor.

### 5.3 Boundary-to-centerline candidates

The generator splits lines, labels boundary sides, groups evidence into forward-distance bins, and estimates plausible road width. It resamples/smooths boundary curves, estimates tangents, and offsets inward. Near/far white boundaries and the yellow divider contribute different center candidates; gating rejects incompatible yellow geometry and width outliers.

Candidates are combined over the shared output range with support/weight tapering. Smoothing reduces jitter and preserves a useful near-field segment. The output is sampled at `path_spacing` starting around `path_start`, with anchoring/optional Bézier blending toward the robot origin.

The generator contains legacy temporal EMA/width memory inherited from the Python algorithm. **RoadTracker resets that generator memory for each map update**, because robot-relative memory would drift as the vehicle moves. Persistent road/path continuity instead lives in the tracker in world coordinates. Parameters affecting multiframe generator memory do not have the same effect under this wrapper as in standalone replay.

### 5.4 Short-gap fallback

When fresh geometry fails, the tracker can reproject the remaining portion of previously observed world-frame paths. It does not extend those paths into unseen road or refresh their observation age just because fallback was used.

Recovery is bounded by time since observation, robot travel, heading change, and distance from the remaining path's start to the robot. Too-short/too-distant remnants are rejected. Once limits are exceeded, paths become empty until road evidence supports reacquisition.

This is continuity for short gaps, not dead reckoning through an arbitrary intersection. Deliberate turns use the [intersection planner](../intersection_ws/DOCUMENTATION.md).

### 5.5 Message conversion

The ROS node publishes planar x/y positions, z=0, and identity quaternions for every lane-path pose. It does **not** compute tangent yaw for these output orientations. Controller goal-heading checks may therefore need careful integration; do not assume path orientation fields encode the curve direction.

Bézier blending is geometric preprocessing, not obstacle avoidance or a verified lane-change maneuver. Collision checking, vehicle turning limits, target-lane clearance and physical completion remain separate concerns.

## 6. Complete ROS parameter reference

Parameters are loaded during construction; restart to apply changes. Defaults below come from the node and parameter structs.

### Interfaces and map handling

| Parameter | Default | Meaning |
|---|---|---|
| `white_skeleton_topic`, `yellow_skeleton_topic` | `/lane_map/white_skeleton`, `/lane_map/yellow_skeleton` | Paired map input |
| `left_centerline_topic`, `right_centerline_topic` | `/path/left_centerline`, `/path/right_centerline` | Output paths |
| `selected_lane_topic` | `/lane_change/selected_lane` | Lane-selection state |
| `initial_lane` | `left` | Startup lane until a valid selection message |
| `base_frame` | `link_base` | Output/local geometry frame |
| `max_lateral_range` | 12.0 m | Lateral map crop |
| `max_map_tf_skew` | 1.0 s | Maximum dynamic map/TF timestamp disagreement |
| `timing_log_period` | 0 | Frames per timing report; zero disables |

### Road tracker

| Parameter | Default | Meaning |
|---|---|---|
| `road_boundary_tolerance` | 2.0 m | Base lateral association tolerance |
| `road_tolerance_per_m` | 0.10 | Additional tolerance with forward distance |
| `road_min_forward_span` | 0.25 m | Minimum useful branch extent |
| `road_min_forward_alignment` | 0.55 | Minimum forward-direction alignment |
| `road_max_branch_heading_error` | 0.7 rad | Allowed departure from tracked road heading |
| `road_reference_timeout` | 8.0 s | Reference age limit |
| `road_reference_max_distance` | 12.0 m | Reference travel limit |
| `road_reference_max_heading_change` | 0.9 rad | Reference rotation limit |
| `path_fallback_timeout` | 2.0 s | Cached-path age limit |
| `path_fallback_max_distance` | 3.0 m | Travel since observed path |
| `path_fallback_max_heading_change` | 0.5 rad | Rotation since observation |
| `path_fallback_max_anchor_distance` | 1.0 m | Allowed remaining-path start distance |

`RoadTrackerParams::bin_size=0.5` is an internal default, not a declared ROS parameter.

### Centerline generator

| Parameter | Default | Meaning |
|---|---|---|
| `max_gap` | 1.0 m | Consecutive-point split threshold |
| `bin_width` | 0.5 m | Width/side-estimation bins |
| `max_bad_frame_streak` | 20 | Generator memory reset streak; wrapper resets every update |
| `max_range` | 8.0 m | Forward generation extent |
| `nominal_road_width` | 7.4 m | Total two-lane road-width prior |
| `min_road_width`, `max_road_width` | 6.6, 8.2 m | Width plausibility range |
| `min_bin_points` | 1 | Minimum support per bin |
| `max_width_update` | 0.5 m | Width-update jump limit |
| `min_offset_fraction` | 0.5 | Minimum offset-related geometry factor |
| `yellow_gate_fraction` | 0.25 | Divider acceptance factor relative to width |
| `path_spacing` | 0.1 m | Output sampling interval |
| `path_start` | 0.2 m | Initial output-grid distance |
| `final_smooth_window` | 25 samples | Final smoothing window |
| `near_field_range` | 3.5 m | Near-boundary support region |
| `min_near_pts` | 2 | Minimum near support |
| `width_stale_decay_frames` | 30 | Legacy width-memory decay delay |
| `width_stale_decay_alpha` | 0.05 | Legacy width-memory return rate |
| `sg_polyorder` | 2 | Local polynomial degree |
| `track_ema_alpha` | 0.35 | Legacy boundary tracking smoothing |
| `width_ema_alpha` | 0.15 | Width smoothing |
| `centerline_ema_alpha` | 0.17 | Legacy centerline temporal smoothing |
| `width_update_max_x` | 4.0 m | Use nearer evidence for width updates |
| `resample_step` | 0.1 m | Boundary resampling step |
| `position_window_m` | 1.0 m | Spatial position-smoothing extent |
| `tangent_window_m` | 2.5 m | Tangent estimation extent |
| `far_near_field_range` | 4.0 m | Near-field condition for far candidates |
| `lane_change_bezier` | true | Blend laterally offset path toward origin |
| `lane_change_factor` | 2.5 | Lateral-offset-dependent blend length factor |
| `lane_change_min_len` | 3.0 m | Minimum blend length |
| `bezier_handle` | 0.4 | Bézier control-handle factor |

Optional library fields `normal_blend_tx_min/max` are not exposed as ROS parameters. `use_sim_time` is the common ROS clock parameter. Change width values coherently across this package, the intersection planner goals, lane filtering, and the scenario.

## 7. Dependencies and build

Requires a C++17 compiler, CMake/ament, `rclcpp`, `message_filters`, `tf2_ros`, `nav_msgs`, `geometry_msgs`, and `std_msgs`. The core generator/tracker is ROS-free standard C++; the node supplies ROS messages/TF. There is no CUDA, PyTorch, PCL or TensorRT dependency here.

Runtime needs paired skeleton maps, valid TF and an appropriate lane-selection source. Full driving additionally needs the lane mux, bridge, active Nav2 controller, and command chain. The Python startup test needs `rclpy`, `ament_index_python`, `geometry_msgs`, `nav_msgs`, and the `tf2_ros` Python bindings; inspect those test imports when provisioning a fresh environment.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to path_generation_cpp --cmake-args -DBUILD_TESTING=ON
source install/setup.bash
ros2 run path_generation_cpp centerline_node --ros-args \
  -p use_sim_time:=true -p initial_lane:=right
```

The package supplies no standalone launch/YAML directory. `mapping_cpp` and `steve_description` launches elsewhere start this executable. Do not start another copy on the same outputs.

For a profile you create, use the actual node name:

```yaml
centerline:
  ros__parameters:
    initial_lane: right
    max_range: 8.0
    nominal_road_width: 7.4
    timing_log_period: 50
```

## 8. Testing and replay

```bash
colcon test --packages-select path_generation_cpp --event-handlers console_direct+
colcon test-result --verbose
ctest --test-dir build/path_generation_cpp --output-on-failure

ROS_DOMAIN_ID=104 ROS_LOCALHOST_ONLY=1 ROS_LOG_DIR=/tmp/lane_ros_logs \
  /usr/bin/python3 src/path_generation_cpp/test/test_centerline_tf_startup.py
```

The Python startup test is not registered by this package's CMake and must be run separately. Do not run another fixture in the same ROS domain concurrently. Related end-to-end map/path tests are in `../mapping_cpp/test/test_map_pipeline.py`.

The benchmark executable accepts:

```bash
ros2 run path_generation_cpp centerline_bench /tmp/frames.txt /tmp/paths.txt 100
```

Input format: first an integer frame count; for each frame, `nWhite nYellow`, then that many white and yellow `x y` lines. Output records `ok nLeft nRight` and path coordinates. The source comment's “F” means a frame-count variable, not a literal character. Optional trailing `key=value` overrides support only the keys explicitly parsed in `bench_centerline.cpp`.

The benchmark exercises the generator, not the full RoadTracker/TF/map pipeline. Its temporal-memory behavior therefore differs from the wrapped ROS node. Do not present its timing as end-to-end perception-to-command latency.

### Regression scenarios

Cover translated/rotated map origins, exact timestamp mismatch, late TF, stale map versus latest TF, wrong frames, straight/curved/dashed lanes, foreign crossing-road branches, missing divider, one-boundary cases, selected-lane changes, brief/long dropout, robot turning, and clock reset. Assert bounded geometry, correct lane identity, finite points, and explicit empty output when unsupported.

In simulation, overlay maps/skeletons/paths in RViz using `odom` as fixed frame. Verify the vehicle's intended road stays selected through a crossing, then test downstream following. Geometric smoothness does not prove collision-free vehicle motion.

## 9. Debugging and extension workflow

| Symptom | Check first |
|---|---|
| No callbacks | Both skeleton topics, exact stamps, transient-local QoS |
| Empty paths | Map frame, TF/skew, selected lane, points in ROI, road width/support |
| Path jumps to crossing road | Branch association tolerances/reference and competing support |
| Reuses path too long | Fallback age/travel/heading limits; source timestamp behavior |
| Paths appear but car does not move | Mux/bridge gate, FollowPath/lifecycle and velocity chain |
| Car continues after paths become empty | Upstream empty publication is not downstream cancellation; inspect mux/bridge |

```bash
ros2 topic info /lane_map/white_skeleton -v
ros2 topic echo /path/left_centerline --once
ros2 topic echo /lane_change/selected_lane --once --qos-durability transient_local
ros2 run tf2_ros tf2_echo odom link_base
```

For changes, build synthetic algorithm tests before tuning a live course. Preserve segment IDs and world-frame reference semantics. If adding road classes, lane counts, or a different driving-side convention, revisit candidate association and offsets rather than only changing one width parameter. Keep a source/parameter/scenario snapshot with every recorded regression.

Continue with [mapping/bridge](../mapping_cpp/DOCUMENTATION.md), [vision](../vision_cpp/DOCUMENTATION.md), [intersection](../intersection_ws/DOCUMENTATION.md), and the [functional-test guide](../../docs/BEHAVIOR_TREE_FUNCTION_TEST_GUIDE.md).
