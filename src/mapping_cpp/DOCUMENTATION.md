# Mapping, skeletons, and path-to-controller integration

Source-based developer guide, reviewed 11 December 2026. This document supplements the existing README and describes current implementation limits as well as intended integration.


## Contents

- [1. What this package owns](#1-what-this-package-owns)
- [2. Terms and coordinate conventions](#2-terms-and-coordinate-conventions)
- [3. Source layout](#3-source-layout)
- [4. Mapper inputs and algorithm](#4-mapper-inputs-and-algorithm)
- [5. Skeletonization](#5-skeletonization)
- [6. Parameters](#6-parameters)
- [7. PathBridge control flow and limitations](#7-pathbridge-control-flow-and-limitations)
- [8. Nav2 configuration explained](#8-nav2-configuration-explained)
- [9. Dependencies, build, and running](#9-dependencies-build-and-running)
- [10. Testing workflow](#10-testing-workflow)
- [11. Changing the package responsibly](#11-changing-the-package-responsibly)

## 1. What this package owns

`mapping_cpp` contains three executable nodes with different responsibilities:

1. `mapping_node`: accumulates camera-derived white/yellow road markings into world-relative rolling maps.
2. `map_skeleton_node`: reduces thick mapped markings into thin connected structures for path extraction.
3. `path_bridge`: selects a lane/intersection path and sends Nav2 FollowPath goals.

The package also provides navigation configuration and a launch file. It does not run neural-network vision, generate the lane centerlines itself, or implement the Nav2 controller. Those responsibilities belong to adjacent packages.

```text
vision white/yellow PointCloud2, stamped at the same image time
                       + acquisition-time TF
                                |
                         mapping_node
                    /lane_map/white, /yellow
                                |
                        map_skeleton_node
              /lane_map/white_skeleton, /yellow_skeleton
                                |
                 path_generation_cpp/centerline_node
                                |
                    left/right centerline paths
                                |
                         lane_path_mux
                                |
                  /path/selected_centerline ----+
                                               |
intersection_server -> /intersection_path -> path_bridge -> /follow_path
BT -----------------> /lane_follow/enable ------+              |
                                                        Nav2 controller
```

## 2. Terms and coordinate conventions

An **occupancy grid** is a 2D array describing the state of equal-sized cells. Here `-1` means unknown/unobserved, `0` means background without accepted lane evidence, and `100` means lane marking. These are lane-evidence maps, not a declaration that background is safe for driving.

A **rolling window** stores a bounded area around the moving vehicle. Default 250×250 cells at 0.1 m gives a 25×25 m window. It is not a saved global map or SLAM system. **SLAM** would estimate pose and map jointly; this mapper assumes odometry/TF already provide pose.

`link_base` means x forward, y left, in meters. `odom` is the locally continuous world frame. **TF** transforms coordinates between these frames at a requested timestamp. Using the vehicle pose at image acquisition, rather than after inference finishes, prevents motion-induced smearing.

A **skeleton** is a thin topology-preserving representation of a thick line. It reduces ambiguous parallel pixels without trying to directly control the robot. The road/path generator then associates those thin branches with the current road.

## 3. Source layout

| File | What to read it for |
|---|---|
| `src/mapping.cpp` | ROS mapper, exact cloud pairing, pending TF queue, map publication |
| `include/mapping_cpp/lane_mapper.hpp` | ROS-independent map API, defaults, pose/grid types |
| `src/lane_mapper.cpp` | Rolling storage, coordinate conversion, Gaussian evidence, misses, snapshots |
| `include/mapping_cpp/skeleton.hpp` | Zhang–Suen thinning and connected-component cleanup |
| `src/map_skeleton_node.cpp` | Skeleton ROS subscriptions/publications and metadata preservation |
| `src/lane_follow_test.cpp` | Actual production `PathBridge` implementation despite the filename |
| `config/nav2_params.yaml` | Controller, costmap, smoother, lifecycle parameters |
| `launch/mapping.launch.py` | Starts mapping/skeleton/centerlines and navigation nodes; see syntax issue below |
| `test/test_lane_maps.cpp` | Pure C++ map/skeleton regression checks |
| `test/test_map_pipeline.py` | ROS pipeline fixture with synthetic clouds and TF |
| `CMakeLists.txt` | Executable/test targets and installed launch/config resources |
| `package.xml` | ROS dependency and runtime/test manifest |
| `README.md` | Earlier short pipeline overview; this guide explains current integration caveats |

Read the mapper header, implementation, ROS node, skeleton helper/node, then bridge. Keep algorithm logic independent of ROS where possible: it makes deterministic tests easier.

## 4. Mapper inputs and algorithm

### 4.1 Synchronization and queueing

The mapper subscribes to `/pc_whitelane` and `/pc_yellowlane` using SensorDataQoS. `message_filters::ExactTime` pairs only equal acquisition timestamps. Each cloud must have `frame_id` equal to `base_frame`, default `link_base`; the node does not accept arbitrary sensor-frame clouds and automatically transform them.

Empty clouds are valid observations. Publishing only white or giving the two colors different timestamps prevents a paired callback. The stop-line cloud is not an input requirement.

Pairs enter a bounded pending queue. The node waits for TF at their acquisition time, retrying on a wall timer. It processes pairs in order. If the oldest pair exceeds the ROS-time age threshold, it is dropped, or optionally inserted using latest TF. The queue also drops old pairs when full.

`tf_max_wait_ms` is evaluated from the cloud timestamp, not strictly elapsed time since queue insertion. Paused simulation or future timestamps can therefore change waiting behavior. `fallback_to_latest=false` avoids silently trading geometry accuracy for availability.

### 4.2 Coordinate conversion and rolling storage

The node extracts finite x/y points inside longitudinal ROI bounds and computes the robot's x/y/yaw from TF. The library transforms points into world coordinates. Rolling storage clears rows/columns that leave the window while retaining evidence still inside it. Large moves can clear/recenter the window; resetting the robot pose without resetting maps can create misleading old geometry.

White and yellow have separate `LaneMapper` instances with the same geometry and independent evidence. Their outputs share timestamp and matching window metadata.

### 4.3 Log-odds evidence

**Log odds** represent confidence additively rather than repeatedly multiplying probabilities. Conceptually `L = log(p/(1-p))`: positive values favor a marking, negative values oppose it. The implementation accumulates bounded hit/miss evidence and exports a thresholded map rather than publishing raw probabilities.

One point deposits a small **Gaussian splat**, a smoothly decreasing disk of evidence. Its spread grows with distance:

```text
sigma = sigma_base + sigma_per_m * range + sigma_per_m2 * range^2
weight = 1 / (1 + (range / range_ref)^2)
```

This represents increasing projection uncertainty and lower trust far from the camera. The code combines within-frame evidence before updating persistent log odds, rather than counting every dense pixel as an independent strong observation. Hits add evidence, misses subtract it, and `l_min/l_max` bound memory strength.

### 4.4 Misses and sensor health

Miss evidence is applied only when the combined white+yellow point count meets `min_points_for_miss`. That prevents a completely failed image from erasing the map as though the road had been observed clear.

Within the trapezoidal visible footprint, a sufficiently healthy observation can reduce old evidence where markings are absent. A color with no points can still receive misses if the combined observation is healthy. Empty cloud handling and “sensor failed” handling are therefore intentionally different.

The snapshot converts evidence to `-1/0/100` and applies a neighborhood **speckle filter**, removing unsupported isolated occupied cells from the output. This is separate from neural-mask cleanup and later skeleton component filtering.

## 5. Skeletonization

Each color map is processed independently. Cells above `occupied_threshold` form a binary mask. **Zhang–Suen thinning** repeatedly removes qualifying edge pixels without cutting the line's connectivity until convergence. Small connected components below `min_component_cells` are removed.

The output remains `nav_msgs/OccupancyGrid`, preserving the input header, resolution, dimensions, origin and unknown cells. These preserved timestamps allow the next node to pair white/yellow skeletons exactly.

Inputs and outputs use reliable/transient-local depth-1 QoS. “Transient-local” means a compatible late subscriber can receive the last stored message. It does not guarantee that stored data is still fresh enough for planning.

## 6. Parameters

These are ROS node defaults; the library header has different generic defaults for some fields. Treat the node declarations as the defaults for `ros2 run`. Parameters are read at startup.

### mapping_node

| Parameter | Default | Purpose |
|---|---|---|
| `white_topic`, `yellow_topic` | `/pc_whitelane`, `/pc_yellowlane` | Paired PointCloud2 input |
| `white_map_topic`, `yellow_map_topic` | `/lane_map/white`, `/lane_map/yellow` | OccupancyGrid output |
| `odom_frame`, `base_frame` | `odom`, `link_base` | Map frame and required input frame |
| `publish_every` | 3 | Publish each third processed pair; clamped to at least 1 |
| `tf_max_wait_ms` | 700 | Maximum observation age while waiting for TF |
| `tf_poll_ms` | 10 | Pending-queue retry timer period |
| `max_pending` | 20 | Buffered paired observations |
| `fallback_to_latest` | false | Use latest TF after timeout instead of dropping |
| `resolution` | 0.1 m | Cell size; smaller increases work and memory |
| `width`, `height` | 250, 250 cells | Rolling-map size |
| `roi_x_min`, `roi_x_max` | 1.02, 7.72 m | Valid forward footprint |
| `roi_half_y_near`, `roi_half_y_far` | 1.93, 11.02 m | Trapezoid half-width at near/far edge |
| `sigma_base` | 0.09 m | Initial splat spread |
| `sigma_per_m`, `sigma_per_m2` | 0.0, 0.002 | Linear/quadratic spread coefficients |
| `range_ref` | 5.0 m | Range evidence attenuation scale |
| `l_hit`, `l_miss` | 0.9, -0.12 | Positive/negative evidence increments |
| `l_min`, `l_max` | -2.0, 5.0 | Persistent log-odds limits |
| `l_occ` | 1.5 | Occupied-output threshold |
| `min_points_for_miss` | 30 | Combined point count needed to apply misses |
| `speckle_radius` | 1 cell | Snapshot support neighborhood radius |
| `speckle_support` | 3 cells | Required occupied neighborhood support |

### map_skeleton_node

| Parameter | Default | Purpose |
|---|---|---|
| `white_map_topic`, `yellow_map_topic` | `/lane_map/white`, `/lane_map/yellow` | Inputs |
| `white_skeleton_topic`, `yellow_skeleton_topic` | `/lane_map/white_skeleton`, `/lane_map/yellow_skeleton` | Outputs |
| `occupied_threshold` | 50 | Input cells considered marking |
| `min_component_cells` | 3 | Minimum retained component size |

Threshold must be 1–100 and component size positive. A too-large cleanup threshold removes real short/dashed markings; too-small leaves noise branches for the path generator.

### path_bridge

| Parameter | Default | Purpose |
|---|---|---|
| `lane_path_topic` | `/path/selected_centerline` | Selected lane Path |
| `intersection_path_topic` | `/intersection_path` | Maneuver Path, transient-local subscription |
| `lane_follow_enable_topic` | `/lane_follow/enable` | Bool gate, transient-local subscription |
| `lane_path_max_age` | 1.0 s | Receipt-age limit for choosing a lane input |
| `lane_update_period` | 1.0 s | Minimum dispatch spacing |

The action name `follow_path` and controller ID `FollowPath` are hardcoded. All nodes also support `use_sim_time` through ROS; align clock mode across the graph.

## 7. PathBridge control flow and limitations

The bridge starts with lane following disabled. A lane message updates the cached path and reception time. A true gate permits a fresh lane path; a false gate cancels the current lane goal unless an intersection owns the path.

A nonempty intersection message cancels previous work and becomes the priority path. An empty intersection message cancels/releases it and permits lane resumption if enabled. This prevents continuous lane updates from replacing a turn halfway through it.

A 50 ms wall timer retries dispatch when the action server is not ready. Generation counters invalidate late goal-acceptance/result callbacks: an old acceptance should not reclaim control after a newer path superseded it. A rejected goal resets sent-path state so it can retry.

Important current limits:

- Freshness uses message **receipt time**, not source-observation timestamp.
- Empty/stale lane data do not explicitly cancel an already active goal in `dispatch()`.
- An aborted FollowPath logs a warning but does not automatically retry the same stored intersection pointer or notify the intersection server directly.
- The lane mux upstream ignores empty paths, potentially retaining stale geometry.
- The lane gate is not a final-velocity brake. An active intersection ignores lane-disable for ownership purposes.

Design and test stale-path invalidation and abort propagation before relying on this as a complete fail-safe motion arbiter.

## 8. Nav2 configuration explained

`config/nav2_params.yaml` belongs to several nodes, not the mapper. **Nav2** is the navigation framework that follows supplied paths and checks local obstacles. **Lifecycle nodes** must be configured and activated; a process appearing in `ros2 node list` can still be inactive.

| Section | Main configured behavior |
|---|---|
| `controller_server` | 20 Hz control; `FollowPath` uses Regulated Pure Pursuit |
| Progress checker | Requires 0.5 m movement within 6 s; blocked/paused control can fail |
| Goal checker | 0.2 m position and 0.1 rad orientation tolerances |
| Pure pursuit | 1.0 m/s desired speed; adaptive lookahead; curvature/cost speed regulation; collision detection; rotate-to-heading disabled |
| `local_costmap.local_costmap` | Rolling 20×20 m at 0.1 m, `odom`/`link_base`, explicit vehicle footprint |
| Physical-obstacle container | Marks `/obstacle_cloud`, clears with `/clearing_cloud`, inflates obstacle costs |
| Lane container | Uses `/lane_pc`, `/vision_clear_pc`, and LiDAR clearing; denoises/inflates |
| `velocity_smoother` | 25 Hz, OPEN_LOOP, limits velocity/acceleration/deceleration, timeout 1 s |
| Lifecycle manager | Autostarts `controller_server` and `velocity_smoother` |

**Pure pursuit** steers toward a lookahead point on a path. A larger lookahead is smoother but can cut corners. **Inflation** raises costs near obstacles to account for clearance. **OPEN_LOOP** smoothing uses the command history rather than odometry feedback for its velocity estimate.

The YAML is the full parameter specification for these external plugins; consult the vendored implementation under `../navigation2/` before copying a newer distribution's options. Verify every observation-source topic actually has a publisher. The current C++ vision node directly publishes three `pc_*` clouds, not `/lane_pc` or `/vision_clear_pc`; those configured sources need another producer or appropriate integration changes. An enabled layer with no data is not successful sensing.

## 9. Dependencies, build, and running

Compilation needs `ament_cmake`, `rclcpp`, `rclcpp_action`, `sensor_msgs`, `nav_msgs`, `std_msgs`, `nav2_msgs`, `geometry_msgs`, `message_filters`, `tf2_ros`, and PCL as found by CMake. PCL's explicit system dependency is not reflected fully in the manifest. The map/skeleton algorithms themselves do not need a GPU.

The launch additionally requires `path_generation_cpp`, `nav2_controller`, `nav2_lifecycle_manager`, `nav2_velocity_smoother`, the configured Nav2 plugins, Python launch packages, and `ament_index_python`. Tests use `rclpy`, `sensor_msgs_py`, TF Python bindings, and the built path-generation executable.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to mapping_cpp path_generation_cpp --cmake-args -DBUILD_TESTING=ON
source install/setup.bash
```

For mapping-only debugging, with cloud/TF producers already running, start in separate sourced terminals:

```bash
ros2 run mapping_cpp mapping_node --ros-args -p use_sim_time:=true
ros2 run mapping_cpp map_skeleton_node --ros-args -p use_sim_time:=true
ros2 run path_generation_cpp centerline_node --ros-args -p use_sim_time:=true
```

These commands do not start vehicle motion by themselves. Adding `path_bridge` needs a configured active controller, selected path, gate owner, and verified velocity chain.

### Existing launch problem

`launch/mapping.launch.py` currently repeats the keyword `remappings=` in both controller and smoother Node calls. Python rejects it before launch. Resolve the duplicate arguments before using `ros2 launch mapping_cpp mapping.launch.py`.

There are also competing velocity-chain definitions. For stop-integrated operation, the intended chain is controller → `/cmd_vel_nav` → smoother → `/cmd_vel_drive` → stop server → `/cmd_vel`. The current full stack in `steve_description` routes smoother output directly to `/cmd_vel` and omits the stop server. Verify the actual graph; do not combine overlapping launches to “add missing pieces” because that duplicates BT/navigation servers.

## 10. Testing workflow

```bash
colcon test --packages-select mapping_cpp --event-handlers console_direct+
colcon test-result --verbose
ctest --test-dir build/mapping_cpp -R '^lane_maps$' --output-on-failure

ROS_DOMAIN_ID=104 ROS_LOCALHOST_ONLY=1 ROS_LOG_DIR=/tmp/lane_ros_logs \
  /usr/bin/python3 src/mapping_cpp/test/test_map_pipeline.py
```

The ROS script is a separate invocation, not registered as a CTest test by this CMake. It starts mapper/skeleton/centerline processes, publishes synthetic clouds/TF, and checks map separation, paths, brief dropout recovery, and eventual expiry. Run it without a simulator in that domain. This documentation task did not run the full ROS/Gazebo pipeline.

Add regression cases for exact-stamp mismatch, missing color, valid empty clouds, wrong frames, delayed TF, queue overflow, map recentering, miss-health gating, rotated world pose, short/dashed components, and source-clock resets. For the bridge, use fake FollowPath servers to verify ownership, cancellation, rejection, delayed acceptance, stale paths and controller aborts.

```bash
ros2 topic info /pc_whitelane -v
ros2 topic echo /lane_map/white --once --field header --qos-durability transient_local
ros2 topic echo /path/selected_centerline --once
ros2 topic echo /lane_follow/enable --once --qos-durability transient_local
ros2 action info /follow_path
ros2 topic info /cmd_vel -v
```

If maps stay empty, inspect inputs, frame equality, timestamp pairing, TF, evidence threshold and ROI in that order. If maps are correct but paths are wrong, continue in the [path-generation guide](../path_generation_cpp/DOCUMENTATION.md). If paths are correct but the robot does not move, inspect bridge gate, lifecycle, action results, costmap collisions, and final commands.

## 11. Changing the package responsibly

Tune geometric calibration before confidence thresholds. A smeared map caused by wrong timestamps cannot be fixed reliably by increasing `l_hit`. Record clouds, TF, maps, skeletons, paths, odometry and parameters for repeatable comparison. Keep white/yellow output metadata consistent and preserve the distinction between an unknown cell and observed non-lane background.

For algorithm changes, test the ROS-independent library first. For graph changes, test timestamp/QoS and startup ordering. For motion changes, test real cancellation and command ownership. Related guides: [vision](../vision_cpp/DOCUMENTATION.md), [LiDAR](../lidar_perception_cpp/DOCUMENTATION.md), [intersection](../intersection_ws/DOCUMENTATION.md), and [BT workflow](../../docs/BEHAVIOR_TREE_FUNCTION_TEST_GUIDE.md).
