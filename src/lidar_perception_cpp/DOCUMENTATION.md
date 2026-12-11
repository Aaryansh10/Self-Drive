# LiDAR perception: from scan points to obstacles and clearing rays

Source-based guide, reviewed 11 December 2026. This package supplies geometry to fusion and Nav2; it does not classify objects as pedestrians/barrels or decide maneuvers.


## Contents

- [1. Purpose and vocabulary](#1-purpose-and-vocabulary)
- [2. Files, build products, dependencies](#2-files-build-products-dependencies)
- [3. Topics, frames, timestamps, and QoS](#3-topics-frames-timestamps-and-qos)
- [4. Processing explained](#4-processing-explained)
- [5. Complete parameter reference](#5-complete-parameter-reference)
- [6. Build and run](#6-build-and-run)
- [7. Integration and validation](#7-integration-and-validation)
- [8. Working on the package](#8-working-on-the-package)

## 1. Purpose and vocabulary

**LiDAR** measures distances along laser beams. A **point cloud** is the set of measured 3D positions. The simulator supplies an **organized cloud**: points follow a fixed horizontal/vertical beam grid. That ordering lets this package compare adjacent vertical beams and distinguish steep surfaces from the road.

Two different products are needed:

- An **obstacle cloud** says “these returns look like raised objects.” Nav2 marks obstacle cells from it, and camera/LiDAR fusion can use it to estimate object distance.
- A **clearing cloud** supplies beam endpoints for **ray tracing**: the costmap traces from the sensor to each endpoint and removes stale obstacles along observed free space. Clearing evidence is not a set of newly detected objects.

```text
/scan PointCloud2 ----> ordered vertical-neighbor analysis ----> /obstacle_cloud
       |                           ^
       |                           |
       +--> hit/miss beam endpoints|-------------------------> /clearing_cloud
                                   |
/imu orientation ------------> latest pitch
```

The input named `/scan` is **PointCloud2, not LaserScan**. Message type matters more than topic spelling.

## 2. Files, build products, dependencies

| File | Purpose |
|---|---|
| `src/lidar_processor.cpp` | Entire node: parameter loading, beam lookup table, IMU conversion, filtering, publishing, component registration |
| `CMakeLists.txt` | Builds `lidar_processor_component` shared library and generated standalone `lidar_processor` executable |
| `package.xml` | ROS dependency manifest and lint dependencies |

A ROS **component** is a node loadable into a shared process. This can reduce communication overhead when deployed with other components. The registration macro names the plugin `LidarProcessor`; the ordinary standalone executable remains available. Merely running several standalone executables does not enable intra-process communication.

Build dependencies are CMake/ament, a C++ compiler, `rclcpp`, `rclcpp_components`, `sensor_msgs`, `std_msgs`, `pcl_conversions`, `tf2`, **PCL** common/filters, and **Eigen3**. PCL is the Point Cloud Library; Eigen supplies vector/matrix operations. PCL and Eigen are explicitly found by CMake but not explicitly listed as system dependencies in the package manifest, so rosdep alone may not completely describe a fresh machine's requirements.

Runtime requires a correctly ordered scan and preferably IMU orientation. There is no TensorRT/CUDA dependency in this package: the fact that Gazebo produces a GPU-ray scan does not make this processing node GPU-based. Integration additionally requires sensor TF and a costmap/fusion consumer.

## 3. Topics, frames, timestamps, and QoS

| Direction | Relative topic | Type | QoS |
|---|---|---|---|
| Input | `scan` | `sensor_msgs/msg/PointCloud2` | SensorDataQoS |
| Input | `imu` | `sensor_msgs/msg/Imu` | SensorDataQoS |
| Output | `obstacle_cloud` | `sensor_msgs/msg/PointCloud2` | SensorDataQoS |
| Output | `clearing_cloud` | `sensor_msgs/msg/PointCloud2` | SensorDataQoS |

With no namespace, these resolve under `/`. Use ROS remappings to change them; there are no topic-name parameters. SensorDataQoS normally prioritizes timely best-effort delivery. A reliable-only subscriber may be incompatible with these publishers; inspect endpoints with `ros2 topic info -v`.

Outputs copy the input cloud's header frame and timestamp. Classification uses a pitch-adjusted working copy, but selected obstacle points are taken from the **original raw cloud**, so their published coordinates remain in the sensor frame. Clearing endpoints are also in that original beam frame. Do not relabel them `link_base` without transforming them.

The node does not look up TF itself. `tf2` is used for quaternion-to-roll/pitch/yaw mathematics. Downstream fusion/costmaps need TF from the input cloud frame, commonly `link_lidar`, to their working frames.

## 4. Processing explained

### 4.1 Startup beam directions

For each beam index `v * horizSamples + u`, the node interpolates vertical and horizontal angles and stores a unit direction:

```text
dx = cos(vertical) * cos(horizontal)
dy = cos(vertical) * sin(horizontal)
dz = sin(vertical)
```

These directions reconstruct a maximum-range endpoint even when the sensor reports NaN/Inf for “no return.” They must match the sensor's angular limits, sample counts, and array ordering in the URDF/driver.

### 4.2 Pitch compensation

The IMU callback converts its orientation quaternion into roll, pitch, and yaw and stores the latest pitch atomically. A quaternion is a four-component rotation representation; the algorithm extracts only forward/backward tilt.

The scan callback converts the ROS message to PCL XYZ points and applies the code's pitch rotation/height translations to a working copy. The intent is to judge surface slopes with vehicle pitch accounted for. Roll and yaw compensation, IMU/cloud synchronization, orientation validity, and IMU freshness checks are not implemented. Before any IMU arrives, pitch is zero.

### 4.3 Vertical gradient classification

At the same horizontal beam column, compare rows `v` and `v+1`:

```text
rise = abs(z2 - z1)
run  = sqrt((x1 - x2)^2 + (y1 - y2)^2)
gradient = rise / run
```

A steep surface exceeds `gradientThresh`. A zero run with nonzero rise uses a large sentinel gradient; identical points are skipped. Height and horizontal-range gates reject unwanted returns. Supported points from both beams are retained using raw coordinates.

This is a heuristic surface classifier. It does not learn semantic classes, cluster complete objects, or guarantee detection of small/flat obstacles. A pothole may need the vision/fusion route. The algorithm assumes neighboring indices are neighboring beams; feeding an unordered cloud silently changes the meaning of the comparison.

### 4.4 Remove the vehicle body

PCL's `CropBox` is configured with a negative selection: points **inside** the configured chassis box are removed. This prevents the robot's own body from becoming an obstacle. The crop applies to raw-coordinate clouds, so limits must match the sensor frame and mounting position.

### 4.5 Build clearing evidence

Each raw return within the horizontal range limit is kept. A nonfinite or beyond-range return is replaced by a unit beam direction multiplied by `maxRange`, if that beam index exists in the lookup table. Extra unmatched indices become NaN. The chassis crop then removes self-body points.

This intentionally generates free-space rays in directions where there was no return; dropping those beams would leave stale costmap cells uncleared. It assumes no-return means a valid unobstructed beam, rather than an invalid sensor measurement. Validate that assumption for a real driver. The “one endpoint per beam” property applies before crop/downsampling, not to the final published cloud.

### 4.6 Voxel filtering

A **voxel grid** partitions 3D space into small cubes and reduces points inside each cube. This bounds processing/communication cost and removes duplicates. Obstacle leaf size is hardcoded to 0.05 m in each axis; clearing leaf size is 0.1 m. They are not ROS parameters in this source.

The two reduced clouds are converted back to ROS messages and published with the original header.

## 5. Complete parameter reference

Parameters are startup values. There is no dynamic reconfiguration callback rebuilding beam directions or updating copied member values.

| Parameter | Default | Units and interpretation |
|---|---|---|
| `gradientThresh` | 0.26 | Dimensionless rise/run threshold; increasing rejects shallower surfaces |
| `hMin` | -0.78 | Meters in classification coordinates; minimum candidate height |
| `horizSamples` | 512 | Horizontal beam count |
| `vertSamples` | 16 | Vertical beam count |
| `cropMinX`, `cropMaxX` | -0.90, 0.38 | Self-body box x bounds, meters |
| `cropMinY`, `cropMaxY` | -0.48, 0.48 | Self-body box y bounds, meters |
| `cropMinZ`, `cropMaxZ` | -1.50, 0.50 | Self-body box z bounds, meters |
| `lidarHeight` | 0.88 | Height used in pitch-adjustment transform, meters |
| `maxRange` | 15.0 | Range gate and synthetic clearing-ray length, meters |
| `hAngleMin`, `hAngleMax` | -3.14159, 3.14159 | Horizontal angular bounds, radians |
| `vAngleMin`, `vAngleMax` | -0.25, 0.05 | Vertical angular bounds, radians |
| `use_sim_time` | ROS default false | Use `/clock` when running simulation |

Radians measure angle: pi radians is 180 degrees. A threshold of 0.26 is a slope, not 0.26 radians. Range checks use x/y distance, while synthetic endpoint scale uses a 3D unit vector; recognize that distinction for high-elevation beams.

A proposed YAML profile, if you choose to create one, begins:

```yaml
lidar_processor:
  ros__parameters:
    horizSamples: 512
    vertSamples: 16
    gradientThresh: 0.26
    maxRange: 15.0
```

The package currently has no installed YAML or launch file. The full simulation stack starts the node using defaults. Compare these defaults to `src/sim/steve_description/urdf/steve.urdf` whenever sensor geometry changes.

## 6. Build and run

```bash
# From Self-Drive
source /opt/ros/humble/setup.bash
colcon build --packages-up-to lidar_perception_cpp --cmake-args -DBUILD_TESTING=ON
source install/setup.bash
ros2 run lidar_perception_cpp lidar_processor --ros-args -p use_sim_time:=true
```

For another sensor topic:

```bash
ros2 run lidar_perception_cpp lidar_processor --ros-args \
  -r scan:=/my_lidar/points -r imu:=/my_imu/data \
  -p horizSamples:=512 -p vertSamples:=16 -p use_sim_time:=false
```

Replace counts/angles with the actual driver contract. Do not infer ordering from point count alone. The input must contain XYZ fields convertible by PCL.

For component deployment, use `ros2 component types` to confirm `lidar_perception_cpp/LidarProcessor` registration, then configure a component container in your system launch. Keep standalone and component deployments mutually exclusive on the same topics.

## 7. Integration and validation

First inspect the unprocessed scan in RViz, then obstacle and clearing clouds in the same fixed frame. Verify TF and the sensor mounting direction before tuning gradients. A raw sensor point should appear in the same physical location after selection; pitch compensation must not accidentally be applied twice downstream.

```bash
ros2 topic type /scan
ros2 topic info /scan -v
ros2 topic hz /obstacle_cloud
ros2 topic echo /scan --once --field header --qos-reliability best_effort
ros2 run tf2_ros tf2_echo link_base link_lidar
```

The Nav2 configuration in `mapping_cpp/config/nav2_params.yaml` uses `/obstacle_cloud` for marking and `/clearing_cloud` for clearing. Fusion uses obstacle geometry alongside camera detections. A cloud can be correct while the costmap remains wrong because its observation source uses the wrong frame, height limits, raytrace distance, or QoS.

### Tests to run or add

The package currently registers lint checks only; it has no dedicated algorithm unit tests. `colcon test --packages-select lidar_perception_cpp` does not prove obstacle classification works.

Create a synthetic organized-cloud fixture with known dimensions/angles and test:

| Fixture | Expected observation |
|---|---|
| Flat road | Most road points rejected from obstacle output |
| Vertical wall/box | Supported steep points retained outside chassis crop |
| Self-body points | Removed from both outputs |
| No-return beams | Finite synthetic clearing endpoints where beam lookup exists |
| Beyond-range returns | No obstacle beyond range; clearing endpoint capped |
| Positive/negative pitch | Classification stays appropriate; output raw frame remains consistent |
| Missing IMU | Zero-pitch fallback documented, not claimed equivalent to compensation |
| Wrong ordering/counts | Fixture detects integration mismatch; add explicit input validation |

In simulation, place then remove an obstacle and rotate the vehicle. Confirm stale costmap cells clear in newly observed free space. Measure scan-to-output latency and CPU usage at actual beam rates.

Important improvement areas include dimension/finite-value validation, rejection of nonpositive sample counts/ranges, full IMU validity/freshness checks, synchronization, and extracting classification into a testable helper. The current source checks finite x/z for gradient pairs but does not comprehensively validate every point/component before all calculations. Document or repair the driver contract before real-sensor use.

## 8. Working on the package

Change one stage at a time. Capture the same input scan/IMU sequence, compare outputs before/after, and inspect both marking and clearing behavior. More obstacle points are not necessarily better if they include road/self-body clutter; more clearing rays are not better if invalid beams clear real obstacles.

Read the [mapping guide](../mapping_cpp/DOCUMENTATION.md) for costmap integration, the [vision guide](../vision_cpp/DOCUMENTATION.md) for the complementary camera pipeline, and [interface documentation](../vision_interfaces/DOCUMENTATION.md) for semantic detections. Preserve header timestamps and frame meaning across any optimization.
