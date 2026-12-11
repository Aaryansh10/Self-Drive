# Vision interfaces: the shared detection contract

Reviewed against the message definitions and producers/consumers in this checkout on 11 December 2026.


## Contents

- [1. Why this package exists](#1-why-this-package-exists)
- [2. File structure](#2-file-structure)
- [3. Every field explained](#3-every-field-explained)
- [4. Where messages flow](#4-where-messages-flow)
- [5. Current producer differences you must understand](#5-current-producer-differences-you-must-understand)
- [6. Dependencies and build](#6-dependencies-and-build)
- [7. Minimal publisher example](#7-minimal-publisher-example)
- [8. Interface changes and compatibility](#8-interface-changes-and-compatibility)
- [9. Testing and debugging checklist](#9-testing-and-debugging-checklist)

## 1. Why this package exists

ROS programs communicate through typed messages. Both sender and receiver must agree on fields, types, and meanings. `vision_interfaces` defines the detection messages used by camera vision, fusion, in-lane filtering, and stopping/intersection logic.

This package contains no detector, subscribers, executable node, model weights, or ROS parameters. Building it generates language bindings. For example, the same definition becomes a C++ struct and a Python class, allowing C++ and Python nodes to exchange detections.

The important distinction is **format versus validity**: a message can be perfectly valid ROS data while containing no valid depth or authenticity information. A zero value is not evidence that an object is zero meters away.

## 2. File structure

| File | Role |
|---|---|
| `msg/Detection2D.msg` | Fields for one image detection and optional downstream enrichment |
| `msg/DetectionArray.msg` | Shared header plus a variable-length list of detections |
| `CMakeLists.txt` | Calls `rosidl_generate_interfaces` for both messages and exports runtime dependency |
| `package.xml` | Declares dependencies and membership in `rosidl_interface_packages` |

**rosidl** is ROS's interface-generation system. Generated files belong in build/install outputs; never maintain them by hand.

## 3. Every field explained

### Detection2D

| Field/type | Meaning and units | Producer/consumer caveat |
|---|---|---|
| `class_id: int32` | Numeric label index | Model-specific, not a universal object enum |
| `class_name: string` | Semantic label used by class rules | Exact spelling matters: `pedestrian` differs from `pedestrians` |
| `score: float32` | Detector confidence | Not a calibrated probability unless the model/producer guarantees that |
| `x1,y1,x2,y2: float32` | Image-box corners in pixels | Identify whether coordinates refer to model-sized or original image |
| `is_in_lane: bool` | Upstream lane-membership decision | False can be default/uncomputed, not proven outside the lane |
| `is_stop_sign: bool` | Sign-related semantic flag | Must agree with class/authenticity policy across producers |
| `sign_real_prob: float32` | Intended real-sign authenticity score | Default zero does not represent a completed classifier assessment |
| `distance: float32` | Downstream target distance, meters | For signs this can be stop-line distance, not physical sign-pole distance |
| `n_pts: uint32` | Supporting depth/geometry point count | Interpretation depends on fusion method; zero is not necessarily a LiDAR failure |
| `depth_valid: bool` | Whether depth enrichment is valid | Check before using distance/position |
| `position: geometry_msgs/Point` | Three floating-point spatial coordinates | No per-detection frame field: producer must document coordinate meaning |

Bounding boxes are image coordinates, while `position` is spatial geometry. A single array header cannot transform one into the other. Camera calibration and the image size are needed to project box rays into 3D.

### DetectionArray

| Field | Meaning |
|---|---|
| `header: std_msgs/Header` | `stamp` and `frame_id` shared by the batch |
| `detections: vision_interfaces/Detection2D[]` | Zero or more detections |

An empty array with a fresh timestamp means the producer processed an observation and found nothing to report. No messages means absence of observations. Safety consumers must distinguish those states.

## 4. Where messages flow

```text
vision_cpp/vision_node OR vision_py/vision
              /detections
                   |
          lidar_cam_fusion/fusion_node
              /detections_depth
                   |
                 in_lane_filter
              /detections_lane
                /          \
       obstacle_memory    stop server + BT live lane checks
              |
       /tracked_obstacles  (a DIFFERENT message package/type)
              |
             BT obstacle decision

/detections_depth + /pc_stopline -> BT IntersectionInput
```

Topic names are conventions chosen by nodes, not hardcoded by this interface package. QoS is also chosen by each publisher/subscriber. See [vision_cpp](../vision_cpp/DOCUMENTATION.md), [vision_py](../vision_py/DOCUMENTATION.md), and `../lidar_cam_fusion/src/` for actual implementation.

`fusion_interfaces/msg/TrackedObstacleArray` carries persistent IDs, base/world positions, range, and hit counts. It cannot be substituted for DetectionArray just because both describe obstacles. The main BT tracked subscription expects the tracked type; live lane/sign subscriptions expect DetectionArray.

## 5. Current producer differences you must understand

### C++ vision

`vision_cpp/src/vision_node.cpp` publishes detection boxes in model-input coordinates and uses a header with the input image timestamp but `ground_frame` as frame ID. Its sign OCR changes class names to `stop_sign` or `unknown`, and can assign IDs beyond the original five model labels. Confirmed OCR verdicts set `is_stop_sign=true` and `sign_real_prob=1`; all other verdicts reset these fields to false/zero. This is a binary verdict, not calibrated confidence.

Consequently, seeing `class_name='stop_sign'` does not prove every consumer expecting an authenticity score will accept it. The detection producer and BT intersection input need an explicit agreement. The message definition alone cannot enforce it.

### Python vision

The main Python node similarly fills class/score/box fields, uses a ground-frame header, and leaves enrichment fields at defaults. It does not run the C++ OCR worker. Model architecture support for a sign-authenticity head does not mean the active ROS callback invokes it.

### Fusion and frame semantics

Fusion enriches depth and may normalize sign names/flags. For sign targets, distance and position can come from the road stop line rather than the detected sign's image ray. Its output header can use the camera frame. Review `depth_estimator.cpp` together with `bt/intersection_input.hpp` before assuming that constructing `(distance,0,0)` in the header frame is correct for every producer.

The type does not encode whether distance is Euclidean range, forward distance, or stop-line target distance. Preserve the consumer contract when modifying it; consider documenting or separating these concepts in a future interface revision.

## 6. Dependencies and build

Build requirements: `ament_cmake`, `rosidl_default_generators`, `std_msgs`, and `geometry_msgs`. Runtime generated bindings require `rosidl_default_runtime`. The manifest also lists ament lint test dependencies.

```bash
# From Self-Drive
source /opt/ros/humble/setup.bash
colcon build --packages-select vision_interfaces
source install/setup.bash
ros2 interface show vision_interfaces/msg/Detection2D
ros2 interface show vision_interfaces/msg/DetectionArray
```

There is no `ros2 run vision_interfaces ...` command because there is no executable.

To use it in another C++ package, declare `<depend>vision_interfaces</depend>` in `package.xml`, call `find_package(vision_interfaces REQUIRED)`, and add it to the executable's ament dependencies. Include:

```cpp
#include "vision_interfaces/msg/detection2_d.hpp"
#include "vision_interfaces/msg/detection_array.hpp"
```

Python imports are:

```python
from vision_interfaces.msg import Detection2D, DetectionArray
```

Source the overlay in every terminal. If Python cannot import a field recently added to the `.msg`, you may be using an older installed binding or an unsourced environment.

## 7. Minimal publisher example

This illustrates construction, timestamps, and explicit validity. It is a synthetic raw detection, **not** proof of valid depth or a full BT trigger. Run in an isolated ROS domain or remap its topic to avoid mixing it with real perception.

```python
import rclpy
from rclpy.node import Node
from vision_interfaces.msg import Detection2D, DetectionArray

class Fixture(Node):
    def __init__(self):
        super().__init__('detection_fixture')
        self.pub = self.create_publisher(DetectionArray, '/fixture/detections', 10)
        self.timer = self.create_timer(0.1, self.publish_sample)

    def publish_sample(self):
        batch = DetectionArray()
        batch.header.stamp = self.get_clock().now().to_msg()
        batch.header.frame_id = 'camera_optical_frame'  # fixture's declared convention
        d = Detection2D()
        d.class_id = 0
        d.class_name = 'barrel'
        d.score = 0.95
        d.x1, d.y1, d.x2, d.y2 = 100.0, 100.0, 180.0, 220.0
        d.depth_valid = False
        batch.detections = [d]
        self.pub.publish(batch)

def main():
    rclpy.init()
    node = Fixture()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

Adapt frame, image dimensions, clock mode, and topic to a documented fixture. Never set `depth_valid=True` merely to satisfy a consumer: supply consistent geometry and timestamped TF as well.

## 8. Interface changes and compatibility

1. Identify every producer and consumer with `rg 'Detection2D|DetectionArray|sign_real_prob|depth_valid' src`.
2. Write the proposed meaning, units, validity rules, and frame convention before changing fields.
3. Edit `.msg` definitions and update all relevant producers/consumers.
4. Rebuild the interface and dependent packages, then restart all communicating processes with the same definitions.
5. Test serialization, empty arrays, default/invalid values, actual geometry, and consumer decisions.
6. Record the interface revision alongside bags and models; old bags/installed nodes may not match the new type.

Do not retain a field with a new meaning silently. For example, changing box coordinates from model pixels to camera pixels without updating fusion breaks distance estimation while messages still deserialize successfully.

Default numeric fields are zero and booleans false. Validate finite distances/probabilities, supported class IDs, ordered/in-bounds boxes, and nonnegative timestamps as appropriate. A producer must not reuse mutable messages without resetting fields whose meaning changes between detections.

## 9. Testing and debugging checklist

No behavioral tests are registered by the interface CMake itself. Compilation proves generated types can be built, not that producers use them consistently.

```bash
ros2 topic type /detections
ros2 topic info /detections -v
ros2 topic echo /detections --once
ros2 topic echo /detections_depth --once
ros2 topic echo /detections_lane --once
```

Check class spelling/ID changes, pixel coordinate domain, header age/frame, depth validity, and whether enrichment survives each stage. For signs, test real, decoy, unreadable, and too-small cases separately. For pedestrians, test fresh empty observations versus stopped publication. For cross-language changes, send a C++-constructed message to Python and vice versa.

A useful contract test stores a known image/calibration/TF/stop-line fixture and asserts the meaning of every enriched field at the pipeline boundary. This catches errors that a raw message echo or package build cannot detect.
