# PARKING

-> pull in
-> pull out
-> parallel parking

Basically , instead of detecting parking spaces independently from individual frames, accumulate observed white-line points in a common odometry coordinate frame, extract geometric line segments, identify parking-space configurations from those segments, and maintain persistent slot identities over time


   White-Line Point Cloud
            |
 Coordinate Transformation   link_base → odom
            |
    Range Filtering  0.8m - 10m
            |
          ACCUMULATED POINT MAP
                VoxelMap
                   |
                   v
             Map Pruning
                   |
                   v
           Point Extraction
          (Minimum voxel hits)
                   |
                   v
          SEQUENTIAL RANSAC
           Line Extraction
                   |
                   v
          PCA Line Refinement
                   |
                   v
          Segment Gap Splitting
                   |
                   v
          Junction Identification
              & Splitting
                   |
                   v
          PARKING SLOT DETECTION
                   |
           +-------+-------+
           |               |
           v               v
      Complete Slot   Partial Slot
       U-shaped       Two parallel
       3 boundaries   side boundaries
           |               |
           +-------+-------+
                   |
                   v
             Slot Deduplication
                   |
                   v
             SLOT TRACKER
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Matching  Smoothing  Confidence
          |        |        |
          +--------+--------+
                   |
                   v
           TRACKED PARKING SLOTS
                   |
          +--------+---------+
          |        |         |
          v        v         v
       PoseArray  SlotInfo  RViz Markers
## Packages

- `parking_detection`: detector, tracking, detector config/tests, and recorded bag.
- `pull_in`: maneuver action server, geometry, Nav2 config/launch, and maneuver tests.
- `parking_interfaces`: shared messages and action definition.

The detector has no Nav2 dependency. Topics and action names retain `/parking/...`.
Launch detection alone with `ros2 launch parking_detection slot_detector.launch.py`.
The combined `pull_in/parking.launch.py` starts both packages; use
`start_detector:=false` if detection is already running.

## Automatic pull-in

The BT automatically parks in the nearest reachable **complete U-shaped slot with width
at most 4.0 m**, sufficient confidence, and room for the whole robot. Partial
slots and the larger approximately 6.2 m slot are ignored. Availability also
requires a feasible bounded path from the current pose and a fresh costmap;
the BT does not latch merely because a distant slot is visible. The detector publishes
`/parking/tracked_slots` with pose and metadata in one stamped message; its
previous debug outputs remain available.

`/parking/pull_in` (`parking_interfaces/action/PullIn`) freezes the selected
slot, disables lane following, and waits for the path bridge to become idle.
It generates one forward-only path: a bounded straight–arc–straight or cubic approach aligned with
the slot, followed by a straight segment ending fully inside the selected slot.
The front faces into the slot. There is no global route search or reverse entry.

Every sampled footprint is checked against the approach corridor, target slot,
other confirmed complete slots (including large parallel-parking spaces), and a fresh
local costmap. Unknown and out-of-map cells are rejected. The approach is
monotone toward the mouth and cannot loop through neighbouring spaces. If the
configured turn cannot fit from the current pose, the maneuver fails without
sending a driving goal. Detection uncertainty still requires simulation tuning.

The finite path travels as a `nav2_msgs/action/FollowPath` goal:

```
pull_in_server -> /parking/follow_path (lane_path_mux)
               -> /parking/execute_path (path_bridge)
               -> /follow_path (Nav2 controller)
```

The mux blocks lane output while parking; the bridge sends exactly one parking
goal and relays feedback, cancellation and the terminal result. Both keep lane
traffic held after parking until explicitly released. A missing parking-server
heartbeat cancels the maneuver. `/parking/preview_path` shows a feasible candidate before the BT handoff.
`/parking/status` reports readiness, the active phase, or a failure reason.
`/parking/path` is the frozen execution visualization path
in `odom`; it is not the lane topic `/path/selected_centerline` or Nav2 `/plan`.

A dedicated forward-only `ParkingFollowPath` controller uses a 0.20 m/s desired
speed and short lookahead. Its `parking_goal_checker` tolerances match
`pull_in/config/pull_in.yaml` (0.08 m, 0.08 rad). Lane controller tuning is unchanged. The shared progress checker now requires
0.10 m progress per 6 s, so a slow parking approach is not falsely aborted.
During execution the server checks fresh TF/costmap data, path tracking,
footprint boundaries and endpoint overshoot. Violations cancel the action.
Success additionally requires stopped odometry and the actual final pose within
tolerance; a controller success alone is insufficient.

The final inset accounts for the rear footprint, boundary clearance, position
and yaw tolerances. Defaults use front/rear 0.50 m and half-width 0.48 m. Keep
these dimensions synchronized with the controller footprint. Tune the **1.5 m
minimum turning radius** and **3.0 m approach corridor width** to the actual
vehicle and aisle before driving. Detected line boundaries and physical obstacles
remain enforced; do not disable costmap collision checking to force a path.

Build in your normal ROS environment:

```bash
colcon build --packages-select parking_interfaces parking_detection pull_in mapping_cpp lane_change bt
source install/setup.bash
```

Run the usual simulation/hardware, vision, mapping_node, TF and odometry first.
The detector reads `/lane_map/white`; the parking server requires fresh full
`/local_costmap/costmap` messages in `odom`. The mapping config enables
`always_send_full_costmap`. Gazebo publishes odometry on `/odom`; this is now
the default. For an EKF/hardware setup, pass `odom_topic:=/odometry/local` only
if that is the actual publisher. Parking readiness requires fresh odometry. Then run these in separate sourced terminals:

```bash
ros2 launch mapping_cpp mapping.launch.py use_sim_time:=true
ros2 launch lane_change lane_system.launch.py use_sim_time:=true
ros2 run mapping_cpp path_bridge --ros-args -p use_sim_time:=true
ros2 launch pull_in parking.launch.py use_sim_time:=true
ros2 launch bt bt.launch.py use_sim_time:=true
```

Do not duplicate nodes already running. `parking.launch.py` starts detection and
the pull-in server. `start_detector:=false` uses an existing detector. The legacy
planner/navigator launch is now off by default (`start_navigation:=false`);
bounded parking does not use `NavigateToPose`, `ParkingPlanner`, or a Nav2
navigation tree. Restart the mapping controller, mux, bridge, pull-in server and
BT after rebuilding. Use `use_sim_time:=false` consistently on hardware.

For a manual simulation test, leave the main BT stopped, keep the mux and bridge
running, then send:

```bash
ros2 action send_goal /parking/pull_in parking_interfaces/action/PullIn '{slot_id: -1}' --feedback
```

Inspect `/parking/preview_path` and `/parking/path` in RViz (`Fixed Frame: odom`,
Reliable/Transient Local QoS) and the local costmap. Read `/parking/status` for
explicit HANDOFF, WAITING_FOR_STOP, BUILDING_PATH, and execution states.
A rejected maneuver reports its reason instead of searching for a detour.

After success **or failure**, the BT holds with lane following disabled. It does
not retry or drive away automatically. Release the hold with:

```bash
ros2 service call /parking/reset std_srvs/srv/Trigger '{}'
```

Reset is rejected during a maneuver or unconfirmed cleanup. After a successful
reset, lane following resumes and automatic parking rearms only after eligible
slots disappear, avoiding immediate parking in the same visible slot. A timeout
waiting for a Nav2 goal response leaves reset blocked even if that late goal is
subsequently canceled; inspect Nav2 and restart the parking server after verifying
it is idle. Stop/intersection integration is deferred in the main tree.

After sourcing generated interfaces and Nav2 messages, run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src/parking_pkg/parking_detection:src/parking_pkg/pull_in:$PYTHONPATH \
  python3 -m pytest src/parking_pkg/parking_detection/test src/parking_pkg/pull_in/test -q
```

The tests include geometry/footprint checks, server failure and stop checks, and
ROS routing integration using the real mux/bridge with a fake controller on an
isolated DDS domain. Source the built mapping_cpp/lane_change overlay to run the
routing tests. These do not establish vehicle tracking performance: validate the
maneuver in Gazebo before hardware use.

## Preventing lane following from entering a bay

The running `centerline` node is from `path_generation_cpp`. It now prefers a
yellow-divider candidate with at least `yellow_min_span` (2 m) of support
starting within the near field. `yellow_max_gap` (3 m) joins dashed markings.
Conflicting white bay edges are not blended into that candidate. Curved yellow
dividers remain curved; insufficient yellow support retains white-line fallback.
Rebuild `path_generation_cpp` and restart `centerline`/the perception stack to
load this correction. Restart the test on the road before the opening, rather
than inside a bay reached under the previous lane path.

The default `max_width` is 4 m to exclude the approximately 6 m parallel bay.
Automatic selection tries eligible slots in distance order until a checked
approach fits. Explicit slot IDs never silently select a different slot.
Readiness diagnostics include slot-local start coordinates, turning radius,
rejection counts for kinematics/corridor/other bays/costmap, and a rejected
footprint location. Collision checks use lethal cells under the full padded
footprint; inflated centre-position costs are not counted as a second robot
radius. Unknown cells remain blocked.
