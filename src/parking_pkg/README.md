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

The BT automatically parks in the nearest **complete U-shaped slot with width
at most 4.0 m**, sufficient confidence, and room for the whole robot. Partial
slots and the larger approximately 6.2 m slot are ignored. The detector publishes
`/parking/tracked_slots` with pose and metadata in one stamped message; its
previous debug outputs remain available.

`/parking/pull_in` (`parking_interfaces/action/PullIn`) freezes the selected
geometry, waits for `/lane_follow/idle`, and sends two sequential
`NavigateToPose` goals: entrance centre facing outward, then the fully-inside
pose with the same outward heading (reverse entry). Feedback has status `RUNNING` and a phase; the terminal result is `SUCCESS`
or `FAILED`. Cancellation propagates to Nav2. Final success requires fresh
odometry showing stopped motion and TF showing arrival within pose tolerances.

The final inset is based on the front footprint extent, boundary clearance,
position tolerance, and yaw tolerance. Width and depth must accommodate the
entire footprint with those margins. Defaults match the current mapping
footprint: front/rear 0.50 m, half-width 0.48 m, clearance 0.15 m, position
allowance 0.20 m and yaw allowance 0.10 rad. Keep these parameters synchronized
with the actual robot and controller goal checker. Detection is geometric;
Nav2 obstacle sources must still cover obstacles inside and approaching the slot.

Build in your normal ROS environment with the existing BT and Nav2 dependencies:

```bash
colcon build --packages-select parking_interfaces parking_detection pull_in mapping_cpp bt
source install/setup.bash
ros2 launch pull_in parking.launch.py use_sim_time:=true
ros2 launch bt bt.launch.py use_sim_time:=true
```

Run the existing mapping/controller, path bridge, perception, TF, and odometry
stack as usual. Do not also launch the old standalone slot detector. The parking
launch adds a planner and navigator because `mapping.launch.py` supplies only
the controller and velocity smoother. Use `start_navigation:=false` when those
servers already exist; the existing planner must then provide `ParkingPlanner`
and the controller must provide `ParkingFollowPath` / `goal_checker`.

The parking planner uses reverse-capable Reeds–Shepp Hybrid-A* with a configurable
**1.5 m turning radius** in `pull_in/config/parking_navigation.yaml`. Set this to
the vehicle's actual minimum turning radius before driving. It uses the mapping
costmap's obstacle sources and footprint, with a rolling global window in odom.
There are no spin/reverse recovery actions. The dedicated `ParkingFollowPath` controller enables reversing at 0.3 m/s;
lane following retains its forward-only `FollowPath` controller. The entrance may involve a brief stop before entry.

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

Validation in the development environment: 15 tests passed, parking interfaces
and both Python packages built, and the modified path bridge compiled separately.
Full BT compilation requires `behaviortree_cpp`, which was unavailable in this
environment. End-to-end navigation still needs a simulation/vehicle test.
