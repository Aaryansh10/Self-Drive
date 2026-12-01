# pull_in

Bounded forward pull-in action server consuming `/parking/tracked_slots`.
Generates a checked, finite parking path and sends it through the lane mux and
path bridge to Nav2's controller. The vehicle finishes facing into the slot.

```bash
ros2 launch pull_in parking.launch.py use_sim_time:=true
```

Starts detection and the pull-in server; the legacy pose planner/navigator is
disabled by default. Use `start_detector:=false` when detection already runs.
The mapping controller, `lane_system` mux, path bridge, TF/odometry, and lane map
must be running separately. Start the main BT last for automatic triggering.

Gazebo odometry defaults to `/odom`; override with `odom_topic:=...` for other stacks.
RViz: display `/parking/preview_path` and `/parking/path` with fixed frame `odom`.
Read `/parking/status` to distinguish readiness, handoff, stopping and execution.
See [workspace parking instructions](../README.md) for commands, constraints,
manual tests, and reset behavior.

Costmap input uses volatile durability so it matches both volatile and
transient-local Nav2 publishers. Full grids must still arrive regularly;
`mapping_cpp/config/nav2_params.yaml` enables `always_send_full_costmap`.
`Parking not ready: no local costmap received` indicates an input/subscription
problem, while `last full grid received ... ago` indicates stale updates.
Neither condition should be bypassed to force a parking attempt.

`robot_tilt_tolerance` allows small suspension roll/pitch (default 0.15 rad)
when projecting robot TF to yaw. Slot and map orientations remain strictly
planar. Rejection messages identify the pose source and the configured slot
width limit; `/parking/available` stays false until those checks pass.
