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

RViz: display `/parking/path` with fixed frame `odom`.
See [workspace parking instructions](../README.md) for commands, constraints,
manual tests, and reset behavior.
