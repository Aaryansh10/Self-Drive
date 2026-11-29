# pull_in

Two-goal reverse-in parking action server (front facing the open end) consuming `/parking/tracked_slots` from
`parking_detection`. Shared messages and actions live in `parking_interfaces`.

```bash
ros2 launch pull_in parking.launch.py use_sim_time:=true
```

This starts detection and the parking navigation servers too. Use
`start_detector:=false` and/or `start_navigation:=false` when already running.
The mapping controller/path bridge and BT are launched separately.
See [workspace parking instructions](../README.md) for build, tuning, and reset.
