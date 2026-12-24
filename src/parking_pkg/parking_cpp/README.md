# parking_cpp: C++ parking servers (pull-in, pull-out, parallel)

Everything that talks to ROS 2 is C++. Only the launch files are Python.

    include/parking_cpp/geometry.hpp   footprint / SAT overlap / costmap + line-map checks / inside_distance (no ROS)
    include/parking_cpp/planners.hpp   pull-in generate_path, plan_pull_out, plan_parallel            (no ROS)
    include/parking_cpp/server_base.hpp, src/server_base.cpp   shared node: slots, odom, TF, costmap, hand-off, action
    src/pull_in_server.cpp  src/pull_out_server.cpp  src/parallel_server.cpp
    config/parking.yaml     one parameter file for all three (wildcard /**)
    launch/                 parking_function_test (pull-in), parking_pull_out_test, parking_parallel_test
    trees/                  parking_function.xml (pull-in + parallel), parking_pull_out.xml

## Build
    cp -r parking_cpp <workspace>/src/
    colcon build --packages-select parking_cpp
    source install/setup.bash
    ros2 run parking_cpp test_planners          # ROS-free self test of the three planners

Needs parking_interfaces (PullIn action, ParkingSlotArray), nav2_msgs, tf2_ros. The existing `bt` package (BT executor with the
ParkingRequested / PullIn / ParkingHold nodes) is unchanged.

## Run (same stack as before: Gazebo, vision + mapping_node, mapping.launch.py, lane_path_mux, path_bridge)
    ros2 launch parking_cpp parking_function_test.launch.py  direction:=right   # pull-in
    ros2 launch parking_cpp parking_pull_out_test.launch.py  direction:=left    # pull-out (robot inside the slot)
    ros2 launch parking_cpp parking_parallel_test.launch.py  direction:=right   # parallel

Run only ONE server at a time, and never together with the old Python pull_in_server (same topics).

## Differences from the Python version
* One parameter file; floating-point values must have a decimal point (`1.0`). `stop_margin`, `heading_limit`
  (the 0.35 start-heading tolerance), the nested-duplicate slot filter and `require_lane_idle` are built in.
* `inside_distance()` (old pull_in_geometry.py) was not available, so it is re-implemented: the robot's front stops
  `clearance` before the back line, then `stop_margin` earlier. Adjust `stop_margin` if the final depth differs.
* TF freshness window is now a parameter (`tf_age_min` / `tf_age_max`).
