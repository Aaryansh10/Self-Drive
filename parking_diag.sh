#!/usr/bin/env bash
# One-shot parking diagnostics.  Usage (sim + detector + pull_in_server + BT running):
#   source install/setup.bash && bash parking_diag.sh 2>&1 | tee parking_diag.txt
# Then paste parking_diag.txt  +  the last "Parking not ready:" lines from the pull_in_server terminal.
sec() { printf '\n=== %s ===\n' "$*"; }

sec "1. nodes (look for DUPLICATES of pull_in_server / slot_detector)"
ros2 node list 2>&1 | grep -E "pull_in|slot_detector|/bt|path_bridge|lane_path_mux|controller_server|local_costmap" 

sec "2. parking status and availability (green detection alone does not mean a reachable path)"
timeout 5 ros2 topic echo /parking/status --once --qos-durability transient_local 2>&1
timeout 5 ros2 topic echo /parking/available --once 2>&1 | head -5

sec "3. slots reaching the server: rate, frame, stamp, content"
timeout 6 ros2 topic hz /parking/tracked_slots 2>&1 | tail -4
timeout 5 ros2 topic echo /parking/tracked_slots --once 2>&1
ros2 topic info /parking/tracked_slots -v 2>&1 | grep -E "Node name|Reliability|Durability|Publisher count"

sec "4. clocks: all parking nodes must agree on use_sim_time"
for n in /pull_in_server /slot_detector /bt /path_bridge /lane_path_mux /controller_server; do
  printf '%s: ' "$n"; ros2 param get "$n" use_sim_time 2>&1 | head -1
done

sec "5. local costmap (needs: odom frame, FULL grid published, big enough for the whole maneuver)"
timeout 5 ros2 topic echo /local_costmap/costmap --once --no-arr 2>&1 | head -30
for k in width height resolution rolling_window always_send_full_costmap update_frequency publish_frequency; do
  printf '%s: ' "$k"; ros2 param get /local_costmap/local_costmap "$k" 2>&1 | head -1
done
ros2 topic info /local_costmap/costmap -v 2>&1 | grep -E "Node name|Reliability|Durability"

sec "6. odometry + TF the server uses"
timeout 4 ros2 topic hz /odom 2>&1 | tail -2
timeout 4 ros2 run tf2_ros tf2_echo odom link_base 2>&1 | head -8

sec "7. Nav2 plugin ids"
ros2 param get /controller_server controller_plugins 2>&1 | head -2
ros2 param get /controller_server goal_checker_plugins 2>&1 | head -2

sec "8. WHAT I STILL NEED BY HAND"
echo "Copy the last few lines containing 'Parking not ready:' from the pull_in_server terminal."
echo "Also copy the FAILED message from /parking/status or the pull_in_server terminal."
