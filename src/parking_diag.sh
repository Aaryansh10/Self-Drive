#!/usr/bin/env bash
# One-shot parking diagnostics (v2: every command has a timeout, adds /odom vs /clock check).
# Usage (sim + detector + pull_in_server running):
#   source install/setup.bash && bash parking_diag.sh 2>&1 | tee parking_diag.txt
sec() { printf '\n=== %s ===\n' "$*"; }

sec "1. nodes (look for DUPLICATES)"
timeout 8 ros2 node list 2>&1 | grep -E "pull_in|slot_detector|/bt|path_bridge|lane_path_mux|controller_server|local_costmap"

sec "2. /parking/available"
timeout 5 ros2 topic echo /parking/available --once 2>&1 | head -3

sec "3. clocks: parameter use_sim_time per node (a hang here = that node's executor is stuck -> restart it)"
for n in /pull_in_server /slot_detector /bt /path_bridge /lane_path_mux /controller_server; do
  printf '%s: ' "$n"; timeout 4 ros2 param get "$n" use_sim_time 2>&1 | head -1; echo
done

sec "4. ODOMETRY vs SIM CLOCK  (stamps must agree within ~0.5 s)"
echo "--- /clock"; timeout 4 ros2 topic echo /clock --once 2>&1 | head -4
echo "--- /odom header"; timeout 4 ros2 topic echo /odom --once --field header 2>&1 | head -8
echo "--- /odom rate (reliable sub)"; timeout 5 ros2 topic hz /odom 2>&1 | tail -2
echo "--- /odom rate (best_effort sub)"; timeout 5 ros2 topic hz /odom --qos-reliability best_effort 2>&1 | tail -2
echo "--- /odom endpoints"; timeout 5 ros2 topic info /odom -v 2>&1 | grep -E "Node name|Reliability|Durability|Publisher count|Subscription count"

sec "5. slots reaching the server"
timeout 6 ros2 topic hz /parking/tracked_slots 2>&1 | tail -3
timeout 5 ros2 topic echo /parking/tracked_slots --once --no-arr 2>&1 | head -12

sec "6. local costmap (odom frame, full grid, big enough for the whole maneuver)"
timeout 5 ros2 topic echo /local_costmap/costmap --once --no-arr 2>&1 | head -24
for k in width height resolution rolling_window always_send_full_costmap publish_frequency; do
  printf '%s: ' "$k"; timeout 4 ros2 param get /local_costmap/local_costmap "$k" 2>&1 | head -1; echo
done

sec "7. TF the server uses"
timeout 4 ros2 run tf2_ros tf2_echo odom link_base 2>&1 | head -8

sec "8. Nav2 plugin ids"
timeout 5 ros2 param get /controller_server controller_plugins 2>&1 | head -2
timeout 5 ros2 param get /controller_server goal_checker_plugins 2>&1 | head -2

sec "9. BY HAND: paste the last 'Parking not ready:' lines from the pull_in_server terminal".gitignore
