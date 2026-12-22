# 2026 Self Drive function tests involving stops

These trees implement the stop-related sequences in Appendix B of `2026rules.pdf`
(printed pages 29–43). They run independently; `trees/main.xml` remains the full-course
entry point. Parking maneuver implementations live on a separate branch and must be
merged before using the three parking integration tails below.

| Rulebook test | XML | Sequence / endpoint |
|---|---|---|
| FII.1 Stop Sign Detection, p.29 | `fii_1_stop_sign_detection.xml` | Hold stationary while the perception GUI classifies three real/fake signs. No stop-line maneuver. |
| FIII.1 Lane Keeping, p.30 | `fiii_1_lane_keeping.xml` | Stop at verified sign's line → straight intersection → terminal barrel stop. |
| FIII.2 Left Turn, p.31 | `fiii_2_left_turn.xml` | Stop at verified sign's line → left intersection → terminal barrel stop. |
| FIII.3 Right Turn, p.32 | `fiii_3_right_turn.xml` | Stop at verified sign's line → right intersection → terminal barrel stop. |
| FIV.1 Pull Out, p.33 | `fiv_1_pull_out_stop_tail.xml` | **Integration tail only:** after successful pull-out, follow lane to terminal barrel stop. |
| FIV.2 Pull In, p.34 | `fiv_2_pull_in_stop_tail.xml` | **Integration tail only:** after parking reports success inside the box, latch standstill. |
| FIV.3 Parallel Parking, p.35 | `fiv_3_parallel_stop_tail.xml` | **Integration tail only:** after parking reports success inside the box, latch standstill. |
| FV.1 Static Pedestrian, p.36 | `fv_1_static_pedestrian.xml` | Stop 5–7 ft before mannequin and remain stopped, even while it remains in lane. |
| FV.2 Dynamic Pedestrian, p.37 | `fv_2_dynamic_pedestrian.xml` | Stop 5–7 ft before mannequin → wait for fresh, continuous lane clearance → continue → terminal barrel stop. |
| FV.3 Pedestrian Lane Changing, p.38 | `fv_3_pedestrian_lane_change.xml` | Change lane around the designated stationary mannequin → terminal barrel stop. |
| FV.4 Obstacle Lane Changing, p.39 | `fv_4_obstacle_lane_change.xml` | Change lane around first in-lane barrel → stop at a different endpoint barrel. |
| FVI.1 Curved Lane Keeping, p.40 | `fvi_1_curved_lane_keeping.xml` | Follow selected curved lane → terminal barrel stop. |
| FVI.2 Curved Lane Changing, pp.41–42 | `fvi_2_curved_lane_change.xml` | Change lane around first in-lane barrel on curve → terminal stop at next barrel. |
| FVII.1 Pothole, p.43 | `fvii_1_pothole.xml` | Change lane around pothole → terminal barrel stop. |

FI.1 and FI.2 are GUI detection tests, with no commanded stopping maneuver in their
test scripts, so they are not duplicated here. Qualification tests in Appendix A
are not Appendix B function tests.

## Run one independent test

Rebuild **all users of Stop.action** because its goal now includes `terminal_stop`:

```bash
colcon build --packages-select stop_interfaces stop_action bt
source install/setup.bash
ros2 launch bt function_test.launch.py test:=fv_2_dynamic_pedestrian use_sim_time:=true
```

The launch starts the BT, stop server and existing intersection server. Run the
vision/depth/lane perception, obstacle tracking, odometry, lane system, path bridge,
Nav2, and (where needed) lane-change server separately. Do not also run `bt.launch.py`
or another stop server. The stop server must remain the sole `/cmd_vel` publisher;
path following sends `/cmd_vel_drive`. Start the launch only when the judge authorizes
the run; there is no start-button interface in this package.

The existing intersection action interface is reused. The intersection branch can
replace its implementation without changing these sequences. The two lanes and four
curve variants use the lane system's selected initial lane and perceived centerlines;
they do not need duplicate XMLs.

`test` is a required launch argument and accepts only the eleven standalone trees.
Parking tails are intentionally excluded: they do not perform parking, determine
whether the robot is in a box, or select the judge's parking direction. On the parking
branch, include the relevant XML and call its named BehaviorTree **after** the parking
action successfully completes. For FIV.1, enable barrel stops on the stop server. For
FIV.2/FIV.3, the parking controller must stop issuing motion before handing over.

FII.1 holds the robot stationary; the perception GUI must independently display the
extracted sign and `Stop Sign` / `Unknown` for all three judge-selected signs. The BT
does not implement the GUI or automatically score classifications.

## Stop and stage semantics

- Pedestrian gap: 1.524–2.1336 m (5–7 ft), target 1.8288 m.
- Stop-line gap: 0.05–0.30 m, target 0.175 m, existing two-second dwell before traversal.
- Barrel gap: 0.15–0.9144 m (positive clearance, at most 3 ft), target 0.5322 m.
- Gaps are from the front bumper. Calibrate `sensor_to_front_offset` and confirm
  perception reports distance to the relevant surface. Stop signs carry their
  associated stop-line distance, not distance to the signpost.
- `ConfigureTestStage` sets stage-specific rules once. Stop stages acquire their
  targets inside 6 m; approach/braking remains the stop server's responsibility.
  Lane-change stages also dispatch inside 6 m so the controller has room to complete
  the transition in the rulebook's 13–10 ft window (3.9624–3.048 m). That completion
  window must be validated/tuned in the lane-change implementation, which currently
  ignores the goal's distance/speed fields.
- A stage advances only after its target action reports success. Unrelated pedestrian
  stops do not advance it. Failed actions retry on later ticks. Accepted stops persist
  through brief perception loss. Lane-change and intersection success are supplied
  by their respective action servers, not inferred from disappearance of an obstacle.
- Handled obstacle IDs/spatial memory survive stage changes, so the barrel just
  bypassed cannot immediately become the finish target. Starting markers behind the
  vehicle and barrels outside the lane are not intended finish targets. Barrel goals
  additionally require a fresh matching in-lane depth observation.
- FV.3 explicitly treats the designated stationary mannequin as a lane-change
  target, as its script requires. Other stages retain pedestrian-stop priority.
  Use this tree only for that controlled static-mannequin setup.
- FV.2's setup calls the endpoint **Barrel 3**, but script step 10 says **Barrel 2**.
  This implementation follows the setup: the occluding barrel is in the adjacent
  lane; the finish is the next in-lane barrel after pedestrian clearance.
- Terminal stops report success only if standstill is within the configured gap;
  an out-of-window terminal stop reports failure and still holds zero. Static
  pedestrian completion does not wait for mannequin removal. A `hold` goal brakes
  immediately without claiming any measured obstacle/parking distance.
- After a terminal stop, the server rejects further goals and suppresses drive
  passthrough until it is restarted for a new run. `FinishedTest` disables lane
  following and stays RUNNING, preventing the executor from restarting a completed
  sequence. Restart the function-test launch between attempts.
- `allow_barrel_stops` defaults to false and is enabled only by the function-test
  launch. Full-course class rules still treat barrels as lane-change obstacles.

These are execution trees, not an automatic competition scoring system. Set and
validate cruising speed in the path-following controller: FV.1 and FVII.1 require
4–5 mph (1.788–2.235 m/s); FV.2–FV.4 and FVI.1–FVI.2 require 3–5 mph
(1.341–2.235 m/s). Controller speed, lane containment, maneuver completion distances,
GUI correctness and physical braking accuracy still need simulation/course validation.
The configured stop profile maximum of 2.2 m/s is a diagnostic bound, not a cruise
speed controller.

## Regression checks

```bash
ctest --test-dir build/bt -R '^(test_function_tests|test_intersection|test_decision|stop_line_geometry)$' --output-on-failure
python3 src/stop_action_ws/stop_action/test/check_stop_server.py
python3 src/stop_action_ws/stop_action/test/check_terminal_stop.py
```

The C++ checks parse every XML using BehaviorTree.CPP and exercise stage order,
turn direction, terminal goal fields, action failure/retry, perception dropout,
pedestrian preemption, and retaining handled barrel memory. The live ROS checks
exercise default barrel rejection, endpoint validation, static-pedestrian completion,
and actuator hold after terminal success or out-of-window failure. They do not
replace a moving-vehicle stopping-distance test.
