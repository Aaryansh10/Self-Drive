#include <cmath>
#include <cstdlib>
#include <iostream>
#include "intersection_cpp/intersection_planner.hpp"

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAIL " << __LINE__ << ": " #expr "\n"; std::exit(1); } } while (0)

int main() {
    nav_msgs::msg::OccupancyGrid map;
    map.info.resolution = 0.1;
    map.info.width = 240;
    map.info.height = 160;
    map.info.origin.position.x = -8.0;
    map.info.origin.position.y = -8.0;
    map.info.origin.orientation.w = 1.0;
    map.data.assign(map.info.width * map.info.height, 0);
    // Two parallel 4-m-apart road boundaries, with the robot initially offset
    // from the right lane's centre. A straight maneuver is longer than the
    // 2-m merge length, so the offset must remain bounded after merging.
    for (int x = 60; x < 180; ++x) {
        map.data[65 * map.info.width + x] = 100;
        map.data[105 * map.info.width + x] = 100;
    }
    intersection::Params params;
    params.min_line_pts = 10;
    intersection::IntersectionPlanner planner(params);
    const auto plan = planner.plan(map, {0.0, 0.0, 0.0}, intersection::Turn::STRAIGHT, 4.0);
    CHECK(plan.success);
    CHECK(plan.path.size() > 50);
    CHECK(std::hypot(plan.path.front().x, plan.path.front().y) < 0.15);
    for (const auto& p : plan.path) CHECK(std::isfinite(p.y) && std::abs(p.y) < 2.0);
    CHECK(std::abs(plan.path.back().y) < 1.0);
    // The function-test profile keeps the stopped robot's lane position and
    // does not introduce a lateral merge before the turn.
    params.align_to_detected_lane_center = false;
    planner.setParams(params);
    const auto anchored = planner.plan(map, {0.0, 0.0, 0.0}, intersection::Turn::LEFT, 4.0);
    CHECK(anchored.success);
    CHECK(std::abs(anchored.path.front().y) < 0.02);
    CHECK(anchored.path.size() > 5);
    CHECK(std::abs(anchored.path[5].y) < 0.1);
    // A fitted road heading that slopes right must not produce an initial
    // rightward path segment for an anchored left turn.
    map.data.assign(map.data.size(), 0);
    for (int x = 60; x < 180; ++x) {
        const int delta = static_cast<int>((x - 80) * -0.2);
        const int right = 65 + delta, left = 105 + delta;
        if (right >= 0 && left < static_cast<int>(map.info.height)) {
            map.data[right * map.info.width + x] = 100;
            map.data[left * map.info.width + x] = 100;
        }
    }
    const auto slanted = planner.plan(map, {0.0, 0.0, 0.0}, intersection::Turn::LEFT, 4.0);
    CHECK(slanted.success);
    CHECK(std::abs(slanted.path.front().yaw) < 0.05);
    for (const auto& p : slanted.path) CHECK(p.y >= -0.01);
    std::cout << "Intersection lane merge remains bounded after merge distance\n";
}
