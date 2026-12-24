// Parallel parking (FIV.3): forward S-curve into a box that lies ALONG the road; final heading parallel to it.
// Serves /parking/pull_in so the existing parking_function.xml tree works unchanged.
#include "parking_cpp/server_base.hpp"

namespace parking {

class ParallelServer : public ParkingServerBase {
 public:
  ParallelServer() : ParkingServerBase("parallel_server", "/parking/pull_in") {
    declare("parallel_min_width", rclcpp::ParameterValue(4.5));
    declare("parallel_max_width", rclcpp::ParameterValue(9.0));
    declare("parallel_min_depth", rclcpp::ParameterValue(1.4));
    declare("parallel_edge_margin", rclcpp::ParameterValue(0.15));
    declare("parallel_offsets", rclcpp::ParameterValue(std::vector<double>{0.0, 0.3, 0.6, 0.9, 1.2}));
  }

 protected:
  Path2 samples_;

  PlanOut compute(const SlotData& slot, double y_target) {
    ParallelParams pr;
    pr.clearance = pd("clearance");
    pr.radius = pd("minimum_turning_radius");
    pr.edge_margin = pd("parallel_edge_margin");
    pr.lane_threshold = pi("lane_threshold");
    pr.spacing = pd("path_spacing");
    const Pose2 start = robot_pose();
    const Grid cost = costmap_grid(), lane = lane_grid();
    return plan_parallel(start, {slot.entrance, slot.width, slot.depth}, y_target, dims(), &cost, &lane, pr);
  }

  Plan select(int slot_id, bool require_path) override {
    const SlotSnapshot snap = snapshot_slots();
    const Pose2 robot = robot_pose();
    const std::string side = ps("target_side");
    std::vector<std::pair<double, SlotData>> cands;
    for (const SlotData& slot : snap.slots) {
      if (slot_id >= 0 && slot.id != slot_id) continue;
      const bool confident = slot.back_seen ? slot.confidence >= pd("min_confidence")
                                            : (pb("allow_partial") && slot.confidence >= pd("partial_min_confidence"));
      if (!(slot.width >= pd("parallel_min_width") && slot.width <= pd("parallel_max_width") &&
            slot.depth >= pd("parallel_min_depth") && confident))
        continue;
      if (side == "left" || side == "right") {
        const double dx = slot.entrance.x - robot.x, dy = slot.entrance.y - robot.y;
        const double lateral = -std::sin(robot.yaw) * dx + std::cos(robot.yaw) * dy;
        if ((side == "left" && lateral < 0.3) || (side == "right" && lateral > -0.3)) continue;
      }
      cands.push_back({std::hypot(slot.entrance.x - robot.x, slot.entrance.y - robot.y), slot});
    }
    if (cands.empty()) {
      char buf[260];
      std::snprintf(buf, sizeof buf, "no eligible PARALLEL slot (side=%s, width %g-%g m, depth>=%g); %zu tracked slots: ",
                    side.c_str(), pd("parallel_min_width"), pd("parallel_max_width"), pd("parallel_min_depth"),
                    snap.slots.size());
      throw std::invalid_argument(std::string(buf) + snap.tracked);
    }
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    const std::vector<double> offsets = get_parameter("parallel_offsets").as_double_array();
    std::string rejected;
    for (const auto& [dist, slot] : cands) {
      (void)dist;
      const double h = wrap(robot.yaw - slot.entrance.yaw);
      const double direction = std::sin(h) >= 0 ? 1. : -1.;
      std::string last;
      for (double offset : offsets) {
        try {
          const PlanOut out = compute(slot, direction * offset);
          Plan plan;
          plan.slot = slot;
          plan.xy_tol = pd("xy_tolerance");
          plan.yaw_tol = pd("yaw_tolerance");
          plan.entrance = pose_stamped(snap.header, slot.entrance);
          plan.inside = pose_stamped(snap.header, out.samples.back());
          if (require_path) preview_pub_->publish(to_path(snap.header, out.samples));
          return plan;
        } catch (const std::exception& e) { last = e.what(); }
      }
      rejected += (rejected.empty() ? "" : "; ") + std::string("slot ") + std::to_string(slot.id) + ": " + last;
    }
    throw std::invalid_argument("no reachable parallel slot; " + rejected);
  }

  nav_msgs::msg::Path make_path(const Plan& plan, bool publish) override {
    // plan.inside is the frozen final pose; re-plan from the settled pose to exactly that y.
    const double y_target = local({plan.inside.pose.position.x, plan.inside.pose.position.y}, plan.slot.entrance).y;
    const PlanOut out = compute(plan.slot, y_target);
    nav_msgs::msg::Path path = to_path(plan.inside.header, out.samples);
    if (publish) {
      RCLCPP_INFO(get_logger(), "parallel plan: %s", out.info.c_str());
      samples_ = out.samples;
      path_pub_->publish(path);
    }
    return path;
  }

  void monitor() override {
    const Pose2 actual = robot_pose();
    costmap_grid();
    double best = 1e300;
    for (const Pose2& p : samples_) best = std::min(best, std::hypot(actual.x - p.x, actual.y - p.y));
    if (best > pd("max_tracking_error")) throw std::runtime_error("parking path tracking error; canceling");
  }
};

}  // namespace parking

int main(int argc, char** argv) { return parking::run_server<parking::ParallelServer>(argc, argv); }
