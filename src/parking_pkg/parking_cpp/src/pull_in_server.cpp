// Perpendicular pull-in (FIV.2). Same behaviour as the former Python pull_in_server.
#include "parking_cpp/server_base.hpp"

namespace parking {

class PullInServer : public ParkingServerBase {
 public:
  PullInServer() : ParkingServerBase("pull_in_server", "/parking/pull_in") {
    declare("stop_margin", rclcpp::ParameterValue(0.40));   // stop this far before the deepest allowed position
  }

 protected:
  struct Maneuver {
    Path2 samples;
    SlotRect target;
    Pose2 start;
    std::vector<SlotRect> others;
  };
  Maneuver m_;

  std::vector<SlotRect> neighbours(const SlotSnapshot& snap, const SlotData& slot) {
    std::vector<SlotRect> others;
    const SlotRect target{slot.entrance, slot.width, slot.depth};
    for (const SlotData& o : snap.slots) {
      if (o.id == slot.id || !o.back_seen || o.confidence < pd("min_confidence")) continue;
      const double cx = o.entrance.x + o.depth / 2 * std::cos(o.entrance.yaw);
      const double cy = o.entrance.y + o.depth / 2 * std::sin(o.entrance.yaw);
      const Pt l = local({cx, cy}, target.origin);
      if (l.x > 0 && l.x < target.depth && std::abs(l.y) < target.width / 2) continue;   // duplicate of the target
      others.push_back({o.entrance, o.width, o.depth});
    }
    return others;
  }

  Plan select(int slot_id, bool require_path) override {
    const SlotSnapshot snap = snapshot_slots();
    const Pose2 robot = robot_pose();
    const std::string side = ps("target_side");
    struct Cand { double dist; SlotData slot; double distance; };
    std::vector<Cand> cands;
    for (const SlotData& slot : snap.slots) {
      if (slot_id >= 0 && slot.id != slot_id) continue;
      bool confident;
      if (slot.back_seen) confident = slot.confidence >= pd("min_confidence");
      else confident = pb("allow_partial") && slot.depth >= pd("min_partial_depth") &&
                       slot.confidence >= pd("partial_min_confidence");
      if (!(slot.width > 0 && slot.width <= pd("max_width") && confident)) continue;
      if (side == "left" || side == "right") {   // judge-selected side, relative to the robot heading
        const double dx = slot.entrance.x - robot.x, dy = slot.entrance.y - robot.y;
        const double lateral = -std::sin(robot.yaw) * dx + std::cos(robot.yaw) * dy;   // + = left
        if ((side == "left" && lateral < 0.3) || (side == "right" && lateral > -0.3)) continue;
      }
      double distance;
      try {
        distance = inside_distance(slot.width, slot.depth, pd("robot_front"), pd("robot_rear"),
                                   pd("robot_half_width"), pd("clearance"), pd("xy_tolerance"), pd("yaw_tolerance"));
      } catch (const std::invalid_argument&) { continue; }
      distance = std::max(distance - pd("stop_margin"), pd("robot_rear") + 0.3);
      cands.push_back({std::hypot(slot.entrance.x - robot.x, slot.entrance.y - robot.y), slot, distance});
    }
    // the same bay can be reported twice (cut at a cross-line): keep the deeper version
    std::vector<Cand> kept;
    for (const Cand& c : cands) {
      bool nested = false;
      for (const Cand& o : cands) {
        if (o.slot.id == c.slot.id) continue;
        const double dx = o.slot.entrance.x - c.slot.entrance.x, dy = o.slot.entrance.y - c.slot.entrance.y;
        const double lateral = -std::sin(c.slot.entrance.yaw) * dx + std::cos(c.slot.entrance.yaw) * dy;
        if (std::abs(lateral) < 0.5 * std::min(c.slot.width, o.slot.width) && o.slot.depth > c.slot.depth + 0.5)
          nested = true;
      }
      if (!nested) kept.push_back(c);
    }
    if (kept.empty()) {
      char buf[300];
      std::snprintf(buf, sizeof buf,
                    "no eligible slot (side=%s, width<=%g m, full conf>=%g or partial depth>=%g conf>=%g); %zu "
                    "tracked slots: ",
                    side.c_str(), pd("max_width"), pd("min_confidence"), pd("min_partial_depth"),
                    pd("partial_min_confidence"), snap.slots.size());
      throw std::invalid_argument(std::string(buf) + snap.tracked);
    }
    std::sort(kept.begin(), kept.end(), [](const Cand& a, const Cand& b) { return a.dist < b.dist; });
    std::string rejected;
    for (const Cand& c : kept) {
      Plan plan;
      plan.slot = c.slot;
      plan.xy_tol = pd("xy_tolerance");
      plan.yaw_tol = pd("yaw_tolerance");
      plan.entrance = pose_stamped(snap.header, c.slot.entrance);
      plan.inside = pose_stamped(snap.header, {c.slot.entrance.x + c.distance * std::cos(c.slot.entrance.yaw),
                                               c.slot.entrance.y + c.distance * std::sin(c.slot.entrance.yaw),
                                               c.slot.entrance.yaw});
      if (require_path) {
        try {
          preview_pub_->publish(make_path(plan, false));
        } catch (const std::exception& e) {
          rejected += (rejected.empty() ? "" : "; ") + std::string("slot ") + std::to_string(c.slot.id) + ": " + e.what();
          continue;
        }
      }
      return plan;
    }
    throw std::invalid_argument("no reachable eligible slot; " + rejected);
  }

  nav_msgs::msg::Path make_path(const Plan& plan, bool publish) override {
    const Pose2 start = robot_pose();
    const SlotRect target{plan.slot.entrance, plan.slot.width, plan.slot.depth};
    const SlotSnapshot snap = snapshot_slots();
    const std::vector<SlotRect> others = neighbours(snap, plan.slot);
    PullInParams pr;
    pr.inset = local({plan.inside.pose.position.x, plan.inside.pose.position.y}, target.origin).x;
    pr.clearance = pd("clearance");
    pr.turning_radius = pd("minimum_turning_radius");
    pr.corridor_width = pd("approach_corridor_width");
    pr.spacing = pd("path_spacing");
    pr.heading_limit = pd("heading_limit");
    const Grid grid = costmap_grid();
    const Path2 samples = generate_path(start, target, dims(), pr, others, &grid);
    nav_msgs::msg::Path path = to_path(plan.inside.header, samples);
    if (publish) {
      m_ = {samples, target, start, others};
      path_pub_->publish(path);
    }
    return path;
  }

  void monitor() override {
    const Pose2 actual = robot_pose();
    double best = 1e300;
    for (const Pose2& p : m_.samples) best = std::min(best, std::hypot(actual.x - p.x, actual.y - p.y));
    if (best > pd("max_tracking_error")) throw std::runtime_error("parking path tracking error; canceling");
    if (local({actual.x, actual.y}, m_.target.origin).x >
        local({m_.samples.back().x, m_.samples.back().y}, m_.target.origin).x + pd("xy_tolerance"))
      throw std::runtime_error("parking endpoint overshoot; canceling");
    const Grid grid = costmap_grid();
    if (!pose_valid(actual, m_.target, m_.start, m_.others, dims(), pd("clearance"), pd("approach_corridor_width"),
                    &grid))
      throw std::runtime_error("parking footprint leaves corridor or encounters obstacle; canceling");
  }
};

}  // namespace parking

int main(int argc, char** argv) { return parking::run_server<parking::PullInServer>(argc, argv); }
