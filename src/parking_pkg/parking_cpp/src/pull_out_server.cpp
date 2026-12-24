// Pull-out (FIV.1): robot starts stopped inside the slot facing the road; straight out, one 90 degree arc
// (left/right = target_side), straight in the lane, stop short of the first obstacle (Barrel 2).
#include "parking_cpp/server_base.hpp"

namespace parking {

class PullOutServer : public ParkingServerBase {
 public:
  PullOutServer() : ParkingServerBase("pull_out_server", "/parking/pull_out") {
    declare("pull_out_max_straight", rclcpp::ParameterValue(8.0));
    declare("pull_out_exit_max", rclcpp::ParameterValue(4.0));
    declare("pull_out_exit_margin", rclcpp::ParameterValue(0.25));
    declare("final_xy_tolerance", rclcpp::ParameterValue(0.5));
    declare("final_yaw_tolerance", rclcpp::ParameterValue(0.3));
    done_status_ = "PULLED_OUT";
    done_message_ = "Pulled out; BT holds until /parking/reset";
  }

 protected:
  Path2 samples_;

  PlanOut compute() {
    const Pose2 start = robot_pose();
    const std::string side = ps("target_side");
    const std::vector<int> signs = side == "any" ? std::vector<int>{1, -1}
                                                 : std::vector<int>{side == "left" ? 1 : -1};
    PullOutParams pr;
    pr.clearance = pd("clearance");
    pr.radius = pd("minimum_turning_radius");
    pr.max_straight = pd("pull_out_max_straight");
    pr.exit_max = pd("pull_out_exit_max");
    pr.exit_margin = pd("pull_out_exit_margin");
    pr.lane_threshold = pi("lane_threshold");
    pr.spacing = pd("path_spacing");
    const Grid cost = costmap_grid(), lane = lane_grid();
    return plan_pull_out(start, dims(), signs, &cost, &lane, pr);
  }

  Plan select(int, bool require_path) override {
    const PlanOut out = compute();
    std_msgs::msg::Header header;
    header.frame_id = "odom";
    header.stamp = now();
    Plan plan;
    plan.entrance = plan.inside = pose_stamped(header, out.samples.back());
    plan.xy_tol = pd("final_xy_tolerance");
    plan.yaw_tol = pd("final_yaw_tolerance");
    if (require_path) preview_pub_->publish(to_path(header, out.samples));
    return plan;
  }

  nav_msgs::msg::Path make_path(const Plan& plan, bool publish) override {
    const PlanOut out = compute();   // re-plan from the settled pose
    nav_msgs::msg::Path path = to_path(plan.inside.header, out.samples);
    if (publish) {
      RCLCPP_INFO(get_logger(), "pull-out plan: %s", out.info.c_str());
      samples_ = out.samples;
      path_pub_->publish(path);
    }
    return path;
  }

  void monitor() override {
    const Pose2 actual = robot_pose();
    costmap_grid();   // must stay fresh
    double best = 1e300;
    for (const Pose2& p : samples_) best = std::min(best, std::hypot(actual.x - p.x, actual.y - p.y));
    if (best > pd("max_tracking_error")) throw std::runtime_error("pull-out path tracking error; canceling");
  }
};

}  // namespace parking

int main(int argc, char** argv) { return parking::run_server<parking::PullOutServer>(argc, argv); }
