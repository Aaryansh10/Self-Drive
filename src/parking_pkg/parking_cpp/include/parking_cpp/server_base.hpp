// Shared ROS 2 node for pull-in / pull-out / parallel parking servers.
// Handles sensing (slots, odometry, costmap, line map, TF), lane hand-off, path relay and final verification.
// Subclasses only implement slot selection, path building and monitoring.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <chrono>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_msgs/action/follow_path.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "parking_cpp/planners.hpp"
#include "parking_interfaces/action/pull_in.hpp"
#include "parking_interfaces/msg/parking_slot_array.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/header.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

namespace parking {

struct SlotData {
  int id{0};
  Pose2 entrance;
  double width{0}, depth{0}, confidence{0};
  bool back_seen{false};
};

struct SlotSnapshot {
  std_msgs::msg::Header header;
  std::vector<SlotData> slots;   // valid, median-smoothed
  std::string tracked;           // human-readable list of ALL tracked slots (for error messages)
};

struct Plan {
  geometry_msgs::msg::PoseStamped entrance, inside;   // inside = final pose
  SlotData slot;
  double xy_tol{0.15}, yaw_tol{0.12};
};

class ParkingServerBase : public rclcpp::Node {
 public:
  using PullIn = parking_interfaces::action::PullIn;
  using GoalHandle = rclcpp_action::ServerGoalHandle<PullIn>;
  using FollowPath = nav2_msgs::action::FollowPath;
  using NavClient = rclcpp_action::Client<FollowPath>;
  using SlotArray = parking_interfaces::msg::ParkingSlotArray;
  using Grid2 = parking::Grid;

  ParkingServerBase(const std::string& node_name, const std::string& action_name);
  ~ParkingServerBase() override;

 protected:
  // ---- hooks implemented by the three servers
  virtual Plan select(int slot_id, bool require_path) = 0;               // throws std::exception when not ready
  virtual nav_msgs::msg::Path make_path(const Plan& plan, bool publish) = 0;
  virtual void monitor() = 0;                                            // throws to abort the maneuver

  // ---- parameters
  void declare(const std::string& name, const rclcpp::ParameterValue& value);
  double pd(const std::string& name) const;
  int pi(const std::string& name) const { return static_cast<int>(pd(name)); }
  bool pb(const std::string& name) const { return get_parameter(name).as_bool(); }
  std::string ps(const std::string& name) const { return get_parameter(name).as_string(); }
  Dims dims() const { return {pd("robot_front"), pd("robot_rear"), pd("robot_half_width")}; }

  // ---- sensing helpers (all throw std::runtime_error / std::invalid_argument with a readable reason)
  static double mono();
  Pose2 robot_pose();
  Grid2 costmap_grid();
  Grid2 lane_grid();
  SlotSnapshot snapshot_slots();
  std::pair<bool, std::string> odometry_status();
  bool is_stopped();
  static Pose2 pose_of(const geometry_msgs::msg::Pose& p, double max_tilt, const std::string& source);
  nav_msgs::msg::Path to_path(const std_msgs::msg::Header& header, const Path2& samples);
  geometry_msgs::msg::PoseStamped pose_stamped(const std_msgs::msg::Header& header, const Pose2& p);

  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_, preview_pub_;
  std::string done_status_{"PARKED"};
  std::string done_message_{"Parked; BT holds until /parking/reset"};

 private:
  void on_slots(const SlotArray::SharedPtr msg);
  void publish_ready();
  void handle_accepted(std::shared_ptr<GoalHandle> goal);
  void execute(std::shared_ptr<GoalHandle> goal);
  void feedback(const std::shared_ptr<GoalHandle>& goal, const std::string& phase, double distance = 0.);
  void wait(const std::function<bool()>& predicate, double timeout, const std::shared_ptr<GoalHandle>& goal = nullptr);
  void wait_stopped(const std::shared_ptr<GoalHandle>& goal, bool with_monitor);
  void set_status(const std::string& text);

  rclcpp::CallbackGroup::SharedPtr group_, sensor_group_, beat_group_, ready_group_;
  std::mutex mtx_;           // guards the shared sensor state below
  std::mutex busy_mtx_;
  bool busy_{false};
  std::atomic<bool> lease_live_{false};
  std::atomic<bool> goal_active_{false};
  std::string phase_{"IDLE"};

  std::shared_ptr<const SlotArray> slots_;
  double slot_time_{0};
  std::map<int, std::deque<std::array<double, 5>>> slot_hist_;
  bool idle_{false};
  double idle_time_{0};
  std::shared_ptr<const nav_msgs::msg::Odometry> odom_;
  double odom_time_{0};
  bool odom_clock_warned_{false};
  std::shared_ptr<const nav_msgs::msg::OccupancyGrid> costmap_, lane_;
  double costmap_time_{0};

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr gate_pub_, safe_pub_, ready_pub_, heartbeat_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Subscription<SlotArray>::SharedPtr slots_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr idle_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_sub_, lane_sub_;
  rclcpp::TimerBase::SharedPtr beat_timer_, ready_timer_;
  NavClient::SharedPtr nav_client_;
  rclcpp_action::Server<PullIn>::SharedPtr server_;
  std::thread exec_thread_;
};

template <typename NodeT>
int run_server(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<NodeT>();
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
  executor.add_node(node);
  executor.spin();
  node.reset();
  rclcpp::shutdown();
  return 0;
}

}  // namespace parking
