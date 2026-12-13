// Standalone parking function test. No obstacle decisions or lane-change actions.
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <stdexcept>

#include "bt/parking_nodes.hpp"
#include "behaviortree_ros2/ros_node_params.hpp"
#include "std_msgs/msg/string.hpp"

namespace {
using Clock = std::chrono::steady_clock;
struct TestState {
  std::shared_ptr<bt::ParkingState> parking = std::make_shared<bt::ParkingState>();
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status;
  bool started = false, finished = false, reset_requested = false;
  bool approach_enabled = true;
  double approach_timeout = 30.;
  unsigned attempt = 0;

  void gate(bool enabled) {
    std_msgs::msg::Bool msg;
    msg.data = enabled;
    parking->gate->publish(msg);
  }
  void report(const std::string& text) {
    std_msgs::msg::String msg;
    msg.data = "attempt=" + std::to_string(attempt) + " " + text;
    status->publish(msg);
  }
  bool safe() const {
    return parking->safe_to_reset && !parking->active &&
        Clock::now() - parking->safe_received < std::chrono::seconds(1);
  }
};

class WaitForTestStart : public BT::StatefulActionNode {
 public:
  WaitForTestStart(const std::string& name, const BT::NodeConfig& config,
                   std::shared_ptr<TestState> state)
      : StatefulActionNode(name, config), state_(state) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus onStart() override { return onRunning(); }
  BT::NodeStatus onRunning() override {
    state_->gate(false);
    return state_->started ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
  }
  void onHalted() override { state_->gate(false); }
 private:
  std::shared_ptr<TestState> state_;
};

class ApproachParkingSlot : public BT::StatefulActionNode {
 public:
  ApproachParkingSlot(const std::string& name, const BT::NodeConfig& config,
                      std::shared_ptr<TestState> state)
      : StatefulActionNode(name, config), state_(state) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus onStart() override {
    began_ = Clock::now();
    state_->report(state_->approach_enabled ? "APPROACHING_SLOT" : "WAITING_FOR_SLOT");
    return onRunning();
  }
  BT::NodeStatus onRunning() override {
    const auto& parking = *state_->parking;
    if (parking.available && Clock::now() - parking.received < std::chrono::seconds(1)) {
      state_->gate(false);
      state_->report("PARKING");
      return BT::NodeStatus::SUCCESS;
    }
    if (std::chrono::duration<double>(Clock::now() - began_).count() >= state_->approach_timeout) {
      state_->gate(false);
      state_->report("APPROACH_TIMEOUT: no reachable complete slot; see /parking/status");
      return BT::NodeStatus::FAILURE;
    }
    state_->gate(state_->approach_enabled);
    return BT::NodeStatus::RUNNING;
  }
  void onHalted() override { state_->gate(false); }
 private:
  std::shared_ptr<TestState> state_;
  Clock::time_point began_{};
};

class RecordParkingResult : public BT::SyncActionNode {
 public:
  RecordParkingResult(const std::string& name, const BT::NodeConfig& config,
                      std::shared_ptr<TestState> state)
      : SyncActionNode(name, config), state_(state) {}
  static BT::PortsList providedPorts() { return {BT::InputPort<bool>("success")}; }
  BT::NodeStatus tick() override {
    bool success = false;
    if (!getInput("success", success)) throw BT::RuntimeError("missing success port");
    state_->finished = true;
    state_->gate(false);
    state_->report(success ? "PARKED: holding until reset" : "FAILED: holding until reset; see /parking/status and logs");
    return BT::NodeStatus::SUCCESS;
  }
 private:
  std::shared_ptr<TestState> state_;
};
}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("parking_test_bt");
  auto state = std::make_shared<TestState>();
  const auto tree_file = node->declare_parameter<std::string>("tree_file", "");
  const auto action = node->declare_parameter<std::string>("pull_in_action", "/parking/pull_in");
  state->approach_enabled = node->declare_parameter<bool>("approach_enabled", true);
  state->approach_timeout = node->declare_parameter<double>("approach_timeout", 30.);
  if (tree_file.empty() || !std::isfinite(state->approach_timeout) || state->approach_timeout <= 0.) {
    RCLCPP_FATAL(node->get_logger(), "tree_file and positive finite approach_timeout are required");
    rclcpp::shutdown();
    return 1;
  }
  const auto latched = rclcpp::QoS(1).reliable().transient_local();
  state->parking->gate = node->create_publisher<std_msgs::msg::Bool>("/lane_follow/enable", latched);
  state->status = node->create_publisher<std_msgs::msg::String>("/parking_test/status", latched);
  state->parking->subscription = node->create_subscription<std_msgs::msg::Bool>(
      "/parking/available", 1, [state](std_msgs::msg::Bool::ConstSharedPtr msg) {
        state->parking->available = msg->data;
        state->parking->received = Clock::now();
      });
  state->parking->safe_subscription = node->create_subscription<std_msgs::msg::Bool>(
      "/parking/safe_to_reset", 1, [state](std_msgs::msg::Bool::ConstSharedPtr msg) {
        state->parking->safe_to_reset = msg->data;
        state->parking->safe_received = Clock::now();
      });
  auto start = node->create_service<std_srvs::srv::Trigger>(
      "/parking_test/start", [state](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
        response->success = !state->started && !state->reset_requested && state->safe();
        if (!response->success) {
          response->message = "Already started, or fresh stationary/cleanup confirmation missing; reset after a finished attempt";
          return;
        }
        state->started = true;
        ++state->attempt;
        state->report("STARTED");
        response->message = "Parking test started";
      });
  auto reset = node->create_service<std_srvs::srv::Trigger>(
      "/parking_test/reset", [state](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
        response->success = (!state->started || state->finished) && state->safe();
        if (!response->success) {
          response->message = "Attempt active, vehicle moving, or navigation cleanup unconfirmed";
          return;
        }
        state->reset_requested = true;
        response->message = "Reset queued; vehicle stays stopped until a new start";
      });

  BT::BehaviorTreeFactory factory;
  factory.registerNodeType<WaitForTestStart>("WaitForTestStart", state);
  factory.registerNodeType<ApproachParkingSlot>("ApproachParkingSlot", state);
  factory.registerNodeType<RecordParkingResult>("RecordParkingResult", state);
  factory.registerNodeType<bt::PullIn>("PullIn", BT::RosNodeParams(node, action), state->parking);
  factory.registerNodeType<bt::ParkingHold>("ParkingHold");
  auto tree = factory.createTreeFromFile(tree_file);
  state->gate(false);
  state->report("WAITING_FOR_START");
  rclcpp::Rate rate(20.);
  while (rclcpp::ok()) {
    rclcpp::spin_some(node);
    if (state->reset_requested) {
      tree.haltTree();
      state->started = state->finished = state->reset_requested = false;
      state->parking->available = false;  // require a new readiness message
      state->report("WAITING_FOR_START");
    }
    tree.tickOnce();
    if (state->finished) state->gate(false);
    rate.sleep();
  }
  tree.haltTree();
  state->gate(false);
  rclcpp::shutdown();
  return 0;
}
