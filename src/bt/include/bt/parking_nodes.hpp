#pragma once
#include <chrono>
#include <memory>
#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_ros2/bt_action_node.hpp"
#include "parking_interfaces/action/pull_in.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_srvs/srv/trigger.hpp"

namespace bt {
struct ParkingState {
  bool safe_to_reset = false;
  std::chrono::steady_clock::time_point safe_received{};
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr safe_subscription;
  bool available = false, latched = false, active = false, armed = true;
  std::chrono::steady_clock::time_point received{};
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr subscription;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr gate;
};

class ParkingRequested : public BT::ConditionNode {
 public:
  ParkingRequested(const std::string& name, const BT::NodeConfig& config,
                   std::shared_ptr<ParkingState> state)
      : ConditionNode(name, config), state_(state) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus tick() override {
    if (!state_->latched && state_->armed && state_->available &&
        std::chrono::steady_clock::now() - state_->received < std::chrono::seconds(1))
      state_->latched = true;
    if (!state_->latched) return BT::NodeStatus::FAILURE;
    std_msgs::msg::Bool disabled;
    disabled.data = false;
    state_->gate->publish(disabled);
    return BT::NodeStatus::SUCCESS;
  }
 private:
  std::shared_ptr<ParkingState> state_;
};

class PullIn : public BT::RosActionNode<parking_interfaces::action::PullIn> {
 public:
  using Action = parking_interfaces::action::PullIn;
  PullIn(const std::string& name, const BT::NodeConfig& config,
         const BT::RosNodeParams& params, std::shared_ptr<ParkingState> state)
      : RosActionNode<Action>(name, config, params), state_(state) {}
  static BT::PortsList providedPorts() { return providedBasicPorts({}); }
  bool setGoal(Goal& goal) override {
    state_->active = true;
    goal.slot_id = -1;
    return true;
  }
  BT::NodeStatus onResultReceived(const WrappedResult& result) override {
    state_->active = false;
    const bool ok = result.code == rclcpp_action::ResultCode::SUCCEEDED && result.result &&
                    result.result->code == Action::Result::SUCCESS;
    RCLCPP_INFO(logger(), "Pull-in %s: %s; holding until reset", ok ? "SUCCESS" : "FAILED",
                result.result ? result.result->message.c_str() : "no result");
    return ok ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
  }
  BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override {
    state_->active = false;
    RCLCPP_ERROR(logger(), "Pull-in FAILED: %s; holding until reset", BT::toStr(error));
    return BT::NodeStatus::FAILURE;
  }
  void onHalt() override { state_->active = false; }
 private:
  std::shared_ptr<ParkingState> state_;
};

class ParkingHold : public BT::StatefulActionNode {
 public:
  ParkingHold(const std::string& name, const BT::NodeConfig& config)
      : StatefulActionNode(name, config) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus onStart() override { return BT::NodeStatus::RUNNING; }
  BT::NodeStatus onRunning() override { return BT::NodeStatus::RUNNING; }
  void onHalted() override {}
};
}  // namespace bt
