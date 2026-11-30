#pragma once
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include "nav2_msgs/action/follow_path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "std_msgs/msg/bool.hpp"

namespace mapping_cpp {
// Single-threaded executor component: forwards one finite maneuver unchanged.
// Holds lane traffic until explicitly released, including after failure/cancel.
// Never reports completion until the downstream controller is terminal.
class ParkingPathRelay {
 public:
  using Action = nav2_msgs::action::FollowPath;
  using ServerHandle = rclcpp_action::ServerGoalHandle<Action>;
  using ClientHandle = rclcpp_action::ClientGoalHandle<Action>;
  using Clock = std::chrono::steady_clock;
  ParkingPathRelay(rclcpp::Node* node, const std::string& input, const std::string& output,
                   std::function<bool()> can_start)
      : node_(node), can_start_(std::move(can_start)) {
    client_ = rclcpp_action::create_client<Action>(node_, output);
    lease_ = node_->create_subscription<std_msgs::msg::Bool>("/parking/heartbeat", 1,
        [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
          if (msg->data) heartbeat_ = Clock::now();
        });
    server_ = rclcpp_action::create_server<Action>(node_, input,
        [this](const rclcpp_action::GoalUUID&, std::shared_ptr<const Action::Goal> goal) {
          if (busy_ || !can_start_() || !client_->action_server_is_ready() ||
              Clock::now()-heartbeat_ > std::chrono::seconds(1) || !valid(*goal)) {
            RCLCPP_WARN(node_->get_logger(),
                "Parking route rejected: busy=%d handoff_ready=%d downstream_ready=%d fresh_heartbeat=%d valid_path=%d",
                busy_, can_start_(), client_->action_server_is_ready(),
                Clock::now()-heartbeat_ <= std::chrono::seconds(1), valid(*goal));
            return rclcpp_action::GoalResponse::REJECT;
          }
          busy_ = held_ = true;
          cancel_ = false;
          started_ = Clock::now();
          RCLCPP_INFO(node_->get_logger(), "Accepted finite parking path (%zu poses)", goal->path.poses.size());
          return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [this](std::shared_ptr<ServerHandle>) {
          cancel_ = true;
          return rclcpp_action::CancelResponse::ACCEPT;
        },
        [this](std::shared_ptr<ServerHandle> handle) { forward(handle); });
    timer_ = node_->create_wall_timer(std::chrono::milliseconds(50), [this] {
      if (!busy_) return;
      if (!cancel_ && (Clock::now()-heartbeat_ > std::chrono::seconds(1) ||
          Clock::now()-started_ > std::chrono::seconds(120))) {
        RCLCPP_ERROR(node_->get_logger(), "Parking watchdog expired; canceling downstream motion");
        cancel_ = true;
      }
      if (cancel_ && downstream_ && !cancel_sent_) {
        try { client_->async_cancel_goal(downstream_); cancel_sent_ = true; }
        catch (const std::exception& e) {
          RCLCPP_ERROR(node_->get_logger(), "Parking cancellation failed: %s", e.what());
        }
      }
    });
  }
  bool busy() const { return busy_; }
  bool held() const { return held_; }
  void release() { if (!busy_) held_ = false; }

 private:
  static bool valid(const Action::Goal& goal) {
    if (goal.path.header.frame_id != "odom" || goal.path.poses.size() < 2 ||
        goal.controller_id != "ParkingFollowPath" || goal.goal_checker_id != "parking_goal_checker")
      return false;
    for (const auto& p : goal.path.poses) {
      const auto& v = p.pose.position;
      const auto& q = p.pose.orientation;
      if (p.header.frame_id != "odom" || !std::isfinite(v.x) || !std::isfinite(v.y) ||
          !std::isfinite(q.z) || !std::isfinite(q.w) ||
          std::abs(q.x)>1e-6 || std::abs(q.y)>1e-6 ||
          std::abs(q.z*q.z+q.w*q.w-1.)>.01) return false;
    }
    return true;
  }
  void finish(rclcpp_action::ResultCode code, std::shared_ptr<Action::Result> result) {
    if (!upstream_) return;
    if (!result) result = std::make_shared<Action::Result>();
    if (upstream_->is_canceling()) upstream_->canceled(result);
    else if (!cancel_ && code == rclcpp_action::ResultCode::SUCCEEDED) upstream_->succeed(result);
    else upstream_->abort(result);
    RCLCPP_INFO(node_->get_logger(), "Parking route terminal (downstream code=%d, cancel=%d); lane hold remains",
                static_cast<int>(code), cancel_);
    upstream_.reset(); downstream_.reset(); busy_ = false;
  }
  void forward(std::shared_ptr<ServerHandle> handle) {
    upstream_ = handle;
    downstream_.reset(); cancel_sent_ = false;
    typename rclcpp_action::Client<Action>::SendGoalOptions options;
    options.goal_response_callback = [this](ClientHandle::SharedPtr h) {
      downstream_ = h;
      if (!h) finish(rclcpp_action::ResultCode::ABORTED, nullptr);
    };
    options.feedback_callback = [this](ClientHandle::SharedPtr,
                                       std::shared_ptr<const Action::Feedback> feedback) {
      if (upstream_ && upstream_->is_active())
        upstream_->publish_feedback(std::make_shared<Action::Feedback>(*feedback));
    };
    options.result_callback = [this](const ClientHandle::WrappedResult& result) {
      finish(result.code, result.result);
    };
    try { client_->async_send_goal(*handle->get_goal(), options); }
    catch (const std::exception& e) {
      RCLCPP_ERROR(node_->get_logger(), "Parking relay failed: %s", e.what());
      finish(rclcpp_action::ResultCode::ABORTED, nullptr);
    }
  }
  rclcpp::Node* node_;
  std::function<bool()> can_start_;
  bool busy_ = false, held_ = false, cancel_ = false, cancel_sent_ = false;
  Clock::time_point heartbeat_{}, started_{};
  ClientHandle::SharedPtr downstream_;
  std::shared_ptr<ServerHandle> upstream_;
  rclcpp_action::Client<Action>::SharedPtr client_;
  rclcpp_action::Server<Action>::SharedPtr server_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr lease_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace mapping_cpp
