#pragma once
#include "bt/function_test_nodes.hpp"

namespace bt {
// State belongs only to the independent stop tests, never to the main tree.
struct StopTestTargets {
    fusion_interfaces::msg::TrackedObstacle selected;
    std::vector<fusion_interfaces::msg::TrackedObstacle> passed;
};

class WaitForStopTestTarget : public BT::StatefulActionNode {
public:
    using Obstacles = fusion_interfaces::msg::TrackedObstacleArray;
    WaitForStopTestTarget(const std::string& name, const BT::NodeConfig& config,
                         rclcpp::Node::SharedPtr node, std::shared_ptr<StopTestTargets> targets)
        : BT::StatefulActionNode(name, config), node_(std::move(node)), targets_(std::move(targets)) {
        sub_ = node_->create_subscription<Obstacles>(
            node_->get_parameter("detections_topic").as_string(), rclcpp::SensorDataQoS(),
            [this](Obstacles::ConstSharedPtr msg) { observe(*msg); });
    }
    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("target"),
                BT::InputPort<double>("trigger_distance", 6.0, "Forward acquisition distance"),
                BT::OutputPort<double>("distance")};
    }
    BT::NodeStatus onStart() override {
        armed_ = true; hits_ = 0; armed_at_ = node_->now().seconds();
        return BT::NodeStatus::RUNNING;
    }
    BT::NodeStatus onRunning() override {
        if (hits_ < 2 || node_->now().seconds() - received_ > 0.5) return BT::NodeStatus::RUNNING;
        targets_->selected = selected_;
        setOutput("distance", selected_.position_base.x);
        armed_ = false;
        return BT::NodeStatus::SUCCESS;
    }
    void onHalted() override { armed_ = false; }
    void observe(const Obstacles& msg) {
        if (!armed_) return;
        const double now = node_->now().seconds();
        const double stamp = rclcpp::Time(msg.header.stamp).seconds();
        if (stamp < armed_at_ || now - stamp > 0.5 || stamp > now + 0.05) return;
        const fusion_interfaces::msg::TrackedObstacle* best = nullptr;
        for (const auto& d : msg.obstacles) {
            if (d.class_name != getInput<std::string>("target").value() || d.hits < 2 ||
                !std::isfinite(d.position_base.x) || d.position_base.x <= 0.0 ||
                d.position_base.x > getInput<double>("trigger_distance").value() ||
                !std::isfinite(d.position_base.y) || std::abs(d.position_base.y) > 1.2 ||
                !std::isfinite(d.position_odom.x) || !std::isfinite(d.position_odom.y)) continue;
            bool handled = false;
            for (const auto& old : targets_->passed) {
                if (old.class_name == d.class_name && (old.id == d.id ||
                    std::hypot(old.position_odom.x - d.position_odom.x,
                               old.position_odom.y - d.position_odom.y) <= 1.8)) handled = true;
            }
            if (!handled && (!best || d.position_base.x < best->position_base.x)) best = &d;
        }
        if (!best) { hits_ = 0; return; }
        hits_ = hits_ && best->id == selected_.id && now - received_ <= 0.5 ? hits_ + 1 : 1;
        selected_ = *best;
        received_ = now;
    }
private:
    rclcpp::Node::SharedPtr node_;
    std::shared_ptr<StopTestTargets> targets_;
    rclcpp::Subscription<Obstacles>::SharedPtr sub_;
    fusion_interfaces::msg::TrackedObstacle selected_;
    bool armed_ = false;
    int hits_ = 0;
    double armed_at_ = 0.0, received_ = -1e9;
};

class StopTestLaneChange : public BT::RosActionNode<lane_change_interfaces::action::LaneChange> {
public:
    StopTestLaneChange(const std::string& name, const BT::NodeConfig& config,
                       const BT::RosNodeParams& params, std::shared_ptr<StopTestTargets> targets)
        : RosActionNode(name, config, params), targets_(std::move(targets)) {}
    static BT::PortsList providedPorts() { return providedBasicPorts({}); }
    bool setGoal(Goal& goal) override {
        sent_ = targets_->selected;
        goal.obstacle_distance = sent_.position_base.x;
        goal.completion_distance = 0.0;
        goal.target_speed = 0.0;
        goal.target_lane_free = true;
        return std::isfinite(goal.obstacle_distance) && goal.obstacle_distance > 0.0;
    }
    BT::NodeStatus onResultReceived(const WrappedResult& result) override {
        if (result.code != rclcpp_action::ResultCode::SUCCEEDED || !result.result ||
            result.result->code != lane_change_interfaces::action::LaneChange::Result::SUCCESS)
            return BT::NodeStatus::FAILURE;
        targets_->passed.push_back(sent_);
        return BT::NodeStatus::SUCCESS;
    }
    BT::NodeStatus onFailure(BT::ActionNodeErrorCode) override { return BT::NodeStatus::FAILURE; }
private:
    std::shared_ptr<StopTestTargets> targets_;
    fusion_interfaces::msg::TrackedObstacle sent_;
};

// Unexpected pedestrian during a bypass ends the test through its held failure
// stop. FV.3 alone explicitly bypasses its stationary mannequin fixture.
class StopTestPedestrianClear : public BT::ConditionNode {
public:
    StopTestPedestrianClear(const std::string& name, const BT::NodeConfig& config,
                           std::shared_ptr<SharedState> state)
        : BT::ConditionNode(name, config), state_(std::move(state)) {}
    static BT::PortsList providedPorts() { return {}; }
    BT::NodeStatus tick() override {
        const auto d = state_->current();
        return d.action == Action::STOP && d.cls == "pedestrian" ?
            BT::NodeStatus::FAILURE : BT::NodeStatus::SUCCESS;
    }
private:
    std::shared_ptr<SharedState> state_;
};
class StopTestStop : public BT::RosActionNode<stop_interfaces::action::Stop> {
public:
    StopTestStop(const std::string& name, const BT::NodeConfig& config,
                     const BT::RosNodeParams& params)
        : RosActionNode(name, config, params) {}
    static BT::PortsList providedPorts() {
        return providedBasicPorts({BT::InputPort<std::string>("target_class"),
            BT::InputPort<double>("distance"), BT::InputPort<double>("max_gap"),
            BT::OutputPort<bool>("stopped")});
    }
    bool setGoal(Goal& goal) override {
        goal.target_class = getInput<std::string>("target_class").value();
        distance_ = getInput<double>("distance").value();
        const double max_gap = getInput<double>("max_gap").value();
        if ((goal.target_class != "stop_sign" && goal.target_class != "finish_barrel" &&
             goal.target_class != "pedestrian" && goal.target_class != "finish_pedestrian") ||
            !std::isfinite(distance_) || distance_ < 0.0 ||
            !std::isfinite(max_gap) || max_gap <= 0.0) return false;
        goal.obstacle_distance = static_cast<float>(distance_);
        goal.hold_time = goal.target_class == "stop_sign" ? 1.5F : 0.0F;
        setOutput("stopped", false);
        RCLCPP_INFO(logger(), "Function-test stop requested: %s at %.2f m",
                    goal.target_class.c_str(), distance_);
        return true;
    }
    BT::NodeStatus onFeedback(const std::shared_ptr<const Feedback> feedback) override {
        if (feedback->state == "STOPPED" && distance_ > 0.0) {
            const double gap = feedback->distance;
            if (!std::isfinite(gap) || gap <= 0.0 || gap > getInput<double>("max_gap").value()) {
                RCLCPP_ERROR(logger(), "Function-test stopped outside allowed gap: %.3f m", gap);
                return BT::NodeStatus::FAILURE;
            }
            setOutput("stopped", true);
        }
        return BT::NodeStatus::RUNNING;
    }
    BT::NodeStatus onResultReceived(const WrappedResult& result) override {
        if (result.code != rclcpp_action::ResultCode::SUCCEEDED || !result.result ||
            !result.result->success) return BT::NodeStatus::FAILURE;
        // A zero-distance goal is the failure stop, with no spatial target.
        const double gap = result.result->final_distance;
        const auto cls = getInput<std::string>("target_class").value();
        const double min_gap = cls == "finish_barrel" ? 0.15 :
            (cls == "pedestrian" || cls == "finish_pedestrian") ? 1.524 : 0.0;
        if (distance_ > 0.0 && (!std::isfinite(gap) || gap <= min_gap ||
            gap > getInput<double>("max_gap").value())) {
            RCLCPP_ERROR(logger(), "Function-test stop outside allowed gap: %.3f m", gap);
            return BT::NodeStatus::FAILURE;
        }
        return BT::NodeStatus::SUCCESS;
    }
    BT::NodeStatus onFailure(BT::ActionNodeErrorCode error) override {
        RCLCPP_ERROR(logger(), "Function-test stop failed: %s", BT::toStr(error));
        return BT::NodeStatus::FAILURE;
    }
private:
    double distance_ = 0.0;
};

} // namespace bt
