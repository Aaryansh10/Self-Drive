#pragma once

#include <algorithm>
#include <limits>
#include <vector>
#include "bt/nodes.hpp"
#include "fusion_interfaces/msg/tracked_obstacle_array.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2_sensor_msgs/tf2_sensor_msgs.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"

namespace bt {

// A test owns exactly one route entry; the XML specifies its direction.
class ConfigureFunctionTest : public BT::SyncActionNode {
public:
    ConfigureFunctionTest(const std::string& name, const BT::NodeConfig& config,
                          std::shared_ptr<SharedState> state)
        : BT::SyncActionNode(name, config), state_(std::move(state)) {}
    static BT::PortsList providedPorts() { return {BT::InputPort<std::string>("turn")}; }
    BT::NodeStatus tick() override {
        const auto turn = getInput<std::string>("turn").value();
        using Goal = intersection_interfaces_cpp::action::Intersection::Goal;
        if (turn == "left") state_->set_turns({Goal::TURN_LEFT});
        else if (turn == "right") state_->set_turns({Goal::TURN_RIGHT});
        else if (turn == "straight") state_->set_turns({Goal::TURN_STRAIGHT});
        else throw BT::RuntimeError("Invalid function-test turn: ", turn);
        return BT::NodeStatus::SUCCESS;
    }
private:
    std::shared_ptr<SharedState> state_;
};

class WaitForTestIntersection : public BT::StatefulActionNode {
public:
    WaitForTestIntersection(const std::string& name, const BT::NodeConfig& config,
                            std::shared_ptr<SharedState> state)
        : BT::StatefulActionNode(name, config), state_(std::move(state)) {}
    static BT::PortsList providedPorts() {
        return {BT::InputPort<bool>("require_stop"), BT::OutputPort<double>("distance"),
                BT::OutputPort<bool>("needs_stop")};
    }
    BT::NodeStatus onStart() override { return check(); }
    BT::NodeStatus onRunning() override { return check(); }
    void onHalted() override {}
private:
    BT::NodeStatus check() {
        const auto d = state_->function_test_intersection();
        if (d.action != Action::INTERSECTION) return BT::NodeStatus::RUNNING;
        const bool required = getInput<bool>("require_stop").value();
        // FIII is a known stop-sign fixture. Always stop at its confirmed line,
        // including while OCR is pending or the sign is outside the camera view.
        if (required && !d.needs_stop) {
            RCLCPP_WARN(rclcpp::get_logger("bt"),
                "Confirmed intersection %.2f m away without an authenticated sign; "
                "the FIII test still requires a stop at the line", d.distance);
        } else {
            RCLCPP_INFO(rclcpp::get_logger("bt"), "Confirmed intersection %.2f m away; stop %s",
                        d.distance, required ? "required" : "not required");
        }
        state_->latch_function_test_intersection(d, required);
        setOutput("distance", d.distance);
        setOutput("needs_stop", required);
        return BT::NodeStatus::SUCCESS;
    }
    std::shared_ptr<SharedState> state_;
};

// Only observations received after the maneuver may identify Barrel 2. This
// avoids a cached Barrel 1 triggering completion when the vehicle starts.
class WaitForFinishBarrel : public BT::StatefulActionNode {
public:
    using Obstacles = fusion_interfaces::msg::TrackedObstacleArray;
    WaitForFinishBarrel(const std::string& name, const BT::NodeConfig& config,
                       rclcpp::Node::SharedPtr node)
        : BT::StatefulActionNode(name, config), node_(std::move(node)),
          tf_buffer_(node_->get_clock()), tf_listener_(tf_buffer_) {
        sub_ = node_->create_subscription<Obstacles>(
            node_->get_parameter("detections_topic").as_string(), rclcpp::SensorDataQoS(),
            [this](Obstacles::ConstSharedPtr msg) { observe(*msg); });
        cloud_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/obstacle_cloud", rclcpp::SensorDataQoS(),
            [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { observe_cloud(*msg); });
    }
    static BT::PortsList providedPorts() {
        return {BT::InputPort<double>("trigger_distance", 5.0, "Meters to Barrel 2"),
                BT::InputPort<double>("half_width", 1.2, "Lane lateral filter in meters"),
                BT::InputPort<double>("max_age", 0.5, "Maximum observation age in seconds"),
                BT::OutputPort<double>("distance")};
    }
    BT::NodeStatus onStart() override {
        armed_ = true;
        hits_ = 0;
        cloud_hits_ = 0;
        cloud_received_ = -1e9;
        received_ = -1e9;
        armed_at_ = node_->now().seconds();
        return BT::NodeStatus::RUNNING;
    }
    BT::NodeStatus onRunning() override {
        const double now = node_->now().seconds();
        const double age = getInput<double>("max_age").value();
        const bool tracked = hits_ >= 2 && now - received_ <= age;
        const bool lidar = cloud_hits_ >= 2 && now - cloud_received_ <= age;
        if (!tracked && !lidar)
            return BT::NodeStatus::RUNNING;
        const double nearest = tracked && lidar ? std::min(distance_, cloud_distance_)
                                                : (tracked ? distance_ : cloud_distance_);
        RCLCPP_INFO(node_->get_logger(), "Finish obstacle %.2f m ahead (%s)", nearest,
                    lidar && (!tracked || cloud_distance_ <= distance_) ? "lidar" : "tracker");
        setOutput("distance", nearest);
        armed_ = false;
        return BT::NodeStatus::SUCCESS;
    }
    void onHalted() override { armed_ = false; }

    void observe(const Obstacles& msg) {
        if (!armed_) return;
        const double now = node_->now().seconds();
        const double stamp = rclcpp::Time(msg.header.stamp).seconds();
        const double max_age = getInput<double>("max_age").value();
        if (stamp < armed_at_ || now - stamp > max_age || stamp > now + 0.05) return;
        const fusion_interfaces::msg::TrackedObstacle* best = nullptr;
        for (const auto& d : msg.obstacles) {
            if (d.class_name != "barrel" || d.hits < 2 ||
                !std::isfinite(d.position_base.x) || d.position_base.x <= 0.0 ||
                !std::isfinite(d.position_base.y) ||
                std::abs(d.position_base.y) > getInput<double>("half_width").value() ||
                !std::isfinite(d.range) || d.range <= 0.0 ||
                d.position_base.x > getInput<double>("trigger_distance").value()) continue;
            if (!best || d.position_base.x < best->position_base.x) best = &d;
        }
        if (!best) { hits_ = 0; return; }
        hits_ = hits_ > 0 && best->id == id_ && now - received_ <= max_age ? hits_ + 1 : 1;
        id_ = best->id;
        // The stop server expects longitudinal distance from link_base, not
        // Euclidean range, which overestimates the gap for off-centre barrels.
        distance_ = best->position_base.x;
        RCLCPP_INFO_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000,
                             "Finish barrel: forward %.2f m, lateral %.2f m",
                             distance_, best->position_base.y);
        received_ = now;
    }

    void observe_cloud(const sensor_msgs::msg::PointCloud2& msg) {
        if (!armed_ || msg.data.empty()) return;
        const double now = node_->now().seconds();
        const double stamp = rclcpp::Time(msg.header.stamp).seconds();
        const double max_age = getInput<double>("max_age").value();
        if (stamp < armed_at_ || now - stamp > max_age || stamp > now + 0.05) return;
        try {
            sensor_msgs::msg::PointCloud2 base_cloud;
            if (msg.header.frame_id == "link_base") base_cloud = msg;
            else tf2::doTransform(msg, base_cloud, tf_buffer_.lookupTransform(
                "link_base", msg.header.frame_id, rclcpp::Time(msg.header.stamp),
                rclcpp::Duration::from_seconds(0.05)));
            // Require three returns within 0.4 m longitudinally, and two
            // consecutive clouds, inside the robot's forward collision corridor.
            std::vector<double> distances;
            sensor_msgs::PointCloud2ConstIterator<float> x(base_cloud, "x"), y(base_cloud, "y");
            for (; x != x.end(); ++x, ++y) {
                if (!std::isfinite(*x) || !std::isfinite(*y) || *x <= 0.15 ||
                    *x > getInput<double>("trigger_distance").value() || std::abs(*y) > 0.65) continue;
                distances.push_back(*x);
            }
            std::sort(distances.begin(), distances.end());
            double nearest = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i + 2 < distances.size(); ++i) {
                if (distances[i + 2] - distances[i] <= 0.4) { nearest = distances[i]; break; }
            }
            if (!std::isfinite(nearest)) { cloud_hits_ = 0; return; }
            cloud_hits_ = cloud_hits_ > 0 && now - cloud_received_ <= max_age &&
                          std::abs(nearest - cloud_distance_) < 0.8 ? cloud_hits_ + 1 : 1;
            cloud_distance_ = nearest;
            cloud_received_ = now;
        } catch (const std::exception& ex) {
            cloud_hits_ = 0;
            RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000,
                                 "Finish obstacle cloud unavailable: %s", ex.what());
        }
    }
private:
    rclcpp::Node::SharedPtr node_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    rclcpp::Subscription<Obstacles>::SharedPtr sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
    bool armed_ = false;
    int hits_ = 0;
    uint32_t id_ = 0;
    double armed_at_ = 0.0, received_ = -1e9, distance_ = 0.0;
    int cloud_hits_ = 0;
    double cloud_received_ = -1e9, cloud_distance_ = 0.0;
};

// Explicit, latched distance goals for the isolated tests. LaneFollowing stays
// active while the stop server monitors the approach and owns final velocity.
class FunctionTestStop : public BT::RosActionNode<stop_interfaces::action::Stop> {
public:
    FunctionTestStop(const std::string& name, const BT::NodeConfig& config,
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
        if ((goal.target_class != "stop_sign" && goal.target_class != "finish_barrel") ||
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
        const double min_gap = getInput<std::string>("target_class").value() == "finish_barrel" ? 0.15 : 0.0;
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

class WaitForFunctionTestStop : public BT::StatefulActionNode {
public:
    WaitForFunctionTestStop(const std::string& name, const BT::NodeConfig& config)
        : BT::StatefulActionNode(name, config) {}
    static BT::PortsList providedPorts() { return {BT::InputPort<bool>("stopped")}; }
    BT::NodeStatus onStart() override { return onRunning(); }
    BT::NodeStatus onRunning() override {
        auto stopped = getInput<bool>("stopped");
        return stopped && stopped.value() ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
    }
    void onHalted() override {}
};

// Never returns SUCCESS: the continuously ticking executor cannot restart a
// completed/failed test. The stop server retains the final zero-velocity hold.
class HoldFunctionTest : public BT::StatefulActionNode {
public:
    HoldFunctionTest(const std::string& name, const BT::NodeConfig& config,
                     rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr gate,
                     rclcpp::Publisher<std_msgs::msg::String>::SharedPtr result)
        : BT::StatefulActionNode(name, config), gate_(std::move(gate)), result_(std::move(result)) {}
    static BT::PortsList providedPorts() { return {BT::InputPort<std::string>("result")}; }
    BT::NodeStatus onStart() override {
        std_msgs::msg::String msg;
        msg.data = getInput<std::string>("result").value();
        result_->publish(msg);
        RCLCPP_INFO(rclcpp::get_logger("bt"), "Function test: %s", msg.data.c_str());
        return onRunning();
    }
    BT::NodeStatus onRunning() override {
        gate_->publish(std_msgs::msg::Bool{});
        return BT::NodeStatus::RUNNING;
    }
    void onHalted() override { gate_->publish(std_msgs::msg::Bool{}); }
private:
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr gate_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr result_;
};
}  // namespace bt
