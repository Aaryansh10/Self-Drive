#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "stop_interfaces/action/stop.hpp"
#include "stop_action/stop_logic.hpp"
#include "vision_interfaces/msg/detection_array.hpp"

namespace igvc_stop {

using Stop = stop_interfaces::action::Stop;
using GoalHandle = rclcpp_action::ServerGoalHandle<Stop>;

enum class State { MONITORING, BRAKING, STOPPED };

static const char * state_name(State s) {
    switch (s) {
        case State::MONITORING: return "MONITORING";
        case State::BRAKING: return "BRAKING";
        case State::STOPPED: return "STOPPED";
    }
    return "UNKNOWN";
}

class StopActionServer : public rclcpp::Node {
public:
    StopActionServer() : Node("stop_action_server") {
        declare_parameters();
        load_parameters();

        odom_sub = create_subscription<nav_msgs::msg::Odometry>(
            odom_topic, rclcpp::SensorDataQoS(),
            std::bind(&StopActionServer::odom_callback, this, std::placeholders::_1));
        cmd_pub = create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic, 10);
        approach_distance_pub = create_publisher<std_msgs::msg::Float32>("/function_test/stop_approach_distance", 10);
        // Single owner of the actuator topic: navigation passes through only before braking.
        drive_sub = create_subscription<geometry_msgs::msg::Twist>(
            get_parameter("drive_cmd_topic").as_string(), 10,
            [this](geometry_msgs::msg::Twist::ConstSharedPtr msg) {
                if (!fault_latched && !finish_latched && (!goal_handle || (state == State::MONITORING &&
                    have_odom && now().seconds() - odom_received <= odom_timeout))) {
                    auto cmd = *msg;
                    if (goal_handle && target_class == "stop_sign" && align_heading_to_stop_line && !have_approach_heading)
                        cmd = geometry_msgs::msg::Twist{};
                    if (heading_hold_active()) cmd.angular.z = heading_command(cmd.linear.x);
                    if (!goal_handle && release_ramp_active) {
                        const double t = now().seconds();
                        const double dt = std::clamp(t - release_ramp_time, 0.0, 0.1);
                        release_ramp_time = t;
                        const double requested = std::max(0.0, cmd.linear.x);
                        const double limited = std::min(requested, release_ramp_speed + 0.5 * dt);
                        cmd.angular.z = requested > 1e-6 ? cmd.angular.z * limited / requested : 0.0;
                        cmd.linear.x = limited;
                        release_ramp_speed = limited;
                        if (requested > 0.05 && limited >= requested - 1e-6) release_ramp_active = false;
                    }
                    if (goal_handle && state == State::MONITORING && target_class == "stop_sign") {
                        const bool moving_command = std::abs(cmd.linear.x) > 0.05;
                        if (have_approach_command && moving_command != approach_command_moving) {
                            RCLCPP_INFO(get_logger(), "Stop approach navigation command %s (speed=%.2f m/s, remaining=%.2f m)",
                                moving_command ? "resumed" : "paused", v_meas,
                                have_distance ? obstacle_s - odometer : -1.0);
                        }
                        approach_command_moving = moving_command;
                        have_approach_command = true;
                    }
                    cmd_pub->publish(cmd);
                }
            });
        line_heading_sub = create_subscription<geometry_msgs::msg::PoseStamped>(
            "/function_test/stop_line_heading", 10,
            [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr msg) {
                const auto & q = msg->pose.orientation;
                const double norm = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
                const double stamp = rclcpp::Time(msg->header.stamp).seconds();
                const double age = now().seconds() - stamp;
                if (!align_heading_to_stop_line || msg->header.frame_id != "odom" ||
                    !std::isfinite(norm) || norm < 0.9 || norm > 1.1 || age < -0.05 || age > 0.5) return;
                const double yaw = std::atan2(2.0*(q.w*q.z + q.x*q.y), 1.0-2.0*(q.y*q.y + q.z*q.z));
                line_heading = yaw;
                line_heading_stamp = stamp;
                if (goal_handle && target_class == "stop_sign" && state == State::MONITORING) {
                    if (!have_approach_heading) {
                        approach_heading = yaw;
                        have_approach_heading = true;
                    } else {
                        const double delta = std::remainder(yaw - approach_heading, 2.0 * 3.14159265358979323846);
                        if (std::abs(delta) < 0.3) approach_heading += 0.2 * delta;
                    }
                }
            });
        intersection_path_sub = create_subscription<std_msgs::msg::Bool>(
            "/intersection_path/ready", rclcpp::QoS(1).reliable().transient_local(),
            [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
                // Only a readiness event received during this stop can release
                // the hold. The bridge emits it after Nav2 accepts the path.
                if (goal_handle && target_class == "stop_sign" && state == State::STOPPED)
                    intersection_path_ready = msg->data;
            });
        lane_sub = create_subscription<vision_interfaces::msg::DetectionArray>(
            get_parameter("lane_detections_topic").as_string(), rclcpp::SensorDataQoS(),
            [this](vision_interfaces::msg::DetectionArray::ConstSharedPtr msg) {
                const double t = now().seconds();
                bool occupied = false;
                for (const auto & d : msg->detections) {
                    // Invalid pedestrian depth is not evidence that the lane is clear.
                    if (d.class_name == "pedestrian" && (!d.depth_valid || d.is_in_lane)) occupied = true;
                }
                if (occupied || !have_lane || t - lane_received > detection_timeout) clear_since = t;
                pedestrian_present = occupied;
                lane_received = t;
                have_lane = true;
            });

        action_server = rclcpp_action::create_server<Stop>(
            this, "stop",
            std::bind(&StopActionServer::handle_goal, this, std::placeholders::_1, std::placeholders::_2),
            std::bind(&StopActionServer::handle_cancel, this, std::placeholders::_1),
            std::bind(&StopActionServer::handle_accepted, this, std::placeholders::_1));

        timer = rclcpp::create_timer(
            this, get_clock(), rclcpp::Duration::from_seconds(1.0 / control_rate_hz),
            std::bind(&StopActionServer::control_loop, this));

        RCLCPP_INFO(get_logger(),
            "Stop action server ready: %zu profile(s), a_comfort=%.2f a_max=%.2f t_lat=%.2f",
            profiles.size(), a_comfort, a_max, t_lat);
    }

private:
    // ------------------------------------------------------------------ parameters
    void declare_parameters() {
        declare_parameter<std::string>("odom_topic", "/odom");
        declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
        declare_parameter<std::string>("drive_cmd_topic", "/cmd_vel_drive");
        declare_parameter<std::string>("lane_detections_topic", "/detections_lane");
        declare_parameter<double>("detection_timeout", 1.0);
        declare_parameter<double>("odom_timeout", 1.0);
        declare_parameter<double>("pedestrian_clear_time", 0.5);
        declare_parameter<double>("control_rate_hz", 20.0);
        declare_parameter<double>("a_comfort", 1.0);
        declare_parameter<double>("a_max", 2.5);
        declare_parameter<double>("latency", 0.15);
        declare_parameter<double>("target_fraction", 0.5);
        declare_parameter<double>("stop_speed_threshold", 0.03);
        declare_parameter<double>("sensor_to_front_offset", 0.0);
        declare_parameter<double>("goal_timeout", 30.0);
        declare_parameter<bool>("wait_for_intersection_path", false);
        declare_parameter<bool>("straight_stop_approach", false);
        declare_parameter<bool>("align_heading_to_stop_line", false);
        declare_parameter<double>("stop_sign_hold_time", 2.0);
        declare_parameter<std::vector<std::string>>("profile_names", std::vector<std::string>{});
        declare_parameter<double>("default_profile.min_distance", 0.5);
        declare_parameter<double>("default_profile.max_distance", 1.5);
        declare_parameter<double>("default_profile.max_speed", 2.2);
    }

    void load_parameters() {
        odom_topic = get_parameter("odom_topic").as_string();
        cmd_vel_topic = get_parameter("cmd_vel_topic").as_string();
        control_rate_hz = get_parameter("control_rate_hz").as_double();
        a_comfort = get_parameter("a_comfort").as_double();
        a_max = get_parameter("a_max").as_double();
        t_lat = get_parameter("latency").as_double();
        target_fraction = get_parameter("target_fraction").as_double();
        v_stop = get_parameter("stop_speed_threshold").as_double();
        sensor_offset = get_parameter("sensor_to_front_offset").as_double();
        goal_timeout = get_parameter("goal_timeout").as_double();
        wait_for_intersection_path = get_parameter("wait_for_intersection_path").as_bool();
        straight_stop_approach = get_parameter("straight_stop_approach").as_bool();
        align_heading_to_stop_line = get_parameter("align_heading_to_stop_line").as_bool();
        stop_sign_hold_time = get_parameter("stop_sign_hold_time").as_double();
        detection_timeout = get_parameter("detection_timeout").as_double();
        odom_timeout = get_parameter("odom_timeout").as_double();
        clear_time = get_parameter("pedestrian_clear_time").as_double();
        if (odom_timeout <= 0.0 || detection_timeout <= 0.0 || clear_time < 0.0 || v_stop <= 0.0 ||
            !std::isfinite(stop_sign_hold_time) || stop_sign_hold_time < 0.0) {
            throw std::runtime_error("Invalid detection timeout, clear time, or stop threshold");
        }

        if (control_rate_hz <= 0.0 || a_comfort <= 0.0 || a_max < a_comfort || t_lat < 0.0 || goal_timeout <= 0.0) {
            throw std::runtime_error("Invalid parameters: need control_rate_hz>0, a_comfort>0, a_max>=a_comfort, latency>=0, goal_timeout>0");
        }

        default_profile = read_profile("default_profile.", "default_profile");
        const auto profile_names = get_parameter("profile_names").as_string_array();
        for (const auto & name : profile_names) {
            if (name.empty()) continue;
            const std::string prefix = "profiles." + name + ".";
            declare_parameter<double>(prefix + "min_distance", default_profile.min_distance);
            declare_parameter<double>(prefix + "max_distance", default_profile.max_distance);
            declare_parameter<double>(prefix + "max_speed", default_profile.max_speed);
            profiles[name] = read_profile(prefix, name);
        }
    }

    Profile read_profile(const std::string & prefix, const std::string & label) {
        Profile p;
        p.min_distance = get_parameter(prefix + "min_distance").as_double();
        p.max_distance = get_parameter(prefix + "max_distance").as_double();
        p.max_speed = get_parameter(prefix + "max_speed").as_double();
        if (p.min_distance < 0.0 || p.max_distance < p.min_distance) {
            throw std::runtime_error("Incorrect distance parameters for profile: " + label);
        }
        return p;
    }

    // ------------------------------------------------------------------ odometry
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg) {
        const double x = msg->pose.pose.position.x;
        const double y = msg->pose.pose.position.y;
        if (have_odom) {
            odometer += std::hypot(x - last_x, y - last_y);
        }
        last_x = x;
        last_y = y;
        have_odom = true;
        odom_received = now().seconds();
        // Odometry producers can report planar motion on either axis. Using
        // only X underestimates speed (and braking distance) when the reported
        // velocity is expressed in world axes or the vehicle moves laterally.
        v_meas = std::hypot(msg->twist.twist.linear.x, msg->twist.twist.linear.y);
        w_meas = msg->twist.twist.angular.z;
        const auto & q = msg->pose.pose.orientation;
        yaw_meas = std::atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        if (goal_handle && straight_stop_approach && !align_heading_to_stop_line && target_class == "stop_sign" && !have_approach_heading) {
            approach_heading = yaw_meas;
            have_approach_heading = true;
        }
    }

    // ------------------------------------------------------------------ action callbacks
    rclcpp_action::GoalResponse handle_goal(const rclcpp_action::GoalUUID &, std::shared_ptr<const Stop::Goal> goal) {
        // Repeating an immediate halt is idempotent and cannot release the
        // terminal hold (e.g. the BT rejected an out-of-window finish result).
        if (finish_latched && !(goal->target_class == "finish_barrel" && goal->obstacle_distance == 0.0F)) {
            RCLCPP_WARN(get_logger(), "Function test finished: restart the stop server for another run");
            return rclcpp_action::GoalResponse::REJECT;
        }
        if (goal_handle) {
            RCLCPP_WARN(get_logger(), "Rejecting goal: another goal is active");
            return rclcpp_action::GoalResponse::REJECT;
        }
        if (goal->target_class != "pedestrian" && goal->target_class != "stop_sign" &&
            goal->target_class != "finish_barrel" && goal->target_class != "finish_pedestrian") {
            RCLCPP_WARN(get_logger(), "Rejecting unsupported stop class: %s", goal->target_class.c_str());
            return rclcpp_action::GoalResponse::REJECT;
        }
        if (!std::isfinite(goal->hold_time) || !(goal->hold_time >= 0.0F)) {
            RCLCPP_WARN(get_logger(), "Rejecting goal: invalid hold_time");
            return rclcpp_action::GoalResponse::REJECT;
        }
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
    }

    rclcpp_action::CancelResponse handle_cancel(const std::shared_ptr<GoalHandle>) {
        return rclcpp_action::CancelResponse::ACCEPT;
    }

    void handle_accepted(const std::shared_ptr<GoalHandle> gh) {
        goal_handle = gh;
        const auto goal = gh->get_goal();
        hold_time = goal->target_class == "stop_sign" ? stop_sign_hold_time : 0.0;
        fault_latched = false;
        target_class = goal->target_class;
        release_ramp_active = false;
        have_approach_command = false;
        stopped_motion_reported = false;
        have_approach_heading = straight_stop_approach && target_class == "stop_sign" && have_odom &&
            now().seconds() - odom_received <= odom_timeout;
        if (have_approach_heading) approach_heading = yaw_meas;
        if (align_heading_to_stop_line && target_class == "stop_sign") {
            const double age = now().seconds() - line_heading_stamp;
            have_approach_heading = age >= -0.05 && age <= 0.5;
            if (have_approach_heading) approach_heading = line_heading;
            else RCLCPP_WARN(get_logger(), "Waiting for a fresh stop-line heading before approaching");
        }
        intersection_path_ready = false;

        const auto it = profiles.find(target_class == "finish_pedestrian" ? "pedestrian" : target_class);
        if (it != profiles.end()) {
            profile = it->second;
        } else {
            profile = default_profile;
            RCLCPP_WARN(get_logger(), "No profile for class '%s': using default_profile [%.2f, %.2f]",
                target_class.c_str(), profile.min_distance, profile.max_distance);
        }
        gap = target_gap(profile, target_fraction);

        const double d0 = static_cast<double>(goal->obstacle_distance);
        have_distance = std::isfinite(d0) && d0 > 0.0;
        if (have_distance) {
            obstacle_s = odometer + d0 - sensor_offset;
            last_distance = d0 - sensor_offset;
        } else {
            last_distance = 0.0;
            RCLCPP_WARN(get_logger(), "Goal has no obstacle_distance: braking to a halt immediately");
        }

        state = State::MONITORING;
        v_cmd = 0.0;
        trigger_speed = 0.0;
        trigger_odometer = 0.0;
        const auto n = this->now();
        goal_start = n;
        last_tick = n;
        last_feedback = n;
        RCLCPP_INFO(get_logger(), "Goal accepted (class='%s', distance=%.2f m, hold_time=%.1f s, target gap=%.2f m)",
            target_class.c_str(), have_distance ? last_distance : -1.0, hold_time, gap);
    }

    // ------------------------------------------------------------------ helpers
    bool heading_hold_active() const {
        return goal_handle && target_class == "stop_sign" && straight_stop_approach && have_approach_heading;
    }

    double heading_command(double speed) const {
        const double error = std::remainder(approach_heading - yaw_meas, 2.0 * 3.14159265358979323846);
        return std::clamp(error, -0.4, 0.4) * std::clamp(speed, 0.0, 1.0);
    }

    void publish_cmd(double v_cmd_val) {
        geometry_msgs::msg::Twist cmd;
        cmd.linear.x = v_cmd_val;
        const double v = std::fabs(v_meas);
        if (heading_hold_active()) {
            cmd.angular.z = heading_command(v_cmd_val);
        } else if (v > 0.1) {
            cmd.angular.z = w_meas * std::min(1.0, v_cmd_val / v);
        }
        cmd_pub->publish(cmd);
    }

    void finish(bool success, const std::string & message) {
        publish_approach_distance(-1.0);
        if (success && target_class == "stop_sign" && straight_stop_approach) {
            release_ramp_active = true;
            release_ramp_speed = 0.0;
            release_ramp_time = now().seconds();
        }
        auto result = std::make_shared<Stop::Result>();
        result->success = success;
        result->message = message;
        result->class_name = target_class;
        result->final_distance = static_cast<float>(have_distance ? last_distance : -1.0);
        result->stopping_distance = static_cast<float>(odometer - trigger_odometer);
        result->trigger_speed = static_cast<float>(trigger_speed);
        if (goal_handle->is_canceling()) {
            goal_handle->canceled(result);
        } else if (success) {
            goal_handle->succeed(result);
        } else {
            goal_handle->abort(result);
        }
        RCLCPP_INFO(get_logger(), "Goal finished: %s", message.c_str());
        goal_handle.reset();
    }

    void begin_braking(double v, double trig) {
        publish_approach_distance(-1.0);
        state = State::BRAKING;
        v_cmd = v;
        trigger_speed = v;
        trigger_odometer = odometer;
        RCLCPP_INFO(get_logger(), "Brake trigger: %s at %.2f m (trigger %.2f m), speed %.2f m/s",
            target_class.c_str(), have_distance ? last_distance : -1.0, trig, v);
    }

    // ------------------------------------------------------------------ control loop
    void control_loop() {
        if (!goal_handle) {
            if (fault_latched || finish_latched) publish_cmd(0.0);
            return;
        }
        const auto now_t = this->now();

        if (goal_handle->is_canceling()) {
            if (target_class == "finish_barrel" || target_class == "finish_pedestrian") fault_latched = true;
            publish_cmd(0.0);
            finish(false, "cancelled");
            return;
        }
        if (state != State::STOPPED && (now_t - goal_start).seconds() > goal_timeout) {
            fault_latched = true;
            publish_cmd(0.0);
            finish(false, "timeout: brake point never reached / never stopped");
            return;
        }
        if (!have_odom || now_t.seconds() - odom_received > odom_timeout) {
            publish_approach_distance(-1.0);
            publish_cmd(0.0);
            if (state == State::STOPPED) stopped_at = now_t;
            return;
        }

        const double dt = std::clamp((now_t - last_tick).seconds(), 1e-3, 0.5);
        last_tick = now_t;
        const double v = std::fabs(v_meas);

        if (have_distance) {
            last_distance = obstacle_s - odometer;
        }
        if (straight_stop_approach && target_class == "stop_sign" && state == State::MONITORING && have_distance)
            publish_approach_distance(last_distance);

        Stop::Feedback fb;
        fb.class_name = target_class;
        fb.distance = static_cast<float>(have_distance ? last_distance : -1.0);

        if (state == State::MONITORING) {
            if (!have_distance) {
                begin_braking(v, 0.0);
            } else {
                const double trig = trigger_distance(v, a_comfort, t_lat, gap);
                fb.trigger_distance = static_cast<float>(trig);
                if (v > profile.max_speed) {
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                        "Speed %.2f m/s exceeds max_speed %.2f of class '%s': stop window not guaranteed",
                        v, profile.max_speed, target_class.c_str());
                }
                if (last_distance <= trig) {
                    begin_braking(v, trig);
                }
            }
        }

        if (state == State::BRAKING) {
            const double v_ref = have_distance ?
                reference_speed(last_distance, v, a_comfort, t_lat, gap) :
                v_cmd - a_comfort * dt;  
            v_cmd = next_command(v_cmd, v_ref, a_max, dt);
            publish_cmd(v_cmd);

            if (v < v_stop && v_cmd < v_stop) {
                if (align_heading_to_stop_line && target_class == "stop_sign" &&
                    (!have_approach_heading || std::abs(std::remainder(approach_heading - yaw_meas,
                        2.0 * 3.14159265358979323846)) > 0.15)) {
                    fault_latched = true;
                    publish_cmd(0.0);
                    RCLCPP_ERROR(get_logger(), "Stop-line heading unavailable or misaligned; cannot cross safely");
                    finish(false, "stop-line heading unavailable or misaligned");
                    return;
                }
                state = State::STOPPED;
                stopped_at = now_t;
                v_cmd = 0.0;
                RCLCPP_INFO(get_logger(), "Stopped: gap %.2f m, stopping distance %.2f m",
                    have_distance ? last_distance : -1.0, odometer - trigger_odometer);
            }
        } else if (state == State::STOPPED) {
            v_cmd = 0.0;
            publish_cmd(0.0);
            const double t = now_t.seconds();
            const bool lane_clear = have_lane && t - lane_received <= detection_timeout &&
                !pedestrian_present && t - clear_since >= clear_time;
            // Also protect a sign stop if a pedestrian enters during its two-second dwell.
            if (v >= v_stop) {
                stopped_at = now_t;
                if (!stopped_motion_reported) {
                    RCLCPP_WARN(get_logger(), "Motion detected during zero-command stop hold: %.2f m/s; dwell restarted", v);
                    stopped_motion_reported = true;
                }
            } else {
                stopped_motion_reported = false;
            }
            const bool terminal = target_class == "finish_barrel" || target_class == "finish_pedestrian";
            const bool path_ready = terminal || target_class != "stop_sign" ||
                !wait_for_intersection_path || intersection_path_ready;
            if (v < v_stop && (terminal || lane_clear) && path_ready &&
                (now_t - stopped_at).seconds() >= hold_time) {
                // A successful terminal stop must never resume cached navigation
                // commands, even if the BT disconnects or is ticked again.
                if (terminal) finish_latched = true;
                finish(true, "stopped");
                return;
            }
        }

        if ((now_t - last_feedback).seconds() >= 0.1) {
            last_feedback = now_t;
            auto msg = std::make_shared<Stop::Feedback>(fb);
            msg->state = state_name(state);
            msg->speed = static_cast<float>(v);
            msg->cmd_speed = static_cast<float>(v_cmd);
            goal_handle->publish_feedback(msg);
        }
    }

    // ------------------------------------------------------------------ members
    void publish_approach_distance(double distance) {
        if (!straight_stop_approach) return;
        std_msgs::msg::Float32 msg;
        msg.data = static_cast<float>(distance);
        approach_distance_pub->publish(msg);
    }
    // parameters
    std::string odom_topic, cmd_vel_topic;
    bool have_lane{false}, pedestrian_present{true}, fault_latched{false}, finish_latched{false};
    bool wait_for_intersection_path{false}, intersection_path_ready{false};
    double lane_received{0.0}, clear_since{0.0}, detection_timeout{1.0}, clear_time{0.5};
    rclcpp::Subscription<vision_interfaces::msg::DetectionArray>::SharedPtr lane_sub;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr drive_sub;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr line_heading_sub;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr intersection_path_sub;
    double control_rate_hz{20.0}, a_comfort{1.0}, a_max{2.5}, t_lat{0.15};
    double target_fraction{0.5}, v_stop{0.03}, sensor_offset{0.0}, goal_timeout{30.0};
    std::unordered_map<std::string, Profile> profiles;
    Profile default_profile;

    // odometry
    bool have_odom{false};
    double odom_received{0.0}, odom_timeout{1.0};
    double last_x{0.0}, last_y{0.0}, odometer{0.0}, v_meas{0.0}, w_meas{0.0};
    double yaw_meas{0.0}, approach_heading{0.0};
    bool straight_stop_approach{false}, have_approach_heading{false};
    bool align_heading_to_stop_line{false};
    double line_heading{0.0}, line_heading_stamp{-1e9};
    bool have_approach_command{false}, approach_command_moving{false};
    bool stopped_motion_reported{false};
    double stop_sign_hold_time{2.0};
    bool release_ramp_active{false};
    double release_ramp_speed{0.0}, release_ramp_time{0.0};

    // current goal
    std::shared_ptr<GoalHandle> goal_handle;
    State state{State::MONITORING};
    Profile profile;
    std::string target_class;
    bool have_distance{false};
    double hold_time{0.0}, gap{0.0}, obstacle_s{0.0}, last_distance{0.0};
    double v_cmd{0.0}, trigger_speed{0.0}, trigger_odometer{0.0};
    rclcpp::Time goal_start{0, 0, RCL_ROS_TIME}, last_tick{0, 0, RCL_ROS_TIME},
        last_feedback{0, 0, RCL_ROS_TIME}, stopped_at{0, 0, RCL_ROS_TIME};

    // ROS handles
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr approach_distance_pub;
    rclcpp_action::Server<Stop>::SharedPtr action_server;
    rclcpp::TimerBase::SharedPtr timer;
};

}  

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<igvc_stop::StopActionServer>());
    rclcpp::shutdown();
    return 0;
}
