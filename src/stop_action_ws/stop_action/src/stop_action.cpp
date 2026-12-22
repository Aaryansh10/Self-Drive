#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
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
        // Single owner of the actuator topic: navigation passes through only before braking.
        drive_sub = create_subscription<geometry_msgs::msg::Twist>(
            get_parameter("drive_cmd_topic").as_string(), 10,
            [this](geometry_msgs::msg::Twist::ConstSharedPtr msg) {
                if (!terminal_latched && !fault_latched && (!goal_handle || (state == State::MONITORING &&
                    have_odom && now().seconds() - odom_received <= odom_timeout))) cmd_pub->publish(*msg);
            });
        lane_sub = create_subscription<vision_interfaces::msg::DetectionArray>(
            get_parameter("lane_detections_topic").as_string(), rclcpp::SensorDataQoS(),
            [this](vision_interfaces::msg::DetectionArray::ConstSharedPtr msg) {
                const double t = now().seconds();
                bool occupied = false;
                double nearest_barrel = std::numeric_limits<double>::infinity();
                const double sign_age = t - rclcpp::Time(msg->header.stamp).seconds();
                for (const auto & d : msg->detections) {
                    if (sign_age >= -0.05 && sign_age <= detection_timeout &&
                        (d.class_name == "stop_sign" || d.class_name == "Stop_Sign") &&
                        d.is_in_lane && d.depth_valid &&
                        std::isfinite(d.distance) && d.distance > 0.0F) {
                        valid_stop_sign_present = true;
                        valid_stop_sign_stamp = rclcpp::Time(msg->header.stamp).seconds();
                        valid_stop_sign_s = odometer + d.distance - sensor_offset -
                            std::max(0.0, v_meas) * std::max(0.0, sign_age);
                    }
                    if (sign_age >= -0.05 && sign_age <= detection_timeout &&
                        d.class_name == "pedestrian" && d.is_in_lane && d.depth_valid &&
                        std::isfinite(d.position.x) && d.position.x > 0.0) {
                        // Use forward clearance, not radial range; never let a
                        // smoothed/stale track put a closer live pedestrian farther away.
                        const double anchor = odometer + d.position.x - sensor_offset -
                            std::max(0.0, v_meas) * std::max(0.0, sign_age);
                        if (t - pedestrian_distance_stamp > detection_timeout)
                            pedestrian_s = anchor;
                        else pedestrian_s = std::min(pedestrian_s, anchor);
                        pedestrian_distance_stamp = t;
                        if (goal_handle && target_class == "pedestrian" && have_distance)
                            obstacle_s = std::min(obstacle_s, anchor);
                    }
                    if (sign_age >= -0.05 && sign_age <= detection_timeout &&
                        d.class_name == "barrel" && d.is_in_lane && d.depth_valid &&
                        std::isfinite(d.position.x) && d.position.x > 0.0) {
                        nearest_barrel = std::min(nearest_barrel, d.position.x);
                    }
                    // Invalid pedestrian depth is not evidence that the lane is clear.
                    if (d.class_name == "pedestrian" && (!d.depth_valid || d.is_in_lane)) occupied = true;
                }
                if (sign_age < -0.05 || sign_age > detection_timeout) return;
                if (std::isfinite(nearest_barrel)) {
                    barrel_stamp = t;
                    barrel_s = odometer + nearest_barrel - sensor_offset -
                        std::max(0.0, v_meas) * std::max(0.0, sign_age);
                    if (goal_handle && target_class == "barrel" && have_distance)
                        obstacle_s = std::min(obstacle_s, barrel_s);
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
        declare_parameter<bool>("allow_barrel_stops", false);
        declare_parameter<double>("detection_timeout", 1.0);
        declare_parameter<double>("stop_event_timeout", 20.0);
        declare_parameter<double>("stop_event_distance_tolerance", 1.5);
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
        detection_timeout = get_parameter("detection_timeout").as_double();
        stop_event_timeout = get_parameter("stop_event_timeout").as_double();
        stop_event_tolerance = get_parameter("stop_event_distance_tolerance").as_double();
        odom_timeout = get_parameter("odom_timeout").as_double();
        clear_time = get_parameter("pedestrian_clear_time").as_double();
        if (odom_timeout <= 0.0 || detection_timeout <= 0.0 || clear_time < 0.0 || v_stop <= 0.0) {
            throw std::runtime_error("Invalid detection timeout, clear time, or stop threshold");
        }

        if (control_rate_hz <= 0.0 || a_comfort <= 0.0 || a_max < a_comfort || t_lat < 0.0 || goal_timeout <= 0.0) {
            throw std::runtime_error("Invalid parameters: need control_rate_hz>0, a_comfort>0, a_max>=a_comfort, latency>=0, goal_timeout>0");
        }

        default_profile = read_profile("default_profile.", "default_profile");
        auto profile_names = get_parameter("profile_names").as_string_array();
        // Supported stop classes always have their own defaults, even when
        // launched directly or when profile_names is omitted from a YAML file.
        for (const std::string name : {"pedestrian", "stop_sign", "barrel"})
            if (std::find(profile_names.begin(), profile_names.end(), name) == profile_names.end())
                profile_names.push_back(name);
        for (const auto & name : profile_names) {
            if (name.empty()) continue;
            const std::string prefix = "profiles." + name + ".";
            const Profile defaults = name == "pedestrian" ? Profile{1.524, 2.1336, 2.2} :
                name == "stop_sign" ? Profile{0.05, 0.3, 2.2} :
                name == "barrel" ? Profile{0.15, 0.9144, 2.2} : default_profile;
            declare_parameter<double>(prefix + "min_distance", defaults.min_distance);
            declare_parameter<double>(prefix + "max_distance", defaults.max_distance);
            declare_parameter<double>(prefix + "max_speed", default_profile.max_speed);
            profiles[name] = read_profile(prefix, name);
            RCLCPP_INFO(get_logger(), "Stop profile %s: allowed gap [%.2f, %.2f] m, target %.2f m",
                name.c_str(), profiles[name].min_distance, profiles[name].max_distance,
                target_gap(profiles[name], target_fraction));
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
        v_meas = msg->twist.twist.linear.x;
        w_meas = msg->twist.twist.angular.z;
    }

    // ------------------------------------------------------------------ action callbacks
    rclcpp_action::GoalResponse handle_goal(const rclcpp_action::GoalUUID &, std::shared_ptr<const Stop::Goal> goal) {
        if (goal_handle || terminal_latched) {
            RCLCPP_WARN(get_logger(), "Rejecting goal: another goal is active");
            return rclcpp_action::GoalResponse::REJECT;
        }
        if (goal->target_class == "barrel" &&
            (!get_parameter("allow_barrel_stops").as_bool() || !goal->terminal_stop ||
             !std::isfinite(goal->obstacle_distance) || goal->obstacle_distance <= 0.0F ||
             now().seconds() - barrel_stamp > detection_timeout ||
             std::abs(barrel_s - odometer - (goal->obstacle_distance - sensor_offset)) > stop_event_tolerance)) {
            RCLCPP_WARN(get_logger(), "Rejecting barrel stop: test mode, terminal goal and matching live in-lane barrel required");
            return rclcpp_action::GoalResponse::REJECT;
        }
        if (goal->target_class == "hold" && !goal->terminal_stop)
            return rclcpp_action::GoalResponse::REJECT;
        if (goal->target_class != "pedestrian" && goal->target_class != "stop_sign" &&
            goal->target_class != "barrel" && goal->target_class != "hold") {
            RCLCPP_WARN(get_logger(), "Rejecting unsupported stop class: %s", goal->target_class.c_str());
            return rclcpp_action::GoalResponse::REJECT;
        }
        if (goal->target_class == "stop_sign" &&
            (!valid_stop_sign_present || now().seconds() - valid_stop_sign_stamp > stop_event_timeout ||
             valid_stop_sign_s - odometer < -0.5 ||
             !std::isfinite(goal->obstacle_distance) ||
             std::abs(valid_stop_sign_s - odometer - (goal->obstacle_distance - sensor_offset)) > stop_event_tolerance)) {
            RCLCPP_WARN(get_logger(),
                "Rejecting stop-sign goal: no matching remembered in-lane stop event (seen=%d, age=%.2f s, remembered=%.2f m, goal=%.2f m)",
                valid_stop_sign_present, now().seconds() - valid_stop_sign_stamp,
                valid_stop_sign_s - odometer, goal->obstacle_distance);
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
        terminal_stop = goal->terminal_stop;
        hold_time = goal->target_class == "stop_sign" ? 2.0 : 0.0;
        fault_latched = false;
        target_class = goal->target_class;

        const auto it = profiles.find(target_class);
        if (it != profiles.end()) {
            profile = it->second;
        } else {
            profile = default_profile;
            RCLCPP_WARN(get_logger(), "No profile for class '%s': using default_profile [%.2f, %.2f]",
                target_class.c_str(), profile.min_distance, profile.max_distance);
        }
        gap = target_gap(profile, target_fraction);

        const double d0 = goal->target_class == "hold" ? 0.0 : static_cast<double>(goal->obstacle_distance);
        have_distance = std::isfinite(d0) && d0 > 0.0;
        if (have_distance) {
            obstacle_s = odometer + d0 - sensor_offset;
            last_distance = d0 - sensor_offset;
        } else {
            last_distance = 0.0;
            RCLCPP_WARN(get_logger(), "Goal has no obstacle_distance: braking to a halt immediately");
        }

        if (target_class == "stop_sign" && have_distance) {
            // The BT distance can lag the robot while a goal travels through
            // tracking and action discovery. Keep the validated line's anchor;
            // do not place it d0 metres ahead of the robot a second time.
            obstacle_s = valid_stop_sign_s;
            last_distance = obstacle_s - odometer;
        }
        if (target_class == "barrel" && have_distance) {
            obstacle_s = barrel_s;
            last_distance = obstacle_s - odometer;
        }
        if (target_class == "pedestrian" && have_distance &&
            now().seconds() - pedestrian_distance_stamp <= detection_timeout) {
            obstacle_s = std::min(obstacle_s, pedestrian_s);
            last_distance = obstacle_s - odometer;
        }
        if (have_distance && last_distance < profile.min_distance) {
            RCLCPP_WARN(get_logger(),
                "Late %s goal: clearance %.2f m already below configured minimum %.2f m; braking immediately",
                target_class.c_str(), last_distance, profile.min_distance);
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
    void publish_cmd(double v_cmd_val) {
        geometry_msgs::msg::Twist cmd;
        cmd.linear.x = v_cmd_val;
        const double v = std::fabs(v_meas);
        if (v > 0.1) {
            cmd.angular.z = w_meas * std::min(1.0, v_cmd_val / v);
        }
        cmd_pub->publish(cmd);
    }

    void finish(bool success, const std::string & message) {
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
        if (success && target_class == "stop_sign") valid_stop_sign_present = false;
        RCLCPP_INFO(get_logger(), "Goal finished: %s", message.c_str());
        goal_handle.reset();
    }

    void begin_braking(double v, double trig) {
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
            if (fault_latched || terminal_latched) publish_cmd(0.0);
            return;
        }
        const auto now_t = this->now();

        if (goal_handle->is_canceling()) {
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
            if (v >= v_stop) stopped_at = now_t;
            if (v < v_stop && terminal_stop && (now_t - stopped_at).seconds() >= hold_time) {
                terminal_latched = true; // No drive passthrough or further goals until a new run.
                const bool in_window = !have_distance ||
                    (last_distance >= profile.min_distance && last_distance <= profile.max_distance);
                finish(in_window, in_window ? "terminal stop: held until server restart" :
                       "terminal stop outside required gap: held until server restart");
                return;
            }
            if (v < v_stop && !terminal_stop && lane_clear && (now_t - stopped_at).seconds() >= hold_time) {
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
    // parameters
    std::string odom_topic, cmd_vel_topic;
    bool terminal_stop{false}, terminal_latched{false};
    double barrel_stamp{-1e9}, barrel_s{0.0};
    bool valid_stop_sign_present{false};
    double valid_stop_sign_stamp{0.0}, valid_stop_sign_s{0.0};
    double stop_event_timeout{20.0}, stop_event_tolerance{1.5};
    double pedestrian_s{0.0}, pedestrian_distance_stamp{-1e9};
    bool have_lane{false}, pedestrian_present{true}, fault_latched{false};
    double lane_received{0.0}, clear_since{0.0}, detection_timeout{1.0}, clear_time{0.5};
    rclcpp::Subscription<vision_interfaces::msg::DetectionArray>::SharedPtr lane_sub;
    rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr drive_sub;
    double control_rate_hz{20.0}, a_comfort{1.0}, a_max{2.5}, t_lat{0.15};
    double target_fraction{0.5}, v_stop{0.03}, sensor_offset{0.0}, goal_timeout{30.0};
    std::unordered_map<std::string, Profile> profiles;
    Profile default_profile;

    // odometry
    bool have_odom{false};
    double odom_received{0.0}, odom_timeout{1.0};
    double last_x{0.0}, last_y{0.0}, odometer{0.0}, v_meas{0.0}, w_meas{0.0};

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