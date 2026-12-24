#include "parking_cpp/server_base.hpp"

#include <cstdio>
#include <sstream>

using namespace std::chrono_literals;

namespace parking {

namespace {
std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b, c, d);
  return buf;
}
}  // namespace

double ParkingServerBase::mono() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void ParkingServerBase::declare(const std::string& name, const rclcpp::ParameterValue& value) {
  rcl_interfaces::msg::ParameterDescriptor d;
  d.dynamic_typing = true;   // yaml may give 1 instead of 1.0
  declare_parameter(name, value, d);
}

double ParkingServerBase::pd(const std::string& name) const {
  const auto p = get_parameter(name);
  return p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER ? static_cast<double>(p.as_int()) : p.as_double();
}

ParkingServerBase::ParkingServerBase(const std::string& node_name, const std::string& action_name)
    : rclcpp::Node(node_name) {
  using rclcpp::ParameterValue;
  const std::pair<const char*, double> numbers[] = {
      {"max_width", 4.0}, {"min_confidence", 0.6}, {"slot_timeout", 2.0}, {"robot_front", 0.50},
      {"robot_rear", 0.50}, {"robot_half_width", 0.48}, {"clearance", 0.15}, {"xy_tolerance", 0.15},
      {"yaw_tolerance", 0.12}, {"stage_timeout", 90.0}, {"handoff_timeout", 10.0}, {"stop_timeout", 15.0},
      {"stopped_speed", 0.03}, {"stopped_yaw_rate", 0.03}, {"stopped_duration", 0.5}, {"lane_threshold", 65.0},
      {"minimum_turning_radius", 1.5}, {"approach_corridor_width", 3.0}, {"path_spacing", 0.03},
      {"max_tracking_error", 0.35}, {"costmap_timeout", 1.0}, {"robot_tilt_tolerance", 0.15},
      {"tf_age_min", -0.5}, {"tf_age_max", 1.5}, {"min_partial_depth", 2.5}, {"partial_min_confidence", 0.30},
      {"slot_median_samples", 5.0}, {"heading_limit", 0.35}};
  for (const auto& [k, v] : numbers) declare(k, ParameterValue(v));
  const std::pair<const char*, const char*> strings[] = {
      {"robot_frame", "link_base"}, {"odom_topic", "/odom"}, {"follow_action", "/parking/follow_path"},
      {"costmap_topic", "/local_costmap/costmap"}, {"lane_map_topic", "/lane_map/white"}, {"target_side", "any"}};
  for (const auto& [k, v] : strings) declare(k, ParameterValue(std::string(v)));
  declare("allow_partial", ParameterValue(true));
  declare("require_lane_idle", ParameterValue(true));

  group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
  sensor_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
  beat_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  ready_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_, this, false);

  const auto latched = rclcpp::QoS(1).transient_local();
  gate_pub_ = create_publisher<std_msgs::msg::Bool>("/lane_follow/enable", latched);
  safe_pub_ = create_publisher<std_msgs::msg::Bool>("/parking/safe_to_reset", 1);
  ready_pub_ = create_publisher<std_msgs::msg::Bool>("/parking/available", 1);
  path_pub_ = create_publisher<nav_msgs::msg::Path>("/parking/path", latched);
  preview_pub_ = create_publisher<nav_msgs::msg::Path>("/parking/preview_path", latched);
  status_pub_ = create_publisher<std_msgs::msg::String>("/parking/status", latched);
  heartbeat_pub_ = create_publisher<std_msgs::msg::Bool>("/parking/heartbeat", 1);

  rclcpp::SubscriptionOptions sensor_opts;
  sensor_opts.callback_group = sensor_group_;
  slots_sub_ = create_subscription<SlotArray>(
      "/parking/tracked_slots", 5, [this](const SlotArray::SharedPtr m) { on_slots(m); }, sensor_opts);
  idle_sub_ = create_subscription<std_msgs::msg::Bool>(
      "/lane_follow/idle", 1,
      [this](const std_msgs::msg::Bool::SharedPtr m) {
        std::lock_guard<std::mutex> l(mtx_);
        idle_ = m->data;
        idle_time_ = mono();
      },
      sensor_opts);
  odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      ps("odom_topic"), rclcpp::SensorDataQoS(),
      [this](const nav_msgs::msg::Odometry::SharedPtr m) {
        std::lock_guard<std::mutex> l(mtx_);
        odom_ = m;
        odom_time_ = mono();
      },
      sensor_opts);
  // volatile reader matches both volatile and transient-local Nav2 publishers
  costmap_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      ps("costmap_topic"), rclcpp::QoS(1),
      [this](const nav_msgs::msg::OccupancyGrid::SharedPtr m) {
        std::lock_guard<std::mutex> l(mtx_);
        costmap_ = m;
        costmap_time_ = mono();
      },
      sensor_opts);
  lane_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
      ps("lane_map_topic"), rclcpp::QoS(1),
      [this](const nav_msgs::msg::OccupancyGrid::SharedPtr m) {
        std::lock_guard<std::mutex> l(mtx_);
        lane_ = m;
      },
      sensor_opts);

  beat_timer_ = create_wall_timer(
      100ms,
      [this]() {
        std_msgs::msg::Bool b;
        b.data = lease_live_;
        heartbeat_pub_->publish(b);
      },
      beat_group_);
  nav_client_ = rclcpp_action::create_client<FollowPath>(this, ps("follow_action"), group_);
  server_ = rclcpp_action::create_server<PullIn>(
      this, action_name,
      [this](const rclcpp_action::GoalUUID&, std::shared_ptr<const PullIn::Goal>) {
        std::lock_guard<std::mutex> l(busy_mtx_);
        if (busy_) return rclcpp_action::GoalResponse::REJECT;
        busy_ = true;
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [](std::shared_ptr<GoalHandle>) { return rclcpp_action::CancelResponse::ACCEPT; },
      [this](std::shared_ptr<GoalHandle> g) { handle_accepted(g); }, rcl_action_server_get_default_options(),
      group_);
  ready_timer_ = create_wall_timer(250ms, [this]() { publish_ready(); }, ready_group_);
}

ParkingServerBase::~ParkingServerBase() {
  if (exec_thread_.joinable()) exec_thread_.join();
}

// ------------------------------------------------------------------------------------------------ sensing
void ParkingServerBase::on_slots(const SlotArray::SharedPtr msg) {
  const size_t n = static_cast<size_t>(std::max(1, pi("slot_median_samples")));
  std::lock_guard<std::mutex> l(mtx_);
  slots_ = msg;
  slot_time_ = mono();
  std::vector<int> live;
  for (const auto& s : msg->slots) {
    live.push_back(s.id);
    const auto& q = s.entrance.orientation;
    const double yaw = std::atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z);
    auto& h = slot_hist_[s.id];
    h.push_back({s.entrance.position.x, s.entrance.position.y, yaw, s.width, s.depth});
    while (h.size() > n) h.pop_front();
  }
  for (auto it = slot_hist_.begin(); it != slot_hist_.end();) {
    if (std::find(live.begin(), live.end(), it->first) == live.end()) it = slot_hist_.erase(it);
    else ++it;
  }
}

Pose2 ParkingServerBase::pose_of(const geometry_msgs::msg::Pose& p, double max_tilt, const std::string& source) {
  if (!std::isfinite(p.position.x) || !std::isfinite(p.position.y))
    throw std::invalid_argument(source + ": non-finite position");
  try {
    return {p.position.x, p.position.y,
            planar_yaw(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w, max_tilt)};
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(source + ": " + e.what());
  }
}

SlotSnapshot ParkingServerBase::snapshot_slots() {
  std::shared_ptr<const SlotArray> msg;
  double age_mono;
  std::map<int, std::deque<std::array<double, 5>>> hist;
  {
    std::lock_guard<std::mutex> l(mtx_);
    msg = slots_;
    age_mono = mono() - slot_time_;
    hist = slot_hist_;
  }
  if (!msg || age_mono > pd("slot_timeout")) throw std::invalid_argument("no fresh slots");
  if (msg->header.frame_id != "odom") throw std::invalid_argument("parking slots must be in odom");
  const double stamp_age = (now().nanoseconds() - rclcpp::Time(msg->header.stamp).nanoseconds()) / 1e9;
  if (stamp_age < -0.1 || stamp_age > pd("slot_timeout")) throw std::invalid_argument("stale slot timestamp");
  SlotSnapshot snap;
  snap.header = msg->header;
  std::ostringstream tracked;
  bool first = true;
  for (const auto& s : msg->slots) {
    tracked << (first ? "" : ", ") << "id=" << s.id
            << " width=" << fmt("%.2f", s.width) << " depth=" << fmt("%.2f", s.depth)
            << " confidence=" << fmt("%.2f", s.confidence) << " back_seen=" << (s.back_seen ? "True" : "False");
    first = false;
    const auto& q = s.entrance.orientation;
    if (!std::isfinite(s.entrance.position.x) || !std::isfinite(s.entrance.position.y) || !std::isfinite(q.x) ||
        !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w) || std::abs(q.x) > 1e-3 ||
        std::abs(q.y) > 1e-3 || std::abs(q.z * q.z + q.w * q.w - 1) > 0.01 || !(s.width > 0) || !(s.depth > 0))
      continue;
    SlotData d;
    d.id = s.id;
    d.entrance = {s.entrance.position.x, s.entrance.position.y, std::atan2(2 * q.w * q.z, 1 - 2 * q.z * q.z)};
    d.width = s.width;
    d.depth = s.depth;
    d.confidence = s.confidence;
    d.back_seen = s.back_seen;
    const auto it = hist.find(s.id);
    if (it != hist.end() && it->second.size() >= 3) {   // median of the last few detections removes jitter
      const auto& h = it->second;
      auto med = [&](int i) {
        std::vector<double> v;
        for (const auto& e : h) v.push_back(e[i]);
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      double sy = 0, cy = 0;
      for (const auto& e : h) { sy += std::sin(e[2]); cy += std::cos(e[2]); }
      d.entrance = {med(0), med(1), std::atan2(sy, cy)};
      d.width = med(3);
      d.depth = med(4);
    }
    snap.slots.push_back(d);
  }
  snap.tracked = tracked.str();
  return snap;
}

Pose2 ParkingServerBase::robot_pose() {
  const auto tf = tf_buffer_->lookupTransform("odom", ps("robot_frame"), tf2::TimePointZero);
  const double age = (now().nanoseconds() - rclcpp::Time(tf.header.stamp).nanoseconds()) / 1e9;
  if (age < pd("tf_age_min") || age > pd("tf_age_max"))
    throw std::runtime_error("stale robot TF during parking (age=" + fmt("%.2f", age) + "s)");
  geometry_msgs::msg::Pose p;
  p.position.x = tf.transform.translation.x;
  p.position.y = tf.transform.translation.y;
  p.orientation = tf.transform.rotation;
  return pose_of(p, pd("robot_tilt_tolerance"), "robot TF");
}

Grid ParkingServerBase::costmap_grid() {
  std::shared_ptr<const nav_msgs::msg::OccupancyGrid> msg;
  double receive_age;
  {
    std::lock_guard<std::mutex> l(mtx_);
    msg = costmap_;
    receive_age = mono() - costmap_time_;
  }
  if (!msg)
    throw std::runtime_error("no local costmap received on " + ps("costmap_topic") +
                             "; check controller activation, topic and publisher QoS");
  if (receive_age > pd("costmap_timeout"))
    throw std::runtime_error("no fresh local costmap: last full grid received " + fmt("%.2f", receive_age) +
                             "s ago; check publish_frequency and always_send_full_costmap");
  const double age = (now().nanoseconds() - rclcpp::Time(msg->header.stamp).nanoseconds()) / 1e9;
  if (msg->header.frame_id != "odom" || age < -0.1 || age > pd("costmap_timeout"))
    throw std::runtime_error("costmap must be fresh and in odom");
  Grid g;
  g.res = msg->info.resolution;
  g.width = static_cast<int>(msg->info.width);
  g.height = static_cast<int>(msg->info.height);
  g.origin = pose_of(msg->info.origin, 0.002, "costmap origin");
  g.data = msg->data.data();
  g.size = msg->data.size();
  g.hold = msg;
  return g;
}

Grid ParkingServerBase::lane_grid() {
  std::shared_ptr<const nav_msgs::msg::OccupancyGrid> msg;
  {
    std::lock_guard<std::mutex> l(mtx_);
    msg = lane_;
  }
  if (!msg) throw std::runtime_error("no map received on " + ps("lane_map_topic"));
  if (msg->header.frame_id != "odom") throw std::runtime_error("line map must be in odom");
  Grid g;
  g.res = msg->info.resolution;
  g.width = static_cast<int>(msg->info.width);
  g.height = static_cast<int>(msg->info.height);
  g.origin = pose_of(msg->info.origin, 0.002, "line map origin");
  g.data = msg->data.data();
  g.size = msg->data.size();
  g.hold = msg;
  return g;
}

std::pair<bool, std::string> ParkingServerBase::odometry_status() {
  std::shared_ptr<const nav_msgs::msg::Odometry> odom;
  double since;
  {
    std::lock_guard<std::mutex> l(mtx_);
    odom = odom_;
    since = mono() - odom_time_;
  }
  const std::string topic = ps("odom_topic");
  if (!odom) return {false, "no message ever received on " + topic + " (topic missing, wrong type or QoS?)"};
  if (since > .5)
    return {false, "last message " + fmt("%.2f", since) + "s ago (> 0.5s): publisher stopped or executor starved"};
  // Freshness = RECEIVE time only: the Gazebo drive plugin may stamp /odom with wall-clock time.
  const double stamp_age = (now().nanoseconds() - rclcpp::Time(odom->header.stamp).nanoseconds()) / 1e9;
  if ((stamp_age < -.1 || stamp_age > .5) && !odom_clock_warned_) {
    odom_clock_warned_ = true;
    RCLCPP_WARN(get_logger(), "%s header stamps are not on this node's clock; using message receive time", topic.c_str());
  }
  return {true, ""};
}

bool ParkingServerBase::is_stopped() {
  if (!odometry_status().first) return false;
  std::shared_ptr<const nav_msgs::msg::Odometry> odom;
  {
    std::lock_guard<std::mutex> l(mtx_);
    odom = odom_;
  }
  const auto& v = odom->twist.twist;
  if (!std::isfinite(v.linear.x) || !std::isfinite(v.linear.y) || !std::isfinite(v.angular.z)) return false;
  return std::hypot(v.linear.x, v.linear.y) <= pd("stopped_speed") && std::abs(v.angular.z) <= pd("stopped_yaw_rate");
}

nav_msgs::msg::Path ParkingServerBase::to_path(const std_msgs::msg::Header& header, const Path2& samples) {
  nav_msgs::msg::Path path;
  path.header = header;
  path.header.stamp = now();
  for (const Pose2& s : samples) path.poses.push_back(pose_stamped(path.header, s));
  return path;
}

geometry_msgs::msg::PoseStamped ParkingServerBase::pose_stamped(const std_msgs::msg::Header& header, const Pose2& p) {
  geometry_msgs::msg::PoseStamped ps_;
  ps_.header = header;
  ps_.pose.position.x = p.x;
  ps_.pose.position.y = p.y;
  ps_.pose.orientation.z = std::sin(p.yaw / 2);
  ps_.pose.orientation.w = std::cos(p.yaw / 2);
  return ps_;
}

void ParkingServerBase::set_status(const std::string& text) {
  std_msgs::msg::String s;
  s.data = text;
  status_pub_->publish(s);
}

// ------------------------------------------------------------------------------------------------ readiness
void ParkingServerBase::publish_ready() {
  bool busy;
  {
    std::lock_guard<std::mutex> l(busy_mtx_);
    busy = busy_;
  }
  std_msgs::msg::Bool safe, ready;
  safe.data = !busy && is_stopped();
  safe_pub_->publish(safe);
  if (busy) {
    ready.data = false;
    ready_pub_->publish(ready);
    return;
  }
  bool available;
  try {
    const auto [ok, why] = odometry_status();
    if (!ok) throw std::runtime_error("no fresh odometry on " + ps("odom_topic") + ": " + why);
    const Plan plan = select(-1, true);
    available = true;
    set_status("READY slot=" + std::to_string(plan.slot.id));
  } catch (const std::exception& e) {
    available = false;
    nav_msgs::msg::Path empty;
    empty.header.frame_id = "odom";
    preview_pub_->publish(empty);
    set_status(std::string("NOT_READY: ") + e.what());
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "Parking not ready: %s", e.what());
  }
  ready.data = available;
  ready_pub_->publish(ready);
}

// ------------------------------------------------------------------------------------------------ action
void ParkingServerBase::handle_accepted(std::shared_ptr<GoalHandle> goal) {
  if (exec_thread_.joinable()) exec_thread_.join();
  exec_thread_ = std::thread([this, goal]() { execute(goal); });
}

void ParkingServerBase::feedback(const std::shared_ptr<GoalHandle>& goal, const std::string& phase, double distance) {
  if (phase != phase_) RCLCPP_INFO(get_logger(), "Parking phase: %s", phase.c_str());
  phase_ = phase;
  set_status(phase);
  if (!goal_active_) return;
  auto fb = std::make_shared<PullIn::Feedback>();
  fb->status = "RUNNING";
  fb->phase = phase;
  fb->distance_remaining = static_cast<float>(distance);
  goal->publish_feedback(fb);
}

void ParkingServerBase::wait(const std::function<bool()>& predicate, double timeout,
                             const std::shared_ptr<GoalHandle>& goal) {
  const double deadline = mono() + timeout;
  while (rclcpp::ok() && mono() < deadline) {
    if (goal && goal->is_canceling()) throw std::runtime_error("parking canceled");
    if (predicate()) return;
    std::this_thread::sleep_for(20ms);
  }
  double speed = std::nan(""), odom_age, idle_age;
  bool idle;
  {
    std::lock_guard<std::mutex> l(mtx_);
    if (odom_) speed = std::hypot(odom_->twist.twist.linear.x, odom_->twist.twist.linear.y);
    odom_age = mono() - odom_time_;
    idle_age = mono() - idle_time_;
    idle = idle_;
  }
  char buf[320];
  std::snprintf(buf, sizeof buf, "timeout in %s: lane_idle=%s, idle_age=%.2fs, odom_age=%.2fs, speed=%.3fm/s",
                phase_.c_str(), idle ? "True" : "False", idle_age, odom_age, speed);
  throw std::runtime_error(buf);
}

void ParkingServerBase::wait_stopped(const std::shared_ptr<GoalHandle>& goal, bool with_monitor) {
  double still_since = -1;
  wait(
      [&]() {
        if (with_monitor) monitor();
        if (!is_stopped()) {
          still_since = -1;
          return false;
        }
        if (still_since < 0) still_since = mono();
        return mono() - still_since >= pd("stopped_duration");
      },
      pd("stop_timeout"), goal);
}

namespace {
struct NavState {
  std::mutex m;
  bool sent{false}, responded{false}, abandoned{false}, result_ready{false};
  ParkingServerBase::NavClient::GoalHandle::SharedPtr handle;
  rclcpp_action::ResultCode code{rclcpp_action::ResultCode::UNKNOWN};
};
}  // namespace

void ParkingServerBase::execute(std::shared_ptr<GoalHandle> goal) {
  auto result = std::make_shared<PullIn::Result>();
  result->code = PullIn::Result::FAILED;
  auto nav = std::make_shared<NavState>();
  bool cleanup_confirmed = true;
  goal_active_ = true;
  try {
    const Plan plan = select(goal->get_goal()->slot_id, true);   // freeze target geometry
    std_msgs::msg::Bool closed;
    closed.data = false;
    gate_pub_->publish(closed);
    const double requested = mono();
    feedback(goal, "HANDOFF");
    if (pb("require_lane_idle"))
      wait(
          [&]() {
            std::lock_guard<std::mutex> l(mtx_);
            return idle_ && idle_time_ > requested && mono() - idle_time_ < 1.0;
          },
          pd("handoff_timeout"), goal);
    feedback(goal, "WAITING_FOR_STOP");
    wait_stopped(goal, false);
    feedback(goal, "BUILDING_PATH");
    const nav_msgs::msg::Path path = make_path(plan, true);
    // Keep a heartbeat through planning/execution/stop verification; the relays cancel if it stops.
    lease_live_ = true;
    feedback(goal, "WAITING_FOR_MUX");
    wait([&]() { return nav_client_->action_server_is_ready(); }, pd("handoff_timeout"), goal);
    std_msgs::msg::Bool beat;
    beat.data = true;
    heartbeat_pub_->publish(beat);
    std::this_thread::sleep_for(150ms);
    monitor();   // recheck TF/costmap after path construction
    feedback(goal, "SENDING_PATH");
    FollowPath::Goal nav_goal;
    nav_goal.path = path;
    nav_goal.controller_id = "ParkingFollowPath";
    nav_goal.goal_checker_id = "parking_goal_checker";
    NavClient::SendGoalOptions options;
    options.goal_response_callback = [this, nav](NavClient::GoalHandle::SharedPtr handle) {
      std::lock_guard<std::mutex> l(nav->m);
      nav->responded = true;
      nav->handle = handle;
      if (nav->abandoned && handle) nav_client_->async_cancel_goal(handle);   // arrived after we gave up
    };
    options.feedback_callback = [this, goal](NavClient::GoalHandle::SharedPtr,
                                              const std::shared_ptr<const FollowPath::Feedback> fb) {
      feedback(goal, "FOLLOWING_PARKING_PATH", fb->distance_to_goal);
    };
    options.result_callback = [nav](const NavClient::GoalHandle::WrappedResult& r) {
      std::lock_guard<std::mutex> l(nav->m);
      nav->code = r.code;
      nav->result_ready = true;
    };
    {
      std::lock_guard<std::mutex> l(nav->m);
      nav->sent = true;
    }
    nav_client_->async_send_goal(nav_goal, options);
    wait([&]() { std::lock_guard<std::mutex> l(nav->m); return nav->responded; }, pd("handoff_timeout"), goal);
    {
      std::lock_guard<std::mutex> l(nav->m);
      if (!nav->handle)
        throw std::runtime_error("parking mux/bridge rejected path; check idle state and controller availability");
    }
    feedback(goal, "FOLLOWING_PARKING_PATH");
    wait(
        [&]() {
          monitor();
          std::lock_guard<std::mutex> l(nav->m);
          return nav->result_ready;
        },
        pd("stage_timeout"), goal);
    {
      std::lock_guard<std::mutex> l(nav->m);
      if (nav->code != rclcpp_action::ResultCode::SUCCEEDED)
        throw std::runtime_error("parking path execution failed; inspect mux/bridge/controller logs");
    }
    feedback(goal, "STOPPING");
    wait_stopped(goal, true);
    // verify the actual stopped pose, not only Nav2's terminal status
    const Pose2 actual = robot_pose();
    const auto& tq = plan.inside.pose.orientation;
    const double target_yaw = std::atan2(2 * tq.w * tq.z, 1 - 2 * tq.z * tq.z);
    const double err_yaw = std::abs(wrap(actual.yaw - target_yaw));
    if (std::hypot(actual.x - plan.inside.pose.position.x, actual.y - plan.inside.pose.position.y) > plan.xy_tol ||
        err_yaw > plan.yaw_tol)
      throw std::runtime_error("stopped pose outside parking clearance tolerances");
    set_status(done_status_);
    result->code = PullIn::Result::SUCCESS;
    result->message = done_message_;
    goal_active_ = false;
    goal->succeed(result);
  } catch (const std::exception& error) {
    result->message = error.what();
    set_status("FAILED: " + result->message);
    {
      std::lock_guard<std::mutex> l(nav->m);
      if (nav->sent && !nav->responded) {
        nav->abandoned = true;   // cancel it if the goal response arrives late
        cleanup_confirmed = false;
      }
    }
    NavClient::GoalHandle::SharedPtr handle;
    bool need_cancel = false;
    {
      std::lock_guard<std::mutex> l(nav->m);
      handle = nav->handle;
      need_cancel = handle && !nav->result_ready;
    }
    if (need_cancel) {
      try {
        nav_client_->async_cancel_goal(handle);
        wait([&]() { std::lock_guard<std::mutex> l(nav->m); return nav->result_ready; }, pd("handoff_timeout"));
      } catch (const std::exception& cancel_error) {
        cleanup_confirmed = false;
        result->message += std::string("; cancellation unconfirmed: ") + cancel_error.what();
      }
    }
    goal_active_ = false;
    if (goal->is_canceling()) goal->canceled(result);
    else goal->abort(result);
    RCLCPP_ERROR(get_logger(), "%s", result->message.c_str());
  }
  goal_active_ = false;
  lease_live_ = false;
  std_msgs::msg::Bool closed;
  closed.data = false;
  gate_pub_->publish(closed);
  std::lock_guard<std::mutex> l(busy_mtx_);
  busy_ = !cleanup_confirmed;
}

}  // namespace parking
