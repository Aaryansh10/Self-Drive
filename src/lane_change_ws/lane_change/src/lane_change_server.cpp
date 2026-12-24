// A lane-change goal remains active until the measured vehicle footprint is in the destination lane.
#include "lane_change/scene.hpp"
#include "lane_change_interfaces/action/lane_change.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/int32.hpp"
#include "std_srvs/srv/trigger.hpp"
#include "nav2_msgs/msg/speed_limit.hpp"
using Action=lane_change_interfaces::action::LaneChange;
using Handle=rclcpp_action::ServerGoalHandle<Action>;
using namespace lane_change;
class LaneChangeServer:public rclcpp::Node {
 public:
  LaneChangeServer():Node("lane_change_server"),scene_(this) {
    auto initial=declare_parameter<std::string>("initial_lane","right");
    if(initial!="right" && initial!="left") throw std::invalid_argument("initial_lane must be right or left");
    initial_=lane_=initial=="right"?0:1;
    enforce_=declare_parameter<bool>("enforce_completion_window",false);
    min_span_=declare_parameter<double>("minimum_transition_length",5.0);
    max_curvature_=declare_parameter<double>("maximum_curvature",0.5);
    timeout_=declare_parameter<double>("maneuver_timeout",20.0);
    if(min_span_<=0 || max_curvature_<=0 || timeout_<=0) throw std::invalid_argument("invalid maneuver parameters");
    lane_pub_=create_publisher<std_msgs::msg::Int32>(declare_parameter<std::string>("selected_lane_topic","/lane_change/selected_lane"),rclcpp::QoS(1).reliable().transient_local());
    path_pub_=create_publisher<nav_msgs::msg::Path>("/lane_change/path",1);
    active_pub_=create_publisher<std_msgs::msg::Bool>("/lane_change/active",rclcpp::QoS(1).reliable().transient_local());
    gate_pub_=create_publisher<std_msgs::msg::Bool>("/lane_follow/enable",rclcpp::QoS(1).reliable().transient_local());
    speed_pub_=create_publisher<nav2_msgs::msg::SpeedLimit>("/speed_limit",1);
    gate_sub_=create_subscription<std_msgs::msg::Bool>("/lane_follow/enable",rclcpp::QoS(1).reliable().transient_local(),
      [this](std_msgs::msg::Bool::ConstSharedPtr m) { enabled_=m->data; });
    reset_=create_service<std_srvs::srv::Trigger>("/lane_change/reset",[this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,std::shared_ptr<std_srvs::srv::Trigger::Response> r) {
      r->success=!goal_ && !enabled_ && scene_.odom_fresh() && scene_.speed<0.05;
      if(r->success) { lane_=initial_; publish_lane(); }
      r->message=r->success?"Initial lane restored":"Stop vehicle and disable lane following before reset";
    });
    server_=rclcpp_action::create_server<Action>(this,"lane_change",
      [this](const rclcpp_action::GoalUUID&,std::shared_ptr<const Action::Goal> g) {
        if(goal_ || !std::isfinite(g->obstacle_distance) || g->obstacle_distance<=0 ||
           !std::isfinite(g->completion_distance) || g->completion_distance<0 ||
           !std::isfinite(g->target_speed) || g->target_speed<0 || g->target_speed>5*kMph)
          return rclcpp_action::GoalResponse::REJECT;
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },[](std::shared_ptr<Handle>) { return rclcpp_action::CancelResponse::ACCEPT; },
      [this](std::shared_ptr<Handle> h) { begin(h); });
    timer_=create_wall_timer(std::chrono::milliseconds(50),[this] { tick(); });
    publish_lane(); active(false);
  }
 private:
  void publish_lane() { std_msgs::msg::Int32 m; m.data=lane_+1; lane_pub_->publish(m); }
  void active(bool value) { std_msgs::msg::Bool m; m.data=value; active_pub_->publish(m); }
  void finish(uint8_t code,const std::string& reason) {
    if(!goal_) return;
    auto result=std::make_shared<Action::Result>(); result->code=code; result->message=reason;
    result->body_clear_distance=clear_gap_; result->in_window=clear_gap_>=0 && in_window(clear_gap_);
    if(code==Action::Result::SUCCESS) { lane_=1-lane_; publish_lane(); goal_->succeed(result); }
    else {
      std_msgs::msg::Bool stop; stop.data=false; gate_pub_->publish(stop);
      if(goal_->is_canceling()) goal_->canceled(result); else goal_->abort(result);
    }
    active(false); goal_.reset();
  }
  void begin(std::shared_ptr<Handle> h) {
    goal_=h; clear_gap_=-1; settled_=0; started_=wall_time();
    if(!enabled_ || !scene_.ready()) { finish(Action::Result::NO_DATA,"Missing fresh geometry, odometry, costmap or lane-follow enable"); return; }
    if(!h->get_goal()->target_lane_free) { finish(Action::Result::TARGET_BLOCKED,"Caller has not established target-lane clearance"); return; }
    source_=scene_.geometry[lane_]; target_=scene_.geometry[1-lane_];
    const double s0=project(source_,scene_.pose.p).s;
    obstacle_station_=s0+h->get_goal()->obstacle_distance;
    double completion=h->get_goal()->completion_distance>0?h->get_goal()->completion_distance:11.5*kFoot;
    if(enforce_ && !in_window(completion)) { finish(Action::Result::INVALID_GOAL,"Completion target must be in 10..13 ft window"); return; }
    try {
      const double available=std::min(length(source_)-s0-2.1,h->get_goal()->obstacle_distance-scene_.front-0.5);
      if(available<min_span_) throw std::runtime_error("Too little distance or lane coverage for transition");
      // Find a smooth path whose first full-body entry occurs at the requested clearance.
      double best=1e100;
      for(double span=min_span_;span<=available;span+=0.1) {
        Line candidate=transition(source_,target_,scene_.pose,span);
        if(max_curvature(candidate)>max_curvature_) continue;
        double station=clearance_station(candidate,source_,target_,scene_.lane_width,scene_.front,scene_.rear,scene_.half_width);
        double gap=obstacle_station_-station;
        if(gap<=0 || (enforce_ && !in_window(gap))) continue;
        double error=std::abs(gap-completion);
        if(error<best) { best=error; path_=std::move(candidate); }
      }
      if(best==1e100) throw std::runtime_error("No feasible transition meets curvature and completion constraints");
      if(!scene_.path_clear(path_)) { finish(Action::Result::TARGET_BLOCKED,"Transition footprint intersects occupied, unknown or off-road space"); return; }
      active(true); path_pub_->publish(scene_.message(path_));
    } catch(const std::exception& e) { finish(Action::Result::TOO_LATE,e.what()); }
  }
  void tick() {
    if(!goal_) return;
    if(goal_->is_canceling()) { finish(Action::Result::CANCELED,"Canceled"); return; }
    if(!enabled_) { finish(Action::Result::CANCELED,"Lane-follow gate disabled"); return; }
    if(!scene_.ready()) { finish(Action::Result::NO_DATA,"Stale lane, odometry or costmap input"); return; }
    if(wall_time()-started_>timeout_) { finish(Action::Result::TIMEOUT,"Lane-change timeout"); return; }
    double progress=project(path_,scene_.pose.p).s;
    if(!scene_.path_clear(path_,progress)) { finish(Action::Result::TARGET_BLOCKED,"Remaining transition is no longer clear"); return; }
    double gap=obstacle_station_-front_station(source_,scene_.pose,scene_.front,scene_.rear,scene_.half_width);
    bool full=inside(target_,scene_.pose,scene_.lane_width,scene_.front,scene_.rear,scene_.half_width);
    if(full) {
      if(clear_gap_<0) clear_gap_=gap;
      if(!settled_) settled_=wall_time();
      if(wall_time()-settled_>=0.2) {
        finish(Action::Result::SUCCESS,"Vehicle footprint confirmed in destination lane"); return;
      }
    } else { settled_=0; clear_gap_=-1; }
    if(gap<=0 || (enforce_ && gap<10*kFoot && !full)) { finish(Action::Result::TOO_LATE,"Vehicle did not clear original lane before completion limit"); return; }
    auto feedback=std::make_shared<Action::Feedback>(); feedback->phase=full?"SETTLING":"CHANGING";
    feedback->remaining_to_obstacle=gap; feedback->lateral_error=project(path_,scene_.pose.p).lateral;
    feedback->progress=std::clamp(progress/length(path_),0.0,1.0); goal_->publish_feedback(feedback);
    nav2_msgs::msg::SpeedLimit speed; speed.header.stamp=now(); speed.percentage=false;
    speed.speed_limit=goal_->get_goal()->target_speed>0?goal_->get_goal()->target_speed:std::clamp(scene_.speed*0.85,1*kMph,5*kMph);
    speed_pub_->publish(speed);
    path_pub_->publish(scene_.message(path_));
  }
  Scene scene_; int lane_=0,initial_=0; bool enforce_=false,enabled_=false;
  double min_span_,max_curvature_,timeout_,started_=0,settled_=0,clear_gap_=-1,obstacle_station_=0;
  Line source_,target_,path_; std::shared_ptr<Handle> goal_;
  rclcpp_action::Server<Action>::SharedPtr server_;
  rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr lane_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr active_pub_,gate_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<nav2_msgs::msg::SpeedLimit>::SharedPtr speed_pub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr gate_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_;
  rclcpp::TimerBase::SharedPtr timer_;
};
int main(int argc,char** argv) {
  rclcpp::init(argc,argv);
  try { rclcpp::spin(std::make_shared<LaneChangeServer>()); }
  catch(const std::exception& e) { RCLCPP_FATAL(rclcpp::get_logger("lane_change_server"),"%s",e.what()); rclcpp::shutdown(); return 1; }
  rclcpp::shutdown(); return 0;
}
