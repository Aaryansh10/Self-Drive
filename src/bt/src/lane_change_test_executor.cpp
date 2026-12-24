// Standalone functional-test BT. Only this executor owns the lane-follow gate during a test.
#include <fstream>
#include <iomanip>
#include <sstream>
#include "behaviortree_cpp/bt_factory.h"
#include "lane_change/scene.hpp"
#include "fusion_interfaces/msg/tracked_obstacle_array.hpp"
#include "vision_interfaces/msg/detection_array.hpp"
#include "lane_change_interfaces/action/lane_change.hpp"
#include "nav2_msgs/msg/speed_limit.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/int32.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_srvs/srv/trigger.hpp"
using namespace lane_change;
using Action=lane_change_interfaces::action::LaneChange;
using ClientHandle=rclcpp_action::ClientGoalHandle<Action>;
using Tracked=fusion_interfaces::msg::TrackedObstacle;
using Trigger=std_srvs::srv::Trigger;

class TestRun:public rclcpp::Node {
 public:
  TestRun():Node("lane_change_test"),scene(this) {
    scenario=declare_parameter<std::string>("scenario","obstacle");
    if(scenario!="obstacle" && scenario!="pedestrian" && scenario!="curve" && scenario!="pothole")
      throw std::invalid_argument("scenario must be obstacle, pedestrian, curve or pothole");
    auto initial=declare_parameter<std::string>("initial_lane","right");
    if(initial!="right" && initial!="left") throw std::invalid_argument("initial_lane must be right or left");
    initial_lane=initial=="right"?0:1;
    curve=declare_parameter<std::string>("curve_direction","left");
    if(curve!="right" && curve!="left") throw std::invalid_argument("curve_direction must be left or right");
    cruise=declare_parameter<double>("cruise_speed",scenario=="pothole"?4.5*kMph:4*kMph);
    change_speed=declare_parameter<double>("change_speed",scenario=="pothole"?4*kMph:3*kMph);
    trigger_distance=declare_parameter<double>("trigger_distance",12.0);
    stop_gap=declare_parameter<double>("stop_gap",0.65);
    deceleration=declare_parameter<double>("braking_deceleration",1.0);
    latency=declare_parameter<double>("braking_latency",0.25);
    run_timeout=declare_parameter<double>("run_timeout",90.0);
    finish_timeout=declare_parameter<double>("finish_search_timeout",30.0);
    confirm=declare_parameter<int>("confirm_observations",3);
    report_file=declare_parameter<std::string>("report_file","/tmp/lane_change_function_results.jsonl");
    if(cruise<(scenario=="pothole"?4:3)*kMph || cruise>5*kMph || change_speed<=0 || change_speed>5*kMph ||
       stop_gap<=0 || stop_gap>=3*kFoot || deceleration<=0 || latency<0 || confirm<1 || trigger_distance<=4 || run_timeout<=0 || finish_timeout<=0)
      throw std::invalid_argument("Invalid functional-test speed, stopping or timing parameters");
    report.open(report_file,std::ios::app);
    if(!report) throw std::runtime_error("Cannot open report_file");
    auto gate_qos=rclcpp::QoS(1).reliable().transient_local();
    gate_pub=create_publisher<std_msgs::msg::Bool>("/lane_follow/enable",gate_qos);
    speed_pub=create_publisher<nav2_msgs::msg::SpeedLimit>("/speed_limit",1);
    status_pub=create_publisher<std_msgs::msg::String>("/lane_change_test/status",gate_qos);
    obstacle_sub=create_subscription<fusion_interfaces::msg::TrackedObstacleArray>("/tracked_obstacles",rclcpp::SensorDataQoS(),
      [this](fusion_interfaces::msg::TrackedObstacleArray::ConstSharedPtr m) {
        if(m->header.frame_id!=scene.base || !scene.fresh_stamp(m->header.stamp)) return;
        obstacles=m->obstacles; tracks_seen=wall_time(); ++observations;
      });
    // ObstacleMemory republishes stored tracks on its own timer. Check the upstream sensor heartbeat too.
    depth_sub=create_subscription<vision_interfaces::msg::DetectionArray>("/detections_depth",rclcpp::SensorDataQoS(),
      [this](vision_interfaces::msg::DetectionArray::ConstSharedPtr m) {
        if(scene.fresh_stamp(m->header.stamp)) depth_seen=wall_time();
      });
    idle_sub=create_subscription<std_msgs::msg::Bool>("/lane_follow/idle",1,
      [this](std_msgs::msg::Bool::ConstSharedPtr m) { idle=m->data; idle_seen=wall_time(); });
    lane_sub=create_subscription<std_msgs::msg::Int32>("/lane_change/selected_lane",gate_qos,
      [this](std_msgs::msg::Int32::ConstSharedPtr m) { selected_lane=m->data-1; });
    action=rclcpp_action::create_client<Action>(this,"/lane_change");
    reset_client=create_client<Trigger>("/lane_change/reset");
    start_service=create_service<Trigger>("/lane_change_test/start",[this](const std::shared_ptr<Trigger::Request>,std::shared_ptr<Trigger::Response> r) {
      r->success=phase=="WAIT_START" && !start_requested && healthy() && stopped() && selected_lane==initial_lane && action->action_server_is_ready();
      r->message=r->success?"Test armed; starting on next BT tick":"Requires fresh sensors/geometry/costmap, idle bridge, stationary vehicle and initial lane; reset completed runs first";
      if(r->success) start_requested=true;
    });
    abort_service=create_service<Trigger>("/lane_change_test/abort",[this](const std::shared_ptr<Trigger::Request>,std::shared_ptr<Trigger::Response> r) {
      fault("operator_abort"); r->success=true; r->message="Stopping and holding";
    });
    reset_service=create_service<Trigger>("/lane_change_test/reset",[this](const std::shared_ptr<Trigger::Request>,std::shared_ptr<Trigger::Response> r) {
      r->success=(phase=="DONE" || phase=="FAILED") && stopped() && !pending_goal && !goal && !reset_pending && reset_client->service_is_ready();
      if(!r->success) { r->message="Reset requires completed/failed run, confirmed standstill, idle bridge and terminal lane-change action"; return; }
      reset_pending=true;
      reset_client->async_send_request(std::make_shared<Trigger::Request>(),[this](rclcpp::Client<Trigger>::SharedFuture f) {
        reset_pending=false;
        if(!f.get()->success) { event("reset_rejected"); return; }
        ++generation; start_requested=false; failed=false; running=false; reported=false; phase="WAIT_START";
        obstacles.clear();
        have_obstacle=false; have_finish=false; action_done=false; action_success=false; braking=false; count=0; candidate_id=0; last_observation=observations;
        completion_gap=-1; terminal_gap=-1; low_speed_seconds=0; speed_max=0; reason=""; stop_since=0;
        event("reset_complete");
      });
      r->message="Reset accepted; wait for WAIT_START status before repositioning/start";
    });
    gate(false); event("ready");
  }
  bool healthy() const {
    double t=wall_time(); return scene.ready() && t-tracks_seen<=scene.max_age && t-depth_seen<=scene.max_age;
  }
  bool stopped() const {
    return scene.odom_fresh() && scene.speed<0.05 && idle && wall_time()-idle_seen<scene.max_age;
  }
  void gate(bool value) { std_msgs::msg::Bool m; m.data=value; gate_pub->publish(m); }
  void speed(double value) { // Nav2 defines zero as "remove speed limit", not "stop".
    nav2_msgs::msg::SpeedLimit m; m.header.stamp=now(); m.percentage=false; m.speed_limit=std::max(0.05,value); speed_pub->publish(m);
  }
  void set_phase(const std::string& next) {
    if(phase==next) return;
    phase=next; phase_started=wall_time(); event("phase");
  }
  void fault(const std::string& why) {
    if(failed || phase=="DONE") return;
    failed=true; running=false; reason=why; set_phase("FAILED"); gate(false);
    if(goal) action->async_cancel_goal(goal);
    // The goal-response callback cancels a late accepted goal if failed is already set.
    emit_report();
  }
  void watchdog() {
    const double t=wall_time(); double dt=std::clamp(t-last_tick,0.0,0.2); last_tick=t;
    if(!running) { gate(false); return; }
    if(!healthy()) { fault("stale_sensor_geometry_odometry_or_costmap"); return; }
    if(t-started>run_timeout) { fault("run_timeout"); return; }
    if(!scene.road_contains(scene.pose)) { fault("vehicle_footprint_outside_lane_corridor"); return; }
    if(!scene.clear(scene.pose)) { fault("occupied_or_unknown_space_at_vehicle_footprint"); return; }
    if(scene.speed>5*kMph+0.10) { fault("speed_above_5_mph"); return; }
    speed_max=std::max(speed_max,scene.speed);
    if((phase=="APPROACH_OBSTACLE" || phase=="APPROACH_FINISH") && t-phase_started>3 &&
        !braking && scene.speed<(scenario=="pothole"?4:3)*kMph-0.1) low_speed_seconds+=dt;
    if(phase!="VERIFY_STOP") gate(true);
  }
  double gap_to(Point obstacle,const Line& line) const {
    return project(line,obstacle).s-front_station(line,scene.pose,scene.front,scene.rear,scene.half_width);
  }
  bool choose(const std::string& cls,int lane,Tracked& result) {
    if(observations==last_observation) return false;
    last_observation=observations;
    double best=1e100; bool found=false;
    const auto& line=scene.geometry[lane]; auto ego=project(line,scene.pose.p);
    for(const auto& o:obstacles) {
      Point p{o.position_odom.x,o.position_odom.y};
      if(o.class_name!=cls || !finite(p) || o.hits<2) continue;
      if(have_obstacle && (o.id==obstacle.id || norm(p-obstacle_point)<2.0)) continue;
      auto projection=project(line,p);
      if(projection.distance>scene.lane_width/2-0.1 || projection.s<=ego.s+scene.front ||
         projection.s>=length(line)-0.1) continue; // do not extrapolate an unseen curve
      double distance=projection.s-ego.s;
      if(distance<best) { best=distance; result=o; found=true; }
    }
    if(!found) { count=0; candidate_id=0; return false; }
    if(candidate_id==result.id) ++count; else { candidate_id=result.id; count=1; }
    return count>=confirm;
  }
  BT::NodeStatus stage(const std::string& name) {
    using S=BT::NodeStatus;
    if(failed) return S::FAILURE;
    if(name=="WaitForStart") {
      if(!start_requested) return S::RUNNING;
      if(!healthy() || !stopped()) { fault("inputs_changed_before_start"); return S::FAILURE; }
      running=true; started=wall_time(); set_phase("APPROACH_OBSTACLE"); gate(true); speed(cruise); return S::SUCCESS;
    }
    if(name=="ApproachObstacle") {
      speed(cruise); Tracked candidate;
      std::string cls=scenario=="pedestrian"?"pedestrian":scenario=="pothole"?"pothole":"barrel";
      if(!choose(cls,initial_lane,candidate)) return S::RUNNING;
      Point p{candidate.position_odom.x,candidate.position_odom.y};
      double gap=gap_to(p,scene.geometry[initial_lane]);
      if(gap>trigger_distance) return S::RUNNING;
      obstacle=candidate; obstacle_point=p; have_obstacle=true;
      source_at_change=scene.geometry[initial_lane];
      if(scenario=="curve") {
        const auto& l=source_at_change; auto a=project(l,scene.pose.p);
        double end=std::min(length(l)-0.1,a.s+6.0);
        auto b=project(l,sample(l,end));
        double turn=std::atan2(std::sin(b.yaw-a.yaw),std::cos(b.yaw-a.yaw));
        if(std::abs(turn)<0.02 || (turn>0)!=(curve=="left")) { fault("curve_direction_does_not_match_scenario"); return S::FAILURE; }
      }
      set_phase("CHANGE_LANE"); return S::SUCCESS;
    }
    if(name=="ExecuteLaneChange") {
      speed(change_speed);
      if(action_done) {
        action_done=false;
        if(!action_success) { fault("lane_change_action_failed"); return S::FAILURE; }
        if((scenario=="obstacle" || scenario=="pedestrian") && !in_window(completion_gap)) {
          fault("completion_outside_10_to_13_ft"); return S::FAILURE;
        }
        count=0; candidate_id=0; last_observation=observations;
        set_phase("APPROACH_FINISH"); return S::SUCCESS;
      }
      if(!pending_goal && !goal) {
        if(!action->action_server_is_ready()) { fault("lane_change_server_unavailable"); return S::FAILURE; }
        Action::Goal request;
        request.obstacle_distance=project(source_at_change,obstacle_point).s-project(source_at_change,scene.pose.p).s;
        request.completion_distance=11.5*kFoot; request.target_speed=change_speed;
        // The server independently checks every footprint along the transition against the costmap.
        request.target_lane_free=scene.ready();
        pending_goal=true; action_success=false;
        rclcpp_action::Client<Action>::SendGoalOptions options;
        options.goal_response_callback=[this](ClientHandle::SharedPtr h) {
          pending_goal=false; goal=h;
          if(!h) { action_done=true; action_success=false; }
          else if(failed) action->async_cancel_goal(h);
        };
        options.result_callback=[this](const ClientHandle::WrappedResult& result) {
          goal.reset(); action_done=true;
          action_success=result.code==rclcpp_action::ResultCode::SUCCEEDED && result.result && result.result->code==Action::Result::SUCCESS;
          if(result.result) completion_gap=result.result->body_clear_distance;
        };
        action->async_send_goal(request,options);
      }
      return S::RUNNING;
    }
    if(name=="ApproachFinish") {
      if(wall_time()-phase_started>finish_timeout) { fault("finish_barrel_not_reached_before_timeout"); return S::FAILURE; }
      if(!have_finish) {
        Tracked candidate;
        if(choose("barrel",1-initial_lane,candidate)) {
          finish=candidate; finish_point={candidate.position_odom.x,candidate.position_odom.y}; have_finish=true;
          event("finish_barrel_acquired");
        }
      }
      if(!have_finish) { speed(cruise); return S::RUNNING; }
      const auto& line=scene.geometry[1-initial_lane];
      double gap=gap_to(finish_point,line);
      if(gap<=0) { fault("finish_barrel_passed_or_contact_possible"); return S::FAILURE; }
      double brake=braking_distance(scene.speed,deceleration,latency);
      braking=gap<stop_gap+brake+1.5;
      double available=std::max(0.0,gap-stop_gap);
      // Solve v*latency + v^2/(2*a) <= available, with a crawl before final cancellation.
      double limit=std::sqrt(deceleration*deceleration*latency*latency+2*deceleration*available)-deceleration*latency;
      speed(std::min(cruise,std::max(0.10,limit)));
      if(gap<=stop_gap+brake && scene.speed<0.35) {
        terminal_line=line; gate(false); set_phase("VERIFY_STOP"); return S::SUCCESS;
      }
      return S::RUNNING;
    }
    if(name=="VerifyStopped") {
      gate(false);
      if(wall_time()-phase_started>5) { fault("stop_not_confirmed"); return S::FAILURE; }
      if(!stopped()) { stop_since=0; return S::RUNNING; }
      if(stop_since==0) stop_since=wall_time();
      if(wall_time()-stop_since<0.5) return S::RUNNING;
      terminal_gap=gap_to(finish_point,terminal_line);
      if(terminal_gap<=0 || terminal_gap>3*kFoot) { fault("final_stop_outside_3_ft"); return S::FAILURE; }
      running=false; set_phase("DONE"); emit_report(); return S::SUCCESS;
    }
    gate(false); return S::RUNNING; // ReportAndHold: reset is explicit, never automatically repeat.
  }
  void event(const std::string& what) {
    std_msgs::msg::String msg;
    msg.data="{\"event\":\""+what+"\",\"scenario\":\""+scenario+"\",\"phase\":\""+phase+"\"}";
    status_pub->publish(msg); RCLCPP_INFO(get_logger(),"%s",msg.data.c_str());
  }
  void emit_report() {
    if(reported) return;
    reported=true;
    std::ostringstream s; s<<std::fixed<<std::setprecision(4);
    s<<"{\"scenario\":\""<<scenario<<"\",\"curve_direction\":\""<<curve<<"\",\"initial_lane\":\""<<(initial_lane==0?"right":"left")
      <<"\",\"result\":\""<<(failed?"FAIL":low_speed_seconds>1?"REVIEW_SPEED":"CONTROL_PASS")
      <<"\",\"reason\":\""<<reason<<"\",\"completion_gap_m\":"<<completion_gap<<",\"stop_gap_m\":"<<terminal_gap
      <<",\"maximum_speed_mps\":"<<speed_max<<",\"cruise_below_minimum_seconds\":"<<low_speed_seconds
      <<",\"collision_and_solid_line_ground_truth\":\"requires_external_evaluation\",\"stamp\":"<<now().seconds()<<"}";
    report<<s.str()<<'\n'; report.flush();
    std_msgs::msg::String msg; msg.data=s.str(); status_pub->publish(msg);
    RCLCPP_INFO(get_logger(),"TEST RESULT %s",msg.data.c_str());
  }
  Scene scene;
  int generation=0;
  bool failed=false,running=false;
  std::string phase="WAIT_START";
 private:
  std::string scenario,curve,report_file,reason;
  int initial_lane=0,selected_lane=-1,confirm=3,count=0;
  uint32_t candidate_id=0;
  size_t observations=0,last_observation=0;
  double cruise,change_speed,trigger_distance,stop_gap,deceleration,latency,run_timeout,finish_timeout;
  double tracks_seen=-1e100,depth_seen=-1e100,idle_seen=-1e100,started=0,phase_started=0,last_tick=wall_time();
  double stop_since=0,completion_gap=-1,terminal_gap=-1,speed_max=0,low_speed_seconds=0;
  bool start_requested=false,idle=false,reported=false,have_obstacle=false,have_finish=false,braking=false;
  bool pending_goal=false,action_done=false,action_success=false,reset_pending=false;
  std::vector<Tracked> obstacles;
  Tracked obstacle,finish; Point obstacle_point,finish_point; Line source_at_change,terminal_line;
  std::ofstream report;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr gate_pub;
  rclcpp::Publisher<nav2_msgs::msg::SpeedLimit>::SharedPtr speed_pub;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub;
  rclcpp::Subscription<fusion_interfaces::msg::TrackedObstacleArray>::SharedPtr obstacle_sub;
  rclcpp::Subscription<vision_interfaces::msg::DetectionArray>::SharedPtr depth_sub;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr idle_sub;
  rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr lane_sub;
  rclcpp_action::Client<Action>::SharedPtr action;
  ClientHandle::SharedPtr goal;
  rclcpp::Client<Trigger>::SharedPtr reset_client;
  rclcpp::Service<Trigger>::SharedPtr start_service,abort_service,reset_service;
};
class TestStage:public BT::StatefulActionNode {
 public:
  TestStage(const std::string& name,const BT::NodeConfig& config,std::shared_ptr<TestRun> run):StatefulActionNode(name,config),run_(run) {}
  static BT::PortsList providedPorts() { return {}; }
  BT::NodeStatus onStart() override { return run_->stage(name()); }
  BT::NodeStatus onRunning() override { return run_->stage(name()); }
  void onHalted() override {}
 private: std::shared_ptr<TestRun> run_;
};
int main(int argc,char** argv) {
  rclcpp::init(argc,argv);
  try {
    auto run=std::make_shared<TestRun>();
    auto file=run->declare_parameter<std::string>("tree_file","");
    BT::BehaviorTreeFactory factory;
    factory.registerNodeType<TestStage>("TestStage",run);
    auto tree=factory.createTreeFromFile(file); int generation=run->generation;
    rclcpp::WallRate rate(20);
    while(rclcpp::ok()) {
      rclcpp::spin_some(run);
      if(generation!=run->generation) { tree.haltTree(); tree=factory.createTreeFromFile(file); generation=run->generation; }
      run->watchdog();
      if(!run->failed) tree.tickOnce(); else tree.haltTree();
      rate.sleep();
    }
    tree.haltTree();
  } catch(const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("lane_change_test"),"%s",e.what()); rclcpp::shutdown(); return 1;
  }
  rclcpp::shutdown(); return 0;
}
