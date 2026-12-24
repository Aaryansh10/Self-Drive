#pragma once
#include "lane_change/geometry.hpp"
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include "rclcpp/rclcpp.hpp"
#include "nav_msgs/msg/path.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2/utils.h"

namespace lane_change {
inline double wall_time() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
class Scene {
 public:
  explicit Scene(rclcpp::Node* node): node_(node), buffer_(node->get_clock()), listener_(buffer_) {
    world=node->declare_parameter<std::string>("world_frame","odom");
    base=node->declare_parameter<std::string>("base_frame","link_base");
    max_age=node->declare_parameter<double>("input_timeout",0.75);
    front=node->declare_parameter<double>("front_extent",0.5);
    rear=node->declare_parameter<double>("rear_extent",0.5);
    half_width=node->declare_parameter<double>("half_width",0.48);
    lane_width=node->declare_parameter<double>("lane_width",3.7);
    if(front<=0 || rear<=0 || half_width<=0 || lane_width<=2*half_width || max_age<=0)
      throw std::invalid_argument("invalid footprint/lane width/input timeout");
    odom_sub_=node->create_subscription<nav_msgs::msg::Odometry>(
      node->declare_parameter<std::string>("odom_topic","/odom"),rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
        if(m->header.frame_id!=world || m->child_frame_id!=base || !fresh_stamp(m->header.stamp)) return;
        Point p{m->pose.pose.position.x,m->pose.pose.position.y};
        double yaw=tf2::getYaw(m->pose.pose.orientation), v=std::hypot(m->twist.twist.linear.x,m->twist.twist.linear.y);
        if(!finite(p)||!std::isfinite(yaw)||!std::isfinite(v)) return;
        pose={p,yaw}; speed=v; odom_time=wall_time();
      });
    for(int i=0;i<2;++i) paths_[i]=node->create_subscription<nav_msgs::msg::Path>(
      node->declare_parameter<std::string>(i==0?"right_geometry_topic":"left_geometry_topic",
                                           i==0?"/lane_geometry/right":"/lane_geometry/left"),
      rclcpp::SensorDataQoS(),[this,i](nav_msgs::msg::Path::ConstSharedPtr m) {
        geometry[i].clear();
        if(!fresh_stamp(m->header.stamp)) return;
        try {
          geometry_msgs::msg::TransformStamped transform;
          if(m->header.frame_id!=world) transform=buffer_.lookupTransform(world,m->header.frame_id,m->header.stamp);
          for(const auto& input:m->poses) {
            auto p=input;
            if(m->header.frame_id!=world) tf2::doTransform(input,p,transform);
            Point q{p.pose.position.x,p.pose.position.y};
            if(!finite(q)) { geometry[i].clear(); return; }
            if(geometry[i].empty() || norm(q-geometry[i].back())>0.01) geometry[i].push_back(q);
          }
          path_time[i]=wall_time();
        } catch(const tf2::TransformException&) { geometry[i].clear(); }
      });
    cost_sub_=node->create_subscription<nav_msgs::msg::OccupancyGrid>(
      node->declare_parameter<std::string>("costmap_topic","/local_costmap/costmap"),
      rclcpp::QoS(1).reliable().transient_local(),
      [this](nav_msgs::msg::OccupancyGrid::ConstSharedPtr m) {
        if(m->header.frame_id!=world || !fresh_stamp(m->header.stamp) || m->info.resolution<=0 ||
          m->data.size()!=size_t(m->info.width)*m->info.height ||
          std::abs(tf2::getYaw(m->info.origin.orientation))>1e-5) return;
        costmap=m; cost_time=wall_time();
      });
  }
  bool fresh_stamp(const builtin_interfaces::msg::Time& stamp) const {
    double age=(node_->now()-rclcpp::Time(stamp)).seconds(); return age>=-0.1 && age<=max_age;
  }
  bool odom_fresh() const { return wall_time()-odom_time<=max_age; }
  bool ready() const {
    double t=wall_time();
    return odom_fresh() && costmap && t-cost_time<=max_age &&
      geometry[0].size()>2 && geometry[1].size()>2 &&
      t-path_time[0]<=max_age && t-path_time[1]<=max_age;
  }
  bool road_contains(Pose p) const {
    for(Point corner:footprint(p,front,rear,half_width))
      if(std::min(project(geometry[0],corner).distance,project(geometry[1],corner).distance)>lane_width/2-0.05) return false;
    return true;
  }
  bool clear(Pose p) const {
    if(!costmap || wall_time()-cost_time>max_age) return false;
    const auto& m=*costmap; double r=m.info.resolution;
    const double pad=r*0.71;  // include cells touched by the footprint, not just cell centres
    const auto corners=footprint(p,front+pad,rear+pad,half_width+pad);
    double xmin=1e100,xmax=-1e100,ymin=1e100,ymax=-1e100;
    for(auto q:corners) { xmin=std::min(xmin,q.x); xmax=std::max(xmax,q.x); ymin=std::min(ymin,q.y); ymax=std::max(ymax,q.y); }
    int x0=std::floor((xmin-m.info.origin.position.x)/r), x1=std::floor((xmax-m.info.origin.position.x)/r);
    int y0=std::floor((ymin-m.info.origin.position.y)/r), y1=std::floor((ymax-m.info.origin.position.y)/r);
    if(x0<0 || y0<0 || x1>=int(m.info.width) || y1>=int(m.info.height)) return false;
    double c=std::cos(p.yaw),s=std::sin(p.yaw);
    for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
      double dx=m.info.origin.position.x+(x+0.5)*r-p.p.x,dy=m.info.origin.position.y+(y+0.5)*r-p.p.y;
      double lx=c*dx+s*dy,ly=-s*dx+c*dy;
      if(lx < -rear-pad || lx > front+pad || std::abs(ly)>half_width+pad) continue;
      int cost=m.data[size_t(y)*m.info.width+x]; if(cost<0 || cost>=65) return false;
    }
    return true;
  }
  bool path_clear(const Line& path, double from=0) const {
    double s=0;
    for(size_t i=1;i<path.size();++i) {
      Point d=path[i]-path[i-1]; s+=norm(d); if(s+0.2<from) continue;
      Pose p{path[i],std::atan2(d.y,d.x)};
      if(!road_contains(p)||!clear(p)) return false;
    }
    return true;
  }
  nav_msgs::msg::Path message(const Line& path) const {
    nav_msgs::msg::Path msg; msg.header.frame_id=world; msg.header.stamp=node_->now();
    for(size_t i=0;i<path.size();++i) {
      Point d=path[std::min(i+1,path.size()-1)]-path[i?i-1:0];
      geometry_msgs::msg::PoseStamped p; p.header=msg.header;
      p.pose.position.x=path[i].x; p.pose.position.y=path[i].y;
      double yaw=std::atan2(d.y,d.x); p.pose.orientation.z=std::sin(yaw/2); p.pose.orientation.w=std::cos(yaw/2);
      msg.poses.push_back(p);
    }
    return msg;
  }
  std::string world,base;
  double max_age,front,rear,half_width,lane_width;
  Pose pose; double speed=0,odom_time=-1e100,cost_time=-1e100;
  std::array<Line,2> geometry;
  std::array<double,2> path_time{{-1e100,-1e100}};
  nav_msgs::msg::OccupancyGrid::ConstSharedPtr costmap;
 private:
  rclcpp::Node* node_;
  tf2_ros::Buffer buffer_; tf2_ros::TransformListener listener_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  std::array<rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr,2> paths_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr cost_sub_;
};
}
