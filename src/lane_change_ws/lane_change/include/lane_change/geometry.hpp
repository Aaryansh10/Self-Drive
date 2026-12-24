#pragma once
// ROS-independent geometry used by the manoeuvre and its functional tests.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lane_change {
constexpr double kFoot = 0.3048;
constexpr double kMph = 0.44704;
struct Point { double x = 0, y = 0; };
struct Pose { Point p; double yaw = 0; };
using Line = std::vector<Point>;
inline Point operator+(Point a, Point b) { return {a.x+b.x, a.y+b.y}; }
inline Point operator-(Point a, Point b) { return {a.x-b.x, a.y-b.y}; }
inline Point operator*(Point a, double s) { return {a.x*s, a.y*s}; }
inline double dot(Point a, Point b) { return a.x*b.x+a.y*b.y; }
inline double norm(Point a) { return std::hypot(a.x,a.y); }
inline bool finite(Point p) { return std::isfinite(p.x) && std::isfinite(p.y); }
struct Projection { double s=0, lateral=0, distance=1e100, yaw=0; Point p; };
inline double length(const Line& l) {
  double s=0; for (size_t i=1;i<l.size();++i) s+=norm(l[i]-l[i-1]); return s;
}
inline Projection project(const Line& l, Point p) {
  Projection best; double s=0;
  for(size_t i=1;i<l.size();++i) {
    Point d=l[i]-l[i-1]; double n=norm(d); if(n<1e-6) continue;
    double t=std::clamp(dot(p-l[i-1],d)/(n*n),0.0,1.0);
    Point q=l[i-1]+d*t; double dist=norm(p-q);
    if(dist<best.distance) best={s+t*n,(d.x*(p.y-q.y)-d.y*(p.x-q.x))/n,dist,std::atan2(d.y,d.x),q};
    s+=n;
  }
  return best;
}
inline Point sample(const Line& l, double s) {
  if(l.size()<2 || s < -1e-6) throw std::runtime_error("insufficient lane geometry");
  for(size_t i=1;i<l.size();++i) {
    double d=norm(l[i]-l[i-1]);
    if(d>1e-6 && s<=d) return l[i-1]+(l[i]-l[i-1])*(s/d);
    s-=d;
  }
  if(s<1e-5) return l.back();
  throw std::runtime_error("lane geometry ends before manoeuvre");
}
inline Line footprint(Pose pose, double front, double rear, double half_width) {
  Line out; double c=std::cos(pose.yaw), s=std::sin(pose.yaw);
  for(Point p: Line{{front,half_width},{front,-half_width},{-rear,-half_width},{-rear,half_width}})
    out.push_back(pose.p+Point{c*p.x-s*p.y,s*p.x+c*p.y});
  return out;
}
inline bool inside(const Line& line, Pose pose, double lane_width,
                   double front, double rear, double half_width, double margin=0.05) {
  if(line.size()<2) return false;
  for(auto p:footprint(pose,front,rear,half_width))
    if(project(line,p).distance > lane_width/2-margin) return false;
  return true;
}
inline double front_station(const Line& line, Pose pose, double front, double rear, double half_width) {
  double result=-1e100;
  for(auto p:footprint(pose,front,rear,half_width)) result=std::max(result,project(line,p).s);
  return result;
}
inline double smooth(double u) { u=std::clamp(u,0.0,1.0); return u*u*u*(10+u*(-15+6*u)); }
inline Line transition(const Line& source, const Line& target, Pose start, double span, double tail=2.0) {
  const double s0=project(source,start.p).s;
  if(span<=0 || length(source)<s0+span+tail) throw std::runtime_error("insufficient forward lane coverage");
  Line out;
  Point offset=start.p-sample(source,s0);
  for(double s=0;s<=span+tail+1e-6;s+=0.1) {
    Point a=sample(source,s0+s); auto b=project(target,a);
    if(b.s > length(target)-0.05) throw std::runtime_error("insufficient adjacent lane coverage");
    double w=smooth(s/span);
    out.push_back((a+offset*(1-w))*(1-w)+b.p*w);
  }
  return out;
}
inline double max_curvature(const Line& path) {
  double result=0;
  for(size_t i=1;i+1<path.size();++i) {
    Point a=path[i]-path[i-1],b=path[i+1]-path[i];
    double denom=norm(a)*norm(b)*norm(path[i+1]-path[i-1]);
    if(denom>1e-9) result=std::max(result,2*std::abs(a.x*b.y-a.y*b.x)/denom);
  }
  return result;
}
inline double clearance_station(const Line& path, const Line& source, const Line& target,
                                double width, double front, double rear, double half_width) {
  for(size_t i=1;i+1<path.size();++i) {
    Point d=path[i+1]-path[i-1]; Pose pose{path[i],std::atan2(d.y,d.x)};
    if(inside(target,pose,width,front,rear,half_width))
      return front_station(source,pose,front,rear,half_width);
  }
  throw std::runtime_error("path never fully enters destination lane");
}
inline bool in_window(double gap) { return gap>=10*kFoot-1e-6 && gap<=13*kFoot+1e-6; }
inline double braking_distance(double speed, double deceleration, double latency) {
  if(!std::isfinite(speed) || deceleration<=0 || latency<0) throw std::invalid_argument("invalid braking inputs");
  return speed*speed/(2*deceleration)+std::abs(speed)*latency;
}
}  // namespace lane_change
