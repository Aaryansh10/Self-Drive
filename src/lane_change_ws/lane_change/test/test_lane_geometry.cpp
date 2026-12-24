#include "lane_change/geometry.hpp"
#include <cstdlib>
#include <iostream>
using namespace lane_change;
void check(bool value,const char* message) { if(!value) { std::cerr<<message<<'\n'; std::exit(1); } }
Line straight(double y) { Line l; for(double x=-2;x<=30;x+=0.1) l.push_back({x,y}); return l; }
int main() {
  auto right=straight(0),left=straight(3.7);
  check(std::abs(project(right,{5,1}).s-7)<1e-5,"arc projection");
  check(!inside(left,{{5,1.9},0},3.7,.5,.5,.48),"centre crossing is not full body completion");
  check(inside(left,{{5,3.7},0},3.7,.5,.5,.48),"full body in lane");
  for(int direction:{-1,1}) {
    auto target=straight(direction*3.7);
    auto path=transition(right,target,{{0,0},0},8);
    check(norm(path.front())<1e-8,"transition starts at vehicle");
    check(std::abs(path.back().y-direction*3.7)<1e-6,"transition reaches target");
    check(max_curvature(path)<0.5,"transition respects curvature");
    auto s=clearance_station(path,right,target,3.7,.5,.5,.48);
    check(s>5 && s<11,"full body clearance station");
  }
  // Both bend directions and both change directions, using arc-length geometry.
  for(int turn:{-1,1}) for(int change:{-1,1}) {
    Line source,target; const double radius=30;
    for(double angle=-0.1;angle<=1.2;angle+=0.003) {
      source.push_back({radius*std::sin(angle),turn*radius*(1-std::cos(angle))});
      double r=radius-turn*change*3.7;
      target.push_back({r*std::sin(angle),turn*(radius-r*std::cos(angle))});
    }
    auto path=transition(source,target,{{0,0},0},8);
    check(max_curvature(path)<0.6,"curved-road path finite curvature");
    check(std::isfinite(clearance_station(path,source,target,3.7,.5,.5,.48)),"curved road full body entry");
  }
  check(in_window(10*kFoot)&&in_window(13*kFoot),"inclusive distance window");
  check(!in_window(9.99*kFoot)&&!in_window(13.01*kFoot),"outside distance window");
  check(std::abs(braking_distance(2,1,.25)-2.5)<1e-9,"braking latency included");
  bool threw=false; try { transition(right,left,{{29,0},0},8); } catch(const std::exception&) { threw=true; }
  check(threw,"reject insufficient lane coverage");
  std::cout<<"lane geometry: straight, four curves, body clearance, limits and braking passed\n";
}
