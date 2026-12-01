#include <cmath>
#include <iostream>
#include <stdexcept>
#include "path_generation_cpp/centerline_generator.hpp"
using namespace centerline;
void check(bool good,const char* message) { if (!good) throw std::runtime_error(message); }
std::vector<Point2> divider(bool curved=false,bool dashed=false) {
  std::vector<Point2> out;
  for (int i=2;i<=80;++i) {
    double x=i*.1;
    if (dashed && (i%30)>12) continue;
    out.push_back({x,curved?.04*x*x:0.});
  }
  return out;
}
std::vector<Point2> edges(bool bay) {
  std::vector<Point2> out;
  for (double side: {1.,-1.}) for (int i=2;i<=80;++i) {
    double x=i*.1;
    out.push_back({x,side*3.7+(bay && side>0 && x>2 ? (x-2)*1.2:0.)});
  }
  return out;
}
double difference(const Path& a,const Path& b) {
  check(a.size()==b.size() && !a.empty(),"paths differ in support");
  double max=0;
  for (std::size_t i=0;i<a.size();++i)
    max=std::max(max,std::hypot(a[i].x-b[i].x,a[i].y-b[i].y));
  return max;
}
int main() {
  Params p;p.lane_change_bezier=false;
  // Freeze width so this test isolates candidate selection, not width learning.
  p.min_road_width=p.max_road_width=p.nominal_road_width;
  for (bool dashed: {false,true}) {
    CenterlineGenerator actual(p),reference(p);
    Result a,b;
    for(int i=0;i<12;++i) {
      a=actual.generate(edges(true),divider(false,dashed));
      b=reference.generate({},divider(false,dashed));
    }
    check(a.ok && b.ok,"missing yellow-supported path");
    check(difference(a.left,b.left)<1e-8,"bay edge overrode road divider");
    check(difference(a.right,b.right)<1e-8,"bay edge distorted opposite lane");
  }
  CenterlineGenerator curved(p);
  auto curve=curved.generate(edges(true),divider(true));
  check(curve.ok && curve.left.back().y>curve.left.front().y+1.,"genuine road curve flattened");
  Params old=p;old.prefer_yellow=false;
  CenterlineGenerator white(p),legacy(old);
  check(difference(white.generate(edges(false),{}).left,
                   legacy.generate(edges(false),{}).left)<1e-8,"white-only fallback changed");
  CenterlineGenerator noise(p),clean(p);
  check(difference(noise.generate(edges(false),{{.2,0.},{.3,0.}}).left,
                   clean.generate(edges(false),{}).left)<1e-8,"short yellow noise overrode road");
  std::cout<<"parking opening, dashed divider, curved road, white fallback and short-noise tests passed\n";
}
