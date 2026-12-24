#include <chrono>
#include <cstdio>
#include "parking_cpp/planners.hpp"
using namespace parking;
static std::vector<int8_t> data;
static Grid mk(int W, int H, double ox, double oy, double res) {
  data.assign(static_cast<size_t>(W) * H, 0);
  Grid g; g.res = res; g.width = W; g.height = H; g.origin = {ox, oy, 0}; g.data = data.data(); g.size = data.size();
  return g;
}
static void put(const Grid& g, double x, double y) {
  const int i = int((x - g.origin.x) / g.res), j = int((y - g.origin.y) / g.res);
  for (int a = -1; a <= 1; ++a) for (int b = -1; b <= 1; ++b)
    if (i + a >= 0 && i + a < g.width && j + b >= 0 && j + b < g.height) data[size_t(j + b) * g.width + i + a] = 100;
}
int main() {
  const Dims dims{.5, .5, .48};
  // ---------------- pull-in: slot 3.4 x 6.6 perpendicular to a road; robot approaches in the lane
  {
    SlotRect slot{{0, 0, 0}, 3.4, 6.6};   // axis +x, y across the mouth
    Pose2 start{-4.0, -5.0, M_PI / 2 - .1};  // on the road, 5 m before, heading roughly along the road (+y)
    PullInParams pr; pr.inset = 3.0;
    for (double yaw : {M_PI / 2, M_PI / 2 + .12, -M_PI / 2, -M_PI / 2 - .05}) {
      start.yaw = yaw; start.y = (yaw > 0) ? -5.0 : 5.0;
      try {
        auto p = generate_path(start, slot, dims, pr, {}, nullptr);
        printf("pull-in start yaw %.2f: OK n=%zu len=%.2f end=(%.2f,%.2f,%.2f)\n", yaw, p.size(), path_length(p),
               p.back().x, p.back().y, p.back().yaw);
      } catch (const std::exception& e) { printf("pull-in start yaw %.2f: FAIL %s\n", yaw, e.what()); }
    }
  }
  // ---------------- pull-out
  {
    Grid g = mk(200, 200, -10, -10, .1);
    for (double x = -3.3; x <= 3.3; x += .05) { put(g, x, 1.65); put(g, x, -1.65); }
    for (double y = -1.65; y <= 1.65; y += .05) put(g, -3.3, y);
    for (double y = 1.65; y <= 8; y += .05) { put(g, 3.3, y); put(g, 3.3, -y); }
    for (double y = -8; y <= 8; y += .05) put(g, 7.0, y);
    PullOutParams pr;
    for (int sign : {1, -1}) {
      auto t = std::chrono::steady_clock::now();
      auto o = plan_pull_out({-2.0, 0., 0.}, dims, {sign}, &g, &g, pr);
      printf("pull-out sign %d: %s end=(%.2f,%.2f,%.2f) %.0f ms\n", sign, o.info.c_str(), o.samples.back().x,
             o.samples.back().y, o.samples.back().yaw,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
  }
  // ---------------- parallel
  {
    Grid g = mk(240, 240, -12, -12, .1);
    const double SW = 6.1, SD = 2.4, lane = 3.2;
    for (double x = 0; x <= SD; x += .05) { put(g, x, SW / 2); put(g, x, -SW / 2); }
    for (double y = -SW / 2; y <= SW / 2; y += .05) put(g, SD, y);
    for (double y = SW / 2; y <= 10; y += .05) { put(g, 0, y); put(g, 0, -y); }
    for (double y = -10; y <= 10; y += .05) put(g, -lane, y);
    SlotRect slot{{0, 0, 0}, SW, SD};
    ParallelParams pr;
    struct C { double sy, yaw; } cs[] = {{-6, M_PI / 2}, {6, -M_PI / 2}, {-4.2, M_PI / 2}};
    for (auto c : cs) {
      auto t = std::chrono::steady_clock::now();
      try {
        auto o = plan_parallel({-1.5, c.sy, c.yaw}, slot, 0., dims, &g, &g, pr);
        printf("parallel sy=%.1f: OK %s end=(%.2f,%.2f,%.2f) %.0f ms\n", c.sy, o.info.c_str(), o.samples.back().x,
               o.samples.back().y, o.samples.back().yaw,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
      } catch (const std::exception& e) { printf("parallel sy=%.1f FAIL %s\n", c.sy, e.what()); }
    }
  }
}
