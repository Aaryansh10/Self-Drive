// Pure geometry helpers (no ROS). Ported from parking_path.py / pull_in_geometry.py.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace parking {

struct Pt { double x{0}, y{0}; };
struct Pose2 { double x{0}, y{0}, yaw{0}; };
using Poly = std::vector<Pt>;

inline double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }

inline Pt local(const Pt& p, const Pose2& o) {
  const double x = p.x - o.x, y = p.y - o.y, c = std::cos(o.yaw), s = std::sin(o.yaw);
  return {x * c + y * s, -x * s + y * c};
}
inline Pt world(const Pt& p, const Pose2& o) {
  const double c = std::cos(o.yaw), s = std::sin(o.yaw);
  return {o.x + p.x * c - p.y * s, o.y + p.x * s + p.y * c};
}

inline Poly footprint(const Pose2& pose, double front, double rear, double hw, double margin = 0.) {
  const Pose2 o = pose;
  return {world({front + margin, hw + margin}, o), world({-rear - margin, hw + margin}, o),
          world({-rear - margin, -hw - margin}, o), world({front + margin, -hw - margin}, o)};
}

// Separating-axis test for convex polygons (edge contact counts as overlap).
inline bool overlap(const Poly& a, const Poly& b) {
  for (const Poly* poly : {&a, &b}) {
    const size_t n = poly->size();
    for (size_t i = 0; i < n; ++i) {
      const Pt& p = (*poly)[i];
      const Pt& q = (*poly)[(i + 1) % n];
      const double nx = -(q.y - p.y), ny = q.x - p.x;
      double amin = 1e300, amax = -1e300, bmin = 1e300, bmax = -1e300;
      for (const Pt& v : a) { const double d = v.x * nx + v.y * ny; amin = std::min(amin, d); amax = std::max(amax, d); }
      for (const Pt& v : b) { const double d = v.x * nx + v.y * ny; bmin = std::min(bmin, d); bmax = std::max(bmax, d); }
      if (amax < bmin || bmax < amin) return false;
    }
  }
  return true;
}

struct SlotRect { Pose2 origin; double width{0}, depth{0}; };

inline Poly slot_polygon(const SlotRect& s) {
  return {world({0., -s.width / 2}, s.origin), world({s.depth, -s.width / 2}, s.origin),
          world({s.depth, s.width / 2}, s.origin), world({0., s.width / 2}, s.origin)};
}

// Approach corridor + target slot (non-convex union): corners and mouth crossings.
inline bool in_corridor(const Poly& polygon, const SlotRect& target, const Pose2& start, double corridor_width) {
  std::vector<Pt> pts;
  for (const Pt& p : polygon) pts.push_back(local(p, target.origin));
  const Pt s = local({start.x, start.y}, target.origin);
  const double low_x = s.x - corridor_width / 2;
  const double low_y = std::min(s.y, 0.) - corridor_width / 2;
  const double high_y = std::max(s.y, 0.) + corridor_width / 2;
  for (const Pt& p : pts) {
    if (p.x < low_x || p.y < low_y || p.y > high_y) return false;
    if (p.x >= 0 && (p.x > target.depth || std::abs(p.y) > target.width / 2)) return false;
  }
  for (size_t i = 0; i < pts.size(); ++i) {
    const Pt& p = pts[i];
    const Pt& q = pts[(i + 1) % pts.size()];
    if ((p.x < 0) != (q.x < 0)) {
      const double t = -p.x / (q.x - p.x);
      if (std::abs(p.y + t * (q.y - p.y)) > target.width / 2) return false;
    }
  }
  return true;
}

// Read-only view of an occupancy grid; `hold` keeps the owning message alive.
struct Grid {
  double res{0};
  int width{0}, height{0};
  Pose2 origin;
  const int8_t* data{nullptr};
  size_t size{0};
  std::shared_ptr<const void> hold;
  bool valid() const { return data != nullptr; }
};

// Costmap check: unknown (<0) or lethal (>= threshold) cells under the footprint, or outside the grid, block.
inline bool grid_free(const Poly& polygon, const Grid& g, int threshold = 100) {
  if (g.res <= 0 || g.size != static_cast<size_t>(g.width) * g.height) return false;
  std::vector<Pt> pts;
  double minx = 1e300, maxx = -1e300, miny = 1e300, maxy = -1e300;
  for (const Pt& p : polygon) {
    Pt l = local(p, g.origin);
    l.x /= g.res; l.y /= g.res;
    pts.push_back(l);
    minx = std::min(minx, l.x); maxx = std::max(maxx, l.x);
    miny = std::min(miny, l.y); maxy = std::max(maxy, l.y);
  }
  const int x0 = static_cast<int>(std::floor(minx)), x1 = static_cast<int>(std::floor(maxx));
  const int y0 = static_cast<int>(std::floor(miny)), y1 = static_cast<int>(std::floor(maxy));
  if (x0 < 0 || y0 < 0 || x1 >= g.width || y1 >= g.height) return false;
  for (int y = y0; y <= y1; ++y)
    for (int x = x0; x <= x1; ++x) {
      const int v = g.data[static_cast<size_t>(y) * g.width + x];
      if (v < 0 || v >= threshold) {
        const Poly cell = {{double(x), double(y)}, {x + 1., double(y)}, {x + 1., y + 1.}, {double(x), y + 1.}};
        if (overlap(pts, cell)) return false;
      }
    }
  return true;
}

// Line-map check: only cells >= threshold block; unknown / outside cells are free.
inline bool line_free(const Poly& polygon, const Grid& g, int threshold = 65) {
  if (g.res <= 0 || g.size != static_cast<size_t>(g.width) * g.height) return false;
  std::vector<Pt> pts;
  double minx = 1e300, maxx = -1e300, miny = 1e300, maxy = -1e300;
  for (const Pt& p : polygon) {
    Pt l = local(p, g.origin);
    l.x /= g.res; l.y /= g.res;
    pts.push_back(l);
    minx = std::min(minx, l.x); maxx = std::max(maxx, l.x);
    miny = std::min(miny, l.y); maxy = std::max(maxy, l.y);
  }
  const int x0 = std::max(static_cast<int>(std::floor(minx)), 0);
  const int x1 = std::min(static_cast<int>(std::floor(maxx)), g.width - 1);
  const int y0 = std::max(static_cast<int>(std::floor(miny)), 0);
  const int y1 = std::min(static_cast<int>(std::floor(maxy)), g.height - 1);
  for (int y = y0; y <= y1; ++y)
    for (int x = x0; x <= x1; ++x)
      if (g.data[static_cast<size_t>(y) * g.width + x] >= threshold) {
        const Poly cell = {{double(x), double(y)}, {x + 1., double(y)}, {x + 1., y + 1.}, {double(x), y + 1.}};
        if (overlap(pts, cell)) return false;
      }
  return true;
}

struct Dims { double front{0.5}, rear{0.5}, half_width{0.48}; };

inline bool pose_valid(const Pose2& pose, const SlotRect& target, const Pose2& start,
                       const std::vector<SlotRect>& others, const Dims& d, double margin, double corridor,
                       const Grid* grid) {
  const Poly poly = footprint(pose, d.front, d.rear, d.half_width, margin);
  if (!in_corridor(poly, target, start, corridor)) return false;
  for (const auto& o : others)
    if (overlap(poly, slot_polygon(o))) return false;
  return grid == nullptr || grid_free(poly, *grid);
}

// Yaw of a (nearly) planar quaternion. Throws if non-unit, non-finite or tilted more than max_tilt rad.
inline double planar_yaw(double qx, double qy, double qz, double qw, double max_tilt) {
  if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz) || !std::isfinite(qw))
    throw std::invalid_argument("non-finite orientation");
  const double n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  if (n < 1e-6 || std::abs(n - 1.) > 0.05) throw std::invalid_argument("orientation is not a unit quaternion");
  qx /= n; qy /= n; qz /= n; qw /= n;
  const double zz = std::max(-1., std::min(1., 1. - 2. * (qx * qx + qy * qy)));
  if (std::acos(zz) > max_tilt) throw std::invalid_argument("orientation is tilted (roll/pitch) beyond tolerance");
  return std::atan2(2. * (qw * qz + qx * qy), 1. - 2. * (qy * qy + qz * qz));
}

// Position of link_base along the slot axis (from the mouth) where the robot rests inside a perpendicular slot.
// Front end stays `clearance` short of the back line; the robot must also be fully past the mouth.
inline double inside_distance(double width, double depth, double front, double rear, double half_width,
                              double clearance, double xy_tol, double yaw_tol) {
  if (width < 2 * half_width + 2 * clearance + 2 * xy_tol)
    throw std::invalid_argument("slot too narrow for the robot");
  const double dist = depth - front - clearance - half_width * std::sin(yaw_tol);
  if (dist < rear + clearance) throw std::invalid_argument("slot too shallow for the robot");
  return dist;
}

}  // namespace parking
