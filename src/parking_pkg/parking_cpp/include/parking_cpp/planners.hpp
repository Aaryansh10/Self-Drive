// Path planners (no ROS): pull-in (port of parking_path.generate_path), pull-out, parallel.
#pragma once
#include <functional>
#include <sstream>

#include "parking_cpp/geometry.hpp"

namespace parking {

using Path2 = std::vector<Pose2>;
struct PlanOut { Path2 samples; std::string info; };

inline double path_length(const Path2& p) {
  double s = 0;
  for (size_t i = 1; i < p.size(); ++i) s += std::hypot(p[i].x - p[i - 1].x, p[i].y - p[i - 1].y);
  return s;
}

// ----------------------------------------------------------------------------------------------- pull-in
struct PullInParams {
  double inset{0}, clearance{.15}, turning_radius{1.5}, corridor_width{3.}, spacing{.03};
  double heading_limit{.35};   // |backward lean| tolerated: cos(heading) >= -heading_limit
};

inline Path2 generate_path(const Pose2& start, const SlotRect& target, const Dims& dims, const PullInParams& pr,
                           const std::vector<SlotRect>& other_slots, const Grid* grid) {
  const double width = target.width, depth = target.depth, inset = pr.inset, spacing = pr.spacing;
  const double maxd = std::max({dims.front, dims.rear, dims.half_width});
  if (!(std::isfinite(start.x) && std::isfinite(start.y) && std::isfinite(start.yaw) && std::isfinite(width) &&
        std::isfinite(depth) && std::isfinite(inset)) ||
      std::min({width, depth, inset, dims.front, dims.rear, dims.half_width, pr.turning_radius, pr.corridor_width,
                spacing}) <= 0 || pr.clearance < 0)
    throw std::invalid_argument("invalid parking geometry");
  const Pose2& origin = target.origin;
  const Pt sl = local({start.x, start.y}, origin);
  const double sx = sl.x, sy = sl.y;
  const double heading = wrap(start.yaw - origin.yaw);
  if (sx >= 0) {
    std::ostringstream m;
    m << "robot is beyond entrance plane: slot-local x=" << sx << ", y=" << sy << "; reposition on approach road";
    throw std::invalid_argument(m.str());
  }
  std::vector<Path2> candidates;
  int rej_kin = 0, rej_cor = 0, rej_nei = 0, rej_cost = 0;
  std::string detail;
  const double sweep_margin = pr.clearance + spacing * (1 + maxd / pr.turning_radius);

  auto add_candidate = [&](Path2 path) {
    for (const Pose2& pose : path) {
      const Poly poly = footprint(pose, dims.front, dims.rear, dims.half_width, sweep_margin);
      if (!in_corridor(poly, target, start, pr.corridor_width)) {
        ++rej_cor;
        std::ostringstream m; m << "footprint crosses corridor/slot boundary at (" << pose.x << "," << pose.y << ")";
        detail = m.str();
        return;
      }
      for (const auto& o : other_slots)
        if (overlap(poly, slot_polygon(o))) {
          ++rej_nei;
          std::ostringstream m; m << "footprint intersects another detected slot at (" << pose.x << "," << pose.y << ")";
          detail = m.str();
          return;
        }
    }
    candidates.push_back(std::move(path));
  };

  // single-turn family: straight, constant-radius arc, straight inset
  if (1e-6 < std::abs(heading) && std::abs(heading) < M_PI - .01) {
    for (double factor : {1., 1.1, 1.25, 1.5, 2.}) {
      const double radius = pr.turning_radius * factor;
      const double sign = std::copysign(1., heading);
      const double arc_dy = sign * radius * (1 - std::cos(heading));
      const double lead = (-sy - arc_dy) / std::sin(heading);
      const double ax = sx + lead * std::cos(heading), ay = sy + lead * std::sin(heading);
      const double end_x = ax + sign * radius * std::sin(heading);
      if (lead < 0 || end_x > inset - .2 || std::cos(heading) < -pr.heading_limit) { ++rej_kin; continue; }
      Path2 path;
      int count = std::max(1, static_cast<int>(std::ceil(lead / spacing)));
      for (int i = 0; i <= count; ++i) {
        const double dist = lead * i / count;
        const Pt w = world({sx + dist * std::cos(heading), sy + dist * std::sin(heading)}, origin);
        path.push_back({w.x, w.y, start.yaw});
      }
      if (lead < 1e-8) path.resize(1);
      const double curvature = -sign / radius;
      count = std::max(1, static_cast<int>(std::ceil(radius * std::abs(heading) / spacing)));
      for (int i = 1; i <= count; ++i) {
        const double yaw = heading * (1 - double(i) / count);
        const double x = ax + (std::sin(yaw) - std::sin(heading)) / curvature;
        const double y = ay - (std::cos(yaw) - std::cos(heading)) / curvature;
        const Pt w = world({x, y}, origin);
        path.push_back({w.x, w.y, origin.yaw + yaw});
      }
      count = std::max(1, static_cast<int>(std::ceil((inset - end_x) / spacing)));
      for (int i = 1; i <= count; ++i) {
        const Pt w = world({end_x + (inset - end_x) * i / count, 0.}, origin);
        path.push_back({w.x, w.y, origin.yaw});
      }
      add_candidate(std::move(path));
    }
  }

  // cubic family: approach ends aligned with the slot just inside / before the mouth
  const double aligns[4] = {-(dims.front + pr.clearance + .15), -.25, 0., std::min(.4, inset - .3)};
  for (double align : aligns) {
    if (align <= sx || align >= inset) continue;
    const double distance = std::hypot(align - sx, sy);
    for (double first : {.25, .5, .75, 1.})
      for (double last : {.25, .5, .75, 1.}) {
        const Pt p0{sx, sy};
        const Pt p1{sx + first * distance * std::cos(heading), sy + first * distance * std::sin(heading)};
        const Pt p2{align - last * distance, 0.};
        const Pt p3{align, 0.};
        const double bound = std::hypot(p1.x - p0.x, p1.y - p0.y) + std::hypot(p2.x - p1.x, p2.y - p1.y) +
                             std::hypot(p3.x - p2.x, p3.y - p2.y);
        const int count = std::max(20, static_cast<int>(std::ceil(3 * bound / spacing)));
        Path2 path;
        bool valid = true;
        for (int i = 0; i <= count; ++i) {
          const double t = double(i) / count, u = 1 - t;
          const double x = u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x;
          const double y = u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y;
          const double dx = 3 * (u * u * (p1.x - p0.x) + 2 * u * t * (p2.x - p1.x) + t * t * (p3.x - p2.x));
          const double dy = 3 * (u * u * (p1.y - p0.y) + 2 * u * t * (p2.y - p1.y) + t * t * (p3.y - p2.y));
          const double ddx = 6 * (u * (p2.x - 2 * p1.x + p0.x) + t * (p3.x - 2 * p2.x + p1.x));
          const double ddy = 6 * (u * (p2.y - 2 * p1.y + p0.y) + t * (p3.y - 2 * p2.y + p1.y));
          const double speed = std::hypot(dx, dy);
          if (speed < 1e-8 || dx < -pr.heading_limit * speed || sy * dy > 1e-8 ||
              std::abs(dx * ddy - dy * ddx) / (speed * speed * speed) > 1. / pr.turning_radius) {
            valid = false;
            break;
          }
          const Pt w = world({x, y}, origin);
          path.push_back({w.x, w.y, origin.yaw + std::atan2(dy, dx)});
        }
        if (!valid) { ++rej_kin; continue; }
        const int n = std::max(1, static_cast<int>(std::ceil((inset - align) / spacing)));
        for (int i = 1; i <= n; ++i) {
          const Pt w = world({align + (inset - align) * i / n, 0.}, origin);
          path.push_back({w.x, w.y, origin.yaw});
        }
        add_candidate(std::move(path));
      }
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const Path2& a, const Path2& b) { return path_length(a) < path_length(b); });
  for (const Path2& path : candidates) {
    bool blocked = false;
    if (grid != nullptr)
      for (const Pose2& p : path)
        if (!grid_free(footprint(p, dims.front, dims.rear, dims.half_width, sweep_margin), *grid)) {
          blocked = true;
          std::ostringstream m;
          m << "costmap rejects footprint at (" << p.x << "," << p.y << ") (occupied, unknown or out of bounds)";
          detail = m.str();
          break;
        }
    if (!blocked) return path;
    ++rej_cost;
  }
  std::ostringstream m;
  m << "no bounded forward path: start_slot=(" << sx << "," << sy << "," << heading << "rad), radius="
    << pr.turning_radius << ", rejected={kinematics: " << rej_kin << ", corridor: " << rej_cor
    << ", neighbour: " << rej_nei << ", costmap: " << rej_cost << "}; " << detail;
  (void)depth;
  throw std::invalid_argument(m.str());
}

// ----------------------------------------------------------------------------------------------- pull-out
struct PullOutParams {
  double clearance{.15}, radius{1.5}, max_straight{8.}, exit_max{4.}, exit_margin{.25};
  int lane_threshold{65};
  double check_step{.1}, spacing{.03}, straight_step{.15};
};

namespace detail {
inline Path2 po_centerline(double s, double radius, double sign, double exit_len, double step) {
  Path2 out;
  if (s > 1e-9) {
    const int n = std::max(1, static_cast<int>(std::ceil(s / step)));
    for (int i = 0; i <= n; ++i) out.push_back({s * i / n, 0., 0.});
  } else {
    out.push_back({0., 0., 0.});
  }
  const int n = std::max(2, static_cast<int>(std::ceil(radius * M_PI / 2 / step)));
  for (int i = 1; i <= n; ++i) {
    const double th = M_PI / 2 * i / n;
    out.push_back({s + radius * std::sin(th), sign * radius * (1 - std::cos(th)), sign * th});
  }
  if (exit_len > 1e-9) {
    const int m = std::max(1, static_cast<int>(std::ceil(exit_len / step)));
    for (int i = 1; i <= m; ++i) out.push_back({s + radius, sign * (radius + exit_len * i / m), sign * M_PI / 2});
  }
  return out;
}
inline Pose2 to_world(const Pose2& p, const Pose2& origin) {
  const Pt w = world({p.x, p.y}, origin);
  return {w.x, w.y, p.yaw + origin.yaw};
}
}  // namespace detail

// Robot starts stopped inside the slot facing the road. signs: +1 left turn, -1 right turn.
inline PlanOut plan_pull_out(const Pose2& start, const Dims& dims, const std::vector<int>& signs, const Grid* costmap,
                             const Grid* lane, const PullOutParams& pr) {
  int tried = 0;
  auto clear = [&](const Pose2& pose, double margin) {
    const Poly poly = footprint(pose, dims.front, dims.rear, dims.half_width, margin);
    return (costmap == nullptr || grid_free(poly, *costmap)) &&
           (lane == nullptr || line_free(poly, *lane, pr.lane_threshold));
  };
  for (double margin : {pr.clearance + pr.exit_margin, pr.clearance}) {
    const double m = margin + .05;   // covers the gap between 10 cm samples
    for (double factor : {1., 1.25, 1.6}) {
      const double R = pr.radius * factor;
      for (int sign : signs) {
        for (double s = 0.; s <= pr.max_straight + 1e-9; s += pr.straight_step) {
          ++tried;
          bool ok = true;
          for (const Pose2& p : detail::po_centerline(s, R, sign, 0., pr.check_step))
            if (!clear(detail::to_world(p, start), m)) { ok = false; break; }
          if (!ok) continue;
          double e = 0.;
          while (e + pr.check_step <= pr.exit_max + 1e-9) {
            const Pose2 nxt{s + R, sign * (R + e + pr.check_step), sign * M_PI / 2};
            if (!clear(detail::to_world(nxt, start), m)) break;
            e += pr.check_step;
          }
          PlanOut out;
          for (const Pose2& p : detail::po_centerline(s, R, sign, e, pr.spacing))
            out.samples.push_back(detail::to_world(p, start));
          std::ostringstream info;
          info << "straight=" << s << " radius=" << R << " turn=" << (sign > 0 ? "left" : "right") << " exit=" << e
               << " margin=" << margin;
          out.info = info.str();
          return out;
        }
      }
    }
  }
  std::ostringstream m;
  m << "no pull-out path: tried " << tried << " candidates (walls/lines/obstacles block every exit at radius "
    << pr.radius << "-" << pr.radius * 1.6 << "); is the robot inside the slot, facing the road, and the costmap / "
    << "line map fresh?";
  throw std::invalid_argument(m.str());
}

// ----------------------------------------------------------------------------------------------- parallel
struct ParallelParams {
  double clearance{.15}, radius{1.5}, edge_margin{.15};
  int lane_threshold{65};
  double check_step{.1}, spacing{.03}, max_heading_error{.35};
};

namespace detail {
struct UVA { double u, v, a; };
inline void par_straight(double& u, double& v, double alpha, double len, double step, std::vector<UVA>& out) {
  const int n = len > 1e-9 ? std::max(1, static_cast<int>(std::ceil(len / step))) : 0;
  const double u0 = u, v0 = v;
  for (int i = 1; i <= n; ++i) {
    const double s = len * i / n;
    out.push_back({u0 + s * std::cos(alpha), v0 + s * std::sin(alpha), alpha});
  }
  if (n) { u = u0 + len * std::cos(alpha); v = v0 + len * std::sin(alpha); }
}
inline void par_arc(double& u, double& v, double a1, double a2, double radius, double step, std::vector<UVA>& out) {
  const double sign = a2 > a1 ? 1. : -1.;
  const int n = std::max(2, static_cast<int>(std::ceil(radius * std::abs(a2 - a1) / step)));
  const double u0 = u, v0 = v;
  for (int i = 1; i <= n; ++i) {
    const double al = a1 + (a2 - a1) * i / n;
    out.push_back({u0 + sign * radius * (std::sin(al) - std::sin(a1)), v0 - sign * radius * (std::cos(al) - std::cos(a1)), al});
  }
  u = out.back().u; v = out.back().v;
}
inline std::vector<UVA> par_build(double a, double R, double theta, double b, double c, double step) {
  std::vector<UVA> out{{0., 0., 0.}};
  double u = 0, v = 0;
  par_straight(u, v, 0., a, step, out);
  par_arc(u, v, 0., theta, R, step, out);
  par_straight(u, v, theta, b, step, out);
  par_arc(u, v, theta, 0., R, step, out);
  par_straight(u, v, 0., c, step, out);
  return out;
}
inline bool contained(const Poly& poly, double width, double depth, double margin) {
  for (const Pt& p : poly)
    if (p.x > 0 && (std::abs(p.y) > width / 2 - margin || p.x > depth - margin)) return false;
  for (size_t i = 0; i < poly.size(); ++i) {
    const Pt& p = poly[i];
    const Pt& q = poly[(i + 1) % poly.size()];
    if ((p.x < 0) != (q.x < 0)) {
      const double t = -p.x / (q.x - p.x);
      if (std::abs(p.y + t * (q.y - p.y)) > width / 2 - margin) return false;
    }
  }
  return true;
}
}  // namespace detail

// Forward S-curve into a box lying ALONG the road. origin: slot mouth centre, +x into the slot.
inline PlanOut plan_parallel(const Pose2& start, const SlotRect& slot, double y_target, const Dims& dims,
                             const Grid* costmap, const Grid* lane, const ParallelParams& pr) {
  const Pose2& origin = slot.origin;
  const Pt sl = local({start.x, start.y}, origin);
  const double sx = sl.x, sy = sl.y;
  const double h = wrap(start.yaw - origin.yaw);
  const double d = std::sin(h) >= 0 ? 1. : -1.;
  const double alpha0 = wrap(M_PI / 2 - d * h);
  if (std::abs(alpha0) > pr.max_heading_error) {
    std::ostringstream m; m << "robot is not parallel to the road (heading error " << alpha0 * 180 / M_PI << " deg)";
    throw std::invalid_argument(m.str());
  }
  if (sx >= 0) {
    std::ostringstream m; m << "robot is not on the road side of the slot mouth (x=" << sx << ")";
    throw std::invalid_argument(m.str());
  }
  const double dx = slot.depth / 2 - sx, u_target = d * (y_target - sy);
  int tried = 0, shortc = 0, blocked = 0;
  auto to_local = [&](const detail::UVA& p) { return Pose2{sx + p.v, sy + d * p.u, d * (M_PI / 2 - p.a)}; };
  auto check = [&](const std::vector<detail::UVA>& poses, double margin) {
    for (const auto& q : poses) {
      const Pose2 pl = to_local(q);
      if (!detail::contained(footprint(pl, dims.front, dims.rear, dims.half_width, margin), slot.width, slot.depth,
                             pr.edge_margin))
        return false;
      const Pose2 pw = detail::to_world(pl, origin);
      const Poly poly = footprint(pw, dims.front, dims.rear, dims.half_width, margin);
      if ((costmap != nullptr && !grid_free(poly, *costmap)) ||
          (lane != nullptr && !line_free(poly, *lane, pr.lane_threshold)))
        return false;
    }
    return true;
  };
  for (double margin : {pr.clearance + .1, pr.clearance}) {
    const double m = margin + .03;
    for (double factor : {1., 1.25, 1.6}) {
      const double R = pr.radius * factor;
      for (double theta : {.35, .5, .65, .8, 1., 1.2}) {
        const double lateral = 2 * R * (1 - std::cos(theta));
        const double b = (dx - lateral) / std::sin(theta);
        if (b < -1e-9) { ++shortc; continue; }
        const double u_curve = 2 * R * std::sin(theta) + b * std::cos(theta);
        for (double c : {.8, .5, .25, 0.}) {
          const double a = u_target - u_curve - c;
          if (a < -1e-9) { ++shortc; continue; }
          ++tried;
          if (check(detail::par_build(std::max(a, 0.), R, theta, b, c, pr.check_step), m)) {
            PlanOut out;
            for (const auto& q : detail::par_build(std::max(a, 0.), R, theta, b, c, pr.spacing))
              out.samples.push_back(detail::to_world(to_local(q), origin));
            std::ostringstream info;
            info << "direction=" << d << " a=" << a << " b=" << b << " c=" << c << " theta=" << theta
                 << " radius=" << R << " margin=" << margin << " y_target=" << y_target;
            out.info = info.str();
            return out;
          }
          ++blocked;
        }
      }
    }
  }
  std::ostringstream m;
  m << "no forward parallel-park path to y=" << y_target << " (tried " << tried << ", too short/long " << shortc
    << ", blocked " << blocked << "); start in slot frame x=" << sx << " y=" << sy << " heading=" << h * 180 / M_PI
    << " deg, radius=" << pr.radius;
  throw std::invalid_argument(m.str());
}

}  // namespace parking
