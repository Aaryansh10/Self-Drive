"""Pull-out geometry (no ROS): robot starts stopped INSIDE the slot facing the road.

Path = straight run out of the slot, one constant-radius 90 degree arc (left or right turn, chosen by the
judge), then a straight run in the road lane that ends short of the first obstacle (Barrel 2).
Every sampled swept footprint must be free in the local costmap AND must not touch a white line in the
line map (/lane_map/white). The shortest candidate with the largest margin wins.
"""
import math
from pull_in.parking_path import footprint, grid_free, overlap, local, world


def line_free(polygon, grid, threshold=65):
    """True if the polygon touches no line cell (value >= threshold). Unknown / outside cells count as free."""
    res, width, height, origin, data = grid
    if res <= 0 or len(data) != width*height:
        return False
    pts = [(x/res, y/res) for x, y in (local(p, origin) for p in polygon)]
    x0, x1 = max(math.floor(min(p[0] for p in pts)), 0), min(math.floor(max(p[0] for p in pts)), width-1)
    y0, y1 = max(math.floor(min(p[1] for p in pts)), 0), min(math.floor(max(p[1] for p in pts)), height-1)
    for y in range(y0, y1+1):
        for x in range(x0, x1+1):
            if data[y*width+x] >= threshold and overlap(pts, [(x, y), (x+1, y), (x+1, y+1), (x, y+1)]):
                return False
    return True


def centerline(s, radius, sign, exit_len, step):
    """Local poses (x, y, yaw), start at the origin heading +x. sign=+1 turns left, -1 right."""
    out = []
    if s > 1e-9:
        n = max(1, math.ceil(s/step))
        out += [(s*i/n, 0., 0.) for i in range(n+1)]
    else:
        out.append((0., 0., 0.))
    n = max(2, math.ceil(radius*math.pi/2/step))
    for i in range(1, n+1):
        th = math.pi/2*i/n
        out.append((s+radius*math.sin(th), sign*radius*(1-math.cos(th)), sign*th))
    if exit_len > 1e-9:
        n = max(1, math.ceil(exit_len/step))
        out += [(s+radius, sign*(radius+exit_len*i/n), sign*math.pi/2) for i in range(1, n+1)]
    return out


def to_world(poses, start):
    return [(*world((x, y), start), start[2]+yaw) for x, y, yaw in poses]


def plan_pull_out(start, dims, clearance, radius, signs, costmap, lane, max_straight=8.0, exit_max=4.0,
                  exit_margin=.25, lane_threshold=65, check_step=.1, spacing=.03, straight_step=.15):
    front, rear, half = dims
    stats = {'tried': 0}

    def clear(pose, margin):
        poly = footprint(pose, front, rear, half, margin)
        return ((costmap is None or grid_free(poly, costmap)) and
                (lane is None or line_free(poly, lane, lane_threshold)))

    for margin in (clearance+exit_margin, clearance):
        m = margin+.05                       # +5 cm covers the gap between 10 cm samples
        for factor in (1., 1.25, 1.6):
            R = radius*factor
            for sign in signs:
                s = 0.
                while s <= max_straight+1e-9:
                    stats['tried'] += 1
                    if all(clear(p, m) for p in to_world(centerline(s, R, sign, 0., check_step), start)):
                        e = 0.
                        while e+check_step <= exit_max+1e-9:
                            nxt = (s+R, sign*(R+e+check_step), sign*math.pi/2)
                            if not clear(to_world([nxt], start)[0], m):
                                break
                            e += check_step
                        samples = to_world(centerline(s, R, sign, e, spacing), start)
                        return samples, dict(straight=s, radius=R, sign=sign, exit=e, margin=margin,
                                             blocked_exit=e+check_step <= exit_max+1e-9)
                    s += straight_step
    raise ValueError(f'no pull-out path: tried {stats["tried"]} candidates (walls/lines/obstacles block every exit '
                     f'at radius {radius:.2f}-{radius*1.6:.2f}); is the robot inside the slot, facing the road, '
                     f'and the costmap / line map fresh?')
