"""Bounded forward pull-in geometry. No ROS or global route search.

A cubic approach ends aligned with the slot, followed by a straight inset.
Every sampled swept footprint must remain in the approach corridor or target
slot, outside every other detected slot, and inside observed free costmap cells.
"""
import math


def local(point, origin):
    x, y = point[0] - origin[0], point[1] - origin[1]
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return x*c + y*s, -x*s + y*c


def world(point, origin):
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return origin[0] + point[0]*c - point[1]*s, origin[1] + point[0]*s + point[1]*c


def footprint(pose, front, rear, half_width, margin=0.):
    return [world(p, pose) for p in ((front+margin, half_width+margin),
            (-rear-margin, half_width+margin), (-rear-margin, -half_width-margin),
            (front+margin, -half_width-margin))]


def overlap(a, b):
    """Separating-axis test, including edge contact, for convex polygons."""
    for polygon in (a, b):
        for p, q in zip(polygon, polygon[1:]+polygon[:1]):
            nx, ny = -(q[1]-p[1]), q[0]-p[0]
            pa = [x*nx+y*ny for x, y in a]
            pb = [x*nx+y*ny for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def slot_polygon(slot):
    origin, width, depth = slot
    return [world(p, origin) for p in ((0., -width/2), (depth, -width/2),
                                      (depth, width/2), (0., width/2))]


def in_corridor(polygon, target, start, corridor_width):
    """Check corners AND mouth intersections for a non-convex lane/slot union."""
    origin, width, depth = target
    points = [local(p, origin) for p in polygon]
    sx, sy = local(start, origin)
    # Approach remains alongside this slot, never loops behind the start.
    low_x = sx - corridor_width/2
    low_y = min(sy, 0.) - corridor_width/2
    high_y = max(sy, 0.) + corridor_width/2
    for x, y in points:
        if x < low_x or y < low_y or y > high_y:
            return False
        if x >= 0 and (x > depth or abs(y) > width/2):
            return False
    for p, q in zip(points, points[1:]+points[:1]):
        if (p[0] < 0) != (q[0] < 0):
            t = -p[0]/(q[0]-p[0])
            if abs(p[1]+t*(q[1]-p[1])) > width/2:
                return False
    return True


def grid_free(polygon, grid, threshold=99):
    """Conservative polygon-vs-cell collision test; unknown/outside is blocked.

    grid = (resolution, width, height, (origin_x, origin_y, yaw), data).
    OccupancyGrid costs are 0..100; 99 includes inscribed obstacles.
    """
    res, width, height, origin, data = grid
    if res <= 0 or len(data) != width*height:
        return False
    points = [(x/res, y/res) for x, y in (local(p, origin) for p in polygon)]
    x0, x1 = math.floor(min(p[0] for p in points)), math.floor(max(p[0] for p in points))
    y0, y1 = math.floor(min(p[1] for p in points)), math.floor(max(p[1] for p in points))
    if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
        return False
    for y in range(y0, y1+1):
        for x in range(x0, x1+1):
            value = data[y*width+x]
            if value < 0 or value >= threshold:
                cell = [(x,y), (x+1,y), (x+1,y+1), (x,y+1)]
                if overlap(points, cell):
                    return False
    return True


def pose_valid(pose, target, start, other_slots, dimensions, margin, corridor_width, grid=None):
    polygon = footprint(pose, *dimensions, margin)
    return (in_corridor(polygon, target, start, corridor_width)
            and not any(overlap(polygon, slot_polygon(s)) for s in other_slots)
            and (grid is None or grid_free(polygon, grid)))


def generate_path(start, target, inset, dimensions, clearance=.15,
                  turning_radius=1.5, corridor_width=3., spacing=.03,
                  other_slots=(), grid=None):
    origin, width, depth = target
    values = (*start, *origin, width, depth, inset, *dimensions,
              clearance, turning_radius, corridor_width, spacing)
    if not all(math.isfinite(v) for v in values) or min(width, depth, inset, *dimensions,
            turning_radius, corridor_width, spacing) <= 0 or clearance < 0:
        raise ValueError('invalid parking geometry')
    sx, sy = local(start, origin)
    heading = math.atan2(math.sin(start[2]-origin[2]), math.cos(start[2]-origin[2]))
    if sx >= 0:
        raise ValueError('robot must start outside the selected slot')
    candidates = []
    # Allow the turn to finish just inside the mouth as real pull-in maneuvers
    # do. The full swept footprint still has to fit through the aperture.
    alignments = (-(dimensions[0]+clearance+.15), -.25, 0., min(.4,inset-.3))
    for align in alignments:
        if align <= sx or align >= inset:
            continue
        distance = math.hypot(align-sx,sy)
        for first in (.25, .5, .75, 1.):
            for last in (.25, .5, .75, 1.):
                p0 = (sx, sy)
                p1 = (sx+first*distance*math.cos(heading), sy+first*distance*math.sin(heading))
                p2 = (align-last*distance, 0.)
                p3 = (align, 0.)
                controls = (p0, p1, p2, p3)
                length_bound = sum(math.dist(a,b) for a,b in zip(controls,controls[1:]))
                count = max(20, math.ceil(3*length_bound/spacing))
                path = []
                valid = True
                for i in range(count+1):
                    t = i/count; u = 1-t
                    x = u**3*p0[0]+3*u*u*t*p1[0]+3*u*t*t*p2[0]+t**3*p3[0]
                    y = u**3*p0[1]+3*u*u*t*p1[1]+3*u*t*t*p2[1]+t**3*p3[1]
                    dx = 3*(u*u*(p1[0]-p0[0])+2*u*t*(p2[0]-p1[0])+t*t*(p3[0]-p2[0]))
                    dy = 3*(u*u*(p1[1]-p0[1])+2*u*t*(p2[1]-p1[1])+t*t*(p3[1]-p2[1]))
                    ddx = 6*(u*(p2[0]-2*p1[0]+p0[0])+t*(p3[0]-2*p2[0]+p1[0]))
                    ddy = 6*(u*(p2[1]-2*p1[1]+p0[1])+t*(p3[1]-2*p2[1]+p1[1]))
                    speed = math.hypot(dx,dy)
                    # No backward travel, loops or overshoot in the approach.
                    if speed < 1e-8 or dx < -1e-8 or sy*dy > 1e-8 or abs(dx*ddy-dy*ddx)/speed**3 > 1/turning_radius:
                        valid = False; break
                    wx, wy = world((x,y), origin)
                    path.append((wx,wy,origin[2]+math.atan2(dy,dx)))
                if not valid:
                    continue
                count = max(1, math.ceil((inset-align)/spacing))
                path.extend((*world((align+(inset-align)*i/count,0.), origin), origin[2])
                            for i in range(1,count+1))
                # Extra margin bounds between-sample sweep (translation + rotation).
                sweep_margin = clearance + spacing*(1+max(dimensions)/turning_radius)
                if all(pose_valid(p, target, start, other_slots, dimensions, sweep_margin,
                                  corridor_width, None) for p in path):
                    candidates.append(path)
    candidates.sort(key=lambda p: sum(math.dist(a[:2],b[:2]) for a,b in zip(p,p[1:])))
    sweep_margin = clearance + spacing*(1+max(dimensions)/turning_radius)
    for path in candidates:
        if grid is None or all(grid_free(footprint(p,*dimensions,sweep_margin),grid) for p in path):
            return path
    raise ValueError('no bounded forward path: turn radius, slot boundary, neighbouring slot or costmap blocks entry')
