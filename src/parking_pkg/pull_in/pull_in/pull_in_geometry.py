"""Geometry independent of ROS; dimensions are relative to the navigation base."""
import math


def inside_distance(width, depth, front, rear, half_width, clearance, xy_tolerance, yaw_tolerance):
    values = (width, depth, front, rear, half_width, clearance, xy_tolerance, yaw_tolerance)
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("invalid dimensions or tolerances")
    if min(width, depth, front, rear, half_width) <= 0 or yaw_tolerance > math.pi / 2:
        raise ValueError("invalid footprint or slot")
    # Conservative rotated bounding box throughout the accepted yaw tolerance.
    side = half_width + max(front, rear) * math.sin(yaw_tolerance)
    longitudinal_extra = half_width * math.sin(yaw_tolerance)
    margin = clearance + xy_tolerance
    if width < 2 * (side + margin):
        raise ValueError("slot too narrow for footprint and clearance")
    minimum = rear + longitudinal_extra + margin
    maximum = depth - front - longitudinal_extra - margin
    if minimum > maximum:
        raise ValueError("slot too shallow for footprint and clearance")
    # Stop deep inside while retaining back clearance at the accepted pose error.
    return maximum


def planar_yaw(quaternion, max_tilt=0.002):
    """Project a valid near-level orientation onto yaw, retaining roll/pitch terms.

    Robot suspension can introduce small roll/pitch; map and slot orientations
    remain subject to the stricter default. Reject corrupt or strongly tilted TF.
    """
    x, y, z, w = quaternion
    if not all(math.isfinite(v) for v in (*quaternion, max_tilt)) or not 0 <= max_tilt < math.pi/2:
        raise ValueError('non-finite quaternion or invalid tilt limit')
    norm2 = x*x+y*y+z*z+w*w
    if abs(norm2-1.) > .01:
        raise ValueError('orientation quaternion is not normalized')
    norm = math.sqrt(norm2)
    x, y, z, w = (v/norm for v in quaternion)
    roll = math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch = math.asin(max(-1.,min(1.,2*(w*y-z*x))))
    if max(abs(roll),abs(pitch)) > max_tilt:
        raise ValueError(f'roll/pitch exceed limit: roll={roll:.4f}, pitch={pitch:.4f}, limit={max_tilt:.4f} rad')
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
