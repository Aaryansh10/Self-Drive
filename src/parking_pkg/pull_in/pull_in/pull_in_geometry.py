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
    # Outward-facing: front is nearest the mouth, rear nearest the back.
    minimum = front + longitudinal_extra + margin
    maximum = depth - rear - longitudinal_extra - margin
    if minimum > maximum:
        raise ValueError("slot too shallow for footprint and clearance")
    return minimum
