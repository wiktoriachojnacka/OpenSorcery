import math
import numpy as np


def lerp(a, b, t):
    """Linear interpolation between a and b by factor t."""
    return a + (b - a) * t


def dist(p1, p2):
    """Euclidean distance between two points."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return math.sqrt(dx * dx + dy * dy)


def midpoint(p1, p2):
    """Midpoint between two points."""
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)


def smooth_point(prev, curr, factor=0.5):
    """Exponential smoothing for a 2D point."""
    if prev is None:
        return curr
    return (
        prev[0] + factor * (curr[0] - prev[0]),
        prev[1] + factor * (curr[1] - prev[1]),
    )


def smooth_value(prev, curr, factor=0.5):
    """Exponential smoothing for a scalar."""
    if prev is None:
        return curr
    return prev + factor * (curr - prev)


def clamp(val, lo, hi):
    """Clamp value between lo and hi."""
    return max(lo, min(hi, val))


def angle_between(p1, p2):
    """Angle in radians from p1 to p2."""
    return math.atan2(p2[1] - p1[1], p2[0] - p1[0])


def rotate_point(px, py, cx, cy, angle):
    """Rotate point (px,py) around (cx,cy) by angle radians."""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dx = px - cx
    dy = py - cy
    return (cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a)
