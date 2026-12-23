import math

import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def lidar_resample(ranges, angle_min, angle_increment, beams, max_range):
    arr = np.asarray(ranges, dtype=np.float32)
    if arr.size < 2 or not np.isfinite(angle_increment) or angle_increment == 0.0:
        return None, None
    angles = angle_min + np.arange(arr.size) * angle_increment
    order = np.argsort(angles)
    angles = angles[order]
    arr = arr[order]
    arr[np.isposinf(arr)] = max_range
    valid = np.isfinite(arr) & (arr > 0.0)
    if valid.sum() < max(2, int(0.7 * arr.size)):
        return None, None
    arr[~valid] = max_range
    arr = np.clip(arr, 0.0, max_range)
    out_angles = np.linspace(angles[0], angles[-1], beams)
    return np.interp(out_angles, angles, arr).astype(np.float32), out_angles


def features(ranges, pose, goal):
    dx = goal[0] - pose[0]
    dy = goal[1] - pose[1]
    relative_angle = wrap(math.atan2(dy, dx) - pose[2])
    return np.concatenate(
        (ranges, np.array([math.hypot(dx, dy), relative_angle], dtype=np.float32))
    )


def front_indices(angles, lidar_yaw, count):
    """Indices of the `count` beams closest to the robot's forward direction.

    `angles` are the beam angles in the LiDAR frame (as returned by
    lidar_resample) and `lidar_yaw` is the yaw of the LiDAR frame relative to
    the robot base frame (pi/2 on the TurtleBot 4).
    """
    angles = np.asarray(angles, dtype=np.float64)
    base = np.arctan2(np.sin(angles + lidar_yaw), np.cos(angles + lidar_yaw))
    count = max(1, min(int(count), angles.size))
    return np.sort(np.argsort(np.abs(base))[:count])
