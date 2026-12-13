import math
import os

import numpy as np

from pathlib import Path

def _find_current_workspace(start_path: Path | None = None) -> Path:
    """Detect the current colcon workspace root without hardcoding a workspace name."""
    candidates: list[Path] = []

    if start_path is not None:
        p = Path(start_path).resolve()
        candidates.append(p.parent if p.is_file() else p)

    cwd = Path.cwd().resolve()
    candidates.append(cwd)

    ament_prefix = os.environ.get("AMENT_PREFIX_PATH", "")
    for prefix in ament_prefix.split(":"):
        if prefix:
            candidates.append(Path(prefix).resolve())

    for base in candidates:
        for parent in [base, *base.parents]:
            # Standard colcon workspace markers
            if (parent / "src").is_dir() and (
                (parent / "install").is_dir() or (parent / "build").is_dir()
            ):
                return parent
            # If base itself is inside .../src/<pkg>/..., its ancestor before 'src' is the workspace
            if parent.name == "src" and parent.parent.is_dir():
                return parent.parent

    return cwd

def get_package_folder(
    package: str,
    folder: str = "record_data",
    start_path: Path | None = None,
    create: bool = True,
) -> Path:
    """Return `<current_workspace>/src/<package>/<folder>` outside `install/`."""
    ws_dir = _find_current_workspace(start_path=start_path)
    target = ws_dir / "src" / package / folder
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target

def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)

def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))

# 找離機器人最近的 path point。
# 從最近點開始，沿著 path 累加距離。
# 在累積距離達到 0.3m、0.6m、1.0m 時取點。
# 如果兩點間距跨過目標距離，做線性插值。
# Path 太短時，重複最後一點。
# 每個點的 heading 使用相鄰 path point 的切線：
# heading = atan2(next_y - current_y, next_x - current_x)
def compute_path_lookahead(
    path,
    robot_pose: tuple[float, float, float],
    distances: tuple[float, ...] = (0.3, 0.6, 1.0),
    lookahead_max_dist: float = 1.0,
) -> np.ndarray:
    """Return [x, y, heading] for each path distance in the robot frame."""
    if not distances or any(distance < 0.0 for distance in distances):
        raise ValueError("lookahead distances must be non-negative")
    if lookahead_max_dist <= 0.0:
        raise ValueError("lookahead_max_dist must be positive")

    poses = getattr(path, "poses", [])
    if len(poses) < 2:
        return np.zeros(len(distances) * 3, dtype=np.float32)

    points = np.asarray([
        [pose.pose.position.x, pose.pose.position.y]
        for pose in poses
    ], dtype=np.float64)
    if not np.isfinite(points).all():
        return np.zeros(len(distances) * 3, dtype=np.float32)

    rx, ry, robot_yaw = robot_pose
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(robot_yaw)):
        return np.zeros(len(distances) * 3, dtype=np.float32)

    robot_xy = np.array([rx, ry], dtype=np.float64)
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
        
    closest_segment = 0
    closest_projection = points[0]
    closest_distance_sq = float("inf")

    for segment_idx in range(len(points) - 1):
        start = points[segment_idx]
        end = points[segment_idx + 1]
        segment = end - start
        segment_sq = float(np.dot(segment, segment))
        if segment_sq <= 1e-12:
            continue

        ratio = float(np.dot(robot_xy - start, segment) / segment_sq)
        ratio = float(np.clip(ratio, 0.0, 1.0))
        projection = start + ratio * segment
        distance_sq = float(np.sum((robot_xy - projection) ** 2))

        if distance_sq < closest_distance_sq:
            closest_segment = segment_idx
            closest_projection = projection
            closest_distance_sq = distance_sq

    prefix_points = np.vstack(
        [closest_projection, points[closest_segment + 1:]]
    )

    features = []
    for target_distance in distances:
        traveled = 0.0
        point = prefix_points[-1]
        heading = 0.0

        for segment_idx in range(len(prefix_points) - 1):
            start = prefix_points[segment_idx]
            end = prefix_points[segment_idx + 1]
            segment = end - start
            segment_length = float(np.linalg.norm(segment))
            if segment_length <= 1e-12:
                continue

            if traveled + segment_length >= target_distance:
                ratio = (target_distance - traveled) / segment_length
                point = start + ratio * segment
                heading = math.atan2(segment[1], segment[0])
                break

            traveled += segment_length
        else:
            point = prefix_points[-1]
            if len(prefix_points) >= 2:
                segment = prefix_points[-1] - prefix_points[-2]
                heading = math.atan2(segment[1], segment[0])

        dx = point[0] - rx
        dy = point[1] - ry
        x_robot = dx * cos_yaw + dy * sin_yaw
        y_robot = -dx * sin_yaw + dy * cos_yaw
        heading_robot = _wrap_pi(heading - robot_yaw)

        features.extend([
            float(np.clip(x_robot / lookahead_max_dist, -1.0, 1.0)),
            float(np.clip(y_robot / lookahead_max_dist, -1.0, 1.0)),
            float(np.clip(heading_robot / math.pi, -1.0, 1.0)),
        ])

    return np.asarray(features, dtype=np.float32)

def compute_goal_xy_raw_norm(
    robot_pose: tuple[float, float, float], 
    goal_xy: tuple[float, float, float],
    goal_max_dist: float = 5.0
) -> tuple[float, float]:
    rx, ry, robot_yaw = robot_pose
    gx, gy, goal_yaw = goal_xy
    
    dx = gx - rx
    dy = gy - ry
    dist_m = math.hypot(dx, dy)

    # cos_y = math.cos(robot_yaw)
    # sin_y = math.sin(robot_yaw)
    # x_robot = dx * cos_y + dy * sin_y
    # y_robot = -dx * sin_y + dy * cos_y

    # goal_x_norm = float(np.clip(x_robot / self.goal_max_dist, -1.0, 1.0))
    # goal_y_norm = float(np.clip(y_robot / self.goal_max_dist, -1.0, 1.0))
    
    # goal_dist_norm = float(np.clip(dist_m / getattr(self, "goal_max_dist", 5.0), 0.0, 1.0))
    goal_dist_norm = float(np.clip(dist_m / goal_max_dist, 0.0, 1.0))
    
    # goal_yaw = math.atan2(dy, dx)
    heading_diff = _wrap_pi(goal_yaw - robot_yaw)
    goal_heading_norm = float(np.clip(heading_diff / math.pi, -1.0, 1.0))
    
    return goal_dist_norm, goal_heading_norm