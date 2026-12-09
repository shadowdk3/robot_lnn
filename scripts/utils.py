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