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
    """
    Converts a ROS orientation quaternion (x, y, z, w) into a 2D yaw angle (in radians) 
    for the goal pose, robot pose (amcl_pose), or fallback path end pose.
    """
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)

def _wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))

def compute_path_lookahead(
    path,
    robot_pose: tuple[float, float, float],
    distances: tuple[float, ...] = (0.3, 0.6, 1.0),
    lookahead_max_dist: float = 1.0,
) -> np.ndarray:
    """
    Return [x, y, heading] for each path distance in the robot frame.
    
    Samples/interpolates lookahead points at 0.3m, 0.6m, and 1.0m along self.latest_plan 
    in the robot's local frame, returning 9 values ([x, y, heading] for each of the 3 distances) 
    heading = atan2(next_y - current_y, next_x - current_x)
    """
    
    # Reject an empty distance list or negative distances.
    if not distances or any(distance < 0.0 for distance in distances):
        raise ValueError("lookahead distances must be non-negative")
    
    # The normalization distance must be positive.
    if lookahead_max_dist <= 0.0:
        raise ValueError("lookahead_max_dist must be positive")

    # Get the path pose list from the Nav2 Path message.
    poses = getattr(path, "poses", [])
    # A path needs at least two poses to define a direction.
    if len(poses) < 2:
        # Return zeros when no usable path exists.
        return np.zeros(len(distances) * 3, dtype=np.float32)

    # Extract all path x/y positions into a NumPy array.
    points = np.asarray([
        [pose.pose.position.x, pose.pose.position.y]
        for pose in poses
    ], dtype=np.float64)
    
    # Reject paths containing NaN or infinite coordinates.
    if not np.isfinite(points).all():
        # Return zeros for invalid path data.
        return np.zeros(len(distances) * 3, dtype=np.float32)

    # Unpack robot position and yaw.
    rx, ry, robot_yaw = robot_pose
    # Reject invalid robot pose values.
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(robot_yaw)):
        # Return zeros when the robot pose is invalid.
        return np.zeros(len(distances) * 3, dtype=np.float32)

    # Store robot position as a two-dimensional point.
    robot_xy = np.array([rx, ry], dtype=np.float64)
    # Precompute robot-frame rotation values.
    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)
        
    # Initialize the closest path segment information.
    closest_segment = 0
    closest_projection = points[0]
    closest_distance_sq = float("inf")

    # Search every path segment for the closest point to the robot.
    for segment_idx in range(len(points) - 1):
        
        # Get the segment start and end points.
        start = points[segment_idx]
        end = points[segment_idx + 1]
        
        # Calculate the segment vector.
        segment = end - start
        
        # Calculate the squared segment length.
        segment_sq = float(np.dot(segment, segment))
        # Skip zero-length path segments.
        if segment_sq <= 1e-12:
            continue

        # Project the robot onto the segment.
        ratio = float(np.dot(robot_xy - start, segment) / segment_sq)
        #  Keep the projection between the segment endpoints.
        ratio = float(np.clip(ratio, 0.0, 1.0))
        # Calculate the projected point.
        projection = start + ratio * segment
        # Calculate squared distance from robot to projection.
        distance_sq = float(np.sum((robot_xy - projection) ** 2))

        # Keep this segment if it is the closest so far.
        if distance_sq < closest_distance_sq:
            closest_segment = segment_idx
            closest_projection = projection
            closest_distance_sq = distance_sq

    # Start the remaining path at the closest projection.
    prefix_points = np.vstack(
        [closest_projection, points[closest_segment + 1:]]
    )

    # Store the computed lookahead features.
    features = []
    
    # Process each requested lookahead distance.
    for target_distance in distances:
        # Reset traveled distance for each lookahead point.
        traveled = 0.0
        # Default to the final path point.
        point = prefix_points[-1]
        # Default heading to zero.
        heading = 0.0

        # Walk through remaining path segments.
        for segment_idx in range(len(prefix_points) - 1):
            # Get the current segment endpoints.
            start = prefix_points[segment_idx]
            end = prefix_points[segment_idx + 1]
            
            # Calculate the segment vector.
            segment = end - start
            
            # Calculate current segment length.
            segment_length = float(np.linalg.norm(segment))
            
            # Skip zero-length segments.
            if segment_length <= 1e-12:
                continue

            # Check whether target distance lies on this segment.
            if traveled + segment_length >= target_distance:
                # Calculate interpolation ratio inside the segment.
                ratio = (target_distance - traveled) / segment_length
                # Interpolate the lookahead point.
                point = start + ratio * segment
                # Use the segment direction as path heading.
                heading = math.atan2(segment[1], segment[0])
                break

            # Add this segment length to traveled distance.
            traveled += segment_length
        else:
            # If the path ends before target distance, use the final point.
            point = prefix_points[-1]
            
            # Use the final segment direction when possible.
            if len(prefix_points) >= 2:
                segment = prefix_points[-1] - prefix_points[-2]
                heading = math.atan2(segment[1], segment[0])

        # Calculate map-frame vector from robot to lookahead point.
        dx = point[0] - rx
        dy = point[1] - ry
        
        # Rotate the vector into the robot frame.
        x_robot = dx * cos_yaw + dy * sin_yaw
        y_robot = -dx * sin_yaw + dy * cos_yaw
        
        # Convert path heading into robot-relative heading.
        heading_robot = _wrap_pi(heading - robot_yaw)

        # Normalize x and clip to [-1, 1].
        features.extend([
            float(np.clip(x_robot / lookahead_max_dist, -1.0, 1.0)),
            float(np.clip(y_robot / lookahead_max_dist, -1.0, 1.0)),
            float(np.clip(heading_robot / math.pi, -1.0, 1.0)),
        ])

    # Convert the feature list to a float32 array.
    return np.asarray(features, dtype=np.float32)

def compute_goal_xy_raw_norm(
    robot_pose: tuple[float, float, float],
    goal_xy: tuple[float, float, float],
    goal_max_dist: float = 5.0
) -> tuple[float, float]:
    """
    Computes the normalized distance and relative bearing from the robot
    to the goal position.

    Returns:
        goal_dist_norm: Goal distance normalized to [0, 1].
        goal_bearing_norm: Relative goal bearing normalized to [-1, 1].
    """
    
    rx, ry, robot_yaw = robot_pose
    gx, gy, goal_yaw = goal_xy

    # Calculate the position difference between the robot and the goal.
    dx = gx - rx
    dy = gy - ry

    # Calculate the Euclidean distance to the goal.
    dist_m = math.hypot(dx, dy)
    
    # Normalize the distance using the configured maximum distance.
    goal_dist_norm = float(np.clip(dist_m / goal_max_dist, 0.0, 1.0))

    # Direction from robot to goal position, relative to robot heading.
    goal_bearing = math.atan2(dy, dx) - robot_yaw
    
    # Wrap the bearing into the range [-pi, pi].
    goal_bearing = _wrap_pi(goal_bearing)

    # Normalize the relative bearing into the range [-1, 1].
    goal_heading_norm = float(goal_bearing / math.pi)

    return goal_dist_norm, goal_heading_norm

def compute_goal_xy_raw_norm_test():
    robot_pose = (0.0, 0.0, 0.0)  # Robot at origin, facing right (0 rad)

    test_goals = {
        "Front": (1.0, 0.0, 0.0),
        "Left":  (0.0, 1.0, 0.0),
        "Right": (0.0, -1.0, 0.0),
        "Behind": (-1.0, 0.0, 0.0),
    }

    for name, goal in test_goals.items():
        dist, heading = compute_goal_xy_raw_norm(
            robot_pose, goal
        )
        print(f"{name:7s}: dist={dist:.2f}, heading={heading:+.3f}")