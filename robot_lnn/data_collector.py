"""
1. Build and source the workspace from ~/oilfield_robot_ws
2. Run a Recording Episode
    - Start Gazebo simulation with map and robot (/scan and /odom publishing)
    - Start keyboard teleoperation node (publishing to /cmd_vel)
    - run the collector node:
        - ros2 run oilfield_robot_lnn data_collector
    - Drive one clean 15–30 second obstacle-avoidance run (such as passing through a doorway or steering around an obstacle) using the keyboard
    - Press Ctrl+C in the collector terminal to stop recording and automatically save ep_001.npz
"""

# import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
from pathlib import Path
import re

class ObstacleDataCollector(Node):
    # num_sectors: devide lidar into number of sectors
    # max_range: lidar max detect range
    # save_path: saved file name
    def __init__(self, num_sectors: int = 18, max_range: float = 5.0, save_path: str = "ep_001.npz"):
        super().__init__("obstacle_data_collector")
        
        self.num_sectors = num_sectors
        self.max_range = max_range
        self.save_path = save_path
        
        # Initialize cached sensor and motion states
        self.latest_sectors = np.ones(num_sectors, dtype=np.float32)
        self.curr_v = 0.0       # save '/odom' current velocity (m/s), robot current speed
        self.curr_w = 0.0       # save '/odom' current w (rad/s)
        self.cmd_v = 0.0        # save '/cmd_vel' velocity (m/s), robot target speed
        self.cmd_w = 0.0        # save '/cmd_vel' w (rad/s)
        self.last_t = None      # record last timestamp

        self.samples_X = []     # sequence features (X)
        self.samples_y = []     # teleop control targets (y)

        # subscribe target topic
        self.create_subscription(LaserScan, "/scan", self.scan_cb, 10)
        self.create_subscription(Odometry, "/odom", self.odom_cb, 10)
        self.create_subscription(TwistStamped, "/cmd_vel", self.cmd_cb, 10)
        
        # sample at 20 Hz (every 0.05 seconds)
        self.create_timer(0.05, self.step_cb)
        
    def scan_cb(self, msg: LaserScan):
        # convert lidar data to float32 
        ranges = np.array(msg.ranges, dtype=np.float32) 
        # replace NaN, inf, or out-of-min-range readings with max_range
        invalid = ~np.isfinite(ranges) | (ranges <= msg.range_min)
        # convert all invalid data to MAX range of the lidar
        ranges[invalid] = self.max_range
        # clamp and normalize distances to [0.0, 1.0]
        ranges = np.clip(ranges, 0.0, self.max_range) / self.max_range

        # Split scan into num_sectors angular bins and take the minimum distance per sector
        chunks = np.array_split(ranges, self.num_sectors)
        self.latest_sectors = np.array([c.min() for c in chunks], dtype=np.float32)

    def odom_cb(self, msg: Odometry):
        self.curr_v = float(msg.twist.twist.linear.x)
        self.curr_w = float(msg.twist.twist.angular.z)

    def cmd_cb(self, msg: TwistStamped):
        self.cmd_v = float(msg.twist.linear.x)
        self.cmd_w = float(msg.twist.angular.z)
        
    def step_cb(self):
        # get current time
        now = time.monotonic()      
        # calculate the time different between current time and last time
        dt = 0.05 if self.last_t is None else max(1e-3, min(0.5, now - self.last_t)) 
        # update time
        self.last_t = now

        # Feature vector: [dt, curr_v, curr_w] + normalized sector distances (3 + 18 = 21 dims)
        # [dt, curr_v, curr_w, sector_0..sector_17]
        feat = np.concatenate(
            [np.array([dt, self.curr_v, self.curr_w], dtype=np.float32), self.latest_sectors],
            axis=0,
        )
        # Target label: teleoperated linear.x and angular.z
        # [cmd_v, cmd_w]
        target = np.array([self.cmd_v, self.cmd_w], dtype=np.float32)

        self.samples_X.append(feat)
        self.samples_y.append(target)

    def save(self):
        if len(self.samples_X) == 0:
            return
        X = np.stack(self.samples_X, axis=0)
        y = np.stack(self.samples_y, axis=0)
        np.savez(self.save_path, X=X, y=y)
        self.get_logger().info(f"Saved {len(X)} steps to {self.save_path}")
         
def find_ros_package_dir(start_path: Path | None = None) -> Path:
    """Finds the ROS 2 package root containing package.xml starting from this file."""
    current = (start_path or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent

    for candidate in [current, *current.parents]:
        if (candidate / "package.xml").is_file():
            return candidate
        # Stop if we hit the workspace root (src/ or install/)
        if candidate.name in {"src", "install", "build"}:
            break

    # Fallback if package.xml isn't found in parent directories
    return current

def ensure_package_record_dir(folder_name: str = "record_data") -> Path:
    pkg_dir = find_ros_package_dir()
    record_dir = pkg_dir / folder_name
    record_dir.mkdir(parents=True, exist_ok=True)
    return record_dir

def get_next_episode_index(record_dir: Path, prefix: str = "ep_") -> int:
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.npz$")
    max_idx = 0

    for file_path in record_dir.glob(f"{prefix}*.npz"):
        match = pattern.match(file_path.name)
        if match:
            max_idx = max(max_idx, int(match.group(1)))

    return max_idx + 1

def build_next_episode_path(record_dir: Path, prefix: str = "ep_", width: int = 3) -> tuple[int, Path]:
    next_idx = get_next_episode_index(record_dir=record_dir, prefix=prefix)
    next_path = record_dir / f"{prefix}{next_idx:0{width}d}.npz"
    return next_idx, next_path

def inspect_ep001_format(record_dir: Path, logger=None) -> dict | None:
    ep001_path = record_dir / "ep_001.npz"
    if not ep001_path.exists():
        return None

    with np.load(ep001_path) as data:
        summary = {
            key: {"shape": data[key].shape, "dtype": str(data[key].dtype)}
            for key in data.files
        }

    if logger is not None:
        logger.info(f"Checked {ep001_path}: {summary}")
    return summary

def main(args=None):
    rclpy.init(args=args)
    
    record_dir = ensure_package_record_dir("record_data")
    next_idx, next_save_path = build_next_episode_path(record_dir)
    
    node = ObstacleDataCollector(save_path=str(next_save_path))
    
    inspect_ep001_format(record_dir, logger=node.get_logger())
    node.get_logger().info(f"Next episode index: {next_idx} -> saving to {next_save_path}")
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.shutdown()