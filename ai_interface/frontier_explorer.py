"""Frontier-based autonomous exploration node.

Reads the live SLAM map, finds frontier cells (free cells adjacent to unknown),
clusters them, picks the nearest frontier, and drives the robot toward it.
Pauses exploration when a thermal hotspot is detected (so YOLO can identify it).
"""

import json
import math
import time
import threading
import numpy as np
import roslibpy

ROSBRIDGE_HOST = "172.20.10.2"
ROSBRIDGE_PORT = 9090

# Exploration parameters
SPEED = 0.12  # m/s linear speed
TURN_SPEED = 0.4  # rad/s angular speed
MIN_FRONTIER_SIZE = 2  # minimum cells to count as a frontier
GOAL_REACHED_DIST = 0.15  # meters — close enough to goal
EXPLORE_INTERVAL = 2.0  # seconds between exploration cycles
OBSTACLE_MARGIN = 2  # cells to stay away from walls
HOTSPOT_PAUSE_SEC = 15  # seconds to pause when hotspot detected
OBSTACLE_DIST = 0.35  # meters — stop if obstacle closer than this
MAX_DRIVE_TIME = 8.0  # seconds per drive segment
STUCK_TIMEOUT = 30.0  # seconds — if no progress, escape


class FrontierExplorer:
    def __init__(self):
        self.client = None
        self.map_data = None
        self.map_info = None
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.exploring = False
        self.paused_for_hotspot = False
        self.paused_by_user = False
        self.hotspot_pause_until = 0
        self.current_goal = None
        self.vel_topic = None
        self.narrate_topic = None
        self.lock = threading.Lock()
        self.min_front_dist = float('inf')  # closest obstacle ahead
        self.failed_goals = {}  # (gx, gy) -> timestamp — blacklisted goals
        self.last_progress_time = time.time()
        self.last_progress_pos = (0, 0)

    def start(self):
        self.client = roslibpy.Ros(host=ROSBRIDGE_HOST, port=ROSBRIDGE_PORT)
        self.client.run()
        print("[EXPLORE] Connected to rosbridge")

        self.vel_topic = roslibpy.Topic(
            self.client, "/robot/controller/cmd_vel", "geometry_msgs/Twist")
        self.narrate_topic = roslibpy.Topic(
            self.client, "/explorer/narration", "std_msgs/String")

        # Subscribe to map
        roslibpy.Topic(self.client, "/map", "nav_msgs/OccupancyGrid",
                       throttle_rate=2000).subscribe(self._on_map)

        # Subscribe to odometry for robot position
        roslibpy.Topic(self.client, "/robot/odom", "nav_msgs/Odometry").subscribe(
            self._on_odom)

        # Subscribe to lidar for obstacle avoidance
        roslibpy.Topic(self.client, "/scan_raw", "sensor_msgs/LaserScan",
                       throttle_rate=200).subscribe(self._on_scan)

        # Subscribe to hotspots — pause exploration when detected
        roslibpy.Topic(self.client, "/thermal/hotspots", "std_msgs/String",
                       throttle_rate=1000).subscribe(self._on_hotspots)

        # Subscribe to external commands (start/stop/pause)
        roslibpy.Topic(self.client, "/explorer/command", "std_msgs/String").subscribe(
            self._on_command)

        self.exploring = True
        print("[EXPLORE] Starting autonomous exploration")
        self._narrate("Starting autonomous exploration.")

        # Main exploration loop in a thread
        threading.Thread(target=self._explore_loop, daemon=True).start()

        try:
            while self.client.is_connected:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[EXPLORE] Stopping...")
            self._stop()
        finally:
            self._stop()
            self.client.terminate()

    def _on_scan(self, msg):
        """Process lidar scan — find minimum distance in front of robot."""
        ranges = msg.get("ranges", [])
        if not ranges:
            return
        n = len(ranges)
        # Front cone: ~30 degrees on each side of center
        front_start = max(0, n // 2 - n // 12)
        front_end = min(n, n // 2 + n // 12)
        front_ranges = [r for r in ranges[front_start:front_end]
                        if isinstance(r, (int, float)) and 0.05 < r < 10.0]
        self.min_front_dist = min(front_ranges) if front_ranges else float('inf')

    def _on_map(self, msg):
        with self.lock:
            self.map_info = msg.get("info", {})
            self.map_data = msg.get("data", [])

    def _on_odom(self, msg):
        pos = msg.get("pose", {}).get("pose", {}).get("position", {})
        ori = msg.get("pose", {}).get("pose", {}).get("orientation", {})
        self.robot_x = pos.get("x", 0)
        self.robot_y = pos.get("y", 0)
        # Quaternion to yaw
        qz = ori.get("z", 0)
        qw = ori.get("w", 1)
        self.robot_yaw = math.atan2(2 * qw * qz, 1 - 2 * qz * qz)

    def _on_hotspots(self, msg):
        try:
            data = json.loads(msg.get("data", "{}"))
            if data.get("count", 0) > 0 and not self.paused_for_hotspot:
                self.paused_for_hotspot = True
                self.hotspot_pause_until = time.time() + HOTSPOT_PAUSE_SEC
                self._stop()
                self._narrate("Hotspot detected. Pausing to investigate.")
                print("[EXPLORE] Paused — hotspot detected")
        except Exception:
            pass

    def _on_command(self, msg):
        """Handle external commands: start, stop, pause_for_movement, resume_after_movement."""
        try:
            data = json.loads(msg.get("data", "{}")) if isinstance(msg, dict) else json.loads(str(msg))
        except Exception:
            return
        command = data.get("command", "")

        if command == "start":
            if self.paused_by_user:
                self.paused_by_user = False
                self._narrate("Exploration resumed.")
                print("[EXPLORE] Resumed by user")
            elif not self.exploring:
                self.exploring = True
                self.paused_by_user = False
                threading.Thread(target=self._explore_loop, daemon=True).start()
                self._narrate("Exploration started.")
                print("[EXPLORE] Started by user")

        elif command in ("stop", "pause"):
            self.paused_by_user = True
            self._stop()
            self._narrate("Exploration paused.")
            print("[EXPLORE] Paused by user")

        elif command == "pause_for_movement":
            self.paused_by_user = True
            self._stop()
            print("[EXPLORE] Paused for user movement")

        elif command == "resume_after_movement":
            self.paused_by_user = False
            print("[EXPLORE] Resumed after user movement")

    def _explore_loop(self):
        """Main exploration loop — find frontiers and drive toward them."""
        # Wait for SLAM to initialize
        self._narrate("Waiting for SLAM to initialize...")
        time.sleep(10)

        # Initial scan: spin 360° then drive forward briefly
        # SLAM needs both rotation AND translation to build a map
        self._narrate("Scanning surroundings.")
        self._spin(360)
        time.sleep(1)

        # Short forward movement to give SLAM translation data
        self._drive_straight(0.3)  # 30cm forward
        time.sleep(3)

        # Wait for map to appear (up to 15s)
        for _ in range(15):
            with self.lock:
                if self.map_data is not None:
                    break
            time.sleep(1)

        with self.lock:
            has_map = self.map_data is not None
        if has_map:
            self._narrate("Map built. Beginning exploration.")
        else:
            self._narrate("Trying again to build map...")
            self._spin(360)
            self._drive_straight(0.3)
            time.sleep(5)

        while self.exploring and self.client.is_connected:
            # Check user pause
            if self.paused_by_user:
                time.sleep(0.5)
                continue

            # Check hotspot pause
            if self.paused_for_hotspot:
                if time.time() > self.hotspot_pause_until:
                    self.paused_for_hotspot = False
                    self._narrate("Resuming exploration.")
                    print("[EXPLORE] Resuming after hotspot pause")
                else:
                    time.sleep(1)
                    continue

            # Get current map
            with self.lock:
                map_data = self.map_data
                map_info = self.map_info

            if map_data is None or map_info is None:
                time.sleep(1)
                continue

            # Find frontiers
            frontiers = self._find_frontiers(map_data, map_info)

            if not frontiers:
                self._narrate("No more frontiers. Exploration complete.")
                print("[EXPLORE] No frontiers found — exploration complete")
                self.exploring = False
                break

            # Pick nearest frontier
            goal = self._pick_best_frontier(frontiers)
            self.current_goal = goal

            dist = math.hypot(goal[0] - self.robot_x, goal[1] - self.robot_y)
            print(f"[EXPLORE] Goal: ({goal[0]:.2f}, {goal[1]:.2f}), dist={dist:.1f}m")

            # Drive toward goal
            self._drive_to_goal(goal)

            time.sleep(EXPLORE_INTERVAL)

    def _find_frontiers(self, data, info):
        """Find frontier cells — free cells adjacent to unknown cells."""
        w = info.get("width", 0)
        h = info.get("height", 0)
        res = info.get("resolution", 0.05)
        origin = info.get("origin", {}).get("position", {})
        ox = origin.get("x", 0)
        oy = origin.get("y", 0)

        if w == 0 or h == 0:
            return []

        grid = np.array(data, dtype=np.int8).reshape(h, w)

        # Find frontier cells: free (0) with at least one unknown (-1) neighbor
        frontier_mask = np.zeros((h, w), dtype=bool)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted = np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
            frontier_mask |= (grid == 0) & (shifted == -1)

        # Remove cells too close to obstacles (but keep frontiers if inflation removes all)
        if OBSTACLE_MARGIN > 0 and frontier_mask.any():
            from scipy.ndimage import binary_dilation
            obstacle_mask = grid > 50
            inflated = binary_dilation(obstacle_mask, iterations=OBSTACLE_MARGIN)
            safe_frontiers = frontier_mask & ~inflated
            if safe_frontiers.any():
                frontier_mask = safe_frontiers

        # Cluster frontiers using connected components
        if not frontier_mask.any():
            return []

        from scipy.ndimage import label
        labeled, num_features = label(frontier_mask)

        frontiers = []
        for i in range(1, num_features + 1):
            cells = np.argwhere(labeled == i)
            if len(cells) < MIN_FRONTIER_SIZE:
                continue
            # Centroid in world coordinates
            cy, cx = cells.mean(axis=0)
            world_x = ox + cx * res
            world_y = oy + cy * res
            frontiers.append((world_x, world_y, len(cells)))

        return frontiers

    def _pick_best_frontier(self, frontiers):
        """Pick the best frontier — prefer large open areas, avoid blacklisted."""
        now = time.time()
        best = None
        best_score = float('inf')

        for fx, fy, size in frontiers:
            # Skip blacklisted goals (failed recently)
            key = (round(fx, 1), round(fy, 1))
            if key in self.failed_goals and now - self.failed_goals[key] < 60:
                continue

            dist = math.hypot(fx - self.robot_x, fy - self.robot_y)
            if dist < 0.2:
                continue  # Too close, probably already there

            # Score: lower is better. Prefer bigger frontiers more heavily
            score = dist / max(size, 1)  # distance per frontier cell — small = good
            if score < best_score:
                best_score = score
                best = (fx, fy)

        return best

    def _drive_to_goal(self, goal):
        """Drive toward goal with obstacle avoidance."""
        gx, gy = goal

        # Calculate angle to goal
        dx = gx - self.robot_x
        dy = gy - self.robot_y
        target_angle = math.atan2(dy, dx)
        angle_diff = target_angle - self.robot_yaw

        # Normalize to [-pi, pi]
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi

        # Turn toward goal
        if abs(angle_diff) > 0.15:  # ~8 degrees
            turn_time = abs(angle_diff) / TURN_SPEED
            turn_time = min(turn_time, 5.0)
            direction = 1.0 if angle_diff > 0 else -1.0

            ticks = int(turn_time * 10)
            for _ in range(ticks):
                if self.paused_for_hotspot or self.paused_by_user or not self.exploring:
                    self._stop()
                    return
                self.vel_topic.publish(roslibpy.Message({
                    "linear": {"x": 0, "y": 0, "z": 0},
                    "angular": {"x": 0, "y": 0, "z": TURN_SPEED * direction},
                }))
                time.sleep(0.1)

        # Drive forward with obstacle avoidance
        dist = math.hypot(dx, dy)
        drive_time = min(dist / SPEED, MAX_DRIVE_TIME)
        ticks = int(drive_time * 10)
        hit_obstacle = False

        for _ in range(ticks):
            if self.paused_for_hotspot or self.paused_by_user or not self.exploring:
                self._stop()
                return

            # Obstacle check
            if self.min_front_dist < OBSTACLE_DIST:
                hit_obstacle = True
                self._stop()
                print(f"[EXPLORE] Obstacle at {self.min_front_dist:.2f}m — stopping")
                break

            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": SPEED, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": 0},
            }))
            time.sleep(0.1)

        self._stop()

        # Blacklist goal if we hit an obstacle trying to reach it
        if hit_obstacle:
            key = (round(gx, 1), round(gy, 1))
            self.failed_goals[key] = time.time()
            print(f"[EXPLORE] Blacklisted goal ({gx:.1f}, {gy:.1f}) for 60s")
            # Turn away from obstacle
            self._spin(90 if angle_diff > 0 else -90)

        # Check if we're stuck (no progress for STUCK_TIMEOUT)
        moved = math.hypot(self.robot_x - self.last_progress_pos[0],
                           self.robot_y - self.last_progress_pos[1])
        if moved > 0.3:
            self.last_progress_time = time.time()
            self.last_progress_pos = (self.robot_x, self.robot_y)
        elif time.time() - self.last_progress_time > STUCK_TIMEOUT:
            print("[EXPLORE] Stuck — escaping")
            self._spin(180)
            self._drive_straight(0.5)
            self.last_progress_time = time.time()
            self.last_progress_pos = (self.robot_x, self.robot_y)

    def _drive_straight(self, distance):
        """Drive forward for the given distance in meters."""
        duration = distance / SPEED
        ticks = int(duration * 10)
        for _ in range(ticks):
            if not self.exploring:
                break
            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": SPEED, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": 0},
            }))
            time.sleep(0.1)
        self._stop()

    def _spin(self, degrees):
        """Spin in place. Positive = left (CCW), negative = right (CW)."""
        direction = 1.0 if degrees > 0 else -1.0
        duration = math.radians(abs(degrees)) / TURN_SPEED
        ticks = int(duration * 10)
        for _ in range(ticks):
            if not self.exploring:
                break
            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": 0, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": TURN_SPEED * direction},
            }))
            time.sleep(0.1)
        self._stop()

    def _stop(self):
        """Send zero velocity."""
        if self.vel_topic:
            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": 0, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": 0},
            }))

    def _narrate(self, text):
        """Publish narration for the AI interface to pick up."""
        if self.narrate_topic:
            self.narrate_topic.publish(roslibpy.Message({"data": text}))
        print(f"[NARRATE] {text}")


def main():
    explorer = FrontierExplorer()
    explorer.start()


if __name__ == "__main__":
    main()
