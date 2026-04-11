"""Frontier-based autonomous exploration with reactive obstacle avoidance.

Architecture:
  1. Frontier selector (every 2-3s): reads SLAM map, finds frontier cells, picks best goal
  2. Reactive navigator (10Hz): steers toward goal while avoiding obstacles using lidar
  3. Stuck detector: backs up and reorients if no progress
"""

import json
import math
import time
import threading
import numpy as np
import roslibpy

ROSBRIDGE_HOST = "172.20.10.2"
ROSBRIDGE_PORT = 9090

# Motion
SPEED = 0.10          # m/s forward speed
TURN_SPEED = 0.35     # rad/s angular speed
TICK_RATE = 0.1       # seconds between control ticks (10Hz)

# Obstacle avoidance
SAFE_DIST = 0.40      # stop forward motion if front obstacle closer than this
EMERGENCY_DIST = 0.20 # full stop if anything this close (>0.12 to clear body)
BACKUP_DIST = 0.25    # back up this far during recovery

# Frontier selection
MIN_FRONTIER_SIZE = 2
OBSTACLE_MARGIN = 2   # cells to buffer from walls
BLACKLIST_SEC = 30    # seconds to blacklist a failed goal
GOAL_REACHED = 0.30   # meters — close enough to goal

# Exploration
STUCK_TIMEOUT = 15.0  # seconds with no progress → stuck
HOTSPOT_PAUSE_SEC = 15


class FrontierExplorer:
    def __init__(self):
        self.client = None
        self.vel_topic = None
        self.narrate_topic = None

        # State
        self.exploring = False
        self.paused_for_hotspot = False
        self.paused_by_user = False
        self.should_stop = False  # immediate stop flag
        self.hotspot_pause_until = 0

        # Map and pose
        self.map_data = None
        self.map_info = None
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.lock = threading.Lock()

        # Lidar sectors
        self.front_dist = float('inf')
        self.left_dist = float('inf')
        self.right_dist = float('inf')
        self.any_dist = float('inf')

        # Goal tracking
        self.current_goal = None
        self.failed_goals = {}
        self.last_progress_time = time.time()
        self.last_progress_pos = (0, 0)
        self.recovery_count = 0

        # Mission tracking
        self.mission_active = False
        self.start_position = (0, 0)
        self.mission_start_time = 0
        self.total_distance = 0.0
        self.anomalies_found = 0
        self.prev_odom_pos = None

    def start(self):
        self.client = roslibpy.Ros(host=ROSBRIDGE_HOST, port=ROSBRIDGE_PORT)
        self.client.run()
        print("[EXPLORE] Connected to rosbridge")

        self.vel_topic = roslibpy.Topic(
            self.client, "/robot/controller/cmd_vel", "geometry_msgs/Twist")
        self.narrate_topic = roslibpy.Topic(
            self.client, "/explorer/narration", "std_msgs/String")

        # Subscriptions
        roslibpy.Topic(self.client, "/map", "nav_msgs/OccupancyGrid",
                       throttle_rate=2000).subscribe(self._on_map)
        roslibpy.Topic(self.client, "/robot/odom", "nav_msgs/Odometry").subscribe(
            self._on_odom)
        roslibpy.Topic(self.client, "/scan_raw", "sensor_msgs/LaserScan",
                       throttle_rate=100).subscribe(self._on_scan)
        roslibpy.Topic(self.client, "/thermal/hotspots", "std_msgs/String",
                       throttle_rate=1000).subscribe(self._on_hotspots)
        roslibpy.Topic(self.client, "/anomaly/detection", "std_msgs/String").subscribe(
            self._on_detection)
        roslibpy.Topic(self.client, "/explorer/command", "std_msgs/String").subscribe(
            self._on_command)

        self.exploring = False
        print("[EXPLORE] Ready — waiting for START MISSION command")

        try:
            while self.client.is_connected:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[EXPLORE] Stopping...")
        finally:
            self._stop()
            self.client.terminate()

    # ── Callbacks ──

    def _on_map(self, msg):
        with self.lock:
            self.map_info = msg.get("info", {})
            self.map_data = msg.get("data", [])

    def _on_odom(self, msg):
        pos = msg.get("pose", {}).get("pose", {}).get("position", {})
        ori = msg.get("pose", {}).get("pose", {}).get("orientation", {})
        self.robot_x = pos.get("x", 0)
        self.robot_y = pos.get("y", 0)
        qx = ori.get("x", 0)
        qy = ori.get("y", 0)
        qz = ori.get("z", 0)
        qw = ori.get("w", 1)
        self.robot_yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        # Track distance for mission summary
        if self.mission_active and self.prev_odom_pos:
            dx = self.robot_x - self.prev_odom_pos[0]
            dy = self.robot_y - self.prev_odom_pos[1]
            self.total_distance += math.hypot(dx, dy)
        self.prev_odom_pos = (self.robot_x, self.robot_y)

    def _on_scan(self, msg):
        """Parse lidar into directional sectors."""
        ranges = msg.get("ranges", [])
        if not ranges:
            return
        n = len(ranges)
        if n < 10:
            return

        def sector_min(start_deg, end_deg):
            """Get min distance in a degree range. 0° = forward."""
            i0 = int((start_deg % 360) / 360 * n)
            i1 = int((end_deg % 360) / 360 * n)
            if i0 < i1:
                sector = ranges[i0:i1]
            else:
                sector = ranges[i0:] + ranges[:i1]
            valid = [r for r in sector if isinstance(r, (int, float)) and 0.12 < r < 10.0]
            return min(valid) if valid else float('inf')

        # MS200: index 0 is typically forward, increases counter-clockwise
        # Adjust based on actual robot frame — assuming 0° = forward
        self.front_dist = sector_min(315, 45)    # ±45° front cone
        self.left_dist = sector_min(45, 135)      # left side
        self.right_dist = sector_min(225, 315)    # right side
        valid_all = [r for r in ranges if isinstance(r, (int, float)) and 0.12 < r < 10.0]
        self.any_dist = min(valid_all) if valid_all else float('inf')

    def _on_detection(self, msg):
        """Count anomalies for mission summary."""
        if self.mission_active:
            self.anomalies_found += 1

    def _on_hotspots(self, msg):
        try:
            data = json.loads(msg.get("data", "{}"))
            if data.get("count", 0) > 0 and not self.paused_for_hotspot:
                if time.time() - getattr(self, '_last_investigation', 0) < 30:
                    return  # Cooldown — don't re-investigate same area
                self.paused_for_hotspot = True
                self._stop()
                # Store hotspot info for investigation
                hotspots = data.get("hotspots", [])
                if hotspots:
                    self._hotspot_data = hotspots[0]  # Primary hotspot
                else:
                    self._hotspot_data = None
                self._narrate("Hotspot detected. Investigating.")
                print("[EXPLORE] Hotspot detected — investigating")
                threading.Thread(target=self._investigate_hotspot, daemon=True).start()
        except Exception:
            pass

    def _investigate_hotspot(self):
        """Navigate toward hotspot, identify with YOLO, announce result."""
        THERMAL_W = 32  # thermal grid width
        THERMAL_FOV = 55  # degrees horizontal FOV of thermal camera

        # Step 1: Turn toward hotspot based on thermal centroid
        if self._hotspot_data:
            cx = self._hotspot_data.get("x", 16)
            temp = self._hotspot_data.get("temp_c", 0)
            offset = (cx - THERMAL_W / 2) / (THERMAL_W / 2)  # -1 to +1
            turn_angle = offset * (THERMAL_FOV / 2)  # degrees

            if abs(turn_angle) > 5:
                self._spin(int(-turn_angle))  # negative because thermal x increases right
                time.sleep(0.3)

            # Step 2: Drive forward 0.5m toward hotspot
            self._drive_straight(0.5)
            time.sleep(0.5)
        else:
            temp = 0

        # Step 3: Trigger YOLO scan
        scan_topic = roslibpy.Topic(self.client, "/yolo/scan_request", "std_msgs/String")
        result_topic = roslibpy.Topic(self.client, "/yolo/scan_result", "std_msgs/String")

        scan_result = {"done": False, "detections": []}
        def on_result(msg):
            try:
                data = json.loads(msg.get("data", "{}"))
                if data.get("scan"):
                    scan_result["detections"] = data.get("detections", [])
                    scan_result["done"] = True
            except Exception:
                pass

        result_topic.subscribe(on_result)
        scan_topic.publish(roslibpy.Message({"data": "scan"}))

        # Wait for result (up to 3s)
        for _ in range(30):
            if scan_result["done"]:
                break
            time.sleep(0.1)
        result_topic.unsubscribe()

        # Step 4: Announce result
        detections = scan_result["detections"]
        if detections:
            labels = [f"{d['label']} ({d['confidence']:.0%})" for d in detections[:3]]
            msg = f"Found: {', '.join(labels)} at {temp:.1f}°C"
        else:
            msg = f"Thermal anomaly at {temp:.1f}°C — could not identify source."

        self._narrate(msg)
        print(f"[INVESTIGATE] {msg}")

        # Cleanup
        self._last_investigation = time.time()
        self.paused_for_hotspot = False
        if self.mission_active:
            self.anomalies_found += 1

    def _on_command(self, msg):
        try:
            data = json.loads(msg.get("data", "{}")) if isinstance(msg, dict) else json.loads(str(msg))
        except Exception:
            return
        cmd = data.get("command", "")

        if cmd == "start":
            self.should_stop = False
            if self.paused_by_user:
                self.paused_by_user = False
                self._narrate("Exploration resumed.")
                print("[EXPLORE] Resumed")
            elif not self.exploring:
                self.exploring = True
                self.paused_by_user = False
                threading.Thread(target=self._explore_loop, daemon=True).start()
                self._narrate("Exploration started.")

        elif cmd in ("stop", "pause"):
            self.should_stop = True
            self.paused_by_user = True
            self._stop()
            self._narrate("Exploration paused.")
            print("[EXPLORE] Paused")

        elif cmd == "pause_for_movement":
            self.should_stop = True
            self.paused_by_user = True
            self._stop()

        elif cmd == "resume_after_movement":
            self.should_stop = False
            self.paused_by_user = False

        elif cmd == "start_mission":
            self.mission_active = True
            self.start_position = (self.robot_x, self.robot_y)
            self.mission_start_time = time.time()
            self.total_distance = 0.0
            self.anomalies_found = 0
            self.should_stop = False
            self.paused_by_user = False
            if not self.exploring:
                self.exploring = True
                threading.Thread(target=self._explore_loop, daemon=True).start()
            self._narrate("Mission started. Beginning exploration.")
            print("[EXPLORE] Mission started")

        elif cmd == "end_mission":
            self._stop()
            self.should_stop = True
            self.paused_by_user = True
            self.exploring = False
            # Generate summary
            self._generate_summary()
            # Return home
            threading.Thread(target=self._return_home, daemon=True).start()

    def _generate_summary(self):
        elapsed = time.time() - self.mission_start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        # Count explored area from map
        area = 0
        with self.lock:
            if self.map_data and self.map_info:
                res = self.map_info.get("resolution", 0.05)
                free_cells = sum(1 for v in self.map_data if v == 0)
                area = free_cells * res * res
        summary = (
            f"Mission complete. Duration: {mins}m {secs}s. "
            f"Distance: {self.total_distance:.1f}m. "
            f"Area mapped: {area:.1f}m2. "
            f"Anomalies found: {self.anomalies_found}."
        )
        self._narrate(summary)
        print(f"[MISSION] {summary}")

    def _return_home(self):
        self._narrate("Returning to starting position.")
        self.should_stop = False
        self.paused_by_user = False
        self.exploring = True  # needed for navigate_to_goal to work
        self._navigate_to_goal(self.start_position)
        self._stop()
        self.exploring = False
        self.mission_active = False
        dist = math.hypot(self.robot_x - self.start_position[0],
                          self.robot_y - self.start_position[1])
        if dist < 0.5:
            self._narrate("Arrived at starting position. Mission ended.")
        else:
            self._narrate(f"Could not reach start ({dist:.1f}m away). Mission ended.")
        print("[MISSION] Return home complete")

    # ── Main Loop ──

    def _explore_loop(self):
        # Wait for SLAM
        time.sleep(8)
        self._narrate("Scanning surroundings.")
        self._spin(360)
        self._drive_straight(0.3)
        time.sleep(3)

        # Wait for map
        for _ in range(15):
            with self.lock:
                if self.map_data is not None:
                    break
            time.sleep(1)

        with self.lock:
            has_map = self.map_data is not None
        if has_map:
            self._narrate("Map built. Exploring.")
        else:
            self._narrate("Retrying map build...")
            self._spin(360)
            self._drive_straight(0.3)
            time.sleep(5)

        self.last_progress_time = time.time()
        self.last_progress_pos = (self.robot_x, self.robot_y)

        while self.exploring and self.client.is_connected:
            if self.paused_by_user or self.should_stop:
                time.sleep(0.3)
                continue

            if self.paused_for_hotspot:
                time.sleep(0.5)
                continue

            # Get map
            with self.lock:
                map_data = self.map_data
                map_info = self.map_info

            if map_data is None or map_info is None:
                time.sleep(1)
                continue

            # Find and pick frontier
            frontiers = self._find_frontiers(map_data, map_info)
            if not frontiers:
                self.exploring = False
                if self.mission_active:
                    self._generate_summary()
                    threading.Thread(target=self._return_home, daemon=True).start()
                else:
                    self._narrate("Exploration complete — no more frontiers.")
                break

            goal = self._pick_best_frontier(frontiers)
            if goal is None:
                # All frontiers blacklisted — wait for blacklist to expire
                time.sleep(3)
                continue

            self.current_goal = goal
            dist = math.hypot(goal[0] - self.robot_x, goal[1] - self.robot_y)
            print(f"[EXPLORE] Goal: ({goal[0]:.1f}, {goal[1]:.1f}), dist={dist:.1f}m")

            # Drive toward goal with reactive obstacle avoidance
            self._navigate_to_goal(goal)

            time.sleep(0.5)

    # ── Reactive Navigation ──

    def _navigate_to_goal(self, goal):
        """Drive toward goal with continuous reactive obstacle avoidance."""
        gx, gy = goal
        start_time = time.time()
        max_time = 20.0  # max seconds per goal attempt

        while self.exploring and self.client.is_connected:
            if self.should_stop or self.paused_by_user or self.paused_for_hotspot:
                self._stop()
                return

            # Check time limit
            if time.time() - start_time > max_time:
                print("[EXPLORE] Goal timeout")
                self._blacklist(gx, gy)
                self._stop()
                return

            # Check if goal reached
            dist = math.hypot(gx - self.robot_x, gy - self.robot_y)
            if dist < GOAL_REACHED:
                self._stop()
                self._update_progress()
                return

            # Emergency: anything too close
            if self.any_dist < EMERGENCY_DIST:
                self._stop()
                print(f"[EXPLORE] Emergency stop — {self.any_dist:.2f}m")
                self._recover()
                self._blacklist(gx, gy)
                return

            # Compute goal angle
            goal_angle = math.atan2(gy - self.robot_y, gx - self.robot_x) - self.robot_yaw
            while goal_angle > math.pi: goal_angle -= 2 * math.pi
            while goal_angle < -math.pi: goal_angle += 2 * math.pi

            # Reactive steering
            linear_x = 0.0
            angular_z = 0.0

            if self.front_dist > SAFE_DIST:
                # Path clear — drive toward goal
                linear_x = SPEED
                angular_z = max(-TURN_SPEED, min(TURN_SPEED, goal_angle * 1.0))
            elif self.front_dist > EMERGENCY_DIST:
                # Obstacle ahead — steer away while still moving slowly
                linear_x = SPEED * 0.3
                if self.right_dist > self.left_dist:
                    angular_z = -TURN_SPEED  # turn right (more space there)
                else:
                    angular_z = TURN_SPEED   # turn left
            else:
                # Very close — rotate in place away from obstacle
                linear_x = 0.0
                if self.right_dist > self.left_dist:
                    angular_z = -TURN_SPEED
                else:
                    angular_z = TURN_SPEED

            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": linear_x, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": angular_z},
            }))
            time.sleep(TICK_RATE)

            # Check progress
            self._check_stuck(gx, gy)

        self._stop()

    def _check_stuck(self, gx, gy):
        """Detect if robot is stuck and trigger recovery."""
        moved = math.hypot(
            self.robot_x - self.last_progress_pos[0],
            self.robot_y - self.last_progress_pos[1])

        if moved > 0.2:
            self.last_progress_time = time.time()
            self.last_progress_pos = (self.robot_x, self.robot_y)
            self.recovery_count = 0

        elif time.time() - self.last_progress_time > STUCK_TIMEOUT:
            print("[EXPLORE] Stuck — recovering")
            self._stop()
            self._recover()
            self._blacklist(gx, gy)
            self.last_progress_time = time.time()
            self.last_progress_pos = (self.robot_x, self.robot_y)
            self.recovery_count += 1

    def _recover(self):
        """Back up and rotate to the most open direction."""
        # Back up
        for _ in range(int(BACKUP_DIST / SPEED / TICK_RATE)):
            if self.should_stop:
                break
            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": -SPEED, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": 0},
            }))
            time.sleep(TICK_RATE)
        self._stop()
        time.sleep(0.3)

        # Rotate toward the most open direction
        if self.right_dist > self.left_dist:
            self._spin(-90)
        else:
            self._spin(90)

    def _blacklist(self, gx, gy):
        key = (round(gx, 1), round(gy, 1))
        self.failed_goals[key] = time.time()
        print(f"[EXPLORE] Blacklisted ({gx:.1f}, {gy:.1f})")

    def _update_progress(self):
        self.last_progress_time = time.time()
        self.last_progress_pos = (self.robot_x, self.robot_y)
        self.recovery_count = 0

    # ── Frontier Detection ──

    def _find_frontiers(self, data, info):
        w = info.get("width", 0)
        h = info.get("height", 0)
        res = info.get("resolution", 0.05)
        origin = info.get("origin", {}).get("position", {})
        ox, oy = origin.get("x", 0), origin.get("y", 0)

        if w == 0 or h == 0:
            return []

        grid = np.array(data, dtype=np.int8).reshape(h, w)

        # Frontier: free cells adjacent to unknown
        frontier_mask = np.zeros((h, w), dtype=bool)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted = np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
            frontier_mask |= (grid == 0) & (shifted == -1)

        # Buffer from obstacles
        if OBSTACLE_MARGIN > 0 and frontier_mask.any():
            from scipy.ndimage import binary_dilation
            obstacle_mask = grid > 50
            inflated = binary_dilation(obstacle_mask, iterations=OBSTACLE_MARGIN)
            safe = frontier_mask & ~inflated
            if safe.any():
                frontier_mask = safe

        if not frontier_mask.any():
            return []

        from scipy.ndimage import label
        labeled, n_features = label(frontier_mask)

        frontiers = []
        for i in range(1, n_features + 1):
            cells = np.argwhere(labeled == i)
            if len(cells) < MIN_FRONTIER_SIZE:
                continue
            cy, cx = cells.mean(axis=0)
            world_x = ox + cx * res
            world_y = oy + cy * res
            frontiers.append((world_x, world_y, len(cells)))

        return frontiers

    def _pick_best_frontier(self, frontiers):
        now = time.time()
        best = None
        best_score = float('inf')

        for fx, fy, size in frontiers:
            key = (round(fx, 1), round(fy, 1))
            if key in self.failed_goals and now - self.failed_goals[key] < BLACKLIST_SEC:
                continue

            dist = math.hypot(fx - self.robot_x, fy - self.robot_y)
            if dist < 0.2:
                continue

            score = dist / max(size, 1)
            if score < best_score:
                best_score = score
                best = (fx, fy)

        return best

    # ── Motion Primitives ──

    def _drive_straight(self, distance):
        ticks = int(distance / SPEED / TICK_RATE)
        for _ in range(ticks):
            if not self.exploring or self.should_stop:
                break
            if self.front_dist < SAFE_DIST:
                break
            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": SPEED, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": 0},
            }))
            time.sleep(TICK_RATE)
        self._stop()

    def _spin(self, degrees):
        direction = 1.0 if degrees > 0 else -1.0
        duration = math.radians(abs(degrees)) / TURN_SPEED
        ticks = int(duration / TICK_RATE)
        for _ in range(ticks):
            if not self.exploring or self.should_stop:
                break
            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": 0, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": TURN_SPEED * direction},
            }))
            time.sleep(TICK_RATE)
        self._stop()

    def _stop(self):
        if self.vel_topic:
            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": 0, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": 0},
            }))

    def _narrate(self, text):
        if self.narrate_topic:
            self.narrate_topic.publish(roslibpy.Message({"data": text}))
        print(f"[NARRATE] {text}")


def main():
    FrontierExplorer().start()


if __name__ == "__main__":
    main()
