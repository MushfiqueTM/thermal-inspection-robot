"""Frontier-based autonomous exploration with reactive obstacle avoidance.

Architecture:
  1. Frontier selector (every 2-3s): reads SLAM map, finds frontier cells, picks best goal
  2. Reactive navigator (10Hz): steers toward goal while avoiding obstacles using lidar
  3. Stuck detector: backs up and reorients if no progress

All goals are computed in the map frame. Robot pose is obtained from the map->odom
transform published by slam_toolbox via /pose topic, falling back to /robot/odom.
"""

import json
import math
import time
import threading
import numpy as np

try:
    from scipy.ndimage import label, binary_dilation
except ImportError:
    print("[EXPLORE] WARNING: scipy not installed. pip install scipy")
    label = None
    binary_dilation = None

import roslibpy

ROSBRIDGE_HOST = "172.20.10.2"
ROSBRIDGE_PORT = 9090

# Motion
SPEED = 0.10
TURN_SPEED = 0.35
TICK_RATE = 0.1  # 10Hz

# Obstacle avoidance
SAFE_DIST = 0.40
EMERGENCY_DIST = 0.20
BACKUP_DIST = 0.25
MIN_VALID_RANGE = 0.12  # ignore readings closer (robot body/wires)

# Frontier selection
MIN_FRONTIER_SIZE = 2
OBSTACLE_MARGIN = 2
BLACKLIST_SEC = 30
GOAL_REACHED = 0.30

# Exploration
STUCK_TIMEOUT = 15.0


class FrontierExplorer:
    def __init__(self):
        self.client = None
        self.vel_topic = None
        self.narrate_topic = None

        # State
        self.exploring = False
        self.paused_for_hotspot = False
        self.paused_by_user = False
        self.should_stop = False

        # Pose
        self.map_data = None
        self.map_info = None
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.pose_from_slam = False
        self.map_to_odom_tf = None  # (tx, ty, yaw) map->odom transform
        self.lock = threading.Lock()

        # Lidar — uses angle_min/angle_increment from message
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
        self._last_investigation = 0
        self._hotspot_data = None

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
        # Prefer /pose from slam_toolbox (map frame) over /robot/odom (odom frame)
        roslibpy.Topic(self.client, "/pose",
                       "geometry_msgs/PoseWithCovarianceStamped").subscribe(self._on_pose)
        roslibpy.Topic(self.client, "/robot/odom",
                       "nav_msgs/Odometry").subscribe(self._on_odom)
        # Subscribe to /tf for map->odom transform
        roslibpy.Topic(self.client, "/tf", "tf2_msgs/TFMessage",
                       throttle_rate=200).subscribe(self._on_tf)
        # IMU for yaw (odom_publisher doesn't track rotation)
        roslibpy.Topic(self.client, "/imu", "sensor_msgs/Imu").subscribe(self._on_imu)
        roslibpy.Topic(self.client, "/scan_raw", "sensor_msgs/LaserScan",
                       throttle_rate=100).subscribe(self._on_scan)
        roslibpy.Topic(self.client, "/thermal/hotspots", "std_msgs/String",
                       throttle_rate=1000).subscribe(self._on_hotspots)
        roslibpy.Topic(self.client, "/explorer/command",
                       "std_msgs/String").subscribe(self._on_command)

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

    def _on_imu(self, msg):
        """Get yaw directly from IMU (more reliable than odom for rotation)."""
        ori = msg.get("orientation", {})
        qx = ori.get("x", 0)
        qy = ori.get("y", 0)
        qz = ori.get("z", 0)
        qw = ori.get("w", 1)
        self.robot_yaw = math.atan2(2 * (qw * qz + qx * qy),
                                     1 - 2 * (qy * qy + qz * qz))

    def _on_tf(self, msg):
        """Capture map->odom transform from slam_toolbox."""
        transforms = msg.get("transforms", [])
        for t in transforms:
            parent = t.get("header", {}).get("frame_id", "")
            child = t.get("child_frame_id", "")
            if "map" in parent and "odom" in child:
                tr = t.get("transform", {})
                tx = tr.get("translation", {}).get("x", 0)
                ty = tr.get("translation", {}).get("y", 0)
                rz = tr.get("rotation", {}).get("z", 0)
                rw = tr.get("rotation", {}).get("w", 1)
                yaw = math.atan2(2 * rw * rz, 1 - 2 * rz * rz)
                self.map_to_odom_tf = (tx, ty, yaw)

    def _on_pose(self, msg):
        """Robot pose from slam_toolbox — in map frame (preferred)."""
        pos = msg.get("pose", {}).get("pose", {}).get("position", {})
        ori = msg.get("pose", {}).get("pose", {}).get("orientation", {})
        self.robot_x = pos.get("x", 0)
        self.robot_y = pos.get("y", 0)
        self._set_yaw(ori)
        self.pose_from_slam = True

    def _on_odom(self, msg):
        """Apply map->odom transform to get map-frame position."""
        pos = msg.get("pose", {}).get("pose", {}).get("position", {})
        ori = msg.get("pose", {}).get("pose", {}).get("orientation", {})
        ox, oy = pos.get("x", 0), pos.get("y", 0)

        # Apply map->odom transform to get map-frame position + yaw
        if self.map_to_odom_tf and not self.pose_from_slam:
            tx, ty, tf_yaw = self.map_to_odom_tf
            self.robot_x = tx + ox * math.cos(tf_yaw) - oy * math.sin(tf_yaw)
            self.robot_y = ty + ox * math.sin(tf_yaw) + oy * math.cos(tf_yaw)
            # Combine tf yaw with odom yaw for correct heading
            qz = ori.get("z", 0)
            qw = ori.get("w", 1)
            odom_yaw = math.atan2(2 * qw * qz, 1 - 2 * qz * qz)
            self.robot_yaw = tf_yaw + odom_yaw
        elif not self.pose_from_slam:
            self.robot_x = ox
            self.robot_y = oy
            self._set_yaw(ori)

        # Track distance
        if self.mission_active and self.prev_odom_pos:
            dx = ox - self.prev_odom_pos[0]
            dy = oy - self.prev_odom_pos[1]
            self.total_distance += math.hypot(dx, dy)
        self.prev_odom_pos = (ox, oy)

    def _set_yaw(self, ori):
        qx = ori.get("x", 0)
        qy = ori.get("y", 0)
        qz = ori.get("z", 0)
        qw = ori.get("w", 1)
        self.robot_yaw = math.atan2(2 * (qw * qz + qx * qy),
                                     1 - 2 * (qy * qy + qz * qz))

    def _on_scan(self, msg):
        """Parse lidar using angle_min and angle_increment from the message."""
        ranges = msg.get("ranges", [])
        n = len(ranges)
        if n < 10:
            return

        angle_min = msg.get("angle_min", 0)
        angle_inc = msg.get("angle_increment", 2 * math.pi / n)

        def angle_to_index(angle_rad):
            """Convert a target angle (rad, 0=forward) to scan index."""
            idx = int((angle_rad - angle_min) / angle_inc) % n
            return idx

        def sector_min(from_rad, to_rad):
            """Min valid range in an angular sector."""
            i0 = angle_to_index(from_rad)
            i1 = angle_to_index(to_rad)
            if i0 <= i1:
                sector = ranges[i0:i1]
            else:
                sector = ranges[i0:] + ranges[:i1]
            valid = [r for r in sector if isinstance(r, (int, float))
                     and MIN_VALID_RANGE < r < 10.0]
            return min(valid) if valid else float('inf')

        # Sectors in radians (0 = forward along x-axis)
        self.front_dist = sector_min(-0.78, 0.78)    # ±45°
        self.left_dist = sector_min(0.78, 2.36)       # 45° to 135°
        self.right_dist = sector_min(-2.36, -0.78)    # -135° to -45°
        valid_all = [r for r in ranges if isinstance(r, (int, float))
                     and MIN_VALID_RANGE < r < 10.0]
        self.any_dist = min(valid_all) if valid_all else float('inf')

    def _on_hotspots(self, msg):
        try:
            data = json.loads(msg.get("data", "{}"))
            if data.get("count", 0) > 0 and not self.paused_for_hotspot:
                if time.time() - self._last_investigation < 30:
                    return
                self.paused_for_hotspot = True
                self.should_stop = True
                self._stop()
                hotspots = data.get("hotspots", [])
                self._hotspot_data = hotspots[0] if hotspots else None
                self._narrate("Hotspot detected. Stopping to investigate.")
                print("[EXPLORE] Hotspot — full stop + investigating")
                # Small delay to ensure robot is fully stopped
                threading.Thread(target=self._investigate_hotspot, daemon=True).start()
        except Exception:
            pass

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

        elif cmd == "end_mission":
            self._stop()
            self.should_stop = True
            self.paused_by_user = True
            self.exploring = False
            self._generate_summary()
            threading.Thread(target=self._return_home, daemon=True).start()

    # ── Hotspot Investigation ──

    def _investigate_hotspot(self):
        THERMAL_W = 32
        THERMAL_FOV = 55

        # Full stop — send multiple zero velocity commands to be sure
        for _ in range(5):
            self._stop()
            time.sleep(0.2)

        if self._hotspot_data:
            cx = self._hotspot_data.get("x", 16)
            temp = self._hotspot_data.get("temp_c", 0)
            # Turn toward hotspot but DON'T drive closer
            offset = (cx - THERMAL_W / 2) / (THERMAL_W / 2)
            turn_angle = offset * (THERMAL_FOV / 2)
            if abs(turn_angle) > 5:
                self._spin(int(-turn_angle))
                # Stop again after turning
                for _ in range(3):
                    self._stop()
                    time.sleep(0.2)
        else:
            temp = 0

        # Wait for robot to be fully stationary before scanning
        time.sleep(1)

        # Capture RGB and thermal frames for Gemini Vision
        rgb_data = {"done": False, "b64": None}
        thermal_data = {"done": False, "b64": None}

        rgb_topic = roslibpy.Topic(self.client,
            "/ascamera/camera_publisher/rgb0/image_compressed",
            "sensor_msgs/CompressedImage")
        thermal_topic = roslibpy.Topic(self.client,
            "/thermal/image_colour", "sensor_msgs/Image")

        def on_rgb(msg):
            rgb_data["b64"] = msg.get("data", "")
            rgb_data["done"] = True

        def on_thermal(msg):
            # Convert raw thermal image to base64 JPEG for Gemini
            try:
                import cv2
                import numpy as np
                import base64
                w, h = msg.get("width", 0), msg.get("height", 0)
                enc = msg.get("encoding", "rgb8")
                raw = bytes([int(b) for b in msg.get("data", [])])  # rosbridge sends as array
                if enc == "rgb8" and w > 0 and h > 0:
                    arr = np.frombuffer(raw[:w*h*3], dtype=np.uint8).reshape(h, w, 3)
                    _, jpg = cv2.imencode('.jpg', cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
                    thermal_data["b64"] = base64.b64encode(jpg).decode()
                    thermal_data["done"] = True
            except Exception:
                pass

        rgb_topic.subscribe(on_rgb)
        thermal_topic.subscribe(on_thermal)

        for _ in range(30):  # wait up to 3s for both
            if rgb_data["done"] and thermal_data["done"]:
                break
            time.sleep(0.1)
        rgb_topic.unsubscribe()
        thermal_topic.unsubscribe()

        # Send to Gemini Vision
        announcement = f"Thermal anomaly at {temp:.1f}°C — could not analyze."
        if rgb_data["b64"]:
            try:
                from llm_client import call_llm_vision

                images = [(rgb_data["b64"], "image/jpeg")]
                thermal_note = ""
                if thermal_data["b64"]:
                    images.append((thermal_data["b64"], "image/jpeg"))
                    thermal_note = (
                        " The second image is the thermal view — hot areas appear "
                        "red/yellow, cold areas blue. Match the hot region in the "
                        "thermal image to the object in the RGB image."
                    )

                vision_prompt = (
                    f"You are a thermal inspection robot. Your thermal camera detected "
                    f"a heat source at {temp:.1f}°C. The first image is the RGB camera "
                    f"view showing what's in front of the robot.{thermal_note} "
                    f"In 1-2 sentences, identify the object causing the thermal anomaly "
                    f"and describe it. Be specific."
                )
                result = call_llm_vision(vision_prompt, images=images)
                announcement = f"[{temp:.1f}°C] {result}"
                print(f"[VISION] Gemini: {result}")
            except Exception as e:
                print(f"[VISION] Error: {e}")
                announcement = self._yolo_fallback(temp)
        else:
            announcement = self._yolo_fallback(temp)

        self._narrate(announcement)
        self._last_investigation = time.time()
        if self.mission_active:
            self.anomalies_found += 1

        # Wait a moment for the user to see the announcement
        time.sleep(3)

        # Resume exploration automatically
        self.paused_for_hotspot = False
        self.should_stop = False
        self._narrate("Resuming exploration.")
        print("[EXPLORE] Investigation complete — resuming")

    def _yolo_fallback(self, temp):
        """Fallback to YOLO if Gemini Vision fails."""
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
        time.sleep(0.2)
        scan_topic.publish(roslibpy.Message({"data": "scan"}))
        for _ in range(40):
            if scan_result["done"]:
                break
            time.sleep(0.1)
        result_topic.unsubscribe()

        detections = scan_result["detections"]
        if detections:
            labels = [f"{d['label']} ({d['confidence']:.0%})" for d in detections[:3]]
            return f"Found: {', '.join(labels)} at {temp:.1f}°C"
        return f"Thermal anomaly at {temp:.1f}°C — could not identify source."

    # ── Mission ──

    def _generate_summary(self):
        elapsed = time.time() - self.mission_start_time
        mins, secs = int(elapsed // 60), int(elapsed % 60)
        area = 0
        with self.lock:
            if self.map_data and self.map_info:
                res = self.map_info.get("resolution", 0.05)
                area = sum(1 for v in self.map_data if v == 0) * res * res
        self._narrate(
            f"Mission complete. Duration: {mins}m {secs}s. "
            f"Distance: {self.total_distance:.1f}m. "
            f"Area mapped: {area:.1f}m². "
            f"Anomalies found: {self.anomalies_found}."
        )

    def _return_home(self):
        self._narrate("Returning to starting position.")
        self.should_stop = False
        self.paused_by_user = False
        self.exploring = True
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

    # ── Main Loop ──

    def _explore_loop(self):
        time.sleep(8)
        self._narrate("Scanning surroundings.")
        self._spin(360)
        self._drive_straight(0.3)
        time.sleep(3)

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

            with self.lock:
                map_data = self.map_data
                map_info = self.map_info

            if map_data is None or map_info is None:
                time.sleep(1)
                continue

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
                time.sleep(3)
                continue

            self.current_goal = goal
            print(f"[EXPLORE] Goal: ({goal[0]:.1f}, {goal[1]:.1f}), "
                  f"dist={math.hypot(goal[0]-self.robot_x, goal[1]-self.robot_y):.1f}m")

            self._navigate_to_goal(goal)
            time.sleep(0.5)

    # ── Reactive Navigation ──

    def _navigate_to_goal(self, goal):
        gx, gy = goal
        start_time = time.time()

        while self.exploring and self.client.is_connected:
            if self.should_stop or self.paused_by_user or self.paused_for_hotspot:
                self._stop()
                return

            if time.time() - start_time > 20.0:
                self._blacklist(gx, gy)
                self._stop()
                return

            dist = math.hypot(gx - self.robot_x, gy - self.robot_y)
            if dist < GOAL_REACHED:
                self._stop()
                self._update_progress()
                return

            if self.any_dist < EMERGENCY_DIST:
                self._stop()
                print(f"[EXPLORE] Emergency stop — {self.any_dist:.2f}m")
                self._recover()
                self._blacklist(gx, gy)
                return

            # Goal angle
            goal_angle = math.atan2(gy - self.robot_y, gx - self.robot_x) - self.robot_yaw
            while goal_angle > math.pi: goal_angle -= 2 * math.pi
            while goal_angle < -math.pi: goal_angle += 2 * math.pi

            # Reactive steering
            if self.front_dist > SAFE_DIST:
                lx = SPEED
                az = max(-TURN_SPEED, min(TURN_SPEED, goal_angle * 1.0))
            elif self.front_dist > EMERGENCY_DIST:
                lx = SPEED * 0.3
                az = -TURN_SPEED if self.right_dist > self.left_dist else TURN_SPEED
            else:
                lx = 0.0
                az = -TURN_SPEED if self.right_dist > self.left_dist else TURN_SPEED

            self.vel_topic.publish(roslibpy.Message({
                "linear": {"x": lx, "y": 0, "z": 0},
                "angular": {"x": 0, "y": 0, "z": az},
            }))
            time.sleep(TICK_RATE)
            self._check_stuck(gx, gy)

        self._stop()

    def _check_stuck(self, gx, gy):
        moved = math.hypot(self.robot_x - self.last_progress_pos[0],
                           self.robot_y - self.last_progress_pos[1])
        if moved > 0.2:
            self.last_progress_time = time.time()
            self.last_progress_pos = (self.robot_x, self.robot_y)
            self.recovery_count = 0
        elif time.time() - self.last_progress_time > STUCK_TIMEOUT:
            self._stop()
            self._recover()
            self._blacklist(gx, gy)
            self.last_progress_time = time.time()
            self.last_progress_pos = (self.robot_x, self.robot_y)
            self.recovery_count += 1

    def _recover(self):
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
        self._spin(-90 if self.right_dist > self.left_dist else 90)

    def _blacklist(self, gx, gy):
        key = (round(gx, 1), round(gy, 1))
        self.failed_goals[key] = time.time()

    def _update_progress(self):
        self.last_progress_time = time.time()
        self.last_progress_pos = (self.robot_x, self.robot_y)
        self.recovery_count = 0

    # ── Frontier Detection ──

    def _find_frontiers(self, data, info):
        if label is None:
            return []  # scipy not available

        w = info.get("width", 0)
        h = info.get("height", 0)
        res = info.get("resolution", 0.05)
        origin = info.get("origin", {}).get("position", {})
        ox, oy = origin.get("x", 0), origin.get("y", 0)

        if w == 0 or h == 0:
            return []

        grid = np.array(data, dtype=np.int8).reshape(h, w)

        # Frontier: free cells adjacent to unknown (no edge wrapping)
        frontier_mask = np.zeros((h, w), dtype=bool)
        # Check each neighbor without wrapping
        if h > 1:
            frontier_mask[1:, :] |= (grid[1:, :] == 0) & (grid[:-1, :] == -1)
            frontier_mask[:-1, :] |= (grid[:-1, :] == 0) & (grid[1:, :] == -1)
        if w > 1:
            frontier_mask[:, 1:] |= (grid[:, 1:] == 0) & (grid[:, :-1] == -1)
            frontier_mask[:, :-1] |= (grid[:, :-1] == 0) & (grid[:, 1:] == -1)

        # Buffer from obstacles
        if OBSTACLE_MARGIN > 0 and frontier_mask.any():
            obstacle_mask = grid > 50
            inflated = binary_dilation(obstacle_mask, iterations=OBSTACLE_MARGIN)
            safe = frontier_mask & ~inflated
            if safe.any():
                frontier_mask = safe

        if not frontier_mask.any():
            return []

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
