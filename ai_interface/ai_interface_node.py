import json
import math
import time
import threading
import roslibpy

from context_builder import build_context
from llm_client import call_llm
from response_parser import parse_response
from command_validator import validate_command

ROSBRIDGE_URL = "ws://172.20.10.2:9090"
MAX_HISTORY_PAIRS = 3
VISION_KEYWORDS = ["what do you see", "what can you see", "look at", "what's near", "go near", "find the", "what's visible", "what is that", "describe what"]

# State
latest_state = {}
conversation_history = []
last_action = None
latest_yolo_detections = []
announced_detections = set()
movement_in_progress = False

# Vision scan synchronization
scan_result = {"detections": []}
scan_event = threading.Event()


def on_robot_state(msg):
    global latest_state
    latest_state = msg


def on_hotspots(msg):
    """Clear announced detections when no hotspots (robot moved to new area)."""
    try:
        data = json.loads(msg.get("data", "{}")) if isinstance(msg, dict) else json.loads(str(msg))
        if data.get("count", 0) == 0 and announced_detections:
            announced_detections.clear()
    except Exception:
        pass


_last_announce_time = 0.0


def on_anomaly_detection(msg, client):
    """Cache YOLO detections for context (no chat spam — visual overlay handles display)."""
    global latest_yolo_detections
    try:
        data = json.loads(msg.get("data", "{}")) if isinstance(msg, dict) else json.loads(str(msg))
    except Exception:
        return
    latest_yolo_detections.append(data)
    if len(latest_yolo_detections) > 10:
        latest_yolo_detections = latest_yolo_detections[-10:]


def on_scan_result(msg):
    """Receive on-demand YOLO scan results."""
    global scan_result
    try:
        data = json.loads(msg.get("data", "{}")) if isinstance(msg, dict) else json.loads(str(msg))
        if data.get("scan"):
            scan_result = data
            scan_event.set()
    except Exception:
        pass


def _publish_reply(client, display_text, action, parameters, user_message):
    """Publish chat reply and update conversation history."""
    roslibpy.Topic(client, "/chat_output", "std_msgs/String").publish(
        roslibpy.Message({"data": display_text}))

    conversation_history.append({
        "role": "user",
        "content": user_message,
        "timestamp": time.time(),
    })
    conversation_history.append({
        "role": "assistant",
        "content": display_text,
        "action": action,
        "parameters": parameters,
        "timestamp": time.time(),
    })

    roslibpy.Topic(client, "/chat_history", "std_msgs/String").publish(
        roslibpy.Message({"data": json.dumps(conversation_history)}))

    print(f"[AI] {display_text[:100]}...")


def _compute_motion(action, parameters):
    """Compute velocity and duration from action + parameters."""
    linear_x, linear_y, angular_z = 0.0, 0.0, 0.0
    duration = 3.0
    speed = 0.15

    if action == "navigate_to":
        tx = float(parameters.get("x", 0))
        ty = float(parameters.get("y", 0))
        pos = latest_state.get("pos") or {}
        cx = float(pos.get("x", 0)) if pos else 0.0
        cy = float(pos.get("y", 0)) if pos else 0.0
        dist = math.hypot(tx - cx, ty - cy)
        angle = math.atan2(ty - cy, tx - cx)
        linear_x = min(speed, dist * 0.3)
        angular_z = max(-0.4, min(0.4, angle * 0.5))
        duration = min(10.0, dist / speed) if linear_x > 0 else 3.0

    elif action == "move":
        direction = parameters.get("direction", "forward")
        dist = float(parameters.get("distance", 0.5))
        angle_deg = float(parameters.get("angle", 90))

        if direction == "forward":
            linear_x = speed
            duration = dist / speed
        elif direction == "backward":
            linear_x = -speed
            duration = dist / speed
        elif direction == "left":
            linear_y = speed
            duration = dist / speed
        elif direction == "right":
            linear_y = -speed
            duration = dist / speed
        elif direction == "turn_left":
            angular_z = 0.5
            duration = math.radians(angle_deg) / 0.5
        elif direction == "turn_right":
            angular_z = -0.5
            duration = math.radians(angle_deg) / 0.5

    duration = max(0.5, min(duration, 15.0))
    return linear_x, linear_y, angular_z, duration


def drive_and_reply(client, display_text, action, parameters, user_message,
                    linear_x, linear_y, angular_z, duration):
    """Execute movement, THEN publish the chat reply."""
    global movement_in_progress, last_action
    movement_in_progress = True

    try:
        # Stop explorer — user is in control
        _cmd = _get_explorer_cmd_topic()
        if _cmd:
            _cmd.publish(roslibpy.Message({"data": json.dumps({"command": "stop"})}))
            time.sleep(0.2)

        ticks = int(duration * 10)
        vel = roslibpy.Topic(client, "/robot/controller/cmd_vel", "geometry_msgs/Twist")
        for _ in range(ticks):
            vel.publish(roslibpy.Message({
                "linear": {"x": linear_x, "y": linear_y, "z": 0.0},
                "angular": {"x": 0.0, "y": 0.0, "z": angular_z},
            }))
            time.sleep(0.1)
        # Stop
        vel.publish(roslibpy.Message({
            "linear": {"x": 0.0, "y": 0.0, "z": 0.0},
            "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
        }))

        last_action = {"action": action, "parameters": parameters, "reason": user_message}

        # Reply AFTER movement completes
        _publish_reply(client, display_text, action, parameters, user_message)
        print(f"[NAV] Complete ({duration:.1f}s)")
    except Exception as e:
        print(f"[NAV] Error during movement: {e}")
    finally:
        movement_in_progress = False


_client_ref = None  # Set in main()


def _get_explorer_cmd_topic():
    """Create a fresh topic object to avoid stale connections."""
    if _client_ref and _client_ref.is_connected:
        return roslibpy.Topic(_client_ref, "/explorer/command", "std_msgs/String")
    return None


def on_chat_input(msg, client):
    """Full pipeline: context -> LLM -> parse -> validate -> execute -> reply."""
    global last_action

    user_message = msg.get("data", "") if isinstance(msg, dict) else str(msg)
    msg_lower = user_message.lower().strip()

    # Explorer control commands — handle directly, skip LLM
    # Check for stop-like phrases
    stop_phrases = ["stop", "halt", "stop the robot", "stop moving", "freeze", "don't move", "emergency stop"]
    if any(msg_lower == p or msg_lower.startswith(p) for p in stop_phrases):
        _cmd = _get_explorer_cmd_topic()
        if _cmd:
            _cmd.publish(roslibpy.Message({"data": json.dumps({"command": "stop"})}))
        roslibpy.Topic(client, "/robot/controller/cmd_vel", "geometry_msgs/Twist").publish(
            roslibpy.Message({"linear": {"x": 0, "y": 0, "z": 0}, "angular": {"x": 0, "y": 0, "z": 0}}))
        _publish_reply(client, "Stopped.", None, {}, user_message)
        return

    if msg_lower in ("explore", "start exploring", "resume", "resume exploring", "continue", "keep going", "go"):
        _cmd = _get_explorer_cmd_topic()
        if _cmd:
            _cmd.publish(roslibpy.Message({"data": json.dumps({"command": "start"})}))
        _publish_reply(client, "Exploration resumed.", None, {}, user_message)
        return

    if msg_lower in ("stop exploring", "pause exploring", "pause"):
        _cmd = _get_explorer_cmd_topic()
        if _cmd:
            _cmd.publish(roslibpy.Message({"data": json.dumps({"command": "stop"})}))
        _publish_reply(client, "Exploration paused.", None, {}, user_message)
        return

    # Reject if movement in progress
    if movement_in_progress:
        _publish_reply(client, "I'm still moving. Please wait.", None, {}, user_message)
        return

    # Vision queries — use Gemini Vision with actual camera image
    VISION_DESCRIBE = ["what do you see", "what can you see", "what is that", "describe what",
                       "what's around", "what's visible", "look around"]
    VISION_NAVIGATE = ["go near", "go to the", "find the", "approach the"]

    if any(kw in user_message.lower() for kw in VISION_DESCRIBE):
        # Capture RGB frame and send to Gemini Vision
        frame_data = {"done": False, "b64": None}
        img_topic = roslibpy.Topic(client,
            "/ascamera/camera_publisher/rgb0/image_compressed",
            "sensor_msgs/CompressedImage")
        def on_frame(msg):
            frame_data["b64"] = msg.get("data", "")
            frame_data["done"] = True
        img_topic.subscribe(on_frame)
        for _ in range(30):
            if frame_data["done"]:
                break
            time.sleep(0.1)
        img_topic.unsubscribe()

        if frame_data["b64"]:
            from llm_client import call_llm_vision
            vision_result = call_llm_vision(
                "You are a thermal inspection robot. Describe what you see in this image "
                "in 2-3 sentences. Mention specific objects, their positions (left, center, right), "
                "and any notable features. Be concise and natural.",
                image_base64=frame_data["b64"])
            _publish_reply(client, vision_result, None, {}, user_message)
        else:
            _publish_reply(client, "I can't see anything right now — no camera feed.", None, {}, user_message)
        return

    # Navigation vision queries — use YOLO for spatial awareness
    vision_detections = latest_yolo_detections
    if any(kw in user_message.lower() for kw in VISION_NAVIGATE):
        scan_event.clear()
        roslibpy.Topic(client, "/yolo/scan_request", "std_msgs/String").publish(
            roslibpy.Message({"data": "scan"}))
        scan_event.wait(timeout=3.0)
        if scan_result.get("detections"):
            vision_detections = scan_result["detections"]

    # Build context with YOLO detections
    system_prompt = build_context(latest_state, last_action=last_action,
                                  yolo_detections=vision_detections)
    history = [{"role": e["role"], "content": e["content"]}
               for e in conversation_history[-(MAX_HISTORY_PAIRS * 2):]]

    llm_response = call_llm(system_prompt, user_message, history=history)
    display_text, action, parameters = parse_response(llm_response)

    # Fallback: if LLM didn't return an action, try to match user intent directly
    if action is None:
        msg_lower = user_message.lower().strip()
        DIRECT_COMMANDS = {
            "move forward": "move_forward", "go forward": "move_forward",
            "move backward": "move_backward", "go backward": "move_backward",
            "go back": "move_backward", "back up": "move_backward",
            "turn left": "turn_left", "turn right": "turn_right",
            "turn around": "turn_around", "stop": "pause", "pause": "pause",
            "resume": "resume", "go home": "return_home",
        }
        for phrase, act in DIRECT_COMMANDS.items():
            if phrase in msg_lower:
                action = act
                parameters = {}
                # Extract distance if present (e.g. "go forward 2m")
                import re
                dist_match = re.search(r'(\d+\.?\d*)\s*m', msg_lower)
                if dist_match:
                    parameters["distance"] = float(dist_match.group(1))
                print(f"[FALLBACK] Matched '{phrase}' -> {act}")
                break

    # Validate command
    is_movement = False
    if action is not None:
        valid, result = validate_command(action, parameters)
        print(f"[DEBUG] action={action} valid={valid} result={result}")
        if valid:
            roslibpy.Topic(client, "/validated_command", "std_msgs/String").publish(
                roslibpy.Message({"data": json.dumps(result)}))

            # Check the validated action (may have been normalized from shortcut)
            validated_action = result["action"]
            validated_params = result["parameters"]
            if validated_action in ("navigate_to", "move") and validated_params:
                is_movement = True
                lx, ly, az, dur = _compute_motion(validated_action, validated_params)

                # Show user message immediately, reply comes after movement
                conversation_history.append({
                    "role": "user", "content": user_message, "timestamp": time.time()
                })
                roslibpy.Topic(client, "/chat_history", "std_msgs/String").publish(
                    roslibpy.Message({"data": json.dumps(conversation_history)}))

                threading.Thread(
                    target=drive_and_reply,
                    args=(client, display_text, action, parameters, user_message,
                          lx, ly, az, dur),
                    daemon=True,
                ).start()
                print(f"[NAV] {action}: lx={lx:.2f} ly={ly:.2f} az={az:.2f} for {dur:.1f}s")

            last_action = {"action": action, "parameters": parameters, "reason": user_message}
            print(f"[CMD] {result}")
        else:
            print(f"[CMD] Rejected: {result}")

    # For non-movement actions: reply immediately
    if not is_movement:
        _publish_reply(client, display_text, action, parameters, user_message)


def main():
    client = roslibpy.Ros(host="172.20.10.2", port=9090)
    client.run()

    print(f"AI Interface ready — connected to robot at {ROSBRIDGE_URL}")

    # Robot state
    roslibpy.Topic(client, "/robot_state", "std_msgs/String").subscribe(
        lambda msg: on_robot_state(
            json.loads(msg["data"]) if isinstance(msg.get("data"), str) else msg
        ))

    # Chat input
    roslibpy.Topic(client, "/chat_input_request", "std_msgs/String").subscribe(
        lambda msg: on_chat_input(msg, client))

    # Auto-announce YOLO detections
    roslibpy.Topic(client, "/anomaly/detection", "std_msgs/String").subscribe(
        lambda msg: on_anomaly_detection(msg, client))

    # Clear announced detections when hotspots disappear
    roslibpy.Topic(client, "/thermal/hotspots", "std_msgs/String").subscribe(on_hotspots)

    # On-demand YOLO scan results
    roslibpy.Topic(client, "/yolo/scan_result", "std_msgs/String").subscribe(on_scan_result)

    # Explorer command publisher
    global _client_ref
    _client_ref = client

    # Explorer narration → show in chat
    def on_narration(msg):
        text = msg.get("data", "") if isinstance(msg, dict) else str(msg)
        if not text:
            return
        conversation_history.append({
            "role": "assistant", "content": f"[Explorer] {text}",
            "action": None, "parameters": {}, "timestamp": time.time(),
        })
        roslibpy.Topic(client, "/chat_history", "std_msgs/String").publish(
            roslibpy.Message({"data": json.dumps(conversation_history)}))

    roslibpy.Topic(client, "/explorer/narration", "std_msgs/String").subscribe(on_narration)

    try:
        while client.is_connected:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down AI Interface...")
    finally:
        # Safety: stop motors before disconnecting
        try:
            vel = roslibpy.Topic(client, "/robot/controller/cmd_vel", "geometry_msgs/Twist")
            vel.publish(roslibpy.Message({
                "linear": {"x": 0.0, "y": 0.0, "z": 0.0},
                "angular": {"x": 0.0, "y": 0.0, "z": 0.0},
            }))
            print("Motors stopped.")
        except Exception:
            pass
        client.terminate()


if __name__ == "__main__":
    main()
