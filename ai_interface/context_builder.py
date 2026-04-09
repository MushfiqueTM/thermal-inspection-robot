def build_context(robot_state: dict, last_action: dict = None,
                  yolo_detections: list = None) -> str:
    """Build a concise system prompt from the robot's current state."""

    # Robot state summary
    state_text = "Robot state unknown."
    if robot_state:
        pos = robot_state.get("pos") or {}
        x = pos.get("x", "?") if isinstance(pos, dict) else "?"
        y = pos.get("y", "?") if isinstance(pos, dict) else "?"
        battery = robot_state.get("battery_pct") or robot_state.get("battery") or "?"
        status = robot_state.get("status", "unknown")
        hotspots = robot_state.get("hotspots") or []

        hotspot_text = "none"
        if hotspots:
            entries = [f"{h.get('temp_c', h.get('temperature', '?'))}°C" for h in hotspots[:3]]
            hotspot_text = ", ".join(entries)

        state_text = (
            f"Position: ({x}, {y}). Battery: {battery}%. Status: {status}. "
            f"Thermal hotspots: {hotspot_text}."
        )

    # Last action
    action_text = ""
    if last_action:
        action_text = f"\nLast action: {last_action.get('action')} — reason: {last_action.get('reason', '?')}"

    # Vision — compute actual angles from bounding box positions
    # USB camera ~60° horizontal FOV, 640px wide
    CAMERA_FOV_DEG = 60.0
    FRAME_WIDTH = 640
    vision_text = ""
    if yolo_detections:
        objects = []
        for d in yolo_detections[:5]:
            label = d.get("label", "?")
            conf = d.get("confidence", 0)
            bbox = d.get("bbox", [0, 0, 0, 0])
            mid_x = (bbox[0] + bbox[2]) / 2 if len(bbox) >= 4 else FRAME_WIDTH / 2
            # Angle from center: negative = left, positive = right
            offset_px = mid_x - (FRAME_WIDTH / 2)
            angle_deg = round(offset_px / FRAME_WIDTH * CAMERA_FOV_DEG)
            # Size estimate from bbox height (larger = closer)
            bbox_h = (bbox[3] - bbox[1]) if len(bbox) >= 4 else 0
            size = "close" if bbox_h > 300 else "medium distance" if bbox_h > 150 else "far"
            if angle_deg < -5:
                direction = f"{abs(angle_deg)}° to the left"
            elif angle_deg > 5:
                direction = f"{angle_deg}° to the right"
            else:
                direction = "straight ahead"
            objects.append(f"{label} ({direction}, {size})")
        vision_text = f"\nVisible objects: {', '.join(objects)}"

    return f"""You are the AI brain of a thermal inspection robot. You help the operator by executing commands and reporting what you detect.

{state_text}{action_text}{vision_text}

Respond with JSON only: {{"message": "your reply", "action": "action_or_null", "parameters": {{}}}}

Available actions:
- "move_forward" / "move_backward" — params: {{"distance": meters}}
- "turn_left" / "turn_right" — params: {{"angle": degrees}}
- "turn_around"
- "navigate_to" — params: {{"x": float, "y": float}}
- "pause" / "resume" / "return_home"
- null — just reply, no movement

Rules:
- Write messages in past tense after actions ("Turned left", "Moved forward 1 meter")
- Keep replies short and natural
- For vision questions, describe what's in the Visible objects list
- To approach a visible object: use the exact angle shown (e.g. "15° to the left" → turn_left 15°), then move_forward. If "straight ahead", just move_forward
- Output ONLY the JSON object, nothing else"""
