import time

WHITELIST = [
    "navigate_to", "move", "investigate_hotspot", "return_home", "pause", "resume",
    # Shortcuts the small LLM often uses instead of move+direction
    "move_forward", "move_backward", "turn_left", "turn_right", "turn_around",
]

# Map shortcut actions to proper move actions
SHORTCUTS = {
    "move_forward": ("move", {"direction": "forward", "distance": 1.0}),
    "move_backward": ("move", {"direction": "backward", "distance": 1.0}),
    "turn_left": ("move", {"direction": "turn_left", "angle": 90}),
    "turn_right": ("move", {"direction": "turn_right", "angle": 90}),
    "turn_around": ("move", {"direction": "turn_left", "angle": 180}),
}
RATE_LIMIT_SEC = 2
MAP_BOUND = 20.0

_last_valid_time = 0.0


def validate_command(action: str, parameters: dict) -> tuple:
    """Validate an action + parameters pair.

    Returns (True, command_dict) or (False, reason_string).
    command_dict has keys "action" and "parameters".
    """
    global _last_valid_time

    if action not in WHITELIST:
        return False, f"Unknown action '{action}'. Allowed: {WHITELIST}"

    if not isinstance(parameters, dict):
        parameters = {}

    # Normalize shortcut actions to proper move actions
    if action in SHORTCUTS:
        action, default_params = SHORTCUTS[action]
        # Merge: user params override defaults
        merged = dict(default_params)
        merged.update(parameters)
        parameters = merged

    if action == "navigate_to":
        x = parameters.get("x")
        y = parameters.get("y")
        if x is None or y is None:
            return False, "navigate_to requires 'x' and 'y' parameters."
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            return False, "navigate_to 'x' and 'y' must be numbers."
        if not (-MAP_BOUND <= x <= MAP_BOUND and -MAP_BOUND <= y <= MAP_BOUND):
            return False, f"Coordinates out of bounds (must be between -{MAP_BOUND} and {MAP_BOUND})."

    now = time.time()
    if now - _last_valid_time < RATE_LIMIT_SEC:
        remaining = RATE_LIMIT_SEC - (now - _last_valid_time)
        return False, f"Rate limited. Try again in {remaining:.1f}s."

    _last_valid_time = now
    return True, {"action": action, "parameters": parameters}
