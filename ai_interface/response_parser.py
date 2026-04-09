import json
import re


def parse_response(llm_response: str) -> tuple:
    """Parse the structured JSON response from the LLM.

    Expected format: {"message": "...", "action": "...|null", "parameters": {...}}

    Returns (display_text, action, parameters) where:
    - display_text is the "message" field
    - action is the action string or None
    - parameters is the parameters dict or {}
    """
    parsed = _extract_json(llm_response)

    if parsed is None:
        # Fallback: treat entire response as display text, no command
        return llm_response.strip(), None, {}

    message = parsed.get("message", llm_response.strip())
    action = parsed.get("action")  # None if null or missing
    parameters = parsed.get("parameters", {}) or {}

    return message, action, parameters


def _extract_json(text: str) -> dict | None:
    """Try to extract a JSON object from the LLM response."""
    # Try parsing the whole response as JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try fenced ```json ... ``` (greedy to capture nested braces)
    fenced = re.search(r"```json\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Try bare {...} — match outermost braces
    bare = re.search(r"\{.*\}", text, re.DOTALL)
    if bare:
        try:
            return json.loads(bare.group(0))
        except json.JSONDecodeError:
            pass

    return None
