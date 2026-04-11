import time
import requests
from config import GEMINI_API_KEY

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash:generateContent"
)

MAX_RETRIES = 3


def call_llm(system_prompt: str, user_message: str, history: list = None) -> str:
    """Send a chat request to Gemini and return the response text."""
    url = f"{GEMINI_URL}?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}

    contents = []
    if history:
        for entry in history:
            role = "user" if entry["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": entry["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_message}]})

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1024},
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=15)
            if resp.status_code == 429:
                wait = 2 ** attempt + 1
                print(f"[LLM] Rate limited, retrying in {wait}s ({attempt+1}/{MAX_RETRIES})")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except requests.exceptions.HTTPError:
            if resp.status_code != 429:
                print(f"[LLM] HTTP {resp.status_code}: {resp.text[:200]}")
                break
        except Exception as e:
            print(f"[LLM] Error: {e}")
            break

    return '{"message": "Having trouble connecting. Try again.", "action": null, "parameters": {}}'


def call_llm_vision(prompt: str, images: list = None,
                     image_base64: str = None, mime_type: str = "image/jpeg") -> str:
    """Send image(s) + text prompt to Gemini Vision.

    images: list of (base64_str, mime_type) tuples for multiple images
    image_base64: single image base64 (backward compatible)
    """
    url = f"{GEMINI_URL}?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}

    parts = [{"text": prompt}]
    if images:
        for img_b64, img_mime in images:
            parts.append({"inline_data": {"mime_type": img_mime, "data": img_b64}})
    elif image_base64:
        parts.append({"inline_data": {"mime_type": mime_type, "data": image_base64}})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 300},
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=20)
            if resp.status_code == 429:
                time.sleep(2 ** attempt + 1)
                continue
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except requests.exceptions.HTTPError:
            if resp.status_code != 429:
                print(f"[VISION] HTTP {resp.status_code}: {resp.text[:200]}")
                break
        except Exception as e:
            print(f"[VISION] Error: {e}")
            break

    return "Could not analyze the image."
