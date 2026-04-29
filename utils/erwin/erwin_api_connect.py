"""
HTTP client for the audio-to-face backend.

Sends raw audio bytes to `/audio_to_blendshapes` and parses the
returned JSON into a list of per-frame blendshape vectors.
"""

import requests
import json
from config import ERWIN_API_KEY, ERWIN_REMOTE_URL, ERWIN_LOCAL_URL

def send_audio_to_erwin(audio_bytes, use_local=True):
    try:
        # Use the local or remote URL depending on the flag
        url = ERWIN_LOCAL_URL if use_local else ERWIN_REMOTE_URL
        headers = {}
        if not use_local:
            headers["API-Key"] = ERWIN_API_KEY

        response = post_audio_bytes(audio_bytes, url, headers)
        response.raise_for_status()  
        json_response = response.json()
        return parse_blendshapes_from_json(json_response)

    except requests.exceptions.RequestException as e:
        print(f"Request error: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        return None

def validate_audio_bytes(audio_bytes):
    return audio_bytes is not None and len(audio_bytes) > 0

def post_audio_bytes(audio_bytes, url, headers):
    headers["Content-Type"] = "application/octet-stream"
    response = requests.post(url, headers=headers, data=audio_bytes)
    return response

def parse_blendshapes_from_json(json_response):
    blendshapes = json_response.get("blendshapes", [])
    facial_data = []

    for frame in blendshapes:
        frame_data = [float(value) for value in frame]
        facial_data.append(frame_data)

    return facial_data
