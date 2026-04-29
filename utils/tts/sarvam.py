"""
Sarvam TTS client.

Alternative cloud TTS for Indian languages, conforming to the same
WAV-bytes contract as the other providers.
"""

import requests
import base64
import os

SARVAM_API_KEY = "sk_5dsfpoc0_vkDEO53YKuXAP9bf1cq3DPyZ"
SARVAM_API_URL = "https://api.sarvam.ai/text-to-speech"

def sarvam_tts(text, message_index, speaker="hitesh", lang_code="en-IN"):
    headers = {
        "api-subscription-key": SARVAM_API_KEY,
        "Content-Type": "application/json"
    }

    payload = {
        "text": text,
        "target_language_code": lang_code,
        "speaker": speaker
    }

    response = requests.post(SARVAM_API_URL, headers=headers, json=payload)
    response.raise_for_status()

    json_response = response.json()
    base64_audio = json_response["audios"][0] if isinstance(json_response["audios"], list) else json_response["audios"]

    if not base64_audio:
        raise ValueError("No audio data found in response")

    audio_bytes = base64.b64decode(base64_audio)

    os.makedirs("audios", exist_ok=True)
    wav_file = f"./audios/message_{message_index}.wav"

    with open(wav_file, "wb") as f:
        f.write(audio_bytes)

    return wav_file

# Example usage
if __name__ == "__main__":
    wav_path = sarvam_tts("Hello, this is Sarvam TTS!", message_index=1)
    print("WAV saved at:", wav_path)
