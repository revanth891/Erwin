"""
Dispatch layer between text chunks and audio bytes.

Reads chunks off `chunk_queue`, calls the configured TTS engine
(local Kokoro, ElevenLabs, or a combined audio + blendshapes
endpoint), pairs the resulting audio with face frames from the
ML backend, and pushes (audio_bytes, facial_data) tuples onto
`audio_queue` for playback.
"""

from utils.erwin.multi_part_return import get_tts_with_blendshapes
from utils.erwin.erwin_api_connect import send_audio_to_erwin
from utils.tts.local_tts import call_local_tts 
from utils.tts.eleven_labs import get_elevenlabs_audio
import string

def tts_worker(chunk_queue, audio_queue, USE_LOCAL_AUDIO=True, VOICE_NAME=None, USE_COMBINED_ENDPOINT=False):
    """
    Processes text chunks from chunk_queue.
    
    When USE_COMBINED_ENDPOINT is True, a single API call retrieves both audio and blendshapes.
    Otherwise, the worker generates audio using either local TTS or ElevenLabs (based on USE_LOCAL_AUDIO)
    and then retrieves facial data separately.
    
    The results (audio_bytes, facial/blendshape data) are enqueued into audio_queue.
    
    Parameters:
      - chunk_queue: Queue holding text chunks.
      - audio_queue: Queue where the (audio_bytes, facial_data) tuple is enqueued.
      - USE_LOCAL_AUDIO (bool): If True, use local TTS. If False, use ElevenLabs.
      - VOICE_NAME (str): Voice name to use for ElevenLabs TTS.
      - USE_COMBINED_ENDPOINT (bool): If True, use the combined TTS+blendshapes endpoint.
    """
    while True:
        chunk = chunk_queue.get()
        # Sentinel value -- shut the worker down.
        if chunk is None:
            break

        # Skip empty / punctuation-only chunks; the LLM occasionally emits
        # bare commas or trailing whitespace which the TTS would render
        # as a long awkward silence.
        if not chunk.strip() or all(c in string.punctuation or c.isspace() for c in chunk):
            chunk_queue.task_done()
            continue

        if USE_COMBINED_ENDPOINT:
            # Single round trip -- the local Kokoro server returns the
            # audio and the blendshapes from one HTTP call.
            audio_bytes, blendshapes = get_tts_with_blendshapes(chunk, VOICE_NAME)
            if audio_bytes and blendshapes:
                audio_queue.put((audio_bytes, blendshapes))
            else:
                print("[tts_bridge] Combined endpoint returned nothing for chunk:", chunk)
        else:
            # Two-step path: synthesise audio first, then send it to the
            # audio-to-face backend for blendshapes.
            if USE_LOCAL_AUDIO:
                audio_bytes = call_local_tts(chunk)
            else:
                audio_bytes = get_elevenlabs_audio(chunk, VOICE_NAME)

            if audio_bytes:
                facial_data = send_audio_to_erwin(audio_bytes)
                if facial_data:
                    audio_queue.put((audio_bytes, facial_data))
                else:
                    print("[tts_bridge] Audio-to-face backend returned nothing for chunk:", chunk)
            else:
                print("[tts_bridge] TTS generation failed for chunk:", chunk)

        chunk_queue.task_done()
