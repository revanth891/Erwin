# utils/audio_face_workers.py

"""
Worker that pulls (audio, facial_data) tuples off `audio_queue` and
drives synchronised playback.

Sends the optional `startspeaking`/`stopspeaking` body emotes,
delegates the actual frame streaming to `run_audio_animation`, and
honours back-pressure so the queue cannot run dry mid-utterance.
"""

import os
from threading import Lock

from utils.generated_runners import run_audio_animation
from utils.files.file_utils import save_generated_data_from_wav
from utils.erwin.erwin_api_connect import send_audio_to_erwin
from utils.audio.play_audio import read_audio_file_as_bytes
from utils.emote_sender.send_emote import EmoteConnect

# Reserved for future cross-thread synchronisation; currently unused
# because each worker owns its own queue.
queue_lock = Lock()


def audio_face_queue_worker(audio_face_queue, py_face, socket_connection,
                            default_animation_thread, enable_emote_calls=True):
    """Long-lived consumer for `audio_queue`.

    Pulls (audio_bytes, facial_data) tuples off the queue and ships them
    to `run_audio_animation`, which plays the audio and streams the face
    frames over LiveLink in lock-step. Wraps the run with optional
    `startspeaking`/`stopspeaking` emote pulses so the body animation in
    Unreal can react to the start and end of an utterance.

    A `None` sentinel on the queue triggers a graceful shutdown.
    """
    speaking = False
    while True:
        item = audio_face_queue.get()
        # Sentinel value -- the application is shutting down.
        if item is None:
            audio_face_queue.task_done()
            break

        # Fire the body-language "started speaking" emote on the first
        # chunk of an utterance only.
        if not speaking and enable_emote_calls:
            EmoteConnect.send_emote("startspeaking")
            speaking = True

        audio_bytes, facial_data = item
        run_audio_animation(audio_bytes, facial_data, py_face,
                            socket_connection, default_animation_thread)
        audio_face_queue.task_done()

        # Once the queue empties, signal that the speaker has finished so
        # the body animation can return to idle.
        if speaking and audio_face_queue.empty() and enable_emote_calls:
            EmoteConnect.send_emote("stopspeaking")
            speaking = False


def log_timing_worker(log_queue):
    """Background printer for timing diagnostics.

    Useful when measuring per-stage latency: other parts of the pipeline
    push pre-formatted log lines here instead of calling `print` directly,
    avoiding interleaved output across threads.
    """
    while True:
        try:
            log_entry = log_queue.get()
            if log_entry is None:
                break
            print(log_entry)
        except Exception as e:
            print(f"Logging error: {e}")


def process_wav_file(wav_file, py_face, socket_connection, default_animation_thread):
    """One-shot helper for replaying a WAV file as audio + face animation.

    Reads the file from disk, queries the audio-to-face backend for
    blendshapes, plays both back synchronously, and persists the result
    to the `generated/` directory for later inspection. Used by the
    offline replay tooling, not by the live conversation loop.
    """
    if not os.path.exists(wav_file):
        print(f"File {wav_file} does not exist.")
        return

    audio_bytes = read_audio_file_as_bytes(wav_file)
    if audio_bytes is None:
        print(f"Failed to read {wav_file}")
        return

    # Round-trip through the audio-to-face backend.
    blendshapes = send_audio_to_erwin(audio_bytes)
    if blendshapes is None:
        print("Failed to get blendshapes from the API.")
        return

    # Play and persist.
    run_audio_animation(wav_file, blendshapes, py_face, socket_connection,
                        default_animation_thread)
    save_generated_data_from_wav(wav_file, blendshapes)
    print("Processing completed successfully.")


