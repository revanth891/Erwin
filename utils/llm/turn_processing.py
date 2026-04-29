# utils/llm/turn_processing.py

"""
Per-turn conversation orchestration.

Builds the system prompt for the next turn (optionally pulling memory
from the vector DB), flushes any in-flight chunks, streams the LLM
response into the chunk queue, and persists the rolling/full chat
history. The single function `process_turn` is the heart of the loop.
"""

import time
import pygame
from datetime import datetime, timezone
from queue import Empty

from utils.llm.llm_utils import stream_llm_chunks

from utils.llm.chat_utils import (
    save_full_chat_history,
    build_rolling_history,
    save_rolling_history,
    save_full_chat_history_ai,
    build_rolling_history_ai,
    save_rolling_history_ai,
)
from utils.vector_db.vector_db_utils import update_system_message_with_context, add_exchange_to_vector_db


def flush_queue(q):
    """
    Flush all items in the given queue.
    """
    try:
        while True:
            q.get_nowait()
    except Empty:
        pass


def wait_until_idle(chunk_queue, audio_queue, check_interval=0.05):
    """
    Wait until:
      - Both the TTS chunk queue and the audio queue are empty, AND
      - pygame is not currently playing any audio.
    """
    while (
        not chunk_queue.empty()
        or not audio_queue.empty()
        or (pygame.mixer.get_init() and pygame.mixer.get_busy())
    ):
        time.sleep(check_interval)


def process_turn(
    user_input,
    chat_history,
    full_history,
    llm_config,
    chunk_queue,
    audio_queue,
    vector_db,
    base_system_message,
    flush=True,
    top_n=4,
    ai_id=None,
):
    """
    Process a conversation turn by:
      - Updating the LLM config’s system message (using context from vector DB if enabled).
      - Flushing the queues or waiting until the system is idle.
      - Streaming the LLM response and updating the conversation history.
      - Saving the updated conversation history (using AI‑specific functions if ai_id is provided).

    Args:
      user_input (str): The user’s message.
      chat_history (list): The rolling chat history.
      full_history (list): The full conversation history.
      llm_config (dict): The LLM configuration dictionary.
      chunk_queue (Queue): The queue used for sending TTS chunks.
      audio_queue (Queue): The audio queue.
      vector_db: The vector database instance.
      base_system_message (str): The base system message to use for this turn.
      flush (bool): If True, flush the queues; if False, wait until idle.
      top_n (int): The number of related context items to pull from the vector DB (if enabled).
      ai_id (optional): If provided, use AI‑specific conversation logging.

    Returns:
      list: The updated chat history.
    """
    # Rebuild the system prompt for this turn. With vector-DB memory we
    # inject the most-similar past turns; without it we just stamp the
    # current UTC time so the model knows when "now" is.
    if llm_config.get("USE_VECTOR_DB"):
        llm_config["system_message"] = update_system_message_with_context(
            user_input, base_system_message, vector_db, top_n=top_n
        )
    else:
        current_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S GMT")
        llm_config["system_message"] = (
            base_system_message + "\nThe current time and date is: " + current_time
        )

    # Cancel the previous turn if asked to (the default lets the user
    # interrupt mid-utterance), otherwise wait for the pipeline to drain.
    if flush:
        flush_queue(chunk_queue)
        flush_queue(audio_queue)
    else:
        wait_until_idle(chunk_queue, audio_queue)

    # Stop any audio still playing from the previous turn so we do not
    # talk over ourselves.
    if pygame.mixer.get_init():
        pygame.mixer.stop()

    # Stream the LLM response. `stream_llm_chunks` blocks until the
    # response is complete and the chunk queue has been drained.
    full_response = stream_llm_chunks(user_input, chat_history, chunk_queue, config=llm_config)

    # Append this turn to both the rolling and full histories.
    new_turn = {"input": user_input, "response": full_response}
    chat_history.append(new_turn)
    full_history.append(new_turn)

    # Persist. The `ai_id` branch keeps separate logs when the front-end
    # drives multiple personas in parallel.
    if ai_id is None:
        save_full_chat_history(full_history)
        updated_chat_history = build_rolling_history(full_history)
        save_rolling_history(updated_chat_history)
    else:
        save_full_chat_history_ai(ai_id, full_history)
        updated_chat_history = build_rolling_history_ai(ai_id, full_history)
        save_rolling_history_ai(ai_id, updated_chat_history)

    # Push the completed exchange into the vector store so it can be
    # retrieved on future turns.
    if llm_config.get("USE_VECTOR_DB"):
        add_exchange_to_vector_db(user_input, full_response, vector_db)

    return updated_chat_history
