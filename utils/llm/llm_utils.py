"""
OpenAI-compatible streaming LLM client used by ERWIN.

Provides streaming and non-streaming entry points that talk to
OpenRouter (or any OpenAI-protocol endpoint). Tokens are forwarded to
a `SentenceBuilder` which batches them into chunks consumable by the
TTS bridge.
"""

import os
import json
from threading import Thread
from queue import Queue
from openai import OpenAI  # OpenAI-compatible client

from utils.llm.sentence_builder import SentenceBuilder

def warm_up_llm_connection(config):
    """Issue a tiny request to OpenRouter so the first real turn is fast.

    The first connection to OpenRouter incurs DNS, TLS handshake and any
    cold-start latency on the provider side. Doing a 1-token throwaway
    call at boot time amortises that out of the first user turn.
    """
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=config.get("OPENROUTER_API_KEY", "YOUR-OPENROUTER-KEY-HERE"),
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "http://localhost:5000",
                "X-Title": "Erwin",
            }
        )
        # 1-token completion -- just enough to open the connection.
        client.chat.completions.create(
            model=config.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct"),
            messages=[{"role": "system", "content": "ping"}],
            max_tokens=1,
            stream=False
        )
        print("OpenRouter API connection warmed up.")
    except Exception as e:
        print("Warm-up failed:", e)


def update_ui(token: str):
    """Print a streamed token while preserving newlines.

    The default print(..., end='', flush=True) collapses CRLF/LF, which
    looks ugly for multi-paragraph responses. This helper splits on
    newlines so paragraph breaks survive.
    """
    token = token.replace('\r\n', '\n')
    if '\n' in token:
        parts = token.split('\n')
        for i, part in enumerate(parts):
            print(part, end='', flush=True)
            if i < len(parts) - 1:
                print()
    else:
        print(token, end='', flush=True)


def build_llm_payload(user_input, chat_history, config):
    """Construct the OpenAI-format `messages` payload for one turn.

    `chat_history` is the rolling context kept by `chat_utils`; each entry
    is replayed as a (user, assistant) message pair, with the new user
    input appended at the end.
    """
    system_message = config.get(
        "system_message",
        "You are Mai, speak naturally and like a human might with humour and dryness."
    )
    messages = [{"role": "system", "content": system_message}]
    for entry in chat_history:
        messages.append({"role": "user", "content": entry["input"]})
        messages.append({"role": "assistant", "content": entry["response"]})
    messages.append({"role": "user", "content": user_input})

    payload = {
        "messages": messages,
        "max_tokens": 1000,
        "temperature": 1,
        "top_p": 0.9
    }
    return payload


def openrouter_streaming(user_input, chat_history, chunk_queue, config):
    """Stream tokens from OpenRouter into the chunk queue.

    Tokens are forwarded into a `SentenceBuilder` running on a side
    thread; the builder is what actually batches them into TTS-ready
    chunks and pushes those onto `chunk_queue`. We block until both the
    LLM stream finishes and the builder drains.
    """
    payload = build_llm_payload(user_input, chat_history, config)
    full_response = ""

    # SentenceBuilder runs on its own thread; we feed it tokens through
    # `token_queue` and signal completion with a `None` sentinel.
    sentence_builder = SentenceBuilder(
        chunk_queue,
        config.get("max_chunk_length", 500),
        config.get("flush_token_count", 10),
    )
    token_queue = Queue()
    sb_thread = Thread(target=sentence_builder.run, args=(token_queue,))
    sb_thread.start()

    client = OpenAI(
        api_key=config.get("OPENROUTER_API_KEY", "YOUR-OPENROUTER-KEY-HERE"),
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost:5000",
            "X-Title": "Erwin",
        }
    )
    model = config.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")

    try:
        response = client.chat.completions.create(
            model=model,
            messages=payload["messages"],
            max_tokens=payload["max_tokens"],
            temperature=payload["temperature"],
            top_p=payload["top_p"],
            stream=True
        )
        print("Assistant Response (streaming - OpenRouter):\n", flush=True)
        # Consume tokens as they arrive; mirror them to the terminal and
        # forward to the SentenceBuilder.
        for chunk in response:
            token = chunk.choices[0].delta.content if chunk.choices[0].delta else ""
            if not token:
                continue
            full_response += token
            update_ui(token)
            token_queue.put(token)

        # Tell the builder no more tokens are coming and wait for it to
        # finish flushing whatever was in flight.
        token_queue.put(None)
        sb_thread.join()
        return full_response.strip()

    except Exception as e:
        print(f"Error calling OpenRouter API (streaming): {e}")
        return "Error: OpenRouter API call failed."


def openrouter_non_streaming(user_input, chat_history, chunk_queue, config):
    """Non-streaming variant -- waits for the full response, then plays.

    Slower per-turn than the streaming path but useful when debugging
    because the model output appears all at once.
    """
    payload = build_llm_payload(user_input, chat_history, config)
    full_response = ""
    sentence_builder = SentenceBuilder(
        chunk_queue,
        config.get("max_chunk_length", 500),
        config.get("flush_token_count", 10),
    )
    token_queue = Queue()
    sb_thread = Thread(target=sentence_builder.run, args=(token_queue,))
    sb_thread.start()

    client = OpenAI(
        api_key=config.get("OPENROUTER_API_KEY", "YOUR-OPENROUTER-KEY-HERE"),
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost:5000",
            "X-Title": "Erwin",
        }
    )
    model = config.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")

    try:
        response = client.chat.completions.create(
            model=model,
            messages=payload["messages"],
            max_tokens=payload["max_tokens"],
            temperature=payload["temperature"],
            top_p=payload["top_p"],
            stream=False
        )
        text = response.choices[0].message.content

        print("Assistant Response (non-streaming - OpenRouter):\n", flush=True)
        # Fake-stream the response one whitespace-separated token at a
        # time so the SentenceBuilder still sees something resembling the
        # streaming protocol.
        tokens = text.split(" ")
        for token in tokens:
            token_with_space = token + " "
            full_response += token_with_space
            update_ui(token_with_space)
            token_queue.put(token_with_space)

        token_queue.put(None)
        sb_thread.join()
        return full_response.strip()

    except Exception as e:
        print(f"Error calling OpenRouter API (non-streaming): {e}")
        return "Error: OpenRouter API call failed."


def stream_llm_chunks(user_input, chat_history, chunk_queue, config):
    """Dispatch to the streaming or non-streaming OpenRouter path."""
    if config.get("USE_STREAMING", True):
        return openrouter_streaming(user_input, chat_history, chunk_queue, config)
    else:
        return openrouter_non_streaming(user_input, chat_history, chunk_queue, config)
