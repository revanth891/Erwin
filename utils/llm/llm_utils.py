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
    """
    Dummy warm-up for OpenRouter API.
    """
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key = config.get("OPENROUTER_API_KEY", "YOUR-OPENROUTER-KEY-HERE"),
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "http://localhost:5000",
                "X-Title": "Erwin",
            }
        )
        # Small request to warm up
        client.chat.completions.create(
            model=config.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct"),
            messages=[{"role": "system", "content": "ping"}],
            max_tokens=1,
            stream=False
        )
        print("OpenRouter API connection warmed up.")
    except Exception as e:
        print("Warm-up failed:", e)

# -------------------------
# Helper: Print tokens to UI
# -------------------------
def update_ui(token: str):
    """
    Immediately update the UI with the token.
    This version checks for newline characters and prints them so that
    line breaks and paragraphs are preserved.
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
    """
    Build payload for OpenRouter LLM.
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
    """
    Stream tokens from OpenRouter.
    """
    payload = build_llm_payload(user_input, chat_history, config)
    full_response = ""
    sentence_builder = SentenceBuilder(chunk_queue, config.get("max_chunk_length", 500), config.get("flush_token_count", 10))
    token_queue = Queue()
    sb_thread = Thread(target=sentence_builder.run, args=(token_queue,))
    sb_thread.start()

    client = OpenAI(
        api_key = config.get("OPENROUTER_API_KEY", "YOUR-OPENROUTER-KEY-HERE"),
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
        for chunk in response:
            token = chunk.choices[0].delta.content if chunk.choices[0].delta else ""
            if not token:
                continue
            full_response += token
            update_ui(token)
            token_queue.put(token)

        token_queue.put(None)
        sb_thread.join()
        return full_response.strip()

    except Exception as e:
        print(f"Error calling OpenRouter API (streaming): {e}")
        return "Error: OpenRouter API call failed."

def openrouter_non_streaming(user_input, chat_history, chunk_queue, config):
    """
    Call OpenRouter without streaming.
    """
    payload = build_llm_payload(user_input, chat_history, config)
    full_response = ""
    sentence_builder = SentenceBuilder(chunk_queue, config.get("max_chunk_length", 500), config.get("flush_token_count", 10))
    token_queue = Queue()
    sb_thread = Thread(target=sentence_builder.run, args=(token_queue,))
    sb_thread.start()

    client = OpenAI(
        api_key = config.get("OPENROUTER_API_KEY", "YOUR-OPENROUTER-KEY-HERE"),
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
    """
    Single dispatcher for OpenRouter API.
    """
    if config.get("USE_STREAMING", True):
        return openrouter_streaming(user_input, chat_history, chunk_queue, config)
    else:
        return openrouter_non_streaming(user_input, chat_history, chunk_queue, config)
