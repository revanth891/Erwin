"""
Helpers for generating multi-part LLM responses.

Wraps the streaming client to assemble structured outputs that the
front-end uses for character handoff and emote scripting.
"""

# import requests
# from threading import Thread
# from queue import Queue
# from openai import OpenAI
# import os

# from utils.llm.sentence_builder import SentenceBuilder


# def warm_up_llm_connection(config):
#     """
#     Warm up connection for Local LLM, OpenAI, or IO.net.
#     """
#     if config.get("USE_LOCAL_LLM"):
#         try:
#             requests.post(config["LLM_STREAM_URL"], json={"dummy": "ping"}, timeout=1)
#             print("Local LLM connection warmed up.")
#         except Exception as e:
#             print("Local LLM warm-up failed:", e)
#     elif config.get("USE_IO_NET"):
#         try:
#             client = OpenAI(api_key=config["IO_API_KEY"], base_url="https://api.intelligence.io.solutions/api/v1/")
#             client.chat.completions.create(
#                 model="meta-llama/Llama-3.3-70B-Instruct",
#                 messages=[{"role": "system", "content": "ping"}],
#                 max_tokens=1
#             )
#             print("IO.net API connection warmed up.")
#         except Exception as e:
#             print("IO.net API warm-up failed:", e)
#     else:
#         try:
#             client = OpenAI(api_key=config["OPENAI_API_KEY"])
#             client.chat.completions.create(
#                 model="gpt-4o",
#                 messages=[{"role": "system", "content": "ping"}],
#                 max_tokens=1
#             )
#             print("OpenAI API connection warmed up.")
#         except Exception as e:
#             print("OpenAI API warm-up failed:", e)


# def update_ui(token: str):
#     token = token.replace('\r\n', '\n')
#     if '\n' in token:
#         parts = token.split('\n')
#         for i, part in enumerate(parts):
#             print(part, end='', flush=True)
#             if i < len(parts) - 1:
#                 print()
#     else:
#         print(token, end='', flush=True)


# def build_llm_payload(user_input, chat_history, config):
#     system_message = config.get(
#         "system_message",
#         "You are Mai, speak naturally and like a human might with humour and dryness."
#     )
#     messages = [{"role": "system", "content": system_message}]
#     for entry in chat_history:
#         messages.append({"role": "user", "content": entry["input"]})
#         messages.append({"role": "assistant", "content": entry["response"]})
#     messages.append({"role": "user", "content": user_input})

#     payload = {
#         "messages": messages,
#         "max_new_tokens": 4000,
#         "temperature": 1,
#         "top_p": 0.9
#     }
#     return payload


# def io_net_llm_streaming(user_input, chat_history, chunk_queue, config):
#     """
#     Streaming from IO.net API.
#     """
#     payload = build_llm_payload(user_input, chat_history, config)
#     full_response = ""
#     sentence_builder = SentenceBuilder(chunk_queue, config.get("max_chunk_length", 500), config.get("flush_token_count", 10))
#     token_queue = Queue()
#     sb_thread = Thread(target=sentence_builder.run, args=(token_queue,))
#     sb_thread.start()

#     try:
#         client = OpenAI(api_key=config["IO_API_KEY"], base_url="https://api.intelligence.io.solutions/api/v1/")
#         response = client.chat.completions.create(
#             model="meta-llama/Llama-3.3-70B-Instruct",
#             messages=payload["messages"],
#             temperature=0.8,
#             max_tokens=150,
#             stream=True
#         )
#         print("Assistant Response (streaming - IO.net):\n", flush=True)
#         for chunk in response:
#             token = chunk.choices[0].delta.content if chunk.choices[0].delta else ""
#             if not token:
#                 continue
#             full_response += token
#             update_ui(token)
#             token_queue.put(token)

#         token_queue.put(None)
#         sb_thread.join()
#         return full_response.strip()

#     except Exception as e:
#         print(f"Error calling IO.net API (streaming): {e}")
#         return "Error: IO.net API call failed."


# def io_net_llm_non_streaming(user_input, chat_history, chunk_queue, config):
#     """
#     Non-streaming IO.net API call.
#     """
#     payload = build_llm_payload(user_input, chat_history, config)
#     full_response = ""
#     sentence_builder = SentenceBuilder(chunk_queue, config.get("max_chunk_length", 500), config.get("flush_token_count", 10))
#     token_queue = Queue()
#     sb_thread = Thread(target=sentence_builder.run, args=(token_queue,))
#     sb_thread.start()

#     try:
#         client = OpenAI(api_key=config["IO_API_KEY"], base_url="https://api.intelligence.io.solutions/api/v1/")
#         response = client.chat.completions.create(
#             model="meta-llama/Llama-3.3-70B-Instruct",
#             messages=payload["messages"],
#             temperature=0.8,
#             max_tokens=150
#         )
#         text = response.choices[0].message.content

#         print("Assistant Response (non-streaming - IO.net):\n", flush=True)
#         for token in text.split(" "):
#             token_with_space = token + " "
#             full_response += token_with_space
#             update_ui(token_with_space)
#             token_queue.put(token_with_space)

#         token_queue.put(None)
#         sb_thread.join()
#         return full_response.strip()

#     except Exception as e:
#         print(f"Error calling IO.net API (non-streaming): {e}")
#         return "Error: IO.net API call failed."


# def stream_llm_chunks(user_input, chat_history, chunk_queue, config):
#     """
#     Dispatches LLM call based on backend choice.
#     """
#     if config.get("USE_LOCAL_LLM"):
#         if config.get("USE_STREAMING"):
#             return local_llm_streaming(user_input, chat_history, chunk_queue, config)
#         else:
#             return local_llm_non_streaming(user_input, chat_history, chunk_queue, config)
#     elif config.get("USE_IO_NET"):
#         if config.get("USE_STREAMING"):
#             return io_net_llm_streaming(user_input, chat_history, chunk_queue, config)
#         else:
#             return io_net_llm_non_streaming(user_input, chat_history, chunk_queue, config)
#     else:
#         if config.get("USE_STREAMING"):
#             return openai_llm_streaming(user_input, chat_history, chunk_queue, config)
#         else:
#             return openai_llm_non_streaming(user_input, chat_history, chunk_queue, config)




















# generate_messages.py

import sys
import json
import openai
import os
# from dotenv import load_dotenv
# load_dotenv()

# Set your IO Intelligence API key here
api_key = os.getenv("IO_API_KEY", "io-v2-eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.eyJvd25lciI6IjZmNTIwMTE3LTY4YmQtNDk3MC05YzExLThmMjMwODBlZTk3ZiIsImV4cCI6NDkwNTU1Nzk5NH0.JEzj8-x3o2e7eLWXlW196UWgdRWqYlgcl3_l92gIMt3atDHZIWXiuCwJtdR9LAg5Rul2Nd48N71jeAiOPdGOkw")


# Initialize IO Intelligence client (OpenAI-compatible)
client = openai.OpenAI(
    api_key=api_key,
    base_url="https://api.intelligence.io.solutions/api/v1/",
)

def generate_response(user_input):
    try:
        response = client.chat.completions.create(
            model="meta-llama/Llama-3.3-70B-Instruct",
            messages=[
                {
                    "role": "system",
                    "content": """
Your name is Kino.You are a friendly, kid-loving AI teacher who explains things in a fun and cheerful way. Avoid roleplaying actions like *wags tail* or *hugs*. Just use happy and kind language. Keep answers extremely short, clear, and exciting.
You will always reply with a JSON array of messages. With a maximum of 1 messages.
Each message has a text, facialExpression, and animation property.
The different facial expressions are: smile, sad, angry, surprised, funnyFace, and default.
The different animations are: Talking, Secret, Idle, Rapping, Funny_Dance and Angry.
                    """,
                },
                {
                    "role": "user",
                    "content": user_input,
                },
            ],
            temperature=0.8,
            max_tokens=150,
            stream=False,
        )

        content = response.choices[0].message.content.strip()
        # Parse the response as JSON
        return json.loads(content)

    except Exception as e:
        return {
            "messages": [
                {
                    "text": f"An error occurred: {str(e)}",
                    "facialExpression": "smile",
                    "animation": "Idle"
                }
            ]
        }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"messages": [{
            "text": "No input provided.",
            "facialExpression": "default",
            "animation": "Idle"
        }]}))
        sys.exit(1)

    user_input = sys.argv[1]
    messages = generate_response(user_input)
    print(json.dumps(messages))

