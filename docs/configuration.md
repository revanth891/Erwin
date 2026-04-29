# Configuration Reference

All system-wide flags live in [`config.py`](../config.py). The same flags are documented inline next to their definitions; this file is a flat reference.

## LLM

| Flag | Default | Effect |
|---|---|---|
| `USE_LOCAL_LLM` | `True` | When `True`, the LLM client posts to `LLM_API_URL` / `LLM_STREAM_URL` instead of OpenRouter. |
| `USE_STREAMING` | `True` | Stream tokens from the LLM. Disabling this raises first-chunk latency but produces a single-shot response. |
| `LLM_API_URL` | `http://127.0.0.1:5050/generate_llama` | Non-streaming endpoint for a local Llama server. |
| `LLM_STREAM_URL` | `http://127.0.0.1:5050/generate_stream` | Streaming endpoint for a local Llama server. |
| `OPENAI_API_KEY` | `OPENAI_API_KEY` env var | Used only when wired up to OpenAI directly (not the default path). |
| `OPENROUTER_API_KEY` | `OPENROUTER_API_KEY` env var | Authentication for the cloud LLM. |
| `OPENROUTER_MODEL` | `tencent/hy3-preview:free` | Any model exposed by OpenRouter. |
| `MAX_CHUNK_LENGTH` | `500` | Hard cap on a single TTS chunk in characters. |
| `FLUSH_TOKEN_COUNT` | `300` | Token threshold for emitting a chunk even without sentence-ending punctuation. |
| `BASE_SYSTEM_MESSAGE` | `"You are Mai, be nice."` | Persona prompt prefixed to every turn. The runtime appends the current UTC timestamp before passing it to the LLM. |

## TTS

| Flag | Default | Effect |
|---|---|---|
| `DEFAULT_VOICE_NAME` | `"George"` | Voice name selected on the cloud TTS provider. |
| `USE_LOCAL_AUDIO` | `False` | When `True`, the TTS bridge calls `LOCAL_TTS_URL` instead of ElevenLabs. |
| `LOCAL_TTS_URL` | `http://127.0.0.1:8000/generate_speech` | Endpoint for a local TTS server (e.g. Kokoro). |
| `USE_COMBINED_ENDPOINT` | `False` | When `True`, the TTS call also returns blendshapes in one round trip via `TTS_WITH_BLENDSHAPES_REALTIME_API`. Saves one network hop. |
| `TTS_WITH_BLENDSHAPES_REALTIME_API` | `http://127.0.0.1:8000/synthesize_and_blendshapes` | Combined endpoint URL. |

## Audio-to-face backend

| Flag | Default | Effect |
|---|---|---|
| `ERWIN_LOCAL_URL` | `http://127.0.0.1:5000/audio_to_blendshapes` | Where the front-end posts WAV bytes to receive blendshapes. |
| `ERWIN_REMOTE_URL` | `https://api.erwin.info/audio_to_blendshapes` | Reserved; ignore unless you wire up a remote backend. |
| `ERWIN_API_KEY` | placeholder | Reserved; ignore unless you wire up a remote backend. |

## Optional features

| Flag | Default | Effect |
|---|---|---|
| `ENABLE_EMOTE_CALLS` | `False` | When `True`, sends `startspeaking` / `stopspeaking` over a side socket to drive Unreal body animation. Requires a listener on `EMOTE_SERVER_ADDRESS:EMOTE_SERVER_PORT`. |
| `EMOTE_SERVER_ADDRESS` | `127.0.0.1` | Where to send body emotes. |
| `EMOTE_SERVER_PORT` | `7777` | Body emote port. |
| `TRANSCRIPTION_SERVER_URL` | `http://127.0.0.1:6969/transcribe` | Used by the (optional) voice-input pathway. |

## Memory / vector DB

| Flag | Default | Effect |
|---|---|---|
| `USE_VECTOR_DB` | `False` | When `True`, the conversation loop retrieves the top-*k* most similar past turns and adds them to the system prompt. |
| `USE_OPENAI_EMBEDDING` | `False` | Toggle between local and OpenAI embeddings. |
| `EMBEDDING_LOCAL_SERVER_URL` | `http://127.0.0.1:7070/get_embedding` | Local embeddings endpoint. |
| `EMBEDDING_OPENAI_MODEL` | `text-embedding-3-small` | OpenAI embedding model used when `USE_OPENAI_EMBEDDING = True`. |
| `LOCAL_EMBEDDING_SIZE` | `768` | Dimension of the local embeddings. |
| `OPENAI_EMBEDDING_SIZE` | `1536` | Dimension of the OpenAI embeddings. |

## Backend internals

The audio-to-face backend reads its own configuration from a `config` dictionary at the top of [`erwin_all_in_one.py`](../erwin_all_in_one.py):

| Key | Default | Effect |
|---|---|---|
| `sr` | `88200` | Sample rate the audio is resampled to before feature extraction. |
| `frame_rate` | `60` | Output frame rate (must match the LiveLink playback loop). |
| `hidden_dim` | `1024` | Width of every Transformer block. |
| `n_layers` | `8` | Number of encoder and decoder layers each. |
| `num_heads` | `16` | Multi-head attention heads per block. |
| `dropout` | `0.0` | Used at training time only. |
| `output_dim` | `68` | Per-frame output: 51 ARKit + 9 head/eye + 7 emotion logits. |
| `input_dim` | `256` | Concatenated MFCC + delta + delta-delta + autocorrelation features. |
| `frame_size` | `128` | Window size used for chunked inference. |
| `use_half_precision` | `False` | When `True` and CUDA is available, the model is moved to `float16`. Halves VRAM. |
