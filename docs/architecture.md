# Architecture

This document describes the runtime architecture of ERWIN in detail. It is the technical companion to the high-level [`README.md`](../README.md). The accompanying report (`erwin_report.pdf`) renders the same content with diagrams.

## Two cooperating processes

ERWIN runs as two processes on the same machine.

### Application layer — `erwin_app.py`

Hosts the user interface, the LLM client, the TTS bridge, the LiveLink streamer, and the conversation history. All long-lived state — queues, sockets, threads — lives inside this process. On launch, the application calls `subprocess.Popen([sys.executable, "erwin_all_in_one.py"])` to spin up the ML backend before initialising its own queues, so the user only ever runs one command.

### ML backend — `erwin_all_in_one.py`

A single-file Flask service bound to `127.0.0.1:5000`. It owns the audio-to-face Seq2Seq Transformer and exposes a single route, `POST /audio_to_blendshapes`, which accepts raw audio bytes (typically WAV) and returns a JSON list of 68-dimensional blendshape vectors at 60 frames per second.

Keeping the ML model in its own process means the Python GIL never serialises model inference with the front-end's queues, and a CUDA fault never tears down the user interface. It also means you can replace the backend with a remote service (the `ERWIN_REMOTE_URL` flag) without touching anything else.

## Two queues

Inside the application, work flows through two thread-safe queues.

| Queue | Producer | Consumer | Item shape |
|---|---|---|---|
| `chunk_queue` | `SentenceBuilder` (the LLM streaming thread) | `tts_worker` | `str` — a small chunk of text |
| `audio_queue` | `tts_worker` (after audio + blendshape calls) | `audio_face_worker` | `(audio_bytes, [[float; 68]])` |

Each consumer is a long-lived thread that calls `queue.get()` and blocks until work appears. The result is that the slow stages of the pipeline overlap: while the user is hearing chunk *n* play, the TTS bridge is already synthesising chunk *n+1* and the audio-to-face backend is predicting its facial frames.

## Lifecycle of a single turn

```
user enter ──▶ turn_processing.process_turn
                  │
                  ├── flush queues, stop pygame
                  ├── stream_llm_chunks ──▶ chunk_queue   ▶ tts_worker
                  │                                          │
                  │                          POST audio ──▶ Flask backend
                  │                                          │  60 FPS blendshapes
                  │                          (audio, frames) ◀┘
                  │                                          │
                  │                                          ▼
                  │                                       audio_queue
                  │                                          │
                  │                                          ▼
                  │                                    audio_face_worker
                  │                                          │
                  │                       ┌──────────────────┼───────────────────┐
                  │                       ▼                  ▼                   ▼
                  │                  pygame audio       LiveLink UDP       emote socket
                  │                                       (Unreal)          (Unreal body)
                  └── append turn to history, persist
```

The `flush` flag in `process_turn` decides whether starting a new turn cancels the previous one (true, the default — lets the user interrupt naturally) or waits for it to finish (`wait_until_idle`).

## Threading topology

Five long-lived threads inside the application process:

1. **Tkinter UI thread** — main thread. Captures input, never blocks.
2. **LLM streaming thread** — spawned per turn, returns once the response is fully streamed and the chunk queue has been drained.
3. **TTS worker** — a single long-lived thread (`tts_bridge.tts_worker`) that pulls chunks off `chunk_queue`, calls TTS, optionally calls the audio-to-face backend, and pushes the result onto `audio_queue`.
4. **Audio-face worker** — a single long-lived thread (`audio_face_workers.audio_face_queue_worker`) that pulls `(audio, frames)` tuples and orchestrates synchronised playback.
5. **Default-animation thread** — a single long-lived thread that drives the idle face whenever the audio-face worker is silent.

The ML backend is in its own process, so its inference does not contend with these threads for the GIL.

## Audio-to-face inference

When the TTS bridge has produced WAV bytes for a chunk it does an HTTP POST to `/audio_to_blendshapes`. The backend, in order:

1. **Decodes** the bytes with `librosa.load` into a 1-D float array.
2. **Resamples** to 88 200 Hz and normalises to peak = 1.
3. **Frames** the audio at 60 FPS with 50 % overlap and a Hann window.
4. **Extracts features per frame** —
   - 23 MFCC coefficients with first and second derivatives (= 69 dims) — the timbral / phonetic fingerprint of the frame.
   - 187 normalised autocorrelation coefficients — the pitch / rhythm signature.
5. **Halves the frame rate** by pairwise mean to land on the model's expected 60 FPS input.
6. **Concatenates** to a 256-dim feature vector per frame.
7. **Chunks** the feature stream into 128-frame windows with 32 frames of overlap.
8. **Runs the model** on each window. The output is a 68-dim blendshape vector per frame.
9. **Blends overlapping windows** linearly across the 32-frame seam to remove discontinuities.
10. **Eases** the first 0.1 s and the last 0.2 s of speech.
11. **Zeros** the indices that should be driven by the idle layer (eye blinks, head pose) so the speaking face cleanly composites on top of the idle stream.

## Model architecture

The model is a Seq2Seq Transformer with the following dimensions:

| Stage | Layers | Heads | Hidden dim | Notes |
|---|---|---|---|---|
| Input | — | — | 256 | per-frame audio features |
| Embedding | 1 | — | 1024 | linear projection |
| Encoder | 8 | 16 | 1024 | self-attention with Rotary Positional Embeddings (RoPE) |
| Decoder | 8 | 16 | 1024 | self-attention + cross-attention over encoder memory |
| Output | 1 | — | 68 | linear projection to blendshape space |

The 68 output dimensions partition as:

- `0-50` — 51 ARKit blendshapes (eyes, jaw, mouth, brows, cheeks, nose, tongue)
- `52-60` — 9 head and eye-pose values
- `61-67` — 7 emotion logits, used downstream by the body-emote system but **not** sent over LiveLink

The pretrained weights come from ConvAI's open NEUROSYNC release (MIT). A clean re-implementation of the same architecture lives in `utils/model/model.py` and is the version to retrain from scratch.

## LiveLink streaming

Unreal Engine's *Live Link Face* expects a fixed-size UDP packet carrying a header, frame and sub-frame numbers, and 61 blendshape values plus head/eye pose. The wire format is implemented in [`livelink/connect/pylivelinkface.py`](../livelink/connect/pylivelinkface.py).

The streamer, in [`livelink/send_to_unreal.py`](../livelink/send_to_unreal.py), pre-encodes every frame of the chunk before playback starts. This shifts CPU work out of the time-critical loop; the loop body becomes:

```python
expected_t = frame_index / 60.0
elapsed    = time.time() - start_time
if elapsed < expected_t:
    time.sleep(expected_t - elapsed)
elif elapsed > expected_t + 1/60:
    continue        # we're late, skip this frame
socket.sendall(packet)
```

Anchoring each frame's deadline to the start of playback (rather than sleeping for a fixed 16.67 ms) prevents drift over long utterances.

## Latency

The latency-critical path is the time from the user pressing **Enter** to the first audio sample playing. By streaming the LLM and starting TTS as soon as the first chunk is ready, this latency is dominated by the TTS engine rather than by any single end-to-end operation.

Indicative per-chunk numbers on a development machine:

| Stage | Latency |
|---|---|
| LLM stream → first chunk | ~300 ms |
| TTS synthesis | ~450 ms |
| Audio → blendshapes | ~180 ms |
| LiveLink first packet | ~40 ms |

Audio-to-face inference is negligible compared to LLM and TTS; the pipeline is designed so that the LLM and TTS for chunk *n+1* overlap with playback of chunk *n*.

## Memory layer

`utils/vector_db/vector_db.py` is a JSON-backed cosine-similarity store, deliberately small and self-contained. Each turn is appended after generation; at retrieval time the top-*k* most-similar past entries are joined into a `Related Memory:` block at the end of the system prompt. The block is capped at 4000 characters so it never crowds out the current user message.

Embeddings are produced by either a local server (`EMBEDDING_LOCAL_SERVER_URL`) or OpenAI's embeddings endpoint, depending on configuration.

## Configuration surface

All toggles live in `config.py`. See [`configuration.md`](configuration.md) for the full reference.
