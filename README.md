# ERWIN

> A real-time conversational MetaHuman system. Type a message; a 3D character speaks back with synchronised lip movement and facial expression at 60 frames per second.

ERWIN bridges a streaming Large Language Model, a Text-to-Speech engine, an audio-to-face neural network, and Unreal Engine's LiveLink protocol behind a queue-based asynchronous architecture. The whole pipeline runs on a single consumer-grade workstation.

---

## Table of Contents

- [Overview](#overview)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)
- [Roadmap](#roadmap)
- [Author](#author)

---

## Overview

ERWIN is built around the idea that every individual ingredient of an embodied conversational character — the language model, the speech synthesiser, the audio-to-face model, the 3D character itself — is now individually available as an open or freely-accessible component. The contribution of this project is the engineering glue that ties those parts together asynchronously, so the latency budget of a single conversation turn fits within human conversational tolerance.

The system is split into two cooperating processes that run on the same machine:

- **Application layer** (`erwin_app.py`) — hosts the user interface, the LLM client, the TTS bridge, and the LiveLink streamer.
- **ML backend** (`erwin_all_in_one.py`) — a small Flask service that owns the audio-to-face model and exposes a single `/audio_to_blendshapes` endpoint. The application spawns this backend automatically on launch.

Within the application, work flows through two thread-safe queues — a `chunk_queue` carrying short text fragments produced by the streaming LLM, and an `audio_queue` carrying pre-rendered audio together with its corresponding facial-animation frames. A worker thread sits at each queue, so the slow stages overlap with playback.

---

## How it works

Each conversation turn passes through five phases:

| Phase | Component | What happens |
|---|---|---|
| 1. Input | `erwin_app.py`, `turn_processing.py` | User text is captured; a system prompt is rebuilt with the current time and any retrieved memory. |
| 2. LLM stream | `llm_utils.py`, `sentence_builder.py` | OpenRouter (or a local Llama) streams tokens; a sentence-builder breaks them into chunks. |
| 3. Speech | `tts_bridge.py` | Each chunk is voiced by the configured TTS engine — local Kokoro, ElevenLabs, or a combined endpoint. |
| 4. Face | `erwin_all_in_one.py` | The audio is sent to the Flask backend, which predicts 60 face-shape vectors for every second of audio. |
| 5. Playback | `audio_face_workers.py`, `send_to_unreal.py` | Audio plus face frames are queued, blended in and out with the idle face, and shipped over UDP to Unreal at exactly 60 FPS. |

For a deeper walk-through, see [`docs/architecture.md`](docs/architecture.md).

---

## Quick start

> Full setup instructions, including Unreal Engine configuration, are in [`docs/setup.md`](docs/setup.md). The minimal path is below.

### Prerequisites

- Windows 10 / 11 (recommended), Linux or macOS for the audio-only pipeline
- Python 3.10 or 3.11
- An NVIDIA GPU with 4 GB or more VRAM (CPU-only also works, ~5x slower)
- FFmpeg on the system PATH
- Unreal Engine 5.3+ with the *MetaHuman* and *Live Link* plugins, if you want to render a character
- An OpenRouter API key (free tier works) or a local Llama server
- An ElevenLabs API key or a local TTS server such as Kokoro

### Install

```bash
git clone https://github.com/revanth891/Erwin.git erwin
cd erwin

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install librosa flask numpy

# PyTorch with CUDA 12.1 (most modern NVIDIA GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu121
# or CPU-only:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Download the audio-to-face model

The pretrained checkpoint is hosted by ConvAI Tech on Hugging Face under the MIT license. It is not bundled with this repository because of its size; `*.pth` files are listed in `.gitignore`.

1. Download the checkpoint from <https://huggingface.co/convaitech/NEUROSYNC/tree/main>.
2. Rename it to `model.pth`.
3. Place it at `utils/model/model.pth`.

### Configure

Open `config.py` and review the flags. The most common configuration uses OpenRouter for the LLM and ElevenLabs for the TTS:

```python
USE_LOCAL_LLM   = False
USE_LOCAL_AUDIO = False
USE_VECTOR_DB   = False
ENABLE_EMOTE_CALLS = False
```

Set your keys via environment variables (`OPENROUTER_API_KEY`, `ELEVEN_LABS_API_KEY`) or edit `config.py` directly.

For the full list of flags, see [`docs/configuration.md`](docs/configuration.md).

### Set up Unreal (optional, for the visual)

1. Install Unreal Engine 5.3 or newer through the Epic Games Launcher.
2. Create a blank project; enable the **Live Link** and **MetaHuman** plugins from `Edit → Plugins`; restart the editor.
3. Import a MetaHuman from *Quixel Bridge* and drag the blueprint into the scene.
4. Tick **Use ARKit Face** on the face skeletal-mesh component.
5. Open `Window → Live Link`, add a *Message Bus → LiveLinkFace* source. Unreal is now listening on UDP `127.0.0.1:11111`.
6. Press **Play**.

### Run

```bash
python erwin_app.py
```

The application launches a small terminal-style window. Wait for the status line to read `[SYSTEM] Ready! Chat with ERWIN.` (this can take 10–20 seconds the first time; the model has to load onto the GPU and the LLM connection is being warmed up). Type a message, press **Enter**, and the MetaHuman will speak the reply.

---

## Configuration

All configuration lives in [`config.py`](config.py). Highlights:

| Flag | Default | Purpose |
|---|---|---|
| `USE_LOCAL_LLM` | `True` | Use a local OpenAI-compatible Llama server instead of OpenRouter. |
| `USE_STREAMING` | `True` | Stream tokens from the LLM (lower first-chunk latency). |
| `USE_LOCAL_AUDIO` | `False` | Use a local TTS server instead of ElevenLabs. |
| `LOCAL_TTS_URL` | `http://127.0.0.1:8000/generate_speech` | Endpoint for local TTS. |
| `USE_COMBINED_ENDPOINT` | `False` | Get audio and blendshapes from a single TTS call. |
| `USE_VECTOR_DB` | `False` | Inject relevant past turns into the system prompt. |
| `ENABLE_EMOTE_CALLS` | `False` | Send `startspeaking` / `stopspeaking` over a side socket for body animation. |
| `ERWIN_LOCAL_URL` | `http://127.0.0.1:5000/audio_to_blendshapes` | Audio-to-face inference endpoint. |
| `BASE_SYSTEM_MESSAGE` | `"You are Mai, be nice."` | Persona prompt prefixed to every conversation. |

See [`docs/configuration.md`](docs/configuration.md) for the full reference.

---

## Project structure

```
erwin/
├── erwin_app.py              # Tkinter front-end; spawns the Flask backend
├── erwin_all_in_one.py       # Flask audio-to-face backend (model + features + smoothing)
├── config.py                 # System-wide flags and endpoint URLs
├── requirements.txt          # Pinned Python dependencies
│
├── livelink/                 # Unreal LiveLink integration
│   ├── send_to_unreal.py     # 60 FPS UDP streamer with pre-encoded frames
│   ├── connect/
│   │   ├── livelink_init.py  # Socket setup and PyLiveLinkFace bootstrap
│   │   ├── pylivelinkface.py # LiveLink wire-format codec
│   │   ├── faceblendshapes.py# Blendshape index enum
│   │   └── dimension_scalars.py
│   └── animations/
│       ├── default_animation.py # Idle face loop
│       ├── blending_anims.py    # Speech-to-idle blend in/out
│       ├── animation_loader.py
│       └── animation_emotion.py
│
├── utils/
│   ├── audio_face_workers.py # Audio playback + blendshape streaming worker
│   ├── generated_runners.py
│   ├── audio/                # Raw audio I/O helpers
│   ├── llm/
│   │   ├── llm_initialiser.py# Bootstraps queues, threads, history
│   │   ├── turn_processing.py# Core conversation loop
│   │   ├── llm_utils.py      # OpenAI-compatible streaming client
│   │   ├── sentence_builder.py # Token → chunk batching
│   │   ├── chat_utils.py     # Rolling history persistence
│   │   ├── generate_msgs.py
│   │   └── local_api/        # Local Llama server wrappers (Llama 3.1 / 3.2)
│   ├── tts/
│   │   ├── tts_bridge.py     # Dispatches to the configured TTS provider
│   │   ├── local_tts.py
│   │   ├── eleven_labs.py
│   │   ├── kokoro/kokoro_api.py
│   │   └── sarvam.py
│   ├── erwin/
│   │   ├── erwin_api_connect.py # Audio-to-face HTTP client
│   │   └── multi_part_return.py
│   ├── vector_db/
│   │   ├── vector_db.py      # JSON-backed cosine-similarity store
│   │   ├── vector_db_utils.py
│   │   └── get_embedding.py  # Local or OpenAI embeddings
│   ├── emote_sender/send_emote.py # Body-emote socket
│   ├── files/file_utils.py
│   ├── csv/save_csv.py
│   └── model/
│       └── model.py          # Re-implementation of the Seq2Seq architecture
│
└── docs/                     # Detailed documentation
```

---

## Documentation

| Document | Topic |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | End-to-end pipeline, threading model, latency analysis |
| [`docs/setup.md`](docs/setup.md) | Step-by-step installation including Unreal Engine |
| [`docs/configuration.md`](docs/configuration.md) | Every flag in `config.py` and its effect |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | Common failure modes and fixes |
| [`docs/model.md`](docs/model.md) | Audio-to-face model architecture, training data notes |

---

## Acknowledgements

This project re-uses one external artefact: the pretrained weights of the audio-to-face neural network. The weights are taken from the open-source **NEUROSYNC** model published by ConvAI Tech on Hugging Face (<https://huggingface.co/convaitech/NEUROSYNC>) and are distributed under the MIT license. ConvAI is a large organisation working on essentially the same problem (embodied conversational characters); ERWIN can be read as a smaller, fully re-implementable approximation of that same idea, achievable on a single GPU.

Everything else in this repository — the orchestration layer, the streaming queue architecture, the TTS bridge, the LiveLink animation streamer, the Tkinter interface, the conversation memory layer, and a closer re-implementation of the model architecture in `utils/model/model.py` — is original work for this project.

Open dependencies the project relies on:

- [PyTorch](https://pytorch.org/), [librosa](https://librosa.org/), [Flask](https://flask.palletsprojects.com/), [pygame](https://www.pygame.org/), [numpy](https://numpy.org/)
- [Epic Games](https://www.unrealengine.com/) for Unreal Engine, MetaHuman and the LiveLink protocol
- [OpenAI](https://platform.openai.com/) and [OpenRouter](https://openrouter.ai/) for the LLM streaming protocol
- [Apple's Live Link Face](https://apps.apple.com/app/live-link-face/id1495370836) is the suggested capture tool for fine-tuning data

---

## Roadmap

- Replace the pretrained NEUROSYNC weights with a from-scratch model fine-tuned on iPhone *Live Link Face* captures of a target speaker, so the resulting MetaHuman matches that speaker's idiolect.
- Fold the TTS step into the model itself, eliminating the audio round-trip.
- Replace the text-driven Tkinter window with a microphone-driven loop so the system is fully voice-to-voice.
- Bundle the Unreal-side blueprint into a small download so the visual side can be set up in a single click.

---

## Author

**Revanth K** · 230545
Department of Chemistry · Indian Institute of Technology Kanpur

Repository: <https://github.com/revanth891/Erwin>
