# Setup Guide

This document is the long-form setup guide. The quick path is in the [`README`](../README.md); use this when something does not work or when you want to understand each step.

## 1. Prerequisites

| Component | Recommended | Minimum |
|---|---|---|
| Operating system | Windows 11 with the latest GPU drivers | Windows 10, or Linux/macOS for the audio-only pipeline |
| Python | 3.11 | 3.10 |
| GPU | NVIDIA GPU with 8 GB+ VRAM | Any NVIDIA GPU with 4 GB+ VRAM, or CPU (~5x slower) |
| Disk | 10 GB free for Unreal + MetaHuman + project | 5 GB without Unreal |
| Network | Stable connection during first install | — |
| Unreal Engine | 5.3 or newer with the *MetaHuman* and *Live Link* plugins enabled | Skip if you only want the audio side |
| FFmpeg | Latest static build, on the system PATH | — |
| LLM access | OpenRouter API key (free tier works) | A local Llama server speaking the OpenAI protocol |
| TTS access | ElevenLabs API key | A local TTS server such as Kokoro |

## 2. Clone the repository

```bash
git clone https://github.com/revanth891/Erwin.git erwin
cd erwin
```

## 3. Create a virtual environment

A virtual environment is strongly recommended so the dependencies do not collide with the system Python.

```bash
python -m venv venv

# Windows (PowerShell):
venv\Scripts\activate

# Linux / macOS:
source venv/bin/activate

python -m pip install --upgrade pip
```

## 4. Install Python dependencies

```bash
# Project dependencies
pip install -r requirements.txt

# Audio + ML stack
pip install librosa flask numpy

# PyTorch with CUDA 12.1 (most modern NVIDIA GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Or CPU-only PyTorch (slower)
# pip install torch --index-url https://download.pytorch.org/whl/cpu
```

If you see an FFmpeg warning when starting the application, install FFmpeg from <https://ffmpeg.org> and add the `bin` directory to your system PATH. On Windows, the simplest path is `winget install Gyan.FFmpeg`.

## 5. Download the audio-to-face model

The pretrained checkpoint is hosted by ConvAI Tech on Hugging Face under the MIT license. It is not bundled with this repository because of its size; `*.pth` files are listed in `.gitignore`.

1. Browse <https://huggingface.co/convaitech/NEUROSYNC/tree/main>.
2. Download the model checkpoint.
3. Rename the file to `model.pth`.
4. Place it at `utils/model/model.pth`.

The Flask backend in `erwin_all_in_one.py` loads the file from this exact path on startup.

## 6. Configure providers

All system-wide settings live in [`config.py`](../config.py). The most common configuration uses OpenRouter for the LLM and ElevenLabs for the TTS.

### LLM provider

**Cloud (recommended for first run).** Set in `config.py`:

```python
USE_LOCAL_LLM = False
USE_STREAMING = True
OPENROUTER_MODEL = "tencent/hy3-preview:free"   # or any model on OpenRouter
```

Get a free key from <https://openrouter.ai/keys> and set the `OPENROUTER_API_KEY` environment variable, or edit it directly into `config.py`.

**Local Llama.** Set `USE_LOCAL_LLM = True` and run a local OpenAI-compatible server on port 5050. The repository ships starter scripts in `utils/llm/local_api/` that wrap Llama 3.1 and 3.2.

### TTS provider

**ElevenLabs (cloud).** Set:

```python
USE_LOCAL_AUDIO = False
DEFAULT_VOICE_NAME = "George"   # or any voice in your ElevenLabs library
```

Export `ELEVEN_LABS_API_KEY` as an environment variable.

**Local TTS (Kokoro).** Set `USE_LOCAL_AUDIO = True` and run a TTS server at `LOCAL_TTS_URL` (default `http://127.0.0.1:8000/generate_speech`). To run the bundled Kokoro wrapper:

```bash
pip install "kokoro>=0.8.2" soundfile
python -c "import utils.tts.kokoro.kokoro_api as k; k.app_kokoro.run(host='127.0.0.1', port=8000)"
```

Any TTS server that accepts a JSON `{ "text": "..." }` POST and returns WAV bytes will work.

### Optional features

**Vector-DB memory.** Set `USE_VECTOR_DB = True`. Run an embedding server on `EMBEDDING_LOCAL_SERVER_URL` (or set `USE_OPENAI_EMBEDDING = True` to use OpenAI embeddings instead).

**Body emotes.** Set `ENABLE_EMOTE_CALLS = True`. An emote socket listener should be running on `EMOTE_SERVER_PORT = 7777`. The `startspeaking` and `stopspeaking` tokens drive body language in Unreal in tandem with the lip-sync.

For the full flag reference, see [`configuration.md`](configuration.md).

## 7. Set up Unreal Engine and the MetaHuman

Skip this section if only the audio pipeline is required.

1. Install Unreal Engine 5.3 or newer through the [Epic Games Launcher](https://www.epicgames.com/site/en-US/home).
2. Create a new blank Unreal project. Open `Edit → Plugins`, search for **Live Link** and **MetaHuman**, enable both, and restart the editor.
3. Open *Quixel Bridge* from inside Unreal, browse the MetaHuman library, pick any character and download to the project.
4. Drag the MetaHuman blueprint into the scene. Select it, scroll to the *LiveLink* properties on the face skeletal-mesh component, and tick **Use ARKit Face**.
5. Open `Window → Live Link`. Click **+ Source → Message Bus Source → LiveLinkFace**. The source name does not matter; what matters is that Unreal is now listening on UDP port 11111 of localhost — the port ERWIN sends to.
6. Press **Play** in the editor. The MetaHuman is now ready to receive blendshape packets.

## 8. Run ERWIN

Once everything above is configured, the application launches itself. It spawns the Flask ML backend as a child process, so only one command is needed:

```bash
python erwin_app.py
```

A black terminal-style Tkinter window opens. Wait until the status line reads `[SYSTEM] Ready! Chat with ERWIN.` — this can take 10–20 seconds the first time because the model has to load onto the GPU and the LLM connection is being warmed up.

Type a message in the entry field, press **Enter**, and ERWIN should speak through your speakers while the MetaHuman lip-syncs in Unreal.

## 9. Verify the pipeline

If the MetaHuman does not move on the first message, isolate the failing stage by checking each component independently. See [`troubleshooting.md`](troubleshooting.md) for the full list. The fastest checks are:

- Open `http://127.0.0.1:5000/audio_to_blendshapes` in a browser; a *Method Not Allowed* page confirms the backend is alive.
- Watch the terminal: streaming tokens mean the LLM is working.
- In Unreal's *Live Link* window, the source should show a green tick when ERWIN is sending. If it stays grey, recreate the LiveLinkFace source.
