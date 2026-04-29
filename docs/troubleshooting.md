# Troubleshooting

When something fails on first launch, the right move is to isolate which subsystem is broken. The pipeline is linear (LLM → TTS → audio-to-face → LiveLink), so failures upstream prevent everything downstream from running.

## Smoke checks

Run these in order. The first one that fails identifies the broken stage.

### 1. The Flask backend is alive

Open a browser at <http://127.0.0.1:5000/audio_to_blendshapes>. A *Method Not Allowed* page means the backend is up — that route only accepts POST. If the page does not load, the backend never started; check the terminal for stack traces from the `erwin_all_in_one.py` subprocess.

### 2. The LLM is responding

The terminal window prints streaming tokens as the model talks. No tokens means the LLM call failed silently — usually a wrong API key or an unreachable local server.

### 3. The TTS is producing audio

The application prints `TTS generation failed for chunk: ...` if a chunk could not be synthesised. Check the relevant API key or local server URL.

### 4. The MetaHuman is subscribed

In Unreal's *Live Link* window, the source should show a green tick when ERWIN is sending. If it stays grey, Unreal is not bound to UDP 11111 — recreate the LiveLinkFace source.

### 5. The face component is wired up

The MetaHuman blueprint has to opt in to LiveLink before it will react to packets. On the face skeletal-mesh component, tick **Use ARKit Face**.

## Common failure modes

### `CUDA out of memory` on backend startup

Set `use_half_precision = True` in the `config` dictionary at the top of [`erwin_all_in_one.py`](../erwin_all_in_one.py). This halves the model's VRAM footprint and runs about 1.7x faster on most modern NVIDIA GPUs.

```python
config = {
    ...
    'use_half_precision': True,
}
```

If the GPU is genuinely too small, set the device to CPU manually in the same file:

```python
device = torch.device('cpu')
```

Inference on CPU is ~5x slower per chunk but still well under TTS latency, so the overall lip-sync experience stays acceptable.

### `Couldn't find ffmpeg or avconv`

`librosa` and `pydub` need FFmpeg to decode anything other than raw WAV. Install FFmpeg, restart the terminal, and re-run.

- Windows: `winget install Gyan.FFmpeg`, then close and reopen PowerShell.
- macOS: `brew install ffmpeg`.
- Linux: `sudo apt install ffmpeg` (Debian/Ubuntu) or equivalent.

### `Address already in use` on port 5000

A previous backend process is still alive. Find and stop it:

- Windows: `Get-Process | Where-Object { $_.ProcessName -like 'python*' }` then `Stop-Process -Id <id>`.
- Linux/macOS: `lsof -i :5000` then `kill <pid>`.

If the conflict is persistent, change the port:

1. Edit the bottom of `erwin_all_in_one.py` to `app.run(host='127.0.0.1', port=5001)`.
2. Update `ERWIN_LOCAL_URL` in `config.py` to match.

### OpenRouter rate-limited

The free tier has a per-minute cap. Either upgrade your OpenRouter plan, switch to a different free model with `OPENROUTER_MODEL`, or move to a local LLM by setting `USE_LOCAL_LLM = True`.

### Audio plays but the face does not move

The blendshape packets are reaching UDP 11111, but the MetaHuman blueprint is not subscribed. Re-tick **Use ARKit Face** on the face component, and confirm the LiveLink source name in `Window → Live Link` shows a green tick while ERWIN is sending.

If the source is green and the face still does not animate, the `model.pth` file is most likely missing or corrupted. Re-download from <https://huggingface.co/convaitech/NEUROSYNC/tree/main> and place it at `utils/model/model.pth`.

### The MetaHuman face moves but the lips look wrong

Two common causes:

- **Wrong audio sample rate.** If you have replaced the TTS provider with a server that returns audio at a non-standard rate, the backend resamples it but feature extraction quality suffers slightly. Ideally feed the backend WAV at 22 050 Hz or higher.
- **The face component is missing the head/eye driver.** Indices 52–60 carry head and eye pose; if those are not wired up in the blueprint, the head stays still while the mouth moves and the result looks uncanny.

### Tkinter window opens but the entry box stays disabled

The boot sequence is still running. Look at the status line just above the entry box; it walks through `Starting API server...`, `Loading model...`, `Warming LLM...`. Wait until it reads `[SYSTEM] Ready! Chat with ERWIN.` — first launch can take 15–20 seconds because the model file has to be paged into the GPU.

If the status line is stuck on an error message, the boot sequence raised an exception. Read the terminal for the traceback and address the root cause (most often a missing API key or a missing `model.pth`).

### `ImportError: No module named 'kokoro'`

You enabled `USE_LOCAL_AUDIO = True` but did not install the Kokoro package. Install it:

```bash
pip install "kokoro>=0.8.2" soundfile
```

Or set `USE_LOCAL_AUDIO = False` and use ElevenLabs.

### Pygame fails to initialise on Linux

Pygame needs a sound device. If you are running headless, install `pulseaudio-utils` or use `dummy` audio:

```bash
SDL_AUDIODRIVER=dummy python erwin_app.py
```

Audio playback will be silenced, but the LiveLink stream still drives Unreal so the face animates correctly.
