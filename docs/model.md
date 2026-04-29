# The Audio-to-Face Model

This document describes the model that maps audio to MetaHuman face shapes — its origin, its architecture, and how to retrain it. The runtime side of the model lives inside `erwin_all_in_one.py`; the architectural reference lives in `utils/model/model.py`.

## Origin of the weights

The pretrained checkpoint shipped at `utils/model/model.pth` is the **NEUROSYNC** model published by ConvAI Tech on Hugging Face:

> <https://huggingface.co/convaitech/NEUROSYNC/tree/main>

It is distributed under the **MIT license**, which permits free reuse with attribution. NEUROSYNC is the open release of an internal audio-to-face system that ConvAI uses for embodied conversational characters; ERWIN integrates that model into a complete real-time pipeline.

This project does not redistribute the weights. The download step in [`setup.md`](setup.md) instructs the user to fetch them directly from Hugging Face.

## What the model does

The model takes a stream of audio features and emits a stream of facial-animation values, frame-aligned at 60 frames per second.

```
Audio summaries  ∈ ℝ^(T × 256)        (one summary per face frame)
        │
        ▼
   Linear embedding
        │
        ▼
    Encoder × 8                       (multi-head self-attention + FFN)
        │
        ▼
   encoder memory
        │
        ▼
    Decoder × 8                       (self-attn + cross-attn + FFN)
        │
        ▼
    Linear projection
        │
        ▼
Per-frame output ∈ ℝ^68
   (51 ARKit + 9 head/eye + 7 emotion logits)
```

## Input feature representation

Each audio frame is summarised by 256 numbers built from two complementary feature families:

| Feature | Dimensions | What it captures |
|---|---|---|
| MFCC + Δ + Δ² | 23 × 3 = 69 | The phonetic / timbral fingerprint — vowel vs consonant, fricative vs nasal, etc. |
| Autocorrelation (lag-0 normalised) | 187 | Pitch, periodicity, rhythm. |

The two families are computed at 60 FPS with 50 % overlap, halved to the model's expected frame rate by pairwise mean, and concatenated frame-wise.

## Output representation

Each of the 68 output dimensions is one of:

- **0–50** (51 values) — The full ARKit blendshape set (eye blinks, jaw, mouth, brows, cheeks, nose, tongue). These drive the MetaHuman face directly via LiveLink.
- **52–60** (9 values) — Head pose (yaw, pitch, roll) and per-eye pose (yaw, pitch, roll for left and right).
- **61–67** (7 values) — Emotion logits: angry, disgusted, fearful, happy, neutral, sad, surprised. These do not go on the LiveLink wire; they are consumed by the body-emote system to pick body language to play in tandem.

Index 51 is `TongueOut`. Indices 0–50 line up exactly with the ARKit standard, which is why the MetaHuman face component just works once **Use ARKit Face** is enabled.

## Architecture

| Stage | Layers | Heads | Hidden dim | Notes |
|---|---|---|---|---|
| Embedding | 1 | — | 1024 | Linear projection from 256 to 1024. |
| Encoder block | 8 | 16 | 1024 | Multi-Head Self-Attention with Rotary Positional Embeddings (RoPE), `Add & LayerNorm`, FFN with 4× expansion, `Add & LayerNorm`. |
| Decoder block | 8 | 16 | 1024 | Masked Self-Attention, Cross-Attention over encoder memory, FFN (4×), `Add & LayerNorm`. |
| Projection | 1 | — | 68 | Linear projection from 1024 to 68. |

The architectural reimplementation in [`utils/model/model.py`](../utils/model/model.py) mirrors this exactly and is the file to retrain from scratch if you want to fine-tune the model on a new speaker.

### Why RoPE

Vanilla self-attention is permutation-invariant — it treats the input as a set rather than a sequence. RoPE injects positional information directly into the query and key projections, avoiding the additive positional embedding step and giving the model strong relative-position behaviour without any extra parameters.

### Why two attention families in the decoder

- **Masked self-attention** lets the decoder consider the face frames it has already produced.
- **Cross-attention** is the bridge between the audio understanding (encoder memory) and the face stream — it is what lets each face frame query the audio for the parts of the speech that matter at this instant.

## Inference pipeline

Inference is performed on overlapping windows of features:

1. The 256-D feature stream for the chunk is built (Section 3 of [`architecture.md`](architecture.md)).
2. The stream is windowed at `frame_size = 128` with an overlap of 32 frames.
3. Each window is run through the model independently.
4. The first and last 32 frames of consecutive windows are linearly blended to remove seams.
5. The first 0.1 s and last 0.2 s are eased so the chunk fades into and out of the idle face.
6. Indices that should be driven by the idle layer (eye blinks, head pose) are zeroed.

## Training data

Training is out of scope for this report, but the data pipeline is straightforward: any video of a human speaker that comes paired with frame-level ARKit blendshape values can be used.

The most accessible source is **Apple's [Live Link Face](https://apps.apple.com/app/live-link-face/id1495370836)** application. It records the audio plus the ARKit blendshape stream from the TrueDepth camera at 60 FPS and saves them in time-aligned files (`.mov` for the video, `.csv` for the blendshapes).

A few hours of recording from a single subject already gives enough paired (audio, blendshape) frames to fine-tune a model of this size; that is the natural follow-up beyond this project.

The CSV format produced by Live Link Face matches the column layout used by [`utils/csv/save_csv.py`](../utils/csv/save_csv.py), so captures from the iPhone can be replayed against the model without conversion.

## Half-precision inference

By default the model loads in `float32`. To halve the VRAM footprint (and roughly 1.7× the inference throughput on modern NVIDIA GPUs):

1. Edit the `config` dictionary at the top of [`erwin_all_in_one.py`](../erwin_all_in_one.py) and set `use_half_precision: True`.
2. Restart the application.

The backend prints `INFO: Model converted to float16 (half-precision).` when this is in effect. If CUDA or cuDNN is not available, the runtime silently falls back to full precision — half-precision inference on CPU is unsupported.
