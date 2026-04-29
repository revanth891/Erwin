"""
Flask-based audio-to-face backend.

Combines, in a single file: the runtime config, the Seq2Seq Transformer
architecture, the librosa-driven audio feature extractor, the chunked
inference pipeline (with smoothing, easing and blink injection), and a
single Flask route `/audio_to_blendshapes` that returns 60 FPS
blendshape vectors as JSON. Spawned automatically by `erwin_app.py`.
"""

import io
import os

# Allow multiple Intel OpenMP runtimes to coexist; without this, NumPy and
# PyTorch can quarrel and the process exits at import time on Windows.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
import flask
from flask import request, jsonify


# ==========================================================================================
# CONFIG
# ==========================================================================================
# Static runtime configuration for the audio-to-face model. These values
# must match the architecture used at training time, otherwise the saved
# state dict will refuse to load. `frame_size` controls how many frames are
# fed to the model in a single forward pass; `frame_rate` is the output
# rate that the LiveLink streamer ticks at. Set `use_half_precision` to
# True to halve the GPU memory footprint when CUDA is available.

config = {
    'sr': 88200,                # input audio sample rate (Hz)
    'frame_rate': 60,           # output blendshape rate (FPS)
    'hidden_dim': 1024,         # Transformer hidden width
    'n_layers': 8,              # depth of both encoder and decoder
    'num_heads': 16,            # multi-head attention heads
    'dropout': 0.0,             # used at training time only
    'output_dim': 68,           # 51 ARKit + 9 head/eye + 7 emotion logits
    'input_dim': 256,           # MFCC + delta + delta-delta + autocorrelation
    'frame_size': 128,          # window length for chunked inference
    'use_half_precision': False # enable float16 inference on supported GPUs
}


# ==========================================================================================
# MODEL ARCHITECTURE
# ==========================================================================================

def apply_rope_qk(q, k, use_local_positional_encoding=True):
    """Rotary Positional Embedding (RoPE) applied to query and key tensors.

    RoPE injects relative-position information directly into the Q/K
    projections, which means the attention mechanism becomes
    position-aware without any additive positional embedding step. The
    transform pairs even/odd channels and rotates each pair by an angle
    that depends on its position in the sequence and on its channel index.
    """
    if not use_local_positional_encoding:
        return q, k

    batch_size, num_heads, seq_len, head_dim = q.size()
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"

    # Per-position, per-pair rotation angles (the standard RoPE formula).
    position = torch.arange(seq_len, dtype=torch.float, device=q.device).unsqueeze(1)
    dim_indices = torch.arange(0, head_dim, 2, dtype=torch.float, device=q.device)
    div_term = torch.exp(-torch.log(torch.tensor(10000.0)) * dim_indices / head_dim)

    angle = position * div_term
    sin = torch.sin(angle).unsqueeze(0).unsqueeze(0)
    cos = torch.cos(angle).unsqueeze(0).unsqueeze(0)

    # Rotate each (even, odd) channel pair by `angle` and re-interleave.
    def rope_transform(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        x_rope_even = x1 * cos - x2 * sin
        x_rope_odd = x1 * sin + x2 * cos
        return torch.stack([x_rope_even, x_rope_odd], dim=-1).flatten(-2)

    q = rope_transform(q)
    k = rope_transform(k)
    return q, k


class MultiHeadAttention(nn.Module):
    """
    Standard multi-head attention with RoPE applied to Q and K.

    Uses PyTorch's fused `scaled_dot_product_attention` when available
    (PyTorch >= 2.0); otherwise falls back to an explicit softmax
    implementation. The two paths are functionally identical.
    """

    def __init__(self, hidden_dim, num_heads, dropout=0.0):
        super(MultiHeadAttention, self).__init__()
        assert hidden_dim % num_heads == 0, "Hidden dimension must be divisible by the number of heads"
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scaling = self.head_dim ** -0.5

        # One projection per Q/K/V plus a final output projection.
        self.q_linear = nn.Linear(hidden_dim, hidden_dim)
        self.k_linear = nn.Linear(hidden_dim, hidden_dim)
        self.v_linear = nn.Linear(hidden_dim, hidden_dim)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.dropout = dropout

        # Detect Flash Attention support at construction time.
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: Flash Attention requires PyTorch >= 2.0")

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # Linear projections, then split into (batch, heads, seq, head_dim).
        query = self.q_linear(query)
        key = self.k_linear(key)
        value = self.v_linear(value)

        query = query.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        key   = key.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K. V is left untouched -- only Q.K interaction
        # needs positional information.
        query, key = apply_rope_qk(query, key)

        if self.flash:
            # Fused implementation; uses CUDA Flash Attention kernels when
            # available and falls back to the math kernel otherwise.
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0)
            attn_weights = None
        else:
            # Explicit attention path for older PyTorch versions.
            scores = torch.matmul(query, key.transpose(-2, -1)) * self.scaling
            if mask is not None:
                scores = scores.masked_fill(mask == 0, float('-inf'))
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.attn_dropout(attn_weights)
            attn_output = torch.matmul(attn_weights, value)

        # Re-merge heads back into the hidden dimension and project out.
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.num_heads * self.head_dim)
        output = self.out_linear(attn_output)
        output = self.resid_dropout(output)

        return output, attn_weights


class FeedForwardNetwork(nn.Module):
    def __init__(self, hidden_dim, dim_feedforward=2048, dropout=0.0):
        super(FeedForwardNetwork, self).__init__()
        self.linear1 = nn.Linear(hidden_dim, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, hidden_dim)

    def forward(self, x):
        x = self.linear1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class CustomTransformerEncoderLayer(nn.Module):
    """One encoder block: MHA -> Add+LN -> FFN -> Add+LN."""

    def __init__(self, hidden_dim, num_heads, dropout=0.0):
        super(CustomTransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        # FFN expansion factor of 4 matches the original Transformer paper.
        self.ffn = FeedForwardNetwork(hidden_dim, 4 * hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, mask=None):
        # Self-attention sublayer with residual + LayerNorm.
        src2, _ = self.self_attn(src, src, src, mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # Feed-forward sublayer with residual + LayerNorm.
        src2 = self.ffn(src)
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class CustomTransformerDecoderLayer(nn.Module):
    """One decoder block: masked self-attn -> cross-attn -> FFN."""

    def __init__(self, hidden_dim, num_heads, dropout=0.0):
        super(CustomTransformerDecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        # Cross-attention is what lets the face-frame stream query the
        # encoder's audio understanding.
        self.multihead_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        self.ffn = FeedForwardNetwork(hidden_dim, 4 * hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        # Masked self-attention over the target stream.
        tgt2, _ = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # Cross-attention: target queries against encoder memory.
        tgt2, _ = self.multihead_attn(tgt, memory, memory, memory_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # Position-wise feed-forward.
        tgt2 = self.ffn(tgt)
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


class Encoder(nn.Module):
    """Stack of encoder blocks with a leading linear embedding."""

    def __init__(self, input_dim, hidden_dim, n_layers, num_heads, dropout=0.0, use_norm=True):
        super(Encoder, self).__init__()
        # Lift the 256-D feature vector into the model's hidden width.
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.transformer_encoder = nn.ModuleList([
            CustomTransformerEncoderLayer(hidden_dim, num_heads, dropout)
            for _ in range(n_layers)
        ])
        self.layer_norm = nn.LayerNorm(hidden_dim) if use_norm else None

    def forward(self, x):
        x = self.embedding(x)
        for layer in self.transformer_encoder:
            x = layer(x)
        if self.layer_norm:
            x = self.layer_norm(x)
        return x


class Decoder(nn.Module):
    """Stack of decoder blocks plus the final linear projection to 68-D."""

    def __init__(self, output_dim, hidden_dim, n_layers, num_heads, dropout=0.0, use_norm=True):
        super(Decoder, self).__init__()
        self.transformer_decoder = nn.ModuleList([
            CustomTransformerDecoderLayer(hidden_dim, num_heads, dropout)
            for _ in range(n_layers)
        ])
        # Final projection from hidden width down to 68 blendshape values.
        self.fc_output = nn.Linear(hidden_dim, output_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim) if use_norm else None

    def forward(self, encoder_outputs):
        # In this Seq2Seq the decoder uses encoder outputs as both its own
        # input stream and as the cross-attention memory.
        x = encoder_outputs
        for layer in self.transformer_decoder:
            x = layer(x, encoder_outputs)
        if self.layer_norm:
            x = self.layer_norm(x)
        return self.fc_output(x)


class Seq2Seq(nn.Module):
    """Top-level wrapper that runs encoder then decoder."""

    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src):
        encoder_outputs = self.encoder(src)
        output = self.decoder(encoder_outputs)
        return output


def load_model(model_path, config, device):
    """Build the Seq2Seq model and load a saved state dictionary.

    Honours the half-precision flag in `config`, but falls back to full
    precision automatically if CUDA or cuDNN is not available so the
    backend keeps working on CPU-only machines.
    """
    device = torch.device(device)

    use_half_precision = config.get('use_half_precision', True)

    # Half precision requires both CUDA and cuDNN. Fall back gracefully
    # if either is missing so the backend still boots on CPU machines.
    if use_half_precision:
        if not (device.type == 'cuda' and torch.cuda.is_available() and torch.backends.cudnn.enabled):
            print("WARNING: Half-precision requested but CUDA or cuDNN not available. Falling back to full precision.")
            use_half_precision = False
            config['use_half_precision'] = False

    hidden_dim = config['hidden_dim']
    n_layers = config['n_layers']
    num_heads = config['num_heads']

    encoder = Encoder(config['input_dim'], hidden_dim, n_layers, num_heads)
    decoder = Decoder(config['output_dim'], hidden_dim, n_layers, num_heads)
    model = Seq2Seq(encoder, decoder, device).to(device)

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)

    if use_half_precision and device.type == 'cuda':
        model = model.to(torch.float16)
        print("INFO: Model converted to float16 (half-precision).")
    else:
        print("INFO: Half-precision not applied (CPU or unsupported GPU or False set in config).")

    model.eval()
    return model


# ==========================================================================================
# AUDIO FEATURE EXTRACTION
# ==========================================================================================

def load_audio(audio_path, sr=88200):
    """Load an audio file from disk and resample it to `sr`."""
    y, sr = librosa.load(audio_path, sr=sr)
    print(f"Loaded audio file '{audio_path}' with sample rate {sr}")
    return y, sr


def load_and_preprocess_audio(audio_path, sr=88200):
    """Load audio, force it to 88.2 kHz, and normalise to peak amplitude."""
    y, sr = load_audio(audio_path, sr)
    if sr != 88200:
        y = librosa.resample(y, orig_sr=sr, target_sr=88200)
        sr = 88200

    # Peak-normalise so the model sees a consistent input range regardless
    # of the upstream TTS engine.
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    return y, sr


def load_audio_from_bytes(audio_bytes, sr=88200):
    """Load audio directly from a bytes buffer (used by the Flask route)."""
    audio_file = io.BytesIO(audio_bytes)
    y, sr = librosa.load(audio_file, sr=sr)

    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    return y, sr


def load_audio_file_from_memory(audio_bytes, sr=88200):
    """Load audio from memory bytes (verbose variant for debugging)."""
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=sr)
    print(f"Loaded audio data with sample rate {sr}")

    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    return y, sr


def cepstral_mean_variance_normalization(mfcc):
    """CMVN -- mean/variance normalise each MFCC channel across time."""
    mean = np.mean(mfcc, axis=1, keepdims=True)
    std = np.std(mfcc, axis=1, keepdims=True)
    return (mfcc - mean) / (std + 1e-10)


def extract_overlapping_mfcc(chunk, sr, num_mfcc, frame_length, hop_length):
    """Compute MFCCs plus first and second derivatives, all stacked."""
    mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=num_mfcc,
                                n_fft=frame_length, hop_length=hop_length)
    mfcc = cepstral_mean_variance_normalization(mfcc)
    # Time-derivative features capture how the spectrum is changing,
    # which is critical for visemes.
    delta_mfcc = librosa.feature.delta(mfcc)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)
    combined_mfcc = np.vstack([mfcc, delta_mfcc, delta2_mfcc])
    return combined_mfcc


def reduce_features(features):
    """Halve the temporal resolution by pairwise mean.

    The feature extractor runs at 120 fps with 50% overlap; the model
    expects 60 fps input, so we collapse pairs of consecutive frames into
    one. If the count is odd, the final frame is preserved unchanged.
    """
    num_frames = features.shape[1]
    paired_frames = features[:, :num_frames // 2 * 2].reshape(features.shape[0], -1, 2)
    reduced_frames = paired_frames.mean(axis=2)

    if num_frames % 2 == 1:
        last_frame = features[:, -1].reshape(-1, 1)
        reduced_final_features = np.hstack((reduced_frames, last_frame))
    else:
        reduced_final_features = reduced_frames

    return reduced_final_features


def extract_mfcc_features(y, sr, frame_length, hop_length, num_mfcc=23):
    """Run the MFCC extractor and reduce to the model's frame rate."""
    mfcc_features = extract_overlapping_mfcc(y, sr, num_mfcc, frame_length, hop_length)
    reduced_mfcc_features = reduce_features(mfcc_features)
    return reduced_mfcc_features.T


def extract_overlapping_autocorr(y, sr, frame_length, hop_length, num_autocorr_coeff=187,
                                 pad_signal=True, padding_mode="reflect", trim_padded=False):
    """Compute per-frame autocorrelation, normalised by the lag-0 value.

    Each frame is windowed with a Hann window, autocorrelated, and the
    first `num_autocorr_coeff + 1` lags are kept. Lag 0 is dropped because
    after normalisation it is always 1 and carries no information.
    """
    # Reflect-pad the signal so the first/last frames are well-defined.
    if pad_signal:
        pad = frame_length // 2
        y_padded = np.pad(y, pad_width=pad, mode=padding_mode)
    else:
        y_padded = y

    frames = librosa.util.frame(y_padded, frame_length=frame_length, hop_length=hop_length)

    if pad_signal and trim_padded:
        num_frames = frames.shape[1]
        start_indices = np.arange(num_frames) * hop_length
        valid_idx = np.where((start_indices >= pad) & (start_indices + frame_length <= len(y) + pad))[0]
        frames = frames[:, valid_idx]

    # Centre and Hann-window each frame before correlating.
    frames = frames - np.mean(frames, axis=0, keepdims=True)
    hann_window = np.hanning(frame_length)
    windowed_frames = frames * hann_window[:, np.newaxis]

    # Per-frame autocorrelation. We keep lags [0, num_autocorr_coeff],
    # normalise by lag 0, then drop lag 0 itself.
    autocorr_list = []
    for frame in windowed_frames.T:
        full_corr = np.correlate(frame, frame, mode='full')
        mid = frame_length - 1
        wanted = full_corr[mid: mid + num_autocorr_coeff + 1]
        if wanted[0] != 0:
            wanted = wanted / wanted[0]
        autocorr_list.append(wanted)

    autocorr_features = np.array(autocorr_list).T
    autocorr_features = autocorr_features[1:, :]

    return autocorr_features


def compute_autocorr_with_deltas(autocorr_base):
    delta_ac = librosa.feature.delta(autocorr_base)
    delta2_ac = librosa.feature.delta(autocorr_base, order=2)
    combined_autocorr = np.vstack([autocorr_base, delta_ac, delta2_ac])
    return combined_autocorr


def extract_autocorrelation_features(y, sr, frame_length, hop_length, include_deltas=False):
    autocorr_features = extract_overlapping_autocorr(y, sr, frame_length, hop_length)

    if include_deltas:
        autocorr_features = compute_autocorr_with_deltas(autocorr_features)

    autocorr_features_reduced = reduce_features(autocorr_features)

    return autocorr_features_reduced.T


def extract_and_combine_features(y, sr, frame_length, hop_length, include_autocorr=True):
    all_features = []

    # 1) MFCC as baseline
    mfcc_features = extract_mfcc_features(y, sr, frame_length, hop_length)
    all_features.append(mfcc_features)

    # 2) Autocorrelation
    if include_autocorr:
        autocorr_features = extract_autocorrelation_features(y, sr, frame_length, hop_length)
        all_features.append(autocorr_features)

    combined_features = np.hstack(all_features)

    return combined_features


def extract_audio_features(audio_input, sr=88200, from_bytes=False):
    if from_bytes:
        y, sr = load_audio_from_bytes(audio_input, sr)
    else:
        y, sr = load_and_preprocess_audio(audio_input, sr)

    frame_length = int(0.01667 * sr)  # Frame length set to 0.01667 seconds (~60 fps)
    hop_length = frame_length // 2     # 2x overlap for smoother transitions
    min_frames = 9                     # Minimum number of frames needed for delta calculation

    num_frames = (len(y) - frame_length) // hop_length + 1

    if num_frames < min_frames:
        print(f"Audio file is too short: {num_frames} frames, required: {min_frames} frames")
        return None, None

    combined_features = extract_and_combine_features(y, sr, frame_length, hop_length)

    return combined_features, y


# ==========================================================================================
# AUDIO PROCESSING (chunking, inference, post-processing)
# ==========================================================================================

def decode_audio_chunk(audio_chunk, model, device, config):
    """Run a single chunk of audio features through the model."""
    use_half_precision = config.get("use_half_precision", True)

    dtype = torch.float16 if use_half_precision else torch.float32

    # Add a batch dimension and move to the inference device.
    src_tensor = torch.tensor(audio_chunk, dtype=dtype).unsqueeze(0).to(device)

    with torch.no_grad():
        # Use autocast for half-precision so any non-fp16 ops are upcast
        # automatically; otherwise call the model in full precision.
        if use_half_precision:
            with autocast(dtype=torch.float16):
                encoder_outputs = model.encoder(src_tensor)
                output_sequence = model.decoder(encoder_outputs)
        else:
            encoder_outputs = model.encoder(src_tensor)
            output_sequence = model.decoder(encoder_outputs)

        # Drop the batch dimension and return as a NumPy array.
        decoded_outputs = output_sequence.squeeze(0).cpu().numpy()
    return decoded_outputs


def concatenate_outputs(all_decoded_outputs, num_frames):
    """Stitch all chunk outputs together and trim to the target length."""
    final_decoded_outputs = np.concatenate(all_decoded_outputs, axis=0)
    final_decoded_outputs = final_decoded_outputs[:num_frames]
    return final_decoded_outputs


def ensure_2d(final_decoded_outputs):
    """Flatten any spurious leading dimension to (T, 68)."""
    if final_decoded_outputs.ndim == 3:
        final_decoded_outputs = final_decoded_outputs.reshape(-1, final_decoded_outputs.shape[-1])
    return final_decoded_outputs


def pad_audio_chunk(audio_chunk, frame_length, num_features, pad_mode='replicate'):
    """
    Pads the audio_chunk to ensure it has a number of frames equal to frame_length.

    Parameters:
        audio_chunk (np.array): Input audio data with shape (num_frames, num_features).
        frame_length (int): Desired number of frames.
        num_features (int): Number of features per frame.
        pad_mode (str): Type of padding to use. Options are:
                        - 'reflect': Pads using reflection.
                        - 'replicate': Pads by replicating the last frame.

    Returns:
        np.array: Padded audio_chunk with shape (frame_length, num_features).
    """
    if audio_chunk.shape[0] < frame_length:
        pad_length = frame_length - audio_chunk.shape[0]

        if pad_mode == 'reflect':
            padding = np.pad(
                audio_chunk,
                pad_width=((0, pad_length), (0, 0)),
                mode='reflect'
            )
            audio_chunk = np.vstack((audio_chunk, padding[-pad_length:, :num_features]))

        elif pad_mode == 'replicate':
            last_frame = audio_chunk[-1:]
            replication = np.tile(last_frame, (pad_length, 1))
            audio_chunk = np.vstack((audio_chunk, replication))

        else:
            raise ValueError(f"Unsupported pad_mode: {pad_mode}. Choose 'reflect' or 'replicate'.")

    return audio_chunk


def blend_chunks(chunk1, chunk2, overlap):
    """Linearly blends the overlapping region between two chunks."""
    actual_overlap = min(overlap, len(chunk1), len(chunk2))

    if actual_overlap == 0:
        return np.vstack((chunk1, chunk2))

    blended_chunk = np.copy(chunk1)
    for i in range(actual_overlap):
        alpha = i / actual_overlap
        blended_chunk[-actual_overlap + i] = (1 - alpha) * chunk1[-actual_overlap + i] + alpha * chunk2[i]

    return np.vstack((blended_chunk, chunk2[actual_overlap:]))


def zero_columns(data):
    """Zero out the channels that should be driven by the idle layer.

    Eye blinks (0-4, 7-11) and head/eye pose (51-60) are not generated by
    the speaking model -- they come from the looping idle animation -- so
    we zero them here to avoid the speaking layer fighting the idle layer.
    """
    columns_to_zero = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60]
    modified_data = np.copy(data)
    modified_data[:, columns_to_zero] = 0
    return modified_data


def process_audio_features(audio_features, model, device, config):
    """Run inference on the entire feature stream with overlapping windows.

    The audio is consumed in `frame_size`-frame windows that overlap by
    `overlap` frames. Successive windows are linearly cross-faded across
    their overlap so the resulting stream has no audible seams. After
    inference we apply ease-in/ease-out to the first 0.1 s and last 0.2 s
    of speech, then zero the channels that the idle layer is responsible
    for.
    """
    frame_length = config['frame_size']
    overlap = config.get('overlap', 32)
    num_features = audio_features.shape[1]
    num_frames = audio_features.shape[0]
    all_decoded_outputs = []

    model.eval()

    # Slide the inference window forward by `frame_length - overlap`
    # frames each iteration; pad short tails so every window has the
    # exact size the model expects.
    start_idx = 0
    while start_idx < num_frames:
        end_idx = min(start_idx + frame_length, num_frames)

        audio_chunk = audio_features[start_idx:end_idx]
        audio_chunk = pad_audio_chunk(audio_chunk, frame_length, num_features)

        decoded_outputs = decode_audio_chunk(audio_chunk, model, device, config)
        decoded_outputs = decoded_outputs[:end_idx - start_idx]

        # Cross-fade the new chunk into the tail of the previous one so
        # the seam is invisible.
        if all_decoded_outputs:
            last_chunk = all_decoded_outputs.pop()
            blended_chunk = blend_chunks(last_chunk, decoded_outputs, overlap)
            all_decoded_outputs.append(blended_chunk)
        else:
            all_decoded_outputs.append(decoded_outputs)

        start_idx += frame_length - overlap

    # If the windowing left a gap at the very end, run one more window
    # over the trailing frames.
    current_length = sum(len(chunk) for chunk in all_decoded_outputs)
    if current_length < num_frames:
        remaining_frames = num_frames - current_length
        final_chunk_start = num_frames - remaining_frames
        audio_chunk = audio_features[final_chunk_start:num_frames]
        audio_chunk = pad_audio_chunk(audio_chunk, frame_length, num_features)
        decoded_outputs = decode_audio_chunk(audio_chunk, model, device, config)
        all_decoded_outputs.append(decoded_outputs[:remaining_frames])

    final_decoded_outputs = np.concatenate(all_decoded_outputs, axis=0)[:num_frames]

    final_decoded_outputs = ensure_2d(final_decoded_outputs)
    # Scale the ARKit + head/eye-pose channels back into the [0, 1] range
    # the LiveLink protocol expects. Emotion logits (61-67) are left
    # unscaled.
    final_decoded_outputs[:, :61] /= 100

    # Ease in over the first 0.1 s so the face does not "snap" into the
    # speaking pose at the start of an utterance.
    ease_duration_frames = min(int(0.1 * 60), final_decoded_outputs.shape[0])
    easing_factors = np.linspace(0, 1, ease_duration_frames)[:, None]
    final_decoded_outputs[:ease_duration_frames] *= easing_factors

    # Ease out over the last 0.2 s so the face relaxes smoothly back to
    # the idle pose.
    fade_out_duration_frames = min(int(0.2 * 60), final_decoded_outputs.shape[0])
    fade_out_factors = np.linspace(1, 0, fade_out_duration_frames)[:, None]
    final_decoded_outputs[-fade_out_duration_frames:] *= fade_out_factors

    # Zero the channels the idle layer is responsible for.
    final_decoded_outputs = zero_columns(final_decoded_outputs)

    return final_decoded_outputs


# ==========================================================================================
# ORCHESTRATION (generate_face_shapes)
# ==========================================================================================

def generate_facial_data_from_bytes(audio_bytes, model, device, config):
    """End-to-end audio-bytes -> blendshape-vectors pipeline."""
    audio_features, y = extract_audio_features(audio_bytes, from_bytes=True)

    # The feature extractor returns None when the audio is too short to
    # produce the minimum number of frames needed for the delta features.
    if audio_features is None or y is None:
        return [], np.array([])

    final_decoded_outputs = process_audio_features(audio_features, model, device, config)
    return final_decoded_outputs


# ==========================================================================================
# FLASK API
# ==========================================================================================
# The backend is a single-route Flask service. The model is loaded once at
# import time so each request only pays for inference.

app = flask.Flask(__name__)

# Prefer CUDA when available; fall back to CPU silently otherwise.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_path = 'utils/model/model.pth'
blendshape_model = load_model(model_path, config, device)


@app.route('/audio_to_blendshapes', methods=['POST'])
def audio_to_blendshapes_route():
    """Accept raw audio bytes; return per-frame blendshapes as JSON."""
    audio_bytes = request.data
    generated_facial_data = generate_facial_data_from_bytes(
        audio_bytes, blendshape_model, device, config)
    # Convert NumPy arrays to plain Python lists so jsonify can serialise.
    generated_facial_data_list = (
        generated_facial_data.tolist()
        if isinstance(generated_facial_data, np.ndarray)
        else generated_facial_data
    )
    print(f"Generated facial data length: {(generated_facial_data_list)}")
    return jsonify({'blendshapes': generated_facial_data_list})


if __name__ == '__main__':
    # Bound to localhost so the model is not exposed beyond the local
    # workstation. Change the port here and in `config.ERWIN_LOCAL_URL`
    # if 5000 conflicts with another service.
    app.run(host='127.0.0.1', port=5000)
