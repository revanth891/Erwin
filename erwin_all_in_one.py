"""
Flask-based audio-to-face backend.

Combines, in a single file: the runtime config, the Seq2Seq Transformer
architecture, the librosa-driven audio feature extractor, the chunked
inference pipeline (with smoothing, easing and blink injection), and a
single Flask route `/audio_to_blendshapes` that returns 60 FPS
blendshape vectors as JSON. Spawned automatically by `erwin_app.py`.
"""

# Erwin All-in-One Script
# Combines: config, model architecture, audio feature extraction, audio processing, and Flask API
#

import io
import os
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

config = {
    'sr': 88200,
    'frame_rate': 60,
    'hidden_dim': 1024,
    'n_layers': 8,
    'num_heads': 16,
    'dropout': 0.0,
    'output_dim': 68,
    'input_dim': 256,
    'frame_size': 128,
    'use_half_precision': False
}


# ==========================================================================================
# MODEL ARCHITECTURE
# ==========================================================================================

def apply_rope_qk(q, k, use_local_positional_encoding=True):
    """Rotary Positional Embedding (RoPE) for Local Attention."""
    if not use_local_positional_encoding:
        return q, k

    batch_size, num_heads, seq_len, head_dim = q.size()
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"

    position = torch.arange(seq_len, dtype=torch.float, device=q.device).unsqueeze(1)
    dim_indices = torch.arange(0, head_dim, 2, dtype=torch.float, device=q.device)
    div_term = torch.exp(-torch.log(torch.tensor(10000.0)) * dim_indices / head_dim)

    angle = position * div_term
    sin = torch.sin(angle).unsqueeze(0).unsqueeze(0)
    cos = torch.cos(angle).unsqueeze(0).unsqueeze(0)

    def rope_transform(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        x_rope_even = x1 * cos - x2 * sin
        x_rope_odd = x1 * sin + x2 * cos
        return torch.stack([x_rope_even, x_rope_odd], dim=-1).flatten(-2)

    q = rope_transform(q)
    k = rope_transform(k)
    return q, k


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.0):
        super(MultiHeadAttention, self).__init__()
        assert hidden_dim % num_heads == 0, "Hidden dimension must be divisible by the number of heads"
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scaling = self.head_dim ** -0.5

        self.q_linear = nn.Linear(hidden_dim, hidden_dim)
        self.k_linear = nn.Linear(hidden_dim, hidden_dim)
        self.v_linear = nn.Linear(hidden_dim, hidden_dim)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.dropout = dropout

        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: Flash Attention requires PyTorch >= 2.0")

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        query = self.q_linear(query)
        key = self.k_linear(key)
        value = self.v_linear(value)

        query = query.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        key   = key.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        query, key = apply_rope_qk(query, key)

        if self.flash:
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=self.dropout if self.training else 0)
            attn_weights = None
        else:
            scores = torch.matmul(query, key.transpose(-2, -1)) * self.scaling
            if mask is not None:
                scores = scores.masked_fill(mask == 0, float('-inf'))
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.attn_dropout(attn_weights)
            attn_output = torch.matmul(attn_weights, value)

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.head_dim)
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
    def __init__(self, hidden_dim, num_heads, dropout=0.0):
        super(CustomTransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        self.ffn = FeedForwardNetwork(hidden_dim, 4 * hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, mask=None):
        src2, _ = self.self_attn(src, src, src, mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        src2 = self.ffn(src)
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class CustomTransformerDecoderLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.0):
        super(CustomTransformerDecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        self.multihead_attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        self.ffn = FeedForwardNetwork(hidden_dim, 4 * hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        tgt2, _ = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        tgt2, _ = self.multihead_attn(tgt, memory, memory, memory_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        tgt2 = self.ffn(tgt)
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers, num_heads, dropout=0.0, use_norm=True):
        super(Encoder, self).__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.transformer_encoder = nn.ModuleList([
            CustomTransformerEncoderLayer(hidden_dim, num_heads, dropout) for _ in range(n_layers)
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
    def __init__(self, output_dim, hidden_dim, n_layers, num_heads, dropout=0.0, use_norm=True):
        super(Decoder, self).__init__()
        self.transformer_decoder = nn.ModuleList([
            CustomTransformerDecoderLayer(hidden_dim, num_heads, dropout) for _ in range(n_layers)
        ])
        self.fc_output = nn.Linear(hidden_dim, output_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim) if use_norm else None

    def forward(self, encoder_outputs):
        x = encoder_outputs
        for layer in self.transformer_decoder:
            x = layer(x, encoder_outputs)
        if self.layer_norm:
            x = self.layer_norm(x)
        return self.fc_output(x)


class Seq2Seq(nn.Module):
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
    device = torch.device(device)

    use_half_precision = config.get('use_half_precision', True)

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
    y, sr = librosa.load(audio_path, sr=sr)
    print(f"Loaded audio file '{audio_path}' with sample rate {sr}")
    return y, sr


def load_and_preprocess_audio(audio_path, sr=88200):
    y, sr = load_audio(audio_path, sr)
    if sr != 88200:
        y = librosa.resample(y, orig_sr=sr, target_sr=88200)
        sr = 88200

    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    return y, sr


def load_audio_from_bytes(audio_bytes, sr=88200):
    audio_file = io.BytesIO(audio_bytes)
    y, sr = librosa.load(audio_file, sr=sr)

    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    return y, sr


def load_audio_file_from_memory(audio_bytes, sr=88200):
    """Load audio from memory bytes."""
    y, sr = librosa.load(io.BytesIO(audio_bytes), sr=sr)
    print(f"Loaded audio data with sample rate {sr}")

    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    return y, sr


def cepstral_mean_variance_normalization(mfcc):
    mean = np.mean(mfcc, axis=1, keepdims=True)
    std = np.std(mfcc, axis=1, keepdims=True)
    return (mfcc - mean) / (std + 1e-10)


def extract_overlapping_mfcc(chunk, sr, num_mfcc, frame_length, hop_length):
    mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=num_mfcc, n_fft=frame_length, hop_length=hop_length)
    mfcc = cepstral_mean_variance_normalization(mfcc)
    delta_mfcc = librosa.feature.delta(mfcc)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)
    combined_mfcc = np.vstack([mfcc, delta_mfcc, delta2_mfcc])
    return combined_mfcc


def reduce_features(features):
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
    mfcc_features = extract_overlapping_mfcc(y, sr, num_mfcc, frame_length, hop_length)
    reduced_mfcc_features = reduce_features(mfcc_features)
    return reduced_mfcc_features.T


def extract_overlapping_autocorr(y, sr, frame_length, hop_length, num_autocorr_coeff=187,
                                 pad_signal=True, padding_mode="reflect", trim_padded=False):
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

    frames = frames - np.mean(frames, axis=0, keepdims=True)

    hann_window = np.hanning(frame_length)
    windowed_frames = frames * hann_window[:, np.newaxis]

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
    use_half_precision = config.get("use_half_precision", True)

    dtype = torch.float16 if use_half_precision else torch.float32

    src_tensor = torch.tensor(audio_chunk, dtype=dtype).unsqueeze(0).to(device)

    with torch.no_grad():
        if use_half_precision:
            with autocast(dtype=torch.float16):
                encoder_outputs = model.encoder(src_tensor)
                output_sequence = model.decoder(encoder_outputs)
        else:
            encoder_outputs = model.encoder(src_tensor)
            output_sequence = model.decoder(encoder_outputs)

        decoded_outputs = output_sequence.squeeze(0).cpu().numpy()
    return decoded_outputs


def concatenate_outputs(all_decoded_outputs, num_frames):
    final_decoded_outputs = np.concatenate(all_decoded_outputs, axis=0)
    final_decoded_outputs = final_decoded_outputs[:num_frames]
    return final_decoded_outputs


def ensure_2d(final_decoded_outputs):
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
    columns_to_zero = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60]
    modified_data = np.copy(data)
    modified_data[:, columns_to_zero] = 0
    return modified_data


def process_audio_features(audio_features, model, device, config):
    frame_length = config['frame_size']
    overlap = config.get('overlap', 32)
    num_features = audio_features.shape[1]
    num_frames = audio_features.shape[0]
    all_decoded_outputs = []

    model.eval()

    start_idx = 0
    while start_idx < num_frames:
        end_idx = min(start_idx + frame_length, num_frames)

        audio_chunk = audio_features[start_idx:end_idx]
        audio_chunk = pad_audio_chunk(audio_chunk, frame_length, num_features)

        decoded_outputs = decode_audio_chunk(audio_chunk, model, device, config)
        decoded_outputs = decoded_outputs[:end_idx - start_idx]

        if all_decoded_outputs:
            last_chunk = all_decoded_outputs.pop()
            blended_chunk = blend_chunks(last_chunk, decoded_outputs, overlap)
            all_decoded_outputs.append(blended_chunk)
        else:
            all_decoded_outputs.append(decoded_outputs)

        start_idx += frame_length - overlap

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
    final_decoded_outputs[:, :61] /= 100

    # Easing effect for smooth start (fades in first 0.1 seconds)
    ease_duration_frames = min(int(0.1 * 60), final_decoded_outputs.shape[0])
    easing_factors = np.linspace(0, 1, ease_duration_frames)[:, None]
    final_decoded_outputs[:ease_duration_frames] *= easing_factors

    # Easing effect for smooth end (fade out over the last 0.2 seconds)
    fade_out_duration_frames = min(int(0.2 * 60), final_decoded_outputs.shape[0])
    fade_out_factors = np.linspace(1, 0, fade_out_duration_frames)[:, None]
    final_decoded_outputs[-fade_out_duration_frames:] *= fade_out_factors

    # Zero out unnecessary columns
    final_decoded_outputs = zero_columns(final_decoded_outputs)

    return final_decoded_outputs


# ==========================================================================================
# ORCHESTRATION (generate_face_shapes)
# ==========================================================================================

def generate_facial_data_from_bytes(audio_bytes, model, device, config):
    audio_features, y = extract_audio_features(audio_bytes, from_bytes=True)

    if audio_features is None or y is None:
        return [], np.array([])

    final_decoded_outputs = process_audio_features(audio_features, model, device, config)

    return final_decoded_outputs


# ==========================================================================================
# FLASK API
# ==========================================================================================

app = flask.Flask(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_path = 'utils/model/model.pth'
blendshape_model = load_model(model_path, config, device)


@app.route('/audio_to_blendshapes', methods=['POST'])
def audio_to_blendshapes_route():
    audio_bytes = request.data
    generated_facial_data = generate_facial_data_from_bytes(audio_bytes, blendshape_model, device, config)
    generated_facial_data_list = generated_facial_data.tolist() if isinstance(generated_facial_data, np.ndarray) else generated_facial_data

    print(f"Generated facial data length: {(generated_facial_data_list)}")
    return jsonify({'blendshapes': generated_facial_data_list})


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
