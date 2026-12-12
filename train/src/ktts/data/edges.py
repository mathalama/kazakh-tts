"""Audio edge padding/fading, boundary space tokens, and synthesis edge trimming."""

from __future__ import annotations

import numpy as np
import torch

from ktts.data.prepare import Alphabet


def pad_to_frame_size(wav: np.ndarray, frame_size: int = 960) -> np.ndarray:
    """Pad 1D waveform on the right with digital zeros to a multiple of frame_size."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32, copy=False)
    if arr.size == 0 or frame_size <= 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    rem = arr.size % frame_size
    if rem == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    pad_right = frame_size - rem
    return np.concatenate([arr, np.zeros(pad_right, dtype=np.float32)])


def pad_edges(
    wav: np.ndarray,
    sr: int,
    pad_ms: float = 100.0,
    fade_in_ms: float = 5.0,
    fade_out_ms: float = 10.0,
    frame_size: int = 960,
) -> np.ndarray:
    """Apply raised-cosine fades to edges, pad with digital zeros, and align to frame_size."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32, copy=False)
    out = np.array(arr, dtype=np.float32, copy=True)

    n = out.size
    if n > 0:
        fade_in_n = min(n, max(0, int(round(sr * fade_in_ms / 1000.0))))
        if fade_in_n == 1:
            out[0] = 0.0
        elif fade_in_n > 1:
            t = np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)
            out[:fade_in_n] *= 0.5 * (1.0 - np.cos(np.pi * t))

        fade_out_n = min(n, max(0, int(round(sr * fade_out_ms / 1000.0))))
        if fade_out_n == 1:
            out[-1] = 0.0
        elif fade_out_n > 1:
            t = np.linspace(0.0, 1.0, fade_out_n, dtype=np.float32)
            out[-fade_out_n:] *= 0.5 * (1.0 + np.cos(np.pi * t))

    pad_n = max(0, int(round(sr * pad_ms / 1000.0)))
    if pad_n > 0:
        zeros = np.zeros(pad_n, dtype=np.float32)
        out = np.concatenate([zeros, out, zeros])

    return pad_to_frame_size(out, frame_size=frame_size)


def pad_left_edge(
    wav: np.ndarray,
    sr: int,
    pad_ms: float = 100.0,
    fade_in_ms: float = 5.0,
    frame_size: int = 960,
) -> np.ndarray:
    """Apply fade-in and left zero padding only; truncate right edge to a multiple of frame_size."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32, copy=False)
    out = np.array(arr, dtype=np.float32, copy=True)

    n = out.size
    if n > 0:
        fade_in_n = min(n, max(0, int(round(sr * fade_in_ms / 1000.0))))
        if fade_in_n == 1:
            out[0] = 0.0
        elif fade_in_n > 1:
            t = np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)
            out[:fade_in_n] *= 0.5 * (1.0 - np.cos(np.pi * t))

    pad_n = max(0, int(round(sr * pad_ms / 1000.0)))
    if pad_n > 0:
        out = np.concatenate([np.zeros(pad_n, dtype=np.float32), out])

    if frame_size > 1:
        trunc_len = (out.size // frame_size) * frame_size
        out = out[:trunc_len]
    return np.ascontiguousarray(out, dtype=np.float32)


def add_left_edge_space(ids: list[int], alphabet: Alphabet) -> list[int]:
    """Ensure token ID sequence starts with a single space token (without adding a trailing one)."""
    if not ids:
        return []
    space_id = alphabet.char_to_id.get(" ")
    if space_id is None:
        raise ValueError("Alphabet does not contain space token ' '")
    out = list(ids)
    if out[0] != space_id:
        out.insert(0, space_id)
    return out


def add_edge_spaces(ids: list[int], alphabet: Alphabet) -> list[int]:
    """Ensure token ID sequence starts and ends with a single space token."""
    if not ids:
        return []
    space_id = alphabet.char_to_id.get(" ")
    if space_id is None:
        raise ValueError("Alphabet does not contain space token ' '")
    out = list(ids)
    if out[0] != space_id:
        out.insert(0, space_id)
    if out[-1] != space_id:
        out.append(space_id)
    return out


def add_edge_spaces_text(text: str) -> str:
    """Ensure text starts and ends with a single ASCII space."""
    if not text:
        return ""
    if not text.startswith(" "):
        text = " " + text
    if not text.endswith(" "):
        text = text + " "
    return text


def trim_edge_audio(
    wav: torch.Tensor,
    lead_frames: int,
    trail_frames: int = 0,
    *,
    sr: int = 24000,
    hop_length: int = 240,
    keep_edge_ms: float = 50.0,
    right_silence_db: float = 40.0,
) -> torch.Tensor:
    """Trim leading edge-space frames and trailing silence by energy, keeping keep_edge_ms."""
    keep_samples = max(0, int(round(sr * keep_edge_ms / 1000.0)))
    total = int(wav.shape[-1])
    if total == 0:
        return wav

    trim_left = max(0, int(lead_frames) * hop_length - keep_samples)
    if trim_left >= total:
        return wav
    out = wav[..., trim_left:]

    # Trim right edge by frame energy (trailing silence is absorbed by '.' rather than trail space)
    x_np = out.detach().float().cpu().numpy()
    if x_np.ndim > 1:
        x_np = x_np.mean(axis=tuple(range(x_np.ndim - 1)))
    n = x_np.size
    frame_len = max(1, int(round(sr * 0.020)))
    hop_len = max(1, int(round(sr * 0.010)))

    if n >= frame_len:
        sq = np.square(x_np.astype(np.float64))
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        starts = np.arange(0, n - frame_len + 1, hop_len, dtype=np.int64)
        rms = np.sqrt(np.maximum((csum[starts + frame_len] - csum[starts]) / frame_len, 0.0))
        ref_rms = float(np.percentile(rms, 90))
        if ref_rms > 1e-6:
            thresh = ref_rms * (10.0 ** (-float(right_silence_db) / 20.0))
            active = np.flatnonzero(rms >= thresh)
            if active.size > 0:
                speech_end = int(starts[active[-1]]) + frame_len
                keep_end = min(n, speech_end + keep_samples)
                return out[..., :keep_end]

    # Fallback for very short or completely silent waveforms
    trim_right = max(0, int(trail_frames) * hop_length - keep_samples)
    if trim_right > 0 and trim_right < n:
        return out[..., : n - trim_right]
    return out
