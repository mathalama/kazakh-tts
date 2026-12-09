"""CER evaluation using shyngys879/kazakh-whisper-large-v3-turbo."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from ktts.data.dataset import load_manifest
from ktts.data.prepare import resample_audio

DEFAULT_WHISPER_MODEL = "shyngys879/kazakh-whisper-large-v3-turbo"
WHISPER_SR = 16000
_NON_WORD_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_cer(text: str) -> str:
    """Normalize Kazakh text for fair CER comparison."""
    text = unicodedata.normalize("NFC", text).lower()
    text = _NON_WORD_RE.sub(" ", text)
    text = text.replace("_", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def compute_cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Compute corpus-level Character Error Rate after normalization."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have the same length")
    if not references:
        return 0.0
    norm_refs = [normalize_for_cer(r) for r in references]
    norm_hyps = [normalize_for_cer(h) for h in hypotheses]
    # Filter out pairs where reference is empty after normalization
    pairs = [(r, h) for r, h in zip(norm_refs, norm_hyps, strict=True) if r]
    if not pairs:
        return 0.0
    r_list, h_list = zip(*pairs, strict=True)
    return float(jiwer.cer(list(r_list), list(h_list)))


class KazakhWhisperASR:
    """Wrapper around shyngys879/kazakh-whisper-large-v3-turbo."""

    def __init__(
        self,
        model_id: str = DEFAULT_WHISPER_MODEL,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            if self.device.startswith("cuda") and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            elif self.device.startswith("cuda"):
                dtype = torch.float16
            else:
                dtype = torch.float32
        self.dtype = dtype

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def transcribe_batch(
        self,
        waveforms_16k: Sequence[np.ndarray],
        language: str = "kk",
    ) -> list[str]:
        inputs = self.processor(
            list(waveforms_16k),
            sampling_rate=WHISPER_SR,
            return_tensors="pt",
            padding=True,
        )
        input_features = inputs.input_features.to(device=self.device, dtype=self.dtype)
        gen_kwargs: dict[str, Any] = {"task": "transcribe"}
        if language:
            gen_kwargs["language"] = language
        predicted_ids = self.model.generate(input_features, **gen_kwargs)
        texts = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)
        return [t.strip() for t in texts]

    def transcribe_files(
        self,
        wav_paths: Sequence[Path],
        batch_size: int = 8,
        language: str = "kk",
        show_progress: bool = True,
    ) -> list[str]:
        results: list[str] = []
        indices = range(0, len(wav_paths), batch_size)
        if show_progress:
            indices = tqdm(indices, desc="Transcribing")
        for start in indices:
            chunk = wav_paths[start : start + batch_size]
            wavs: list[np.ndarray] = []
            for p in chunk:
                audio, sr = sf.read(str(p), dtype="float32", always_2d=False)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != WHISPER_SR:
                    audio = resample_audio(audio, sr, WHISPER_SR)
                wavs.append(audio)
            results.extend(self.transcribe_batch(wavs, language=language))
        return results


def evaluate_manifest_cer(
    manifest_path: Path,
    data_root: Path | None = None,
    audio_override_dir: Path | None = None,
    model_id: str = DEFAULT_WHISPER_MODEL,
    batch_size: int = 8,
    max_samples: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate CER on a manifest (original wavs or synthesized wavs in audio_override_dir)."""
    records = load_manifest(manifest_path)
    if max_samples is not None:
        records = records[:max_samples]

    wav_paths: list[Path] = []
    references: list[str] = []
    utt_ids: list[str] = []

    for rec in records:
        if audio_override_dir is not None:
            p = audio_override_dir / f"{rec['utt_id']}.wav"
        else:
            raw_p = Path(rec["audio_path"])
            p = raw_p if raw_p.is_absolute() else (data_root / raw_p if data_root else raw_p)
        wav_paths.append(p)
        references.append(rec["text"])
        utt_ids.append(rec["utt_id"])

    asr = KazakhWhisperASR(model_id=model_id, device=device)
    hypotheses = asr.transcribe_files(wav_paths, batch_size=batch_size)

    overall_cer = compute_cer(references, hypotheses)
    details = []
    for uid, ref, hyp in zip(utt_ids, references, hypotheses, strict=True):
        details.append(
            {
                "utt_id": uid,
                "reference": ref,
                "hypothesis": hyp,
                "cer": round(compute_cer([ref], [hyp]), 6),
            }
        )

    return {
        "model_id": model_id,
        "manifest": str(manifest_path),
        "num_samples": len(records),
        "cer": round(overall_cer, 6),
        "details": details,
    }


def save_cer_report(report: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
