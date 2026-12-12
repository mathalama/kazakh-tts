"""Extract normalized 25 Hz latents and 100 Hz character durations for teacher training."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from ktts.data.dataset import load_manifest
from ktts.data.edges import add_edge_spaces, add_edge_spaces_text, pad_edges, pad_to_frame_size
from ktts.data.prepare import Alphabet
from ktts.paths import get_data_paths
from ktts.training.train_aligner import load_aligner_from_checkpoint
from ktts.training.train_autoencoder import load_encoder_from_checkpoint


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def _parse_speaker_limits(spec: str | None) -> dict[str, int]:
    """Parse 'F1=2000,other=500' into a dict of per-speaker limits."""
    if not spec:
        return {}
    limits: dict[str, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split("=", 1)
        limits[k.strip()] = int(v.strip())
    return limits


def _filter_records_by_limits(
    records: list[dict[str, Any]],
    limits: dict[str, int],
) -> list[dict[str, Any]]:
    if not limits:
        return records
    default_limit = limits.get("other")
    counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for rec in records:
        spk = str(rec.get("speaker", ""))
        lim = limits.get(spk, default_limit)
        if lim is not None:
            cur = counts.get(spk, 0)
            if cur >= lim:
                continue
            counts[spk] = cur + 1
        selected.append(rec)
    return selected


def extract_teacher_dataset(
    encoder_path: Path,
    aligner_path: Path,
    latent_stats_path: Path,
    alphabet_path: Path,
    manifests: dict[str, Path],
    output_dir: Path,
    *,
    data_root: Path | None = None,
    speaker_limits: dict[str, int] | None = None,
    edges: bool = False,
    pad_ms: float = 100.0,
    fade_in_ms: float = 5.0,
    fade_out_ms: float = 10.0,
    device: str | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Extract float16 normalized latents and int16 100 Hz durations for each split."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder, enc_meta = load_encoder_from_checkpoint(encoder_path, device=dev)
    aligner, mel_extractor, aligner_step = load_aligner_from_checkpoint(aligner_path, device=dev)
    alphabet = Alphabet.load(alphabet_path)

    stats = json.loads(latent_stats_path.read_text(encoding="utf-8"))
    ch_mean = torch.tensor(stats["mean"], dtype=torch.float32, device=dev).view(1, -1, 1)
    ch_std = (
        torch.tensor(stats["std"], dtype=torch.float32, device=dev).clamp(min=1e-8).view(1, -1, 1)
    )

    frame_size = encoder.cfg.frame_size  # 960 at 25 Hz
    hop_length = aligner.cfg.hop_length  # 240 at 100 Hz
    if frame_size % hop_length != 0:
        raise ValueError(
            f"encoder frame_size ({frame_size}) must be a multiple of aligner hop ({hop_length})"
        )
    frames_per_latent = frame_size // hop_length

    output_dir.mkdir(parents=True, exist_ok=True)
    lat_root = output_dir / "latents"
    dur_root = output_dir / "durations"
    lat_root.mkdir(parents=True, exist_ok=True)
    dur_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    split_summaries: dict[str, Any] = {}
    total_written = 0
    total_skipped = 0
    total_bytes = 0
    dur_all_count = 0
    dur_one_count = 0
    dur_sum = 0

    with torch.inference_mode():
        for split_name, mf_path in manifests.items():
            records = load_manifest(mf_path)
            if speaker_limits and split_name == "train":
                records = _filter_records_by_limits(records, speaker_limits)

            out_mf = output_dir / f"{split_name}.jsonl"
            written = 0
            skipped = 0
            it = tqdm(records, desc=f"Extracting {split_name}") if show_progress else records

            with out_mf.open("w", encoding="utf-8") as fh:
                for rec in it:
                    raw_text = rec["text"]
                    text_ids = alphabet.encode(raw_text)
                    if not text_ids:
                        skipped += 1
                        continue
                    if edges:
                        text = add_edge_spaces_text(raw_text)
                        text_ids = add_edge_spaces(text_ids, alphabet)
                    else:
                        text = raw_text

                    audio_p = _resolve_audio(rec["audio_path"], data_root)
                    wav, sr = sf.read(str(audio_p), dtype="float32", always_2d=False)
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    if wav.size == 0:
                        skipped += 1
                        continue

                    if edges:
                        wav_padded = pad_edges(
                            wav,
                            sr=sr,
                            pad_ms=pad_ms,
                            fade_in_ms=fade_in_ms,
                            fade_out_ms=fade_out_ms,
                            frame_size=frame_size,
                        )
                    else:
                        wav_padded = pad_to_frame_size(wav, frame_size=frame_size)

                    padded_len = len(wav_padded)
                    if padded_len < frame_size:
                        skipped += 1
                        continue
                    num_lat = padded_len // frame_size
                    num_mel = num_lat * frames_per_latent
                    if num_mel < len(text_ids):
                        skipped += 1
                        continue

                    wav_t = torch.from_numpy(np.ascontiguousarray(wav_padded, dtype=np.float32)).to(
                        dev
                    )

                    # Latents in float32, normalized by channel stats, saved as float16
                    mean, _ = encoder(wav_t.unsqueeze(0))
                    z_norm = ((mean.float() - ch_mean) / ch_std).squeeze(0).cpu().numpy()
                    z_f16 = z_norm.astype(np.float16)

                    # Durations at 100 Hz on exact same truncated waveform
                    mel = mel_extractor(wav_t.unsqueeze(0))
                    ids_t = torch.tensor(text_ids, dtype=torch.long, device=dev)
                    durs = aligner.durations(ids_t, mel.squeeze(0)).cpu().numpy().astype(np.int16)
                    if int(durs.sum()) != num_mel:
                        raise RuntimeError(
                            f"Duration sum {int(durs.sum())} != {num_mel} for {rec['utt_id']}"
                        )

                    spk = str(rec.get("speaker", "unknown"))
                    uid = str(rec["utt_id"])
                    lat_rel = Path("latents") / spk / f"{uid}.npy"
                    dur_rel = Path("durations") / spk / f"{uid}.npy"
                    lat_abs = output_dir / lat_rel
                    dur_abs = output_dir / dur_rel
                    lat_abs.parent.mkdir(parents=True, exist_ok=True)
                    dur_abs.parent.mkdir(parents=True, exist_ok=True)
                    np.save(lat_abs, z_f16)
                    np.save(dur_abs, durs)

                    total_bytes += lat_abs.stat().st_size + dur_abs.stat().st_size
                    dur_all_count += len(durs)
                    dur_one_count += int((durs == 1).sum())
                    dur_sum += int(durs.sum())

                    entry = {
                        "utt_id": uid,
                        "speaker": spk,
                        "text": text,
                        "latent_path": str(lat_rel),
                        "duration_path": str(dur_rel),
                        "num_latent_frames": num_lat,
                        "num_mel_frames": num_mel,
                        "num_chars": len(text_ids),
                    }
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    written += 1

            total_written += written
            total_skipped += skipped
            split_summaries[split_name] = {
                "manifest": str(out_mf),
                "written": written,
                "skipped": skipped,
            }

    elapsed = max(1e-6, time.perf_counter() - t0)
    meta = {
        "encoder_path": str(encoder_path),
        "encoder_step": enc_meta["step"],
        "encoder_frozen": enc_meta["encoder_frozen"],
        "encoder_frozen_since_step": enc_meta["encoder_frozen_since_step"],
        "aligner_path": str(aligner_path),
        "aligner_step": aligner_step,
        "latent_stats_path": str(latent_stats_path),
        "alphabet_path": str(alphabet_path),
        "latent_rate_hz": encoder.cfg.latent_rate_hz,
        "latent_dim": encoder.cfg.latent_dim,
        "frame_size": frame_size,
        "frames_per_latent": frames_per_latent,
        "splits": split_summaries,
        "total_written": total_written,
        "total_skipped": total_skipped,
        "total_bytes": total_bytes,
        "bytes_per_utterance": round(total_bytes / max(1, total_written), 1),
        "elapsed_sec": round(elapsed, 2),
        "ms_per_utterance": round(1000.0 * elapsed / max(1, total_written), 2),
        "mean_char_duration_frames": round(dur_sum / max(1, dur_all_count), 3),
        "one_frame_char_count": dur_one_count,
        "one_frame_char_fraction": round(dur_one_count / max(1, dur_all_count), 5),
    }
    if edges:
        meta["edges"] = {
            "pad_ms": pad_ms,
            "fade_in_ms": fade_in_ms,
            "fade_out_ms": fade_out_ms,
            "edge_spaces": True,
        }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract latents and durations for teacher.")
    parser.add_argument(
        "--encoder",
        type=Path,
        required=True,
        help="Path to exported encoder (.pt) from scripts/export_encoder.py.",
    )
    parser.add_argument("--aligner", type=Path, required=True, help="Aligner checkpoint (.pt).")
    parser.add_argument(
        "--latent-stats",
        type=Path,
        required=True,
        help="latent_stats JSON from scripts/analyze_latents.py.",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Output folder name under KTTS_DATA/teacher/<name>.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=None,
        help="Train manifest (default: manifests/kazakhtts2/all/train.jsonl).",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        default=None,
        help="Val manifest (default: manifests/kazakhtts2/all/val.jsonl).",
    )
    parser.add_argument(
        "--speaker-limits",
        default=None,
        help="Optional train limits, e.g. 'F1=2000,other=500'.",
    )
    parser.add_argument(
        "--edges",
        action="store_true",
        help="Pad audio edges with fades and digital zeros, and add boundary space tokens.",
    )
    parser.add_argument("--pad-ms", type=float, default=100.0, help="Edge zero padding (ms).")
    parser.add_argument("--fade-in-ms", type=float, default=5.0, help="Edge fade-in (ms).")
    parser.add_argument("--fade-out-ms", type=float, default=10.0, help="Edge fade-out (ms).")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    train_mf = (
        args.train_manifest.expanduser().resolve()
        if args.train_manifest is not None
        else paths.kazakhtts2_manifests / "all" / "train.jsonl"
    )
    val_mf = (
        args.val_manifest.expanduser().resolve()
        if args.val_manifest is not None
        else paths.kazakhtts2_manifests / "all" / "val.jsonl"
    )
    manifests = {"train": train_mf, "val": val_mf}
    alphabet_path = paths.kazakhtts2_manifests / "alphabet.json"

    meta = extract_teacher_dataset(
        encoder_path=args.encoder.expanduser().resolve(),
        aligner_path=args.aligner.expanduser().resolve(),
        latent_stats_path=args.latent_stats.expanduser().resolve(),
        alphabet_path=alphabet_path,
        manifests=manifests,
        output_dir=paths.teacher / args.name,
        data_root=paths.root,
        speaker_limits=_parse_speaker_limits(args.speaker_limits),
        edges=args.edges,
        pad_ms=args.pad_ms,
        fade_in_ms=args.fade_in_ms,
        fade_out_ms=args.fade_out_ms,
        device=args.device,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
