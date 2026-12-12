"""Synthesize Kazakh speech from text using Teacher + Aligner + Autoencoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ktts.data.prepare import Alphabet
from ktts.data.teacher_data import text_to_ids
from ktts.paths import get_data_paths
from ktts.training.train_aligner import load_aligner_from_checkpoint
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint
from ktts.training.train_teacher import (
    encode_prompt_context,
    load_teacher_from_checkpoint,
    resolve_speaker_id,
    synthesize_from_ids,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize speech with Teacher TTS.")
    parser.add_argument("--text", required=True, help="Kazakh text to synthesize.")
    parser.add_argument("--out", type=Path, required=True, help="Output WAV path.")
    parser.add_argument("--teacher", type=Path, required=True, help="Teacher checkpoint (.pt).")
    parser.add_argument(
        "--autoencoder", type=Path, required=True, help="Autoencoder checkpoint (.pt)."
    )
    parser.add_argument(
        "--aligner",
        type=Path,
        default=None,
        help="Aligner checkpoint (.pt), required when --prompt-wav is provided.",
    )
    parser.add_argument(
        "--latent-stats",
        type=Path,
        default=None,
        help="latent_stats JSON (default: from teacher checkpoint extra).",
    )
    parser.add_argument("--prompt-wav", type=Path, default=None, help="Optional voice prompt WAV.")
    parser.add_argument(
        "--prompt-text",
        default=None,
        help="Transcript of --prompt-wav (required if --prompt-wav is given).",
    )
    parser.add_argument("--speaker", default=None, help="Optional speaker label (e.g. F1).")
    parser.add_argument("--alphabet", type=Path, default=None, help="Path to alphabet.json.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--n-steps", type=int, default=32, help="Euler ODE steps.")
    parser.add_argument("--cfg-scale", type=float, default=2.0, help="Classifier-free guidance.")
    parser.add_argument("--sway", type=float, default=0.0, help="F5-TTS sway sampling coef.")
    parser.add_argument("--noise-temp", type=float, default=1.0, help="Initial noise temperature.")
    parser.add_argument("--cfg-t-min", type=float, default=0.0, help="Min t for CFG.")
    parser.add_argument("--cfg-t-max", type=float, default=1.0, help="Max t for CFG.")
    parser.add_argument(
        "--keep-edge-ms",
        type=float,
        default=50.0,
        help="Edge silence to keep on each side when trimming boundary space frames (ms).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if (args.prompt_wav is None) != (args.prompt_text is None):
        parser.error("--prompt-wav and --prompt-text must be provided together.")
    if args.prompt_wav is not None and args.aligner is None:
        parser.error("--aligner is required when synthesizing with --prompt-wav.")

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    teacher, t_step, extra = load_teacher_from_checkpoint(
        args.teacher.expanduser().resolve(), device=dev, use_ema=True
    )
    autoencoder, ae_step = load_autoencoder_from_checkpoint(
        args.autoencoder.expanduser().resolve(), device=dev
    )

    if args.alphabet is not None:
        alphabet = Alphabet.load(args.alphabet.expanduser().resolve())
    else:
        paths = get_data_paths(args.data_dir)
        alphabet = Alphabet.load(paths.kazakhtts2_manifests / "alphabet.json")

    stats_path = args.latent_stats
    if stats_path is None:
        raw_stats = extra.get("latent_stats_path")
        if not raw_stats:
            parser.error("--latent-stats is required (not found in teacher checkpoint).")
        stats_path = Path(raw_stats)
    stats = json.loads(stats_path.expanduser().resolve().read_text(encoding="utf-8"))
    ch_mean = torch.tensor(stats["mean"], dtype=torch.float32, device=dev).view(1, -1, 1)
    ch_std = (
        torch.tensor(stats["std"], dtype=torch.float32, device=dev).clamp(min=1e-8).view(1, -1, 1)
    )

    edges = extra.get("edges") if isinstance(extra.get("edges"), dict) else None
    edge_spaces = bool(edges and edges.get("edge_spaces", False))
    target_ids = text_to_ids(args.text, alphabet, edge_spaces=edge_spaces)
    speaker_id = resolve_speaker_id(args.speaker, extra.get("speakers"))

    prompt_ids: list[int] | None = None
    prompt_durs: torch.Tensor | None = None
    prompt_lats: torch.Tensor | None = None
    if args.prompt_wav is not None and args.prompt_text is not None and args.aligner is not None:
        aligner, mel_extractor, _ = load_aligner_from_checkpoint(
            args.aligner.expanduser().resolve(), device=dev
        )
        prompt_ids, prompt_durs, prompt_lats = encode_prompt_context(
            prompt_wav_path=args.prompt_wav.expanduser().resolve(),
            prompt_text=args.prompt_text,
            alphabet=alphabet,
            autoencoder=autoencoder,
            aligner=aligner,
            mel_extractor=mel_extractor,
            ch_mean=ch_mean,
            ch_std=ch_std,
            device=dev,
            edges=edges,
        )

    wav, latent_sec, decode_sec = synthesize_from_ids(
        teacher=teacher,
        target_ids=target_ids,
        autoencoder=autoencoder,
        ch_mean=ch_mean,
        ch_std=ch_std,
        prompt_ids=prompt_ids,
        prompt_durations=prompt_durs,
        prompt_latents=prompt_lats,
        speaker_id=speaker_id,
        n_steps=args.n_steps,
        cfg_scale=args.cfg_scale,
        sway_coef=args.sway,
        noise_temp=args.noise_temp,
        cfg_t_min=args.cfg_t_min,
        cfg_t_max=args.cfg_t_max,
        seed=args.seed,
        device=dev,
        sep_id=alphabet.char_to_id.get(" "),
        trim_edge_spaces=edge_spaces,
        keep_edge_ms=args.keep_edge_ms,
    )

    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav_np = np.clip(wav.numpy(), -1.0, 1.0)
    sr = autoencoder.cfg.sample_rate
    sf.write(str(out_path), wav_np, sr)

    dur_sec = len(wav_np) / float(sr)
    total_sec = latent_sec + decode_sec
    rtf = total_sec / max(1e-6, dur_sec)
    mode = "prompted" if prompt_ids is not None else "unprompted"
    print(
        f"Synthesized ({mode}, teacher step={t_step}, ae step={ae_step}): "
        f"audio={dur_sec:.2f}s | latents={latent_sec * 1000:.1f}ms | "
        f"decoder={decode_sec * 1000:.1f}ms | RTF={rtf:.4f} -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
