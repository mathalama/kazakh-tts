"""Evaluate Teacher TTS: CER (synth vs original), WavLM speaker similarity, and RTF."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ktts.data.dataset import load_manifest
from ktts.data.prepare import Alphabet, resample_audio
from ktts.data.teacher_data import text_to_ids
from ktts.eval.cer import KazakhWhisperASR, compute_cer
from ktts.paths import get_data_paths
from ktts.training.train_aligner import load_aligner_from_checkpoint
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint
from ktts.training.train_teacher import load_teacher_from_checkpoint, synthesize_from_ids

WAVLM_SV_MODEL = "microsoft/wavlm-base-plus-sv"
WAVLM_SR = 16000


class WavLMSpeakerEmbedder:
    """Computes L2-normalized x-vector speaker embeddings with WavLMForXVector."""

    def __init__(self, model_id: str = WAVLM_SV_MODEL, device: str | None = None) -> None:
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = WavLMForXVector.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def embed_file(self, wav_path: Path) -> torch.Tensor:
        wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != WAVLM_SR:
            wav = resample_audio(wav, sr, WAVLM_SR)
        inputs = self.feature_extractor(wav, sampling_rate=WAVLM_SR, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        emb = self.model(**inputs).embeddings  # (1, D)
        return F.normalize(emb.float(), dim=-1).squeeze(0).cpu()


def _resolve_audio(raw_path: str, data_root: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return data_root / p if data_root is not None else p


def _pick_prompt_pairs(
    records: list[dict[str, Any]],
    num_samples: int,
    seed: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Select target phrases and random distinct 3-6 s same-speaker prompts."""
    rng = random.Random(seed)
    pool_3_6 = [r for r in records if 3.0 <= float(r.get("duration", 0.0)) <= 6.0]
    if len(pool_3_6) < 2:
        pool_3_6 = list(records)

    targets = list(records[:num_samples])
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rec in targets:
        candidates = [
            p
            for p in pool_3_6
            if p["utt_id"] != rec["utt_id"] and p.get("speaker") == rec.get("speaker")
        ]
        if not candidates:
            candidates = [p for p in records if p["utt_id"] != rec["utt_id"]]
        prompt = rng.choice(candidates)
        pairs.append((rec, prompt))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Teacher TTS quality and speed.")
    parser.add_argument("--teacher", type=Path, required=True, help="Teacher checkpoint (.pt).")
    parser.add_argument("--aligner", type=Path, required=True, help="Aligner checkpoint (.pt).")
    parser.add_argument(
        "--autoencoder", type=Path, required=True, help="Autoencoder checkpoint (.pt)."
    )
    parser.add_argument("--latent-stats", type=Path, default=None)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Evaluation manifest (default: manifests/kazakhtts2/F1/test.jsonl).",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    paths = get_data_paths(args.data_dir)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    teacher_path = args.teacher.expanduser().resolve()
    teacher, t_step, extra = load_teacher_from_checkpoint(teacher_path, device=dev, use_ema=True)
    aligner, mel_extractor, _ = load_aligner_from_checkpoint(
        args.aligner.expanduser().resolve(), device=dev
    )
    autoencoder, ae_step = load_autoencoder_from_checkpoint(
        args.autoencoder.expanduser().resolve(), device=dev
    )
    alphabet = Alphabet.load(paths.kazakhtts2_manifests / "alphabet.json")

    stats_path = args.latent_stats
    if stats_path is None:
        raw_stats = extra.get("latent_stats_path")
        if not raw_stats:
            parser.error("--latent-stats required (not stored in teacher checkpoint).")
        stats_path = Path(raw_stats)
    stats = json.loads(stats_path.expanduser().resolve().read_text(encoding="utf-8"))
    ch_mean = torch.tensor(stats["mean"], dtype=torch.float32, device=dev).view(1, -1, 1)
    ch_std = (
        torch.tensor(stats["std"], dtype=torch.float32, device=dev).clamp(min=1e-8).view(1, -1, 1)
    )

    mf_path = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else paths.kazakhtts2_manifests / "F1" / "test.jsonl"
    )
    records = load_manifest(mf_path)
    pairs = _pick_prompt_pairs(records, num_samples=args.num_samples, seed=args.seed)

    run_tag = f"eval_teacher_{teacher_path.parent.parent.name}_step{t_step}"
    out_dir = args.out_dir.expanduser().resolve() if args.out_dir else paths.reports / run_tag
    wav_prompted_dir = out_dir / "wav_prompted"
    wav_unprompted_dir = out_dir / "wav_unprompted"
    wav_prompted_dir.mkdir(parents=True, exist_ok=True)
    wav_unprompted_dir.mkdir(parents=True, exist_ok=True)

    sr = autoencoder.cfg.sample_rate
    frame_size = autoencoder.frame_size

    orig_paths: list[Path] = []
    prompt_paths: list[Path] = []
    prompted_wav_paths: list[Path] = []
    unprompted_wav_paths: list[Path] = []
    references: list[str] = []

    lat_times_p: list[float] = []
    dec_times_p: list[float] = []
    audio_secs_p: list[float] = []
    lat_times_u: list[float] = []
    dec_times_u: list[float] = []
    audio_secs_u: list[float] = []

    with torch.inference_mode():
        for i, (rec, prompt_rec) in enumerate(tqdm(pairs, desc="Synthesizing")):
            target_ids = text_to_ids(rec["text"], alphabet)
            orig_p = _resolve_audio(rec["audio_path"], paths.root)
            prompt_p = _resolve_audio(prompt_rec["audio_path"], paths.root)

            # Prepare prompt context
            p_wav, p_sr = sf.read(str(prompt_p), dtype="float32", always_2d=False)
            if p_wav.ndim > 1:
                p_wav = p_wav.mean(axis=1)
            if p_sr != sr:
                p_wav = resample_audio(p_wav, p_sr, sr)
            trunc = (len(p_wav) // frame_size) * frame_size
            p_wav_t = torch.from_numpy(np.ascontiguousarray(p_wav[:trunc], dtype=np.float32)).to(
                dev
            )
            p_mean, _ = autoencoder.encode(p_wav_t.unsqueeze(0))
            p_lat = ((p_mean.float() - ch_mean) / ch_std).squeeze(0).transpose(0, 1)
            p_ids = text_to_ids(prompt_rec["text"], alphabet)
            p_mel = mel_extractor(p_wav_t.unsqueeze(0))
            p_durs = aligner.durations(
                torch.tensor(p_ids, dtype=torch.long, device=dev), p_mel.squeeze(0)
            )

            # Prompted synthesis
            wav_p, t_lat_p, t_dec_p = synthesize_from_ids(
                teacher,
                target_ids,
                autoencoder,
                ch_mean,
                ch_std,
                prompt_ids=p_ids,
                prompt_durations=p_durs,
                prompt_latents=p_lat,
                n_steps=args.n_steps,
                cfg_scale=args.cfg_scale,
                seed=args.seed + i,
                device=dev,
                sep_id=alphabet.char_to_id.get(" "),
            )
            out_p = wav_prompted_dir / f"{rec['utt_id']}.wav"
            sf.write(str(out_p), np.clip(wav_p.numpy(), -1.0, 1.0), sr)
            lat_times_p.append(t_lat_p)
            dec_times_p.append(t_dec_p)
            audio_secs_p.append(len(wav_p) / float(sr))

            # Unprompted synthesis
            wav_u, t_lat_u, t_dec_u = synthesize_from_ids(
                teacher,
                target_ids,
                autoencoder,
                ch_mean,
                ch_std,
                n_steps=args.n_steps,
                cfg_scale=args.cfg_scale,
                seed=args.seed + 10000 + i,
                device=dev,
            )
            out_u = wav_unprompted_dir / f"{rec['utt_id']}.wav"
            sf.write(str(out_u), np.clip(wav_u.numpy(), -1.0, 1.0), sr)
            lat_times_u.append(t_lat_u)
            dec_times_u.append(t_dec_u)
            audio_secs_u.append(len(wav_u) / float(sr))

            orig_paths.append(orig_p)
            prompt_paths.append(prompt_p)
            prompted_wav_paths.append(out_p)
            unprompted_wav_paths.append(out_u)
            references.append(rec["text"])

    # Free synthesis models before loading Whisper & WavLM to stay within 8 GB VRAM
    del teacher, aligner, autoencoder
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    asr = KazakhWhisperASR(device=str(dev))
    hyps_orig = asr.transcribe_files(orig_paths, show_progress=True)
    hyps_prompted = asr.transcribe_files(prompted_wav_paths, show_progress=True)
    hyps_unprompted = asr.transcribe_files(unprompted_wav_paths, show_progress=True)
    del asr
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    cer_orig = compute_cer(references, hyps_orig)
    cer_prompted = compute_cer(references, hyps_prompted)
    cer_unprompted = compute_cer(references, hyps_unprompted)

    embedder = WavLMSpeakerEmbedder(device=str(dev))
    sim_prompted: list[float] = []
    sim_unprompted: list[float] = []
    sim_orig_pair: list[float] = []
    for op, pp, sp, su in tqdm(
        list(zip(orig_paths, prompt_paths, prompted_wav_paths, unprompted_wav_paths, strict=True)),
        desc="Speaker similarity",
    ):
        e_orig = embedder.embed_file(op)
        e_prompt = embedder.embed_file(pp)
        e_sp = embedder.embed_file(sp)
        e_su = embedder.embed_file(su)
        sim_orig_pair.append(float(torch.dot(e_orig, e_prompt).item()))
        sim_prompted.append(float(torch.dot(e_sp, e_prompt).item()))
        sim_unprompted.append(float(torch.dot(e_su, e_prompt).item()))

    tot_audio_p = max(1e-6, sum(audio_secs_p))
    tot_audio_u = max(1e-6, sum(audio_secs_u))
    rtf_prompted = (sum(lat_times_p) + sum(dec_times_p)) / tot_audio_p
    rtf_unprompted = (sum(lat_times_u) + sum(dec_times_u)) / tot_audio_u

    report: dict[str, Any] = {
        "teacher_checkpoint": str(teacher_path),
        "teacher_step": t_step,
        "autoencoder_step": ae_step,
        "manifest": str(mf_path),
        "num_samples": len(pairs),
        "n_steps": args.n_steps,
        "cfg_scale": args.cfg_scale,
        "cer_original": round(cer_orig, 6),
        "cer_prompted": round(cer_prompted, 6),
        "cer_unprompted": round(cer_unprompted, 6),
        "speaker_sim_orig_vs_prompt": round(float(np.mean(sim_orig_pair)), 4),
        "speaker_sim_prompted_vs_prompt": round(float(np.mean(sim_prompted)), 4),
        "speaker_sim_unprompted_vs_prompt": round(float(np.mean(sim_unprompted)), 4),
        "rtf_prompted": round(rtf_prompted, 5),
        "rtf_unprompted": round(rtf_unprompted, 5),
        "mean_latent_ms_prompted": round(1000.0 * float(np.mean(lat_times_p)), 2),
        "mean_decode_ms_prompted": round(1000.0 * float(np.mean(dec_times_p)), 2),
    }

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
