"""Evaluate Teacher TTS: CER, WavLM speaker similarity, noise floor / SNR, and RTF."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from ktts.data.dataset import load_manifest
from ktts.data.edges import pad_edges
from ktts.data.prepare import Alphabet, resample_audio
from ktts.data.teacher_data import text_to_ids
from ktts.eval.audio_metrics import pause_noise_file
from ktts.eval.audit import WavLMSpeakerEmbedder, audit_wav_file
from ktts.eval.cer import KazakhWhisperASR, compute_cer
from ktts.paths import get_data_paths
from ktts.training.train_aligner import load_aligner_from_checkpoint
from ktts.training.train_autoencoder import load_autoencoder_from_checkpoint
from ktts.training.train_teacher import (
    load_teacher_from_checkpoint,
    resolve_speaker_id,
    synthesize_from_ids,
)


def _summarize_pause_noise(rows: list[dict[str, float | None]]) -> dict[str, float | None]:
    keys = ("pause_frac", "band_0_1k_db", "band_1_4k_db", "band_4_12k_db", "spectral_flatness")
    out: dict[str, float | None] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    return out


def _diff_pause_noise(
    synth: dict[str, float | None],
    orig: dict[str, float | None],
) -> dict[str, float | None]:
    keys = ("pause_frac", "band_0_1k_db", "band_1_4k_db", "band_4_12k_db", "spectral_flatness")
    out: dict[str, float | None] = {}
    for k in keys:
        sv, ov = synth.get(k), orig.get(k)
        out[k] = round(float(sv - ov), 4) if (sv is not None and ov is not None) else None
    return out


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


def _encode_prompt(
    prompt_wav_path: Path,
    prompt_text: str,
    alphabet: Alphabet,
    autoencoder: torch.nn.Module,
    aligner: torch.nn.Module,
    mel_extractor: torch.nn.Module,
    ch_mean: torch.Tensor,
    ch_std: torch.Tensor,
    device: torch.device,
    edges: dict[str, Any] | None = None,
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    sr = autoencoder.cfg.sample_rate
    frame_size = autoencoder.frame_size
    p_wav, p_sr = sf.read(str(prompt_wav_path), dtype="float32", always_2d=False)
    if p_wav.ndim > 1:
        p_wav = p_wav.mean(axis=1)
    if p_sr != sr:
        p_wav = resample_audio(p_wav, p_sr, sr)
    if edges:
        p_wav = pad_edges(
            p_wav,
            sr=sr,
            pad_ms=float(edges.get("pad_ms", 100.0)),
            fade_in_ms=float(edges.get("fade_in_ms", 5.0)),
            fade_out_ms=float(edges.get("fade_out_ms", 10.0)),
            frame_size=frame_size,
        )
        edge_spaces = bool(edges.get("edge_spaces", False))
    else:
        trunc = (len(p_wav) // frame_size) * frame_size
        if trunc < frame_size:
            raise ValueError(f"Prompt audio too short ({len(p_wav)} samples < {frame_size})")
        p_wav = p_wav[:trunc]
        edge_spaces = False
    p_wav_t = torch.from_numpy(np.ascontiguousarray(p_wav, dtype=np.float32)).to(device)
    p_mean, _ = autoencoder.encode(p_wav_t.unsqueeze(0))
    p_lat = ((p_mean.float() - ch_mean) / ch_std).squeeze(0).transpose(0, 1)
    p_ids = text_to_ids(prompt_text, alphabet, edge_spaces=edge_spaces)
    p_mel = mel_extractor(p_wav_t.unsqueeze(0))
    p_durs = aligner.durations(
        torch.tensor(p_ids, dtype=torch.long, device=device), p_mel.squeeze(0)
    )
    return p_ids, p_durs, p_lat


def _load_text_lines(texts_path: Path) -> list[str]:
    lines: list[str] = []
    for raw in texts_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            lines.append(line)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Teacher TTS quality and speed.")
    parser.add_argument("--teacher", type=Path, required=True, help="Teacher checkpoint (.pt).")
    parser.add_argument("--aligner", type=Path, default=None, help="Aligner checkpoint (.pt).")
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
    parser.add_argument(
        "--texts",
        type=Path,
        default=None,
        help="UTF-8 file with one phrase per line (no reference audio).",
    )
    parser.add_argument(
        "--prompt-wav",
        type=Path,
        default=None,
        help="Fixed voice prompt WAV used for all phrases.",
    )
    parser.add_argument(
        "--prompt-text",
        default=None,
        help="Transcript of --prompt-wav (required with --prompt-wav).",
    )
    parser.add_argument(
        "--skip-unprompted",
        action="store_true",
        help="Skip unprompted synthesis and metrics.",
    )
    parser.add_argument("--speaker", default=None, help="Optional speaker label (e.g. F1).")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override KTTS_DATA.")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Max samples (default: all lines for --texts, 100 for --manifest).",
    )
    parser.add_argument("--n-steps", type=int, default=32)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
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
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if (args.prompt_wav is None) != (args.prompt_text is None):
        parser.error("--prompt-wav and --prompt-text must be provided together.")

    fixed_prompt = args.prompt_wav is not None
    use_texts = args.texts is not None
    run_prompted = fixed_prompt or (not use_texts)
    run_unprompted = not args.skip_unprompted

    if not run_prompted and not run_unprompted:
        parser.error(
            "Nothing to evaluate: --texts without --prompt-wav combined with --skip-unprompted."
        )
    if run_prompted and args.aligner is None:
        parser.error("--aligner is required for prompted synthesis.")

    paths = get_data_paths(args.data_dir)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    teacher_path = args.teacher.expanduser().resolve()
    teacher, t_step, extra = load_teacher_from_checkpoint(teacher_path, device=dev, use_ema=True)
    edges = extra.get("edges") if isinstance(extra.get("edges"), dict) else None
    edge_spaces = bool(edges and edges.get("edge_spaces", False))
    speaker_id = resolve_speaker_id(args.speaker, extra.get("speakers"))
    aligner = None
    mel_extractor = None
    if args.aligner is not None:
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

    # Evaluation entries: (item_id, text, orig_path, prompt_path, prompt_text)
    eval_entries: list[tuple[str, str, Path | None, Path | None, str | None]] = []
    source_desc: str
    if use_texts:
        assert args.texts is not None
        texts_path = args.texts.expanduser().resolve()
        lines = _load_text_lines(texts_path)
        if args.num_samples is not None:
            lines = lines[: args.num_samples]
        if not lines:
            raise ValueError(f"No non-empty lines found in {texts_path}")
        source_desc = str(texts_path)
        fixed_p_wav = (
            args.prompt_wav.expanduser().resolve() if args.prompt_wav is not None else None
        )
        for idx, text in enumerate(lines, start=1):
            eval_entries.append((f"{idx:03d}", text, None, fixed_p_wav, args.prompt_text))
    else:
        mf_path = (
            args.manifest.expanduser().resolve()
            if args.manifest is not None
            else paths.kazakhtts2_manifests / "F1" / "test.jsonl"
        )
        source_desc = str(mf_path)
        records = load_manifest(mf_path)
        num_samples = args.num_samples if args.num_samples is not None else 100
        if fixed_prompt:
            assert args.prompt_wav is not None
            fixed_p_wav = args.prompt_wav.expanduser().resolve()
            for rec in records[:num_samples]:
                orig_p = _resolve_audio(rec["audio_path"], paths.root)
                eval_entries.append(
                    (rec["utt_id"], rec["text"], orig_p, fixed_p_wav, args.prompt_text)
                )
        else:
            pairs = _pick_prompt_pairs(records, num_samples=num_samples, seed=args.seed)
            for rec, prompt_rec in pairs:
                orig_p = _resolve_audio(rec["audio_path"], paths.root)
                prompt_p = _resolve_audio(prompt_rec["audio_path"], paths.root)
                eval_entries.append(
                    (rec["utt_id"], rec["text"], orig_p, prompt_p, prompt_rec["text"])
                )

    run_tag = f"eval_teacher_{teacher_path.parent.parent.name}_step{t_step}"
    out_dir = args.out_dir.expanduser().resolve() if args.out_dir else paths.reports / run_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_prompted_dir = out_dir / "wav_prompted"
    wav_unprompted_dir = out_dir / "wav_unprompted"
    if run_prompted:
        wav_prompted_dir.mkdir(parents=True, exist_ok=True)
    if run_unprompted:
        wav_unprompted_dir.mkdir(parents=True, exist_ok=True)

    sr = autoencoder.cfg.sample_rate

    orig_paths: list[Path] = []
    prompt_paths: list[Path] = []
    prompted_wav_paths: list[Path] = []
    unprompted_wav_paths: list[Path] = []
    references: list[str] = []
    item_ids: list[str] = []

    lat_times_p: list[float] = []
    dec_times_p: list[float] = []
    audio_secs_p: list[float] = []
    lat_times_u: list[float] = []
    dec_times_u: list[float] = []
    audio_secs_u: list[float] = []

    synth_kwargs = {
        "speaker_id": speaker_id,
        "n_steps": args.n_steps,
        "cfg_scale": args.cfg_scale,
        "sway_coef": args.sway,
        "noise_temp": args.noise_temp,
        "cfg_t_min": args.cfg_t_min,
        "cfg_t_max": args.cfg_t_max,
        "device": dev,
        "trim_edge_spaces": edge_spaces,
        "keep_edge_ms": args.keep_edge_ms,
    }

    with torch.inference_mode():
        fixed_prompt_encoded: tuple[list[int], torch.Tensor, torch.Tensor] | None = None
        if fixed_prompt and args.prompt_wav is not None and args.prompt_text is not None:
            assert aligner is not None and mel_extractor is not None
            fixed_prompt_encoded = _encode_prompt(
                args.prompt_wav.expanduser().resolve(),
                args.prompt_text,
                alphabet,
                autoencoder,
                aligner,
                mel_extractor,
                ch_mean,
                ch_std,
                dev,
                edges=edges,
            )

        for i, (item_id, text, orig_p, prompt_p, prompt_txt) in enumerate(
            tqdm(eval_entries, desc="Synthesizing")
        ):
            target_ids = text_to_ids(text, alphabet, edge_spaces=edge_spaces)
            item_ids.append(item_id)
            references.append(text)
            if orig_p is not None:
                orig_paths.append(orig_p)
            if prompt_p is not None:
                prompt_paths.append(prompt_p)

            if run_prompted:
                if fixed_prompt_encoded is not None:
                    p_ids, p_durs, p_lat = fixed_prompt_encoded
                else:
                    assert prompt_p is not None and prompt_txt is not None
                    assert aligner is not None and mel_extractor is not None
                    p_ids, p_durs, p_lat = _encode_prompt(
                        prompt_p,
                        prompt_txt,
                        alphabet,
                        autoencoder,
                        aligner,
                        mel_extractor,
                        ch_mean,
                        ch_std,
                        dev,
                        edges=edges,
                    )
                wav_p, t_lat_p, t_dec_p = synthesize_from_ids(
                    teacher,
                    target_ids,
                    autoencoder,
                    ch_mean,
                    ch_std,
                    prompt_ids=p_ids,
                    prompt_durations=p_durs,
                    prompt_latents=p_lat,
                    seed=args.seed + i,
                    sep_id=alphabet.char_to_id.get(" "),
                    **synth_kwargs,
                )
                out_p = wav_prompted_dir / f"{item_id}.wav"
                sf.write(str(out_p), np.clip(wav_p.numpy(), -1.0, 1.0), sr)
                lat_times_p.append(t_lat_p)
                dec_times_p.append(t_dec_p)
                audio_secs_p.append(len(wav_p) / float(sr))
                prompted_wav_paths.append(out_p)

            if run_unprompted:
                wav_u, t_lat_u, t_dec_u = synthesize_from_ids(
                    teacher,
                    target_ids,
                    autoencoder,
                    ch_mean,
                    ch_std,
                    seed=args.seed + 10000 + i,
                    **synth_kwargs,
                )
                out_u = wav_unprompted_dir / f"{item_id}.wav"
                sf.write(str(out_u), np.clip(wav_u.numpy(), -1.0, 1.0), sr)
                lat_times_u.append(t_lat_u)
                dec_times_u.append(t_dec_u)
                audio_secs_u.append(len(wav_u) / float(sr))
                unprompted_wav_paths.append(out_u)

    # Free synthesis models before loading Whisper & WavLM to stay within 8 GB VRAM
    del teacher, aligner, autoencoder
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    asr = KazakhWhisperASR(device=str(dev))
    hyps_orig = asr.transcribe_files(orig_paths, show_progress=True) if orig_paths else []
    hyps_prompted = (
        asr.transcribe_files(prompted_wav_paths, show_progress=True) if prompted_wav_paths else []
    )
    hyps_unprompted = (
        asr.transcribe_files(unprompted_wav_paths, show_progress=True)
        if unprompted_wav_paths
        else []
    )
    del asr
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    sim_orig_pair: list[float] = []
    sim_prompted: list[float] = []
    sim_unprompted: list[float] = []
    if prompt_paths:
        embedder = WavLMSpeakerEmbedder(device=str(dev))
        prompt_emb_cache: dict[Path, torch.Tensor] = {}

        def _embed_prompt(p: Path) -> torch.Tensor:
            if p not in prompt_emb_cache:
                prompt_emb_cache[p] = embedder.embed_file(p)
            return prompt_emb_cache[p]

        for idx in tqdm(range(len(eval_entries)), desc="Speaker similarity"):
            e_prompt = _embed_prompt(prompt_paths[idx])
            if orig_paths:
                e_orig = embedder.embed_file(orig_paths[idx])
                sim_orig_pair.append(float(torch.dot(e_orig, e_prompt).item()))
            if prompted_wav_paths:
                e_sp = embedder.embed_file(prompted_wav_paths[idx])
                sim_prompted.append(float(torch.dot(e_sp, e_prompt).item()))
            if unprompted_wav_paths:
                e_su = embedder.embed_file(unprompted_wav_paths[idx])
                sim_unprompted.append(float(torch.dot(e_su, e_prompt).item()))

    # Audio audit (noise floor & SNR) and pause noise per WAV
    audits_p = [audit_wav_file(p) for p in prompted_wav_paths]
    audits_u = [audit_wav_file(p) for p in unprompted_wav_paths]
    pause_orig = [pause_noise_file(p) for p in orig_paths]
    pause_p = [pause_noise_file(p) for p in prompted_wav_paths]
    pause_u = [pause_noise_file(p) for p in unprompted_wav_paths]

    items_report: list[dict[str, Any]] = []
    for idx, item_id in enumerate(item_ids):
        entry: dict[str, Any] = {"id": item_id, "text": references[idx]}
        if prompted_wav_paths:
            p_info: dict[str, Any] = {
                "wav": str(prompted_wav_paths[idx]),
                "hyp": hyps_prompted[idx],
                "noise_floor_db": round(audits_p[idx].noise_floor_db, 3),
                "snr_db": round(audits_p[idx].snr_db, 3),
            }
            if sim_prompted:
                p_info["speaker_sim"] = round(sim_prompted[idx], 4)
            entry["prompted"] = p_info
        if unprompted_wav_paths:
            u_info: dict[str, Any] = {
                "wav": str(unprompted_wav_paths[idx]),
                "hyp": hyps_unprompted[idx],
                "noise_floor_db": round(audits_u[idx].noise_floor_db, 3),
                "snr_db": round(audits_u[idx].snr_db, 3),
            }
            if sim_unprompted:
                u_info["speaker_sim"] = round(sim_unprompted[idx], 4)
            entry["unprompted"] = u_info
        items_report.append(entry)

    report: dict[str, Any] = {
        "teacher_checkpoint": str(teacher_path),
        "teacher_step": t_step,
        "autoencoder_step": ae_step,
        "source": source_desc,
        "mode": "texts" if use_texts else "manifest",
        "speaker": args.speaker,
        "fixed_prompt_wav": str(args.prompt_wav.expanduser().resolve()) if fixed_prompt else None,
        "num_samples": len(eval_entries),
        "n_steps": args.n_steps,
        "cfg_scale": args.cfg_scale,
        "sway_coef": args.sway,
        "noise_temp": args.noise_temp,
        "cfg_t_min": args.cfg_t_min,
        "cfg_t_max": args.cfg_t_max,
    }
    if not use_texts:
        report["manifest"] = source_desc

    pause_orig_summary: dict[str, float | None] | None = None
    if orig_paths:
        report["cer_original"] = round(compute_cer(references, hyps_orig), 6)
        pause_orig_summary = _summarize_pause_noise(pause_orig)
        report["pause_noise_original"] = pause_orig_summary
    if prompted_wav_paths:
        tot_audio_p = max(1e-6, sum(audio_secs_p))
        report["cer_prompted"] = round(compute_cer(references, hyps_prompted), 6)
        if sim_orig_pair:
            report["speaker_sim_orig_vs_prompt"] = round(float(np.mean(sim_orig_pair)), 4)
        if sim_prompted:
            report["speaker_sim_prompted_vs_prompt"] = round(float(np.mean(sim_prompted)), 4)
        report["mean_noise_floor_db_prompted"] = round(
            float(np.mean([a.noise_floor_db for a in audits_p])), 3
        )
        report["mean_snr_db_prompted"] = round(float(np.mean([a.snr_db for a in audits_p])), 3)
        pause_p_summary = _summarize_pause_noise(pause_p)
        report["pause_noise_prompted"] = pause_p_summary
        if pause_orig_summary is not None:
            report["pause_noise_prompted_diff_vs_orig"] = _diff_pause_noise(
                pause_p_summary, pause_orig_summary
            )
        report["rtf_prompted"] = round((sum(lat_times_p) + sum(dec_times_p)) / tot_audio_p, 5)
        report["mean_latent_ms_prompted"] = round(1000.0 * float(np.mean(lat_times_p)), 2)
        report["mean_decode_ms_prompted"] = round(1000.0 * float(np.mean(dec_times_p)), 2)

    if unprompted_wav_paths:
        tot_audio_u = max(1e-6, sum(audio_secs_u))
        report["cer_unprompted"] = round(compute_cer(references, hyps_unprompted), 6)
        if sim_unprompted:
            report["speaker_sim_unprompted_vs_prompt"] = round(float(np.mean(sim_unprompted)), 4)
        report["mean_noise_floor_db_unprompted"] = round(
            float(np.mean([a.noise_floor_db for a in audits_u])), 3
        )
        report["mean_snr_db_unprompted"] = round(float(np.mean([a.snr_db for a in audits_u])), 3)
        pause_u_summary = _summarize_pause_noise(pause_u)
        report["pause_noise_unprompted"] = pause_u_summary
        if pause_orig_summary is not None:
            report["pause_noise_unprompted_diff_vs_orig"] = _diff_pause_noise(
                pause_u_summary, pause_orig_summary
            )
        report["rtf_unprompted"] = round((sum(lat_times_u) + sum(dec_times_u)) / tot_audio_u, 5)

    summary_only = dict(report)
    report["items"] = items_report

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary_only, ensure_ascii=False, indent=2))
    print(f"Saved report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
