"""Tests for edge padding, boundary spaces, synthesis trimming, exclude lists, and truncation."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ktts.data.edges import (
    add_edge_spaces,
    add_edge_spaces_text,
    add_left_edge_space,
    pad_edges,
    pad_left_edge,
    pad_to_frame_size,
    trim_edge_audio,
)
from ktts.data.prepare import Alphabet
from ktts.data.teacher_data import load_exclude_lists, text_to_ids
from ktts.models.aligner import AlignerConfig, AlignerMelExtractor, AlignmentModel
from ktts.models.autoencoder import AudioAutoencoder, AutoencoderConfig
from ktts.models.teacher import TeacherConfig, TeacherModel
from ktts.training.train_teacher import (
    encode_prompt_context,
    load_teacher_from_checkpoint,
    synthesize_from_ids,
    train_teacher,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _make_alphabet() -> Alphabet:
    tokens = ["<pad>", "<unk>", " ", "а", "б", "с", "ә", "л", "е", "м", "."]
    return Alphabet(tokens=tokens, counts={t: 1 for t in tokens})


def test_pad_edges_length_zeros_smooth_and_middle_preserved() -> None:
    sr = 24000
    pad_ms = 100.0
    fade_in_ms = 5.0
    fade_out_ms = 10.0
    frame_size = 960
    # Non-multiple of 960, constant amplitude 0.8
    orig_len = 5000
    wav = np.full(orig_len, 0.8, dtype=np.float32)

    out = pad_edges(
        wav,
        sr=sr,
        pad_ms=pad_ms,
        fade_in_ms=fade_in_ms,
        fade_out_ms=fade_out_ms,
        frame_size=frame_size,
    )

    pad_n = int(round(sr * pad_ms / 1000.0))  # 2400
    fade_in_n = int(round(sr * fade_in_ms / 1000.0))  # 120
    fade_out_n = int(round(sr * fade_out_ms / 1000.0))  # 240

    expected_min = orig_len + 2 * pad_n
    expected_len = int(math.ceil(expected_min / frame_size) * frame_size)
    assert len(out) == expected_len
    assert len(out) % frame_size == 0

    # Exact digital zeros on left and right padding regions
    assert np.all(out[:pad_n] == 0.0)
    assert np.all(out[pad_n + orig_len :] == 0.0)

    # No jump at fade boundaries: boundary samples are 0, adjacent non-zero samples are small
    assert abs(float(out[pad_n])) < 1e-6
    assert abs(float(out[pad_n + 1])) < 0.01
    assert abs(float(out[pad_n + orig_len - 1])) < 1e-6
    assert abs(float(out[pad_n + orig_len - 2])) < 0.01

    # Middle speech region is completely unchanged
    mid_start = pad_n + fade_in_n
    mid_end = pad_n + orig_len - fade_out_n
    assert np.array_equal(out[mid_start:mid_end], wav[fade_in_n : orig_len - fade_out_n])

    # Input not mutated
    assert np.all(wav == 0.8)


def test_pad_to_frame_size_does_not_truncate_tail() -> None:
    frame_size = 960
    for length in (1, 100, 959, 960, 961, 2000):
        wav = np.ones(length, dtype=np.float32)
        out = pad_to_frame_size(wav, frame_size=frame_size)
        expected_latents = int(math.ceil(length / frame_size))
        assert len(out) == expected_latents * frame_size
        assert np.array_equal(out[:length], wav)
        if len(out) > length:
            assert np.all(out[length:] == 0.0)


def test_add_edge_spaces_idempotent_and_text_to_ids() -> None:
    alpha = _make_alphabet()
    sp = alpha.char_to_id[" "]

    base_ids = alpha.encode("сәлем.")
    with_sp = add_edge_spaces(base_ids, alpha)
    assert with_sp[0] == sp and with_sp[-1] == sp
    assert len(with_sp) == len(base_ids) + 2

    # Idempotent: does not double spaces
    assert add_edge_spaces(with_sp, alpha) == with_sp
    assert add_edge_spaces([], alpha) == []
    assert add_edge_spaces_text("сәлем.") == " сәлем. "
    assert add_edge_spaces_text(" сәлем. ") == " сәлем. "

    # text_to_ids with and without edge_spaces
    ids_plain = text_to_ids("Сәлем.", alpha, edge_spaces=False)
    ids_edges = text_to_ids("Сәлем.", alpha, edge_spaces=True)
    assert ids_plain == base_ids
    assert ids_edges == [sp, *base_ids, sp]


def test_trim_edge_audio_and_synthesis_keeps_keep_edge_ms() -> None:
    sr = 24000
    hop = 240  # 10 ms per 100 Hz frame
    # 120 ms lead silence + 500 ms speech (0.5 amplitude) + 250 ms trailing silence
    lead_n = 12 * hop  # 2880
    speech_n = 50 * hop  # 12000
    trail_n = 25 * hop  # 6000
    wav = torch.cat(
        [
            torch.zeros(lead_n, dtype=torch.float32),
            torch.full((speech_n,), 0.5, dtype=torch.float32),
            torch.zeros(trail_n, dtype=torch.float32),
        ]
    )
    # Even when trail_frames=2 (absorbed by '.'), right edge is trimmed by energy to ~50 ms
    trimmed = trim_edge_audio(
        wav, lead_frames=12, trail_frames=2, sr=sr, hop_length=hop, keep_edge_ms=50.0
    )
    # Left trimmed: 12*240 - 1200 = 1680 -> 1200 samples (50 ms) of lead silence remain
    # Right trimmed by energy: ~1200 samples (50 ms) of trail silence remain (within 1 hop)
    expected_len = 1200 + speech_n + 1200
    assert abs(len(trimmed) - expected_len) <= hop

    # Synthesis integration with fixed predicted durations
    alpha = _make_alphabet()
    t_cfg = TeacherConfig(
        vocab_size=len(alpha.tokens),
        latent_dim=8,
        frames_per_latent=4,
        text_dim=16,
        text_layers=1,
        text_heads=2,
        dit_dim=16,
        dit_layers=1,
        dit_heads=2,
        conv_pos_kernel=3,
        conv_pos_layers=1,
        dur_dim=16,
        dur_layers=1,
        dur_heads=2,
    )
    teacher = TeacherModel(t_cfg).eval()
    ae_cfg = AutoencoderConfig(
        latent_rate_hz=25.0,
        latent_dim=8,
        encoder_dim=16,
        encoder_intermediate_dim=32,
        encoder_blocks_per_stage=1,
        decoder_dim=16,
        decoder_intermediate_dim=32,
        decoder_num_layers=1,
    )
    ae = AudioAutoencoder(ae_cfg).eval()

    # Monkeypatch duration predictor to return [12, 6, 6, 16] (sum 40 frames = 10 latents)
    fixed_durs = torch.tensor([[12, 6, 6, 16]], dtype=torch.long)
    teacher.duration_predictor.predict = lambda *a, **kw: fixed_durs  # type: ignore[method-assign]

    ch_mean = torch.zeros(1, 8, 1)
    ch_std = torch.ones(1, 8, 1)
    ids = text_to_ids("аб", alpha, edge_spaces=True)
    assert len(ids) == 4

    wav_full, _, _ = synthesize_from_ids(
        teacher, ids, ae, ch_mean, ch_std, n_steps=2, seed=7, trim_edge_spaces=False
    )
    wav_trim, _, _ = synthesize_from_ids(
        teacher,
        ids,
        ae,
        ch_mean,
        ch_std,
        n_steps=2,
        seed=7,
        trim_edge_spaces=True,
        keep_edge_ms=50.0,
    )
    # 10 latents = 9600 samples; at least lead trim (12*240 - 1200 = 1680 samples) is removed
    assert len(wav_full) == 10 * 960
    assert len(wav_trim) <= len(wav_full) - 1680


def test_load_exclude_lists_string_and_list(tmp_path: Path) -> None:
    f1 = tmp_path / "ex1.txt"
    f2 = tmp_path / "ex2.txt"
    f1.write_text("# comment\nutt_1\nutt_2\n", encoding="utf-8")
    f2.write_text("utt_2\nutt_3\n", encoding="utf-8")

    single = load_exclude_lists("ex1.txt", data_root=tmp_path)
    assert single == {"utt_1", "utt_2"}

    merged = load_exclude_lists(["ex1.txt", "ex2.txt"], data_root=tmp_path)
    assert merged == {"utt_1", "utt_2", "utt_3"}
    assert load_exclude_lists(None, data_root=tmp_path) is None


def test_extract_teacher_dataset_no_tail_truncation_and_edges(tmp_path: Path) -> None:
    from extract_teacher_data import extract_teacher_dataset

    alpha = _make_alphabet()
    alpha_path = tmp_path / "alphabet.json"
    alpha.save(alpha_path)

    ae_cfg = AutoencoderConfig(
        latent_rate_hz=25.0,
        latent_dim=8,
        encoder_dim=16,
        encoder_intermediate_dim=32,
        encoder_blocks_per_stage=1,
        decoder_dim=16,
        decoder_intermediate_dim=32,
        decoder_num_layers=1,
    )
    ae = AudioAutoencoder(ae_cfg).eval()
    enc_path = tmp_path / "enc.pt"
    torch.save(
        {
            "model_config": asdict(ae_cfg),
            "encoder": ae.encoder.state_dict(),
            "step": 100,
            "encoder_frozen": True,
            "encoder_frozen_since_step": 100,
        },
        enc_path,
    )

    al_cfg = AlignerConfig(vocab_size=len(alpha.tokens), dim=16)
    aligner = AlignmentModel(al_cfg).eval()
    al_path = tmp_path / "aligner.pt"
    torch.save(
        {"model": aligner.state_dict(), "step": 10, "extra": {"model_config": asdict(al_cfg)}},
        al_path,
    )

    stats_path = tmp_path / "stats.json"
    stats_path.write_text(json.dumps({"mean": [0.0] * 8, "std": [1.0] * 8}), encoding="utf-8")

    # Wav length 2900 (not multiple of 960): ceil(2900/960) = 4 latents, 16 mel frames
    wav_path = tmp_path / "u1.wav"
    sf.write(str(wav_path), np.full(2900, 0.1, dtype=np.float32), 24000)

    mf_path = tmp_path / "train.jsonl"
    mf_path.write_text(
        json.dumps({"utt_id": "u1", "speaker": "F1", "text": "сәлем.", "audio_path": str(wav_path)})
        + "\n",
        encoding="utf-8",
    )

    # Without --edges: tail is padded, not truncated
    out_plain = tmp_path / "out_plain"
    meta_plain = extract_teacher_dataset(
        encoder_path=enc_path,
        aligner_path=al_path,
        latent_stats_path=stats_path,
        alphabet_path=alpha_path,
        manifests={"train": mf_path},
        output_dir=out_plain,
        edges=False,
        device="cpu",
        show_progress=False,
    )
    assert "edges" not in meta_plain
    rec_plain = json.loads((out_plain / "train.jsonl").read_text(encoding="utf-8").strip())
    assert rec_plain["num_latent_frames"] == int(math.ceil(2900 / 960))
    assert rec_plain["text"] == "сәлем."

    # With --edges: padded + edge spaces + meta["edges"]
    out_edges = tmp_path / "out_edges"
    meta_edges = extract_teacher_dataset(
        encoder_path=enc_path,
        aligner_path=al_path,
        latent_stats_path=stats_path,
        alphabet_path=alpha_path,
        manifests={"train": mf_path},
        output_dir=out_edges,
        edges=True,
        device="cpu",
        show_progress=False,
    )
    assert meta_edges["edges"] == {
        "pad_ms": 100.0,
        "fade_in_ms": 5.0,
        "fade_out_ms": 10.0,
        "edge_spaces": True,
    }
    rec_edges = json.loads((out_edges / "train.jsonl").read_text(encoding="utf-8").strip())
    assert rec_edges["text"] == " сәлем. "
    expected_edge_lat = int(math.ceil((2900 + 2 * 2400) / 960))
    assert rec_edges["num_latent_frames"] == expected_edge_lat
    durs = np.load(out_edges / rec_edges["duration_path"])
    assert len(durs) == len(" сәлем. ")
    assert int(durs.sum()) == expected_edge_lat * 4


def test_train_teacher_saves_edges_in_checkpoint(tmp_path: Path) -> None:
    alpha = _make_alphabet()
    alpha_path = tmp_path / "alphabet.json"
    alpha.save(alpha_path)

    teacher_dir = tmp_path / "teacher_data"
    (teacher_dir / "latents" / "F1").mkdir(parents=True)
    (teacher_dir / "durations" / "F1").mkdir(parents=True)

    np.save(teacher_dir / "latents" / "F1" / "u1.npy", np.zeros((8, 4), dtype=np.float16))
    np.save(teacher_dir / "durations" / "F1" / "u1.npy", np.array([4, 4, 4, 4], dtype=np.int16))
    rec = {
        "utt_id": "u1",
        "speaker": "F1",
        "text": " аб ",
        "latent_path": "latents/F1/u1.npy",
        "duration_path": "durations/F1/u1.npy",
        "num_latent_frames": 4,
        "num_mel_frames": 16,
        "num_chars": 4,
    }
    (teacher_dir / "train.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    (teacher_dir / "val.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    edges_meta = {"pad_ms": 100.0, "fade_in_ms": 5.0, "fade_out_ms": 10.0, "edge_spaces": True}
    (teacher_dir / "meta.json").write_text(
        json.dumps({"edges": edges_meta, "alphabet_path": str(alpha_path)}), encoding="utf-8"
    )

    cfg = {
        "model": {
            "vocab_size": len(alpha.tokens),
            "latent_dim": 8,
            "frames_per_latent": 4,
            "text_dim": 16,
            "text_layers": 1,
            "text_heads": 2,
            "dit_dim": 16,
            "dit_layers": 1,
            "dit_heads": 2,
            "conv_pos_kernel": 3,
            "conv_pos_layers": 1,
            "dur_dim": 16,
            "dur_layers": 1,
            "dur_heads": 2,
        },
        "data": {
            "teacher_dir": str(teacher_dir),
            "alphabet_path": str(alpha_path),
            "max_frames_per_batch": 100,
            "num_workers": 0,
        },
        "loss": {"dur_weight": 1.0, "aux_weight": 0.1, "aux_off_step": 10},
        "training": {
            "seed": 42,
            "max_steps": 1,
            "warmup_steps": 1,
            "lr_schedule": "wsd",
            "decay_steps": 0,
            "lr": 1e-4,
            "bf16": False,
            "log_interval": 1,
            "val_interval": 1,
            "checkpoint_interval": 1,
        },
    }
    run_dir = tmp_path / "run"
    result = train_teacher(cfg, run_dir=run_dir, device_str="cpu")
    _, _, extra = load_teacher_from_checkpoint(Path(result["latest_checkpoint"]), device="cpu")
    assert extra["edges"] == edges_meta


def test_find_truncated_utterances(tmp_path: Path) -> None:
    from find_truncated import classify_text_end, compute_end_rel_db, find_truncated_utterances

    assert classify_text_end("сәлем.") == (".", False)
    assert classify_text_end("сәлем,") == (",", False)
    assert classify_text_end("сәлем") == ("letter", True)

    sr = 24000
    # Loud throughout -> end_rel_db ≈ 0 > -15
    wav_loud = np.full(sr, 0.5, dtype=np.float32)
    assert compute_end_rel_db(wav_loud, sr) > -1.0

    # Quiet tail -> end_rel_db < -30
    wav_quiet = np.concatenate(
        [np.full(sr - 1200, 0.5, dtype=np.float32), np.zeros(1200, dtype=np.float32)]
    )
    assert compute_end_rel_db(wav_quiet, sr) < -30.0

    p1 = tmp_path / "u1.wav"
    p2 = tmp_path / "u2.wav"
    p3 = tmp_path / "u3.wav"
    sf.write(str(p1), wav_quiet, sr)
    sf.write(str(p2), wav_loud, sr)
    sf.write(str(p3), wav_quiet, sr)

    mf = tmp_path / "train.jsonl"
    mf.write_text(
        "\n".join(
            [
                json.dumps(
                    {"utt_id": "u1", "speaker": "F1", "text": "сәлем.", "audio_path": str(p1)}
                ),
                json.dumps(
                    {"utt_id": "u2", "speaker": "F1", "text": "сәлем.", "audio_path": str(p2)}
                ),
                json.dumps(
                    {"utt_id": "u3", "speaker": "M1", "text": "сәлем", "audio_path": str(p3)}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    summary = find_truncated_utterances(
        mf, out_dir, loud_end_db=15.0, num_workers=2, show_progress=False
    )
    assert summary["letter_end_total"] == 1
    assert summary["by_threshold_db"]["15"]["loud_end_total"] == 1
    assert (out_dir / "exclude_letter_end.txt").read_text(encoding="utf-8").splitlines() == ["u3"]
    assert (out_dir / "exclude_loud_end_15.txt").read_text(encoding="utf-8").splitlines() == ["u2"]


def test_prompted_synthesis_with_edges_no_double_spaces_or_right_pad(tmp_path: Path) -> None:
    sr = 24000
    frame_size = 960
    pad_ms = 100.0
    pad_n = int(round(sr * pad_ms / 1000.0))  # 2400
    orig_len = 5000  # non-multiple of 960
    wav = np.full(orig_len, 0.6, dtype=np.float32)

    # 1. pad_left_edge: left zeros + fade-in, right truncated to 960 with no fade-out or zeros
    left_only = pad_left_edge(wav, sr=sr, pad_ms=pad_ms, fade_in_ms=5.0, frame_size=frame_size)
    expected_len = ((pad_n + orig_len) // frame_size) * frame_size  # 7400 // 960 * 960 = 6720
    assert len(left_only) == expected_len
    assert np.all(left_only[:pad_n] == 0.0)
    assert abs(float(left_only[pad_n])) < 1e-6
    # Right edge has real speech amplitude (no fade-out, no trailing zero padding)
    assert np.allclose(left_only[-frame_size:], 0.6)

    # 2. encode_prompt_context + synthesize_from_ids: single spaces, no consecutive spaces
    alpha = _make_alphabet()
    sp = alpha.char_to_id[" "]
    assert add_left_edge_space(alpha.encode("аб."), alpha) == [sp, *alpha.encode("аб.")]
    assert add_left_edge_space([sp, *alpha.encode("аб.")], alpha) == [sp, *alpha.encode("аб.")]

    wav_path = tmp_path / "prompt.wav"
    sf.write(str(wav_path), wav, sr)

    ae_cfg = AutoencoderConfig(
        latent_rate_hz=25.0,
        latent_dim=8,
        encoder_dim=16,
        encoder_intermediate_dim=32,
        encoder_blocks_per_stage=1,
        decoder_dim=16,
        decoder_intermediate_dim=32,
        decoder_num_layers=1,
    )
    ae = AudioAutoencoder(ae_cfg).eval()
    al_cfg = AlignerConfig(vocab_size=len(alpha.tokens), dim=16)
    aligner = AlignmentModel(al_cfg).eval()
    mel_ext = AlignerMelExtractor(al_cfg).eval()
    ch_mean = torch.zeros(1, 8, 1)
    ch_std = torch.ones(1, 8, 1)
    edges_meta = {"pad_ms": pad_ms, "fade_in_ms": 5.0, "fade_out_ms": 10.0, "edge_spaces": True}

    p_ids, p_durs, p_lats = encode_prompt_context(
        wav_path,
        "аб.",
        alpha,
        ae,
        aligner,
        mel_ext,
        ch_mean,
        ch_std,
        device="cpu",
        edges=edges_meta,
    )
    # Prompt has leading space only, no trailing space, and latents match truncated left-only wav
    assert p_ids[0] == sp
    assert p_ids[-1] != sp
    assert p_lats.shape[0] == expected_len // frame_size

    # Verify full_ids seen by teacher has single spaces and no consecutive (sp, sp)
    t_cfg = TeacherConfig(
        vocab_size=len(alpha.tokens),
        latent_dim=8,
        frames_per_latent=4,
        text_dim=16,
        text_layers=1,
        text_heads=2,
        dit_dim=16,
        dit_layers=1,
        dit_heads=2,
        conv_pos_kernel=3,
        conv_pos_layers=1,
        dur_dim=16,
        dur_layers=1,
        dur_heads=2,
    )
    teacher = TeacherModel(t_cfg).eval()
    seen_full_ids: list[int] = []

    def _fake_predict(ids_t: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        seen_full_ids.extend(ids_t[0].tolist())
        # Give prompt exact p_durs, sep_id=12 frames, target chars=6 each, trail space=2 frames
        n_tot = ids_t.shape[1]
        durs = torch.full((1, n_tot), 6, dtype=torch.long)
        durs[0, : len(p_ids)] = p_durs
        durs[0, len(p_ids)] = 12  # separating space duration
        durs[0, -1] = 2
        return durs

    teacher.duration_predictor.predict = _fake_predict  # type: ignore[method-assign]
    target_ids = text_to_ids("сәлем.", alpha, edge_spaces=True)

    wav_out, _, _ = synthesize_from_ids(
        teacher,
        target_ids,
        ae,
        ch_mean,
        ch_std,
        prompt_ids=p_ids,
        prompt_durations=p_durs,
        prompt_latents=p_lats,
        n_steps=2,
        seed=7,
        sep_id=sp,
        trim_edge_spaces=True,
        keep_edge_ms=50.0,
    )
    assert seen_full_ids == alpha.encode(" аб. сәлем. ")
    # No two consecutive spaces anywhere in full_ids
    assert all(
        not (seen_full_ids[i] == sp and seen_full_ids[i + 1] == sp)
        for i in range(len(seen_full_ids) - 1)
    )
    assert len(wav_out) > 0
