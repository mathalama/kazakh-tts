"""Unit tests for aligner, MAS, teacher model, EMA checkpoints, and data extraction."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from ktts.data.prepare import Alphabet
from ktts.data.teacher_data import (
    BucketBatchSampler,
    TeacherDataset,
    collate_teacher_batch,
    load_exclude_list,
    text_to_ids,
)
from ktts.models.aligner import (
    AlignerConfig,
    AlignerMelExtractor,
    AlignmentModel,
    monotonic_alignment_search,
)
from ktts.models.autoencoder import AudioAutoencoder, AutoencoderConfig
from ktts.models.teacher import (
    TeacherConfig,
    TeacherModel,
    expand_by_durations_4x,
    make_time_grid,
    sample_span_mask,
)
from ktts.training.checkpoint import CheckpointManager
from ktts.training.schedule import make_wsd_scheduler, wsd_lr_multiplier
from ktts.training.train_aligner import train_step_aligner
from ktts.training.train_autoencoder import make_warmup_cosine_scheduler
from ktts.training.train_teacher import (
    build_teacher_scheduler,
    ema_decay_for_step,
    load_teacher_checkpoint,
    load_teacher_from_checkpoint,
    resolve_speaker_id,
    save_teacher_checkpoint,
    train_step_teacher,
    train_teacher,
)


def _tiny_teacher_cfg(t_sampling: str = "logit_normal") -> TeacherConfig:
    return TeacherConfig(
        vocab_size=52,
        pad_id=0,
        latent_dim=8,
        frames_per_latent=4,
        text_dim=32,
        text_layers=2,
        text_heads=4,
        text_ffn_mult=2,
        dit_dim=32,
        dit_layers=4,
        dit_heads=4,
        dit_ffn_mult=2,
        conv_pos_kernel=7,
        conv_pos_layers=2,
        dur_dim=32,
        dur_layers=2,
        dur_heads=4,
        dur_ffn_mult=2,
        t_sampling=t_sampling,
    )


def test_mas_monotonic_sum_and_diagonal() -> None:
    # 1. Explicit diagonal-max matrix (T=12, L=4 -> 3 frames per char)
    t_len, l_len = 12, 4
    scores = torch.full((1, t_len, l_len), -5.0)
    for t in range(t_len):
        k = t // 3
        scores[0, t, k] = 0.0

    hard = monotonic_alignment_search(
        scores,
        text_lens=torch.tensor([l_len]),
        mel_lens=torch.tensor([t_len]),
    )
    durs = hard.sum(dim=1).long()[0]
    assert durs.tolist() == [3, 3, 3, 3]
    assert int(durs.sum().item()) == t_len

    # 2. Random batched scores with variable lengths
    torch.manual_seed(0)
    log_attn = torch.log_softmax(torch.randn(3, 20, 6), dim=-1)
    text_lens = torch.tensor([4, 6, 3])
    mel_lens = torch.tensor([15, 20, 10])
    hard_b = monotonic_alignment_search(log_attn, text_lens, mel_lens)
    for b in range(3):
        tl = int(text_lens[b].item())
        ml = int(mel_lens[b].item())
        d = hard_b[b, :ml, :tl].sum(dim=0).long()
        assert int(d.sum().item()) == ml
        assert torch.all(d >= 1)
        # Check monotonicity: argmax index never decreases
        path = hard_b[b, :ml, :tl].argmax(dim=-1)
        assert torch.all(path[1:] >= path[:-1])
        assert int(path[0].item()) == 0
        assert int(path[-1].item()) == tl - 1


def test_aligner_ctc_loss_and_two_steps() -> None:
    torch.manual_seed(1)
    cfg = AlignerConfig(vocab_size=52, dim=32, n_mels=80)
    model = AlignmentModel(cfg)
    mel_ext = AlignerMelExtractor(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    wav = torch.randn(2, 240 * 32)
    batch = {
        "wav": wav,
        "text_ids": torch.tensor([[3, 4, 5, 6, 7, 0], [8, 9, 10, 11, 12, 13]], dtype=torch.long),
        "text_lens": torch.tensor([5, 6], dtype=torch.long),
        "mel_lens": torch.tensor([28, 32], dtype=torch.long),
    }

    m0 = train_step_aligner(model, mel_ext, opt, batch, step=0, prior_weight=1.0, bin_start_step=1)
    assert math.isfinite(m0["loss_ctc"]) and m0["loss_ctc"] > 0.0
    assert m0["loss_bin"] == 0.0

    m1 = train_step_aligner(model, mel_ext, opt, batch, step=1, prior_weight=1.0, bin_start_step=1)
    assert all(math.isfinite(v) for v in m1.values())
    assert m1["loss_bin"] > 0.0

    mel = mel_ext(wav[0:1]).squeeze(0)
    durs = model.durations(batch["text_ids"][0, :5], mel)
    assert durs.shape == (5,)
    assert int(durs.sum().item()) == mel.shape[-1]
    assert torch.all(durs >= 1)


def test_text_to_ids_wrapper() -> None:
    alphabet = Alphabet.default()
    ids = text_to_ids("Сәлем, әлем!", alphabet)
    assert len(ids) > 0
    assert alphabet.unk_id not in ids

    with pytest.raises(ValueError, match="disfluency"):
        text_to_ids("Кіші (көк) сөз", alphabet)
    with pytest.raises(ValueError, match="bad_chars"):
        text_to_ids("123 теңге", alphabet)
    with pytest.raises(ValueError, match="empty_text"):
        text_to_ids("...", alphabet)


def test_expand_and_fold_4x_preserves_short_chars() -> None:
    # 4 distinct chars with durations [1, 2, 1, 4] -> total 8 frames = 2 latent frames
    text_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
    text_lens = torch.tensor([4], dtype=torch.long)
    durations = torch.tensor([[1, 2, 1, 4]], dtype=torch.long)

    # Distinct unit vectors for each char
    text_enc = torch.eye(4, dtype=torch.float32).unsqueeze(0)  # (1, 4, 4)
    folded, char_targets, lat_lens = expand_by_durations_4x(
        text_enc, text_ids, durations, text_lens, frames_per_latent=4
    )
    assert lat_lens.tolist() == [2]
    assert folded.shape == (1, 2, 16)
    assert char_targets.shape == (1, 2, 4)
    # First latent frame contains all 3 short chars [10, 11, 11, 12]
    assert char_targets[0, 0].tolist() == [10, 11, 11, 12]
    assert char_targets[0, 1].tolist() == [13, 13, 13, 13]
    # Verify folded embeddings match sub-frames without losing any short char
    sub0 = folded[0, 0].view(4, 4)
    assert torch.equal(sub0[0], text_enc[0, 0])
    assert torch.equal(sub0[1], text_enc[0, 1])
    assert torch.equal(sub0[2], text_enc[0, 1])
    assert torch.equal(sub0[3], text_enc[0, 2])


def test_span_mask_bounds_and_masked_loss_only() -> None:
    torch.manual_seed(7)
    lengths = torch.tensor([20, 30, 15, 40])
    mask = sample_span_mask(lengths, max_len=40, min_ratio=0.7, max_ratio=1.0, p_full_mask=0.0)
    for b in range(4):
        valid_len = int(lengths[b].item())
        m_valid = mask[b, :valid_len]
        m_pad = mask[b, valid_len:]
        assert not torch.any(m_pad)
        n_masked = int(m_valid.sum().item())
        assert int(round(0.7 * valid_len)) <= n_masked <= valid_len
        # Contiguous span check
        idx = torch.nonzero(m_valid, as_tuple=False).squeeze(-1)
        assert int(idx[-1].item() - idx[0].item() + 1) == n_masked


@pytest.mark.parametrize("t_sampling", ["logit_normal", "uniform"])
def test_teacher_training_steps_aux_and_sampling(t_sampling: str) -> None:
    torch.manual_seed(3)
    cfg = _tiny_teacher_cfg(t_sampling=t_sampling)
    model = TeacherModel(cfg)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    batch = {
        "text_ids": torch.tensor([[3, 4, 5, 6, 0], [7, 8, 9, 10, 11]], dtype=torch.long),
        "text_lens": torch.tensor([4, 5], dtype=torch.long),
        "durations": torch.tensor([[4, 4, 4, 4, 0], [4, 4, 4, 4, 4]], dtype=torch.long),
        "latents": torch.randn(2, 5, cfg.latent_dim),
        "latent_lens": torch.tensor([4, 5], dtype=torch.long),
    }

    m0 = train_step_teacher(model, ema, opt, batch, step=0, aux_weight=0.1, aux_off_step=10)
    assert all(math.isfinite(v) for v in m0.values())
    assert m0["loss_aux"] > 0.0
    assert 0.0 <= m0["aux_acc"] <= 1.0

    # After aux_off_step, aux loss is disabled
    m1 = train_step_teacher(model, ema, opt, batch, step=10, aux_weight=0.1, aux_off_step=10)
    assert all(math.isfinite(v) for v in m1.values())
    assert m1["loss_aux"] == 0.0

    # Sampling without prompt
    model.eval()
    z_out, z_lens = model.sample(
        batch["text_ids"], batch["text_lens"], batch["durations"], n_steps=4, cfg_scale=2.0
    )
    assert z_out.shape == (2, 5, cfg.latent_dim)
    assert z_lens.tolist() == [4, 5]
    assert torch.isfinite(z_out).all()

    # Sampling with prompt
    z_p, z_p_lens = model.sample(
        batch["text_ids"],
        batch["text_lens"],
        batch["durations"],
        prompt_latents=torch.randn(2, 2, cfg.latent_dim),
        prompt_latent_lens=torch.tensor([2, 2]),
        n_steps=4,
        cfg_scale=2.0,
    )
    assert z_p.shape == (2, 5, cfg.latent_dim)
    assert z_p_lens.tolist() == [4, 5]


def test_duration_predictor_bounds_and_prompt_preservation() -> None:
    torch.manual_seed(5)
    cfg = _tiny_teacher_cfg()
    model = TeacherModel(cfg)
    model.eval()

    text_ids = torch.tensor([[3, 4, 5, 6, 7, 0]], dtype=torch.long)
    text_lens = torch.tensor([5], dtype=torch.long)
    pred = model.duration_predictor.predict(text_ids, text_lens)
    assert pred.shape == (1, 6)
    assert torch.all(pred[0, :5] >= 1)
    assert int(pred[0, 5].item()) == 0

    prompt_durs = torch.tensor([[6, 8, 0, 0, 0, 0]], dtype=torch.long)
    prompt_lens = torch.tensor([2], dtype=torch.long)
    pred_p = model.duration_predictor.predict(
        text_ids, text_lens, prompt_durations=prompt_durs, prompt_lens=prompt_lens
    )
    assert pred_p[0, :2].tolist() == [6, 8]
    assert torch.all(pred_p[0, 2:5] >= 1)


def test_teacher_checkpoint_with_ema_save_and_load(tmp_path: Path) -> None:
    torch.manual_seed(9)
    cfg = _tiny_teacher_cfg()
    model = TeacherModel(cfg)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = make_warmup_cosine_scheduler(opt, warmup_steps=2, max_steps=10)

    batch = {
        "text_ids": torch.tensor([[3, 4, 5, 6]], dtype=torch.long),
        "text_lens": torch.tensor([4], dtype=torch.long),
        "durations": torch.tensor([[4, 4, 4, 4]], dtype=torch.long),
        "latents": torch.randn(1, 4, cfg.latent_dim),
        "latent_lens": torch.tensor([4], dtype=torch.long),
    }
    train_step_teacher(model, ema, opt, batch, step=0, ema_decay=0.9)
    sched.step()

    mgr = CheckpointManager(tmp_path / "ckpts")
    ckpt = save_teacher_checkpoint(mgr, model, ema, opt, sched, step=17, best_metric=0.45)

    model2 = TeacherModel(cfg)
    ema2 = TeacherModel(cfg)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = make_warmup_cosine_scheduler(opt2, warmup_steps=2, max_steps=10)
    step, best = load_teacher_checkpoint(mgr, model2, ema2, opt2, sched2)
    assert step == 17
    assert best == pytest.approx(0.45)
    for p1, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        assert torch.equal(p1, p2)
    for p1, p2 in zip(ema.parameters(), ema2.parameters(), strict=True):
        assert torch.equal(p1, p2)

    ema_inf, inf_step, _ = load_teacher_from_checkpoint(ckpt, use_ema=True)
    assert inf_step == 17
    for p1, p2 in zip(ema.parameters(), ema_inf.parameters(), strict=True):
        assert torch.equal(p1, p2)


def test_extract_teacher_data_synthetic(tmp_path: Path) -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from extract_teacher_data import extract_teacher_dataset

    sr = 24000
    alphabet = Alphabet.default()
    alpha_path = tmp_path / "alphabet.json"
    alphabet.save(alpha_path)

    # Create tiny exported encoder (as produced by scripts/export_encoder.py)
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
    ae = AudioAutoencoder(ae_cfg)
    enc_path = tmp_path / "encoder.pt"
    torch.save(
        {
            "encoder": ae.encoder.state_dict(),
            "model_config": asdict(ae_cfg),
            "step": 72000,
            "encoder_frozen": True,
            "encoder_frozen_since_step": 72000,
        },
        enc_path,
    )

    # Create tiny aligner checkpoint
    al_cfg = AlignerConfig(vocab_size=len(alphabet.tokens), dim=16)
    aligner = AlignmentModel(al_cfg)
    al_path = tmp_path / "aligner.pt"
    torch.save(
        {"step": 500, "model": aligner.state_dict(), "extra": {"model_config": asdict(al_cfg)}},
        al_path,
    )

    # Latent stats
    stats_path = tmp_path / "latent_stats.json"
    stats_path.write_text(
        json.dumps({"mean": [0.0] * 8, "std": [1.0] * 8}),
        encoding="utf-8",
    )

    # Synthetic wav (non-multiple of 960 to verify truncation)
    wav_path = tmp_path / "utt1.wav"
    n_samples = 960 * 6 + 137
    t = np.linspace(0.0, n_samples / sr, n_samples, endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.1 * np.sin(2.0 * np.pi * 300.0 * t), sr)

    mf_path = tmp_path / "train.jsonl"
    rec = {
        "utt_id": "u1",
        "speaker": "F1",
        "audio_path": str(wav_path),
        "text": "сәлем",
        "sample_rate": sr,
        "num_samples": n_samples,
    }
    mf_path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

    out_dir = tmp_path / "teacher_out"
    meta = extract_teacher_dataset(
        encoder_path=enc_path,
        aligner_path=al_path,
        latent_stats_path=stats_path,
        alphabet_path=alpha_path,
        manifests={"train": mf_path},
        output_dir=out_dir,
        device="cpu",
        show_progress=False,
    )
    assert meta["encoder_frozen_since_step"] == 72000
    assert meta["total_written"] == 1

    ds = TeacherDataset(out_dir / "train.jsonl", alphabet, teacher_dir=out_dir)
    assert len(ds) == 1
    item = ds[0]
    assert item["latents"].shape == (7, 8)
    assert int(item["durations"].sum().item()) == 4 * 7

    sampler = BucketBatchSampler(ds.lengths, max_frames_per_batch=100, shuffle=False)
    batch = collate_teacher_batch([ds[i] for i in next(iter(sampler))])
    assert batch["latents"].shape == (1, 7, 8)


def test_span_mask_full_and_zero_length() -> None:
    lengths = torch.tensor([10, 0, 7])
    mask = sample_span_mask(lengths, max_len=12, p_full_mask=1.0)
    assert mask[0].sum() == 10 and mask[0, :10].all()
    assert not mask[1].any()
    assert mask[2].sum() == 7 and not mask[2, 7:].any()


def test_ema_decay_warmup() -> None:
    assert ema_decay_for_step(0, 0.9999) == 0.1
    assert ema_decay_for_step(1000, 0.9999) < 0.995
    assert ema_decay_for_step(10_000_000, 0.9999) == 0.9999


def test_aux_loss_finite_when_all_text_dropped() -> None:
    torch.manual_seed(0)
    cfg = TeacherConfig(**{**asdict(_tiny_teacher_cfg()), "p_uncond_all": 1.0})
    model = TeacherModel(cfg)
    text_lens = torch.tensor([6, 4])
    text_ids = torch.randint(2, cfg.vocab_size, (2, 6))
    durations = torch.tensor([[4, 4, 4, 4, 4, 4], [4, 4, 4, 4, 0, 0]])
    latents = torch.randn(2, 6, cfg.latent_dim)
    latent_lens = torch.tensor([6, 4])
    out = model.compute_loss(text_ids, text_lens, durations, latents, latent_lens)
    assert torch.isfinite(out["loss_total"])
    assert out["loss_aux"].item() == 0.0
    out["loss_total"].backward()


def _best_path_score_bruteforce(scores: torch.Tensor, t_len: int, l_len: int) -> float:
    import itertools

    best = -float("inf")
    # Durations >= 1 summing to t_len <=> choose l_len - 1 cut points among t_len - 1
    for cuts in itertools.combinations(range(1, t_len), l_len - 1):
        bounds = [0, *cuts, t_len]
        total = sum(
            float(scores[t, k]) for k in range(l_len) for t in range(bounds[k], bounds[k + 1])
        )
        best = max(best, total)
    return best


def test_mas_matches_bruteforce_optimum() -> None:
    torch.manual_seed(3)
    for t_len, l_len in [(7, 3), (9, 4), (6, 6), (8, 1)]:
        scores = torch.randn(1, 10, 6)
        hard = monotonic_alignment_search(scores, torch.tensor([l_len]), torch.tensor([t_len]))[0]
        got = float((hard[:t_len, :l_len] * scores[0, :t_len, :l_len]).sum())
        assert hard[t_len:].sum() == 0 and hard[:, l_len:].sum() == 0
        assert abs(got - _best_path_score_bruteforce(scores[0], t_len, l_len)) < 1e-4


def test_make_time_grid_uniform_and_sway() -> None:
    uniform = make_time_grid(8, sway_coef=0.0)
    expected = [i / 8.0 for i in range(9)]
    assert len(uniform) == 9
    assert uniform == expected

    swayed = make_time_grid(8, sway_coef=-1.0)
    assert len(swayed) == 9
    assert abs(swayed[0] - 0.0) < 1e-12
    assert abs(swayed[-1] - 1.0) < 1e-12
    # Negative sway concentrates points near t=0 (smaller initial step than final step)
    assert (swayed[1] - swayed[0]) < (swayed[-1] - swayed[-2])
    assert all(swayed[i] < swayed[i + 1] for i in range(8))


def test_teacher_sample_defaults_bit_exact_and_cfg_interval() -> None:
    torch.manual_seed(7)
    cfg = _tiny_teacher_cfg()
    model = TeacherModel(cfg).eval()
    # Un-zero out_proj and final_ada so velocity depends on x and t
    with torch.no_grad():
        torch.nn.init.normal_(model.out_proj.weight, std=0.1)
        torch.nn.init.normal_(model.final_ada[1].weight, std=0.1)
    text_ids = torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.long)
    text_lens = torch.tensor([5], dtype=torch.long)
    durations = torch.tensor([[4, 4, 4, 4, 4]], dtype=torch.long)

    # 1. Default sample() is bit-for-bit identical to explicit defaults and reference Euler loop
    g1 = torch.Generator().manual_seed(123)
    z_default, lens_default = model.sample(text_ids, text_lens, durations, n_steps=4, generator=g1)

    g2 = torch.Generator().manual_seed(123)
    z_explicit, _ = model.sample(
        text_ids,
        text_lens,
        durations,
        n_steps=4,
        cfg_scale=2.0,
        sway_coef=0.0,
        noise_temp=1.0,
        cfg_t_min=0.0,
        cfg_t_max=1.0,
        generator=g2,
    )
    assert torch.equal(z_default, z_explicit)
    assert lens_default.tolist() == [5]

    # Compare bit-for-bit against the original reference Euler loop
    with torch.inference_mode():
        text_enc = model.text_encoder(text_ids, text_lens)
        folded, _, _ = expand_by_durations_4x(
            text_enc, text_ids, durations, text_lens, frames_per_latent=cfg.frames_per_latent
        )
        text_cond = model.fold_proj(folded)
        max_t = text_cond.shape[1]
        valid_lat = torch.ones((1, max_t), dtype=torch.bool)
        context = torch.zeros((1, max_t, cfg.latent_dim), dtype=text_cond.dtype)
        g_ref = torch.Generator().manual_seed(123)
        x_ref = torch.randn((1, max_t, cfg.latent_dim), dtype=text_cond.dtype, generator=g_ref)
        valid_2b = torch.cat([valid_lat, valid_lat], dim=0)
        ctx_2b = torch.cat([context, torch.zeros_like(context)], dim=0)
        txt_2b = torch.cat([text_cond, torch.zeros_like(text_cond)], dim=0)
        dt = 1.0 / 4.0
        for i in range(4):
            t_2b = torch.full((2,), float(i) * dt, dtype=torch.float32)
            v_2b, _ = model.forward_dit(
                torch.cat([x_ref, x_ref], dim=0), ctx_2b, txt_2b, t_2b, valid_2b, return_aux=False
            )
            v_c, v_u = v_2b.chunk(2, dim=0)
            x_ref = x_ref + dt * (v_c + 2.0 * (v_c - v_u))
    assert torch.equal(z_default, x_ref)

    # 2. noise_temp and sway change output
    g_temp = torch.Generator().manual_seed(123)
    z_temp, _ = model.sample(
        text_ids, text_lens, durations, n_steps=4, noise_temp=0.8, generator=g_temp
    )
    assert not torch.equal(z_default, z_temp)

    g_sway = torch.Generator().manual_seed(123)
    z_sway, _ = model.sample(
        text_ids, text_lens, durations, n_steps=4, sway_coef=-1.0, generator=g_sway
    )
    assert not torch.equal(z_default, z_sway)

    # 3. cfg_t_min=cfg_t_max=0 runs single-batch forward pass (no CFG pass) on every step
    seen_batches: list[int] = []
    orig_forward_dit = model.forward_dit

    def _spy_forward_dit(x_t, context, text_cond, t, valid_mask, *, return_aux=False):
        seen_batches.append(int(x_t.shape[0]))
        return orig_forward_dit(x_t, context, text_cond, t, valid_mask, return_aux=return_aux)

    model.forward_dit = _spy_forward_dit  # type: ignore[method-assign]
    try:
        model.sample(
            text_ids,
            text_lens,
            durations,
            n_steps=4,
            cfg_t_min=0.0,
            cfg_t_max=0.0,
            generator=torch.Generator().manual_seed(123),
        )
        assert seen_batches == [1, 1, 1, 1]

        seen_batches.clear()
        # With n_steps=4, t_vals = [0.0, 0.25, 0.5, 0.75] -> only 0.25 and 0.5 inside [0.2, 0.6]
        model.sample(
            text_ids,
            text_lens,
            durations,
            n_steps=4,
            cfg_t_min=0.2,
            cfg_t_max=0.6,
            generator=torch.Generator().manual_seed(123),
        )
        assert seen_batches == [1, 2, 2, 1]
    finally:
        model.forward_dit = orig_forward_dit  # type: ignore[method-assign]


def test_speaker_embedding_changes_dit_and_durations() -> None:
    torch.manual_seed(11)
    cfg = TeacherConfig(**{**asdict(_tiny_teacher_cfg()), "num_speakers": 5, "p_speaker_drop": 0.2})
    model = TeacherModel(cfg).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.out_proj.weight, std=0.1)
        torch.nn.init.normal_(model.final_ada[1].weight, std=0.1)

    text_ids = torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.long)
    text_lens = torch.tensor([5], dtype=torch.long)
    durations = torch.tensor([[4, 4, 4, 4, 4]], dtype=torch.long)

    # DurationPredictor output depends on speaker
    ctx = torch.zeros((1, 5), dtype=torch.float32)
    mask = torch.ones((1, 5), dtype=torch.float32)
    d1 = model.duration_predictor(text_ids, text_lens, ctx, mask, speaker_ids=torch.tensor([1]))
    d2 = model.duration_predictor(text_ids, text_lens, ctx, mask, speaker_ids=torch.tensor([2]))
    d0 = model.duration_predictor(text_ids, text_lens, ctx, mask, speaker_ids=None)
    assert not torch.allclose(d1, d2)
    assert not torch.allclose(d1, d0)

    # DiT sample output depends on speaker
    z1, _ = model.sample(
        text_ids,
        text_lens,
        durations,
        speaker=1,
        n_steps=4,
        generator=torch.Generator().manual_seed(77),
    )
    z2, _ = model.sample(
        text_ids,
        text_lens,
        durations,
        speaker=2,
        n_steps=4,
        generator=torch.Generator().manual_seed(77),
    )
    z_none, _ = model.sample(
        text_ids,
        text_lens,
        durations,
        speaker=None,
        n_steps=4,
        generator=torch.Generator().manual_seed(77),
    )
    assert not torch.allclose(z1, z2)
    assert not torch.allclose(z1, z_none)

    # Speaker resolution helper
    assert resolve_speaker_id(None, ["F1", "F2"]) is None
    assert resolve_speaker_id("F1", ["F1", "F2"]) == 1
    assert resolve_speaker_id("F2", ["F1", "F2"]) == 2
    with pytest.raises(ValueError):
        resolve_speaker_id("M9", ["F1", "F2"])
    with pytest.raises(ValueError):
        resolve_speaker_id("F1", None)


def test_speaker_drop_always_unknown_when_p_is_one() -> None:
    torch.manual_seed(13)
    cfg = TeacherConfig(**{**asdict(_tiny_teacher_cfg()), "num_speakers": 5, "p_speaker_drop": 1.0})
    model = TeacherModel(cfg)

    seen_dit_spk: list[torch.Tensor] = []
    seen_dur_spk: list[torch.Tensor] = []
    orig_dit = model.forward_dit
    orig_dur = model.duration_predictor.forward

    def _spy_dit(*args, speaker_ids=None, **kwargs):
        assert speaker_ids is not None
        seen_dit_spk.append(speaker_ids.detach().clone())
        return orig_dit(*args, speaker_ids=speaker_ids, **kwargs)

    def _spy_dur(*args, speaker_ids=None, **kwargs):
        assert speaker_ids is not None
        seen_dur_spk.append(speaker_ids.detach().clone())
        return orig_dur(*args, speaker_ids=speaker_ids, **kwargs)

    model.forward_dit = _spy_dit  # type: ignore[method-assign]
    model.duration_predictor.forward = _spy_dur  # type: ignore[method-assign]
    try:
        batch_spk = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        text_ids = torch.randint(2, 50, (4, 5))
        text_lens = torch.tensor([5, 4, 5, 3])
        durations = torch.full((4, 5), 4, dtype=torch.long)
        latents = torch.randn(4, 5, cfg.latent_dim)
        latent_lens = torch.tensor([5, 4, 5, 3])
        model.compute_loss(
            text_ids, text_lens, durations, latents, latent_lens, speaker_ids=batch_spk
        )
    finally:
        model.forward_dit = orig_dit  # type: ignore[method-assign]
        model.duration_predictor.forward = orig_dur  # type: ignore[method-assign]

    assert len(seen_dit_spk) == 1 and torch.all(seen_dit_spk[0] == 0)
    assert len(seen_dur_spk) == 1 and torch.all(seen_dur_spk[0] == 0)


def test_vocab_size_56_spare_tokens() -> None:
    alphabet = Alphabet.default()
    assert len(alphabet.tokens) == 52
    cfg = TeacherConfig(**{**asdict(_tiny_teacher_cfg()), "vocab_size": 56, "num_speakers": 2})
    model = TeacherModel(cfg)
    assert model.text_encoder.emb.weight.shape[0] == 56
    assert model.duration_predictor.emb.weight.shape[0] == 56
    assert model.aux_head.out_features == cfg.frames_per_latent * 56

    ids = text_to_ids("сәлем әлем", alphabet)
    assert max(ids) < 52
    text_ids = torch.tensor([ids], dtype=torch.long)
    text_lens = torch.tensor([len(ids)], dtype=torch.long)
    durations = torch.full((1, len(ids)), 4, dtype=torch.long)
    latents = torch.randn(1, len(ids), cfg.latent_dim)
    latent_lens = torch.tensor([len(ids)], dtype=torch.long)
    out = model.compute_loss(
        text_ids,
        text_lens,
        durations,
        latents,
        latent_lens,
        speaker_ids=torch.tensor([1]),
    )
    out["loss_total"].backward()
    # Spare embeddings 52..55 exist and receive zero gradient from alphabet IDs 0..51
    assert model.text_encoder.emb.weight.grad is not None
    assert torch.all(model.text_encoder.emb.weight.grad[52:] == 0)
    assert model.duration_predictor.emb.weight.grad is not None
    assert torch.all(model.duration_predictor.emb.weight.grad[52:] == 0)


def test_exclude_list_and_speaker_weights_ratios(tmp_path: Path) -> None:
    alphabet = Alphabet.default()
    lat_dir = tmp_path / "lat"
    dur_dir = tmp_path / "dur"
    lat_dir.mkdir()
    dur_dir.mkdir()
    np.save(lat_dir / "x.npy", np.zeros((8, 6), dtype=np.float16))
    np.save(dur_dir / "x.npy", np.full((5,), 4, dtype=np.int16))

    # 5 speakers x 400 records = 2000 records; exclude 10 of F2
    records = []
    exclude_lines = []
    for spk in ("F1", "F2", "F3", "M1", "M2"):
        for i in range(400):
            utt_id = f"{spk}_{i:04d}"
            if spk == "F2" and i < 10:
                exclude_lines.append(utt_id)
            records.append(
                {
                    "utt_id": utt_id,
                    "speaker": spk,
                    "text": "сәлем",
                    "latent_path": "lat/x.npy",
                    "duration_path": "dur/x.npy",
                    "num_latent_frames": 6,
                }
            )
    mf = tmp_path / "train.jsonl"
    mf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    ex_file = tmp_path / "exclude.txt"
    ex_file.write_text("\n".join(exclude_lines) + "\n")

    exclude_ids = load_exclude_list(ex_file)
    ds = TeacherDataset(mf, alphabet, teacher_dir=tmp_path, exclude_ids=exclude_ids)
    assert len(ds) == 1990
    assert ds.excluded_count == 10
    assert ds.excluded_by_speaker == {"F2": 10}
    assert ds.speakers == ["F1", "F2", "F3", "M1", "M2"]

    weights_map = {"F1": 2.0, "F2": 0.5}
    sample_weights = [weights_map.get(r["speaker"], 1.0) for r in ds.records]
    sampler = BucketBatchSampler(
        ds.lengths, max_frames_per_batch=600, shuffle=True, seed=42, weights=sample_weights
    )

    # Check epoch 0 proportions and that epoch 1 draws a different F2 subset
    sampler.set_epoch(0)
    ep0_indices = [idx for batch in sampler for idx in batch]
    sampler.set_epoch(1)
    ep1_indices = [idx for batch in sampler for idx in batch]

    def _spk_counts(idxs: list[int]) -> dict[str, int]:
        c: dict[str, int] = {}
        for i in idxs:
            s = ds.records[i]["speaker"]
            c[s] = c.get(s, 0) + 1
        return c

    c0 = _spk_counts(ep0_indices)
    # Expected total: F1=800, F2~195, F3=400, M1=400, M2=400 -> total ~2195
    tot0 = sum(c0.values())
    assert c0["F1"] == 800
    assert abs(c0["F1"] / tot0 - (800.0 / 2195.0)) < 0.02
    assert abs(c0["F2"] / tot0 - (195.0 / 2195.0)) < 0.02

    f2_ep0 = {i for i in ep0_indices if ds.records[i]["speaker"] == "F2"}
    f2_ep1 = {i for i in ep1_indices if ds.records[i]["speaker"] == "F2"}
    assert f2_ep0 != f2_ep1


def test_wsd_scheduler_key_steps_and_resume_recompute() -> None:
    base_lr = 1e-4
    warmup, max_steps, decay_steps, min_ratio = 100, 1000, 200, 0.1
    # decay_start = 800
    assert wsd_lr_multiplier(0, warmup, max_steps, decay_steps, min_ratio) == pytest.approx(0.01)
    assert wsd_lr_multiplier(99, warmup, max_steps, decay_steps, min_ratio) == pytest.approx(1.0)
    assert wsd_lr_multiplier(500, warmup, max_steps, decay_steps, min_ratio) == pytest.approx(1.0)
    assert wsd_lr_multiplier(800, warmup, max_steps, decay_steps, min_ratio) == pytest.approx(1.0)
    # Quarter through decay (step 850, progress = 0.25 -> 1 - sqrt(0.25) = 0.5)
    assert wsd_lr_multiplier(850, warmup, max_steps, decay_steps, min_ratio) == pytest.approx(
        min_ratio + (1.0 - min_ratio) * 0.5
    )
    assert wsd_lr_multiplier(1000, warmup, max_steps, decay_steps, min_ratio) == pytest.approx(
        min_ratio
    )

    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=base_lr)
    sched = make_wsd_scheduler(opt, warmup, max_steps, decay_steps, min_lr_ratio=min_ratio)
    for step in range(max_steps + 1):
        expected = base_lr * wsd_lr_multiplier(step, warmup, max_steps, decay_steps, min_ratio)
        assert opt.param_groups[0]["lr"] == pytest.approx(expected, rel=1e-6)
        opt.step()
        sched.step()

    # Resume at step 500 with new max_steps=600, decay_steps=100 -> decay starts immediately at 500
    opt2 = torch.optim.AdamW([p], lr=base_lr)
    sched2, decay_start = build_teacher_scheduler(
        opt2,
        lr_schedule="wsd",
        warmup_steps=100,
        max_steps=600,
        decay_steps=100,
        min_lr_ratio=0.0,
        start_step=500,
        base_lr=base_lr,
    )
    assert decay_start == 500
    assert opt2.param_groups[0]["lr"] == pytest.approx(base_lr * 1.0, rel=1e-6)
    for step in range(501, 601):
        opt2.step()
        sched2.step()
        expected = base_lr * wsd_lr_multiplier(step, 100, 600, 100, 0.0)
        assert opt2.param_groups[0]["lr"] == pytest.approx(expected, rel=1e-6)


def test_resume_exact_loss_and_lr_match(tmp_path: Path) -> None:
    alphabet = Alphabet.default()
    alpha_path = tmp_path / "alphabet.json"
    alphabet.save(alpha_path)

    teacher_dir = tmp_path / "teacher_data"
    (teacher_dir / "lat").mkdir(parents=True)
    (teacher_dir / "dur").mkdir(parents=True)
    rng = np.random.default_rng(0)
    recs = []
    for i in range(6):
        spk = "F1" if i % 2 == 0 else "F2"
        np.save(teacher_dir / "lat" / f"u{i}.npy", rng.standard_normal((8, 5)).astype(np.float16))
        np.save(teacher_dir / "dur" / f"u{i}.npy", np.full((5,), 4, dtype=np.int16))
        recs.append(
            {
                "utt_id": f"u{i}",
                "speaker": spk,
                "text": "сәлем",
                "latent_path": f"lat/u{i}.npy",
                "duration_path": f"dur/u{i}.npy",
                "num_latent_frames": 5,
            }
        )
    mf_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n"
    (teacher_dir / "train.jsonl").write_text(mf_text, encoding="utf-8")
    (teacher_dir / "val.jsonl").write_text(mf_text, encoding="utf-8")

    base_cfg = {
        "model": {
            "vocab_size": 56,
            "latent_dim": 8,
            "frames_per_latent": 4,
            "text_dim": 32,
            "text_layers": 1,
            "text_heads": 4,
            "text_ffn_mult": 2,
            "dit_dim": 32,
            "dit_layers": 2,
            "dit_heads": 4,
            "dit_ffn_mult": 2,
            "conv_pos_kernel": 5,
            "conv_pos_layers": 1,
            "dur_dim": 32,
            "dur_layers": 1,
            "dur_heads": 4,
            "dur_ffn_mult": 2,
            "p_speaker_drop": 0.2,
        },
        "data": {
            "teacher_dir": str(teacher_dir),
            "alphabet_path": str(alpha_path),
            "max_frames_per_batch": 10,
            "num_workers": 0,
            "speaker_weights": {"F1": 2.0, "F2": 0.5},
        },
        "loss": {"dur_weight": 1.0, "aux_weight": 0.1, "aux_off_step": 100},
        "training": {
            "seed": 42,
            "max_steps": 6,
            "warmup_steps": 2,
            "lr_schedule": "wsd",
            "decay_steps": 2,
            "lr": 1e-3,
            "bf16": False,
            "log_interval": 100,
            "val_interval": 0,
            "checkpoint_interval": 4,
        },
    }

    # Continuous run for 6 steps (saves checkpoint at step 4 and step 6)
    cont_dir = tmp_path / "run_cont"
    res_cont = train_teacher(copy.deepcopy(base_cfg), cont_dir, device_str="cpu")

    # Resume from step 4 checkpoint to step 6 -> exact match on loss and lr
    res_dir = tmp_path / "run_resume"
    ckpt_dir = res_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    step4_src = cont_dir / "checkpoints" / "step_00000004.pt"
    (ckpt_dir / "step_00000004.pt").write_bytes(step4_src.read_bytes())

    res_part2 = train_teacher(copy.deepcopy(base_cfg), res_dir, resume=True, device_str="cpu")
    assert res_part2["last_metrics"]["loss_total"] == pytest.approx(
        res_cont["last_metrics"]["loss_total"], abs=1e-6
    )
    assert res_part2["last_metrics"]["loss_fm"] == pytest.approx(
        res_cont["last_metrics"]["loss_fm"], abs=1e-6
    )


def test_bucket_sampler_resume_with_persistent_workers(tmp_path: Path) -> None:
    from functools import partial

    from torch.utils.data import DataLoader

    alphabet = Alphabet.default()
    (tmp_path / "lat").mkdir()
    (tmp_path / "dur").mkdir()
    np.save(tmp_path / "lat" / "x.npy", np.zeros((8, 5), dtype=np.float16))
    np.save(tmp_path / "dur" / "x.npy", np.full((5,), 4, dtype=np.int16))

    records = [
        {
            "utt_id": f"u_{i:03d}",
            "speaker": "F1" if i % 2 == 0 else "F2",
            "text": "сәлем",
            "latent_path": "lat/x.npy",
            "duration_path": "dur/x.npy",
            "num_latent_frames": 5,
        }
        for i in range(40)
    ]
    mf = tmp_path / "train.jsonl"
    mf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    ds = TeacherDataset(mf, alphabet, teacher_dir=tmp_path)
    weights = [2.0 if r["speaker"] == "F1" else 0.5 for r in ds.records]
    collate_fn = partial(collate_teacher_batch, pad_id=alphabet.pad_id)

    # Continuous run across epoch boundary
    s_cont = BucketBatchSampler(
        ds.lengths, max_frames_per_batch=15, shuffle=True, seed=42, weights=weights
    )
    loader_cont = DataLoader(
        ds,
        batch_sampler=s_cont,
        num_workers=2,
        persistent_workers=True,
        collate_fn=collate_fn,
        generator=torch.Generator().manual_seed(42),
    )
    epoch = 0
    s_cont.set_epoch(epoch)
    it = iter(loader_cont)
    cont_utts: list[list[str]] = []
    n_step = 20
    saved_epoch = 0
    saved_in_epoch = 0
    in_epoch = 0
    for step in range(1, n_step + 6):
        try:
            b = next(it)
        except StopIteration:
            epoch += 1
            in_epoch = 0
            s_cont.set_epoch(epoch)
            it = iter(loader_cont)
            b = next(it)
        in_epoch += 1
        if step == n_step:
            saved_epoch = epoch
            saved_in_epoch = in_epoch
        if step > n_step:
            cont_utts.append(list(b["utt_id"]))

    # Resumed loader from step N with num_workers=2 and persistent_workers=True
    s_res = BucketBatchSampler(
        ds.lengths, max_frames_per_batch=15, shuffle=True, seed=42, weights=weights
    )
    loader_res = DataLoader(
        ds,
        batch_sampler=s_res,
        num_workers=2,
        persistent_workers=True,
        collate_fn=collate_fn,
        generator=torch.Generator().manual_seed(42),
    )
    res_epoch = saved_epoch
    res_in_epoch = saved_in_epoch
    s_res.set_epoch(res_epoch)
    if res_in_epoch >= len(s_res):
        res_epoch += 1
        res_in_epoch = 0
    s_res.set_epoch(res_epoch, skip_batches=res_in_epoch)
    it_res = iter(loader_res)
    res_utts: list[list[str]] = []
    for _ in range(5):
        try:
            b = next(it_res)
        except StopIteration:
            res_epoch += 1
            s_res.set_epoch(res_epoch)
            it_res = iter(loader_res)
            b = next(it_res)
        res_utts.append(list(b["utt_id"]))

    assert res_utts == cont_utts
