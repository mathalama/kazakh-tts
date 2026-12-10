"""Tests for TensorBoard ExperimentLogger and resumable CheckpointManager."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ktts.training.checkpoint import CheckpointManager
from ktts.training.logging import ExperimentLogger


def test_experiment_logger(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_001"
    with ExperimentLogger(run_dir) as logger:
        logger.log_config({"lr": 1e-4, "sample_rate": 24000})
        logger.log_scalars({"loss": 0.5, "grad_norm": 1.2}, step=1, prefix="train")
        logger.log_audio("val/sample", np.zeros(2400, dtype=np.float32), sample_rate=24000, step=1)
        logger.log_text("val/text", "Сәлем", step=1)

    assert (run_dir / "config.yaml").exists()
    events = list((run_dir / "tb").glob("events.out.tfevents.*"))
    assert len(events) >= 1


def test_checkpoint_save_rotate_and_resume(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    mgr = CheckpointManager(ckpt_dir, keep_last=2)

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)

    for step in (10, 20, 30):
        x = torch.randn(3, 4)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        mgr.save(
            model=model,
            step=step,
            epoch=1,
            optimizer=opt,
            scheduler=sched,
            best_metric=float(loss.item()),
            is_best=(step == 20),
            extra={"note": f"s{step}"},
        )

    # Rotation keeps only last 2 step checkpoints
    step_files = [p.name for p in mgr.list_step_checkpoints()]
    assert step_files == ["step_00000020.pt", "step_00000030.pt"]
    assert mgr.latest_path.exists()
    assert mgr.best_path.exists()

    # Resume into a fresh model/opt/sched and verify identical weights & next random draw
    expected_next_rand = torch.randn(2, 2)
    model2 = torch.nn.Linear(4, 2)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-2)
    sched2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=1, gamma=0.9)

    state = mgr.load(model2, optimizer=opt2, scheduler=sched2)
    assert state.step == 30
    assert state.epoch == 1
    assert state.extra == {"note": "s30"}
    assert torch.allclose(model.weight, model2.weight)
    assert torch.allclose(model.bias, model2.bias)
    assert sched2.get_last_lr() == sched.get_last_lr()
    assert torch.allclose(torch.randn(2, 2), expected_next_rand)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_checkpoint_save_and_load_cuda_map_location(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts_cuda"
    mgr = CheckpointManager(ckpt_dir, keep_last=2)

    device = torch.device("cuda")
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)
    model = torch.nn.Linear(4, 2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randn(3, 4, device=device)
    loss = model(x).pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    mgr.save(model=model, step=5, optimizer=opt)

    expected_cpu_rand = torch.randn(2, 2)
    expected_cuda_rand = torch.randn(2, 2, device=device)

    model2 = torch.nn.Linear(4, 2).to(device)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-2)
    state = mgr.load(model2, optimizer=opt2, map_location="cuda", restore_rng=True)

    assert state.step == 5
    assert torch.allclose(model.weight, model2.weight)
    assert torch.allclose(model.bias, model2.bias)
    assert torch.allclose(torch.randn(2, 2), expected_cpu_rand)
    assert torch.allclose(torch.randn(2, 2, device=device), expected_cuda_rand)
