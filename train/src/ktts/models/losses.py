"""Losses for VAE + GAN audio autoencoder training."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class MultiResolutionMelLoss(nn.Module):
    """Multi-resolution log-mel spectrogram L1 loss computed in float32."""

    DEFAULT_CONFIGS: tuple[tuple[int, int, int, int], ...] = (
        (512, 128, 512, 64),
        (1024, 256, 1024, 80),
        (2048, 512, 2048, 128),
    )

    def __init__(
        self,
        sample_rate: int = 24000,
        configs: Sequence[tuple[int, int, int, int]] = DEFAULT_CONFIGS,
        f_min: float = 0.0,
        f_max: float | None = 12000.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.mels = nn.ModuleList(
            [
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    win_length=win_length,
                    hop_length=hop_length,
                    n_mels=n_mels,
                    f_min=f_min,
                    f_max=f_max if f_max is not None else sample_rate / 2.0,
                    power=1.0,
                    center=True,
                    pad_mode="reflect",
                )
                for n_fft, hop_length, win_length, n_mels in configs
            ]
        )

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if est.ndim == 3:
            est = est.squeeze(1)
        if ref.ndim == 3:
            ref = ref.squeeze(1)
        with torch.amp.autocast(device_type=est.device.type, enabled=False):
            est_f32 = est.float()
            ref_f32 = ref.float()
            total = est_f32.new_tensor(0.0)
            for mel_tf in self.mels:
                ref_mel = torch.log(torch.clamp(mel_tf(ref_f32), min=self.eps))
                est_mel = torch.log(torch.clamp(mel_tf(est_f32), min=self.eps))
                total = total + F.l1_loss(est_mel, ref_mel)
            return total / len(self.mels)


def hinge_discriminator_loss(
    real_scores: Sequence[torch.Tensor],
    fake_scores: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Mean hinge discriminator loss across sub-discriminators."""
    loss = real_scores[0].new_tensor(0.0)
    for dr, dg in zip(real_scores, fake_scores, strict=True):
        loss = loss + torch.mean(F.relu(1.0 - dr)) + torch.mean(F.relu(1.0 + dg))
    return loss / len(real_scores)


def hinge_generator_loss(fake_scores: Sequence[torch.Tensor]) -> torch.Tensor:
    """Mean hinge generator loss across sub-discriminators."""
    loss = fake_scores[0].new_tensor(0.0)
    for dg in fake_scores:
        loss = loss + torch.mean(F.relu(1.0 - dg))
    return loss / len(fake_scores)


def feature_matching_loss(
    real_fmaps: Sequence[Sequence[torch.Tensor]],
    fake_fmaps: Sequence[Sequence[torch.Tensor]],
) -> torch.Tensor:
    """Mean L1 feature matching loss across sub-discriminators (summed over layers)."""
    loss = real_fmaps[0][0].new_tensor(0.0)
    for rf_list, ff_list in zip(real_fmaps, fake_fmaps, strict=True):
        sub_loss = loss.new_tensor(0.0)
        for rf, ff in zip(rf_list, ff_list, strict=True):
            sub_loss = sub_loss + F.l1_loss(ff, rf.detach())
        loss = loss + sub_loss
    return loss / len(real_fmaps)


def kl_divergence_loss(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Mean KL(N(mean, exp(logvar)) || N(0, I)) averaged over batch, channels, and frames."""
    kl = -0.5 * (1.0 + logvar - mean.pow(2) - torch.exp(logvar))
    return kl.mean()


def anti_wrap(x: torch.Tensor) -> torch.Tensor:
    """Anti-wrapping phase distance f(x) = |x - 2*pi * round(x / (2*pi))| in [0, pi]."""
    two_pi = 2.0 * math.pi
    return torch.abs(x - two_pi * torch.round(x / two_pi))


def compute_phase_losses(
    pred_phase: torch.Tensor,
    ref_phase: torch.Tensor,
    ref_mag: torch.Tensor,
    *,
    silence_db: float = -60.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute magnitude-weighted APNet phase losses (IP, GD, IAF) in float32."""
    with torch.amp.autocast(device_type=pred_phase.device.type, enabled=False):
        p_hat = pred_phase.float()
        p_ref = ref_phase.float()
        mag = ref_mag.float()

        t_min = min(p_hat.shape[-1], p_ref.shape[-1], mag.shape[-1])
        p_hat = p_hat[..., :t_min]
        p_ref = p_ref[..., :t_min]
        mag = mag[..., :t_min]

        mag_max = mag.amax(dim=(1, 2), keepdim=True)
        thresh = mag_max * (10.0 ** (float(silence_db) / 20.0))
        active = (mag >= thresh) & (mag_max > 0.0)
        w_raw = torch.where(active, mag, torch.zeros_like(mag))

        # IP: instantaneous phase
        w_ip = w_raw / w_raw.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        err_ip = anti_wrap(p_hat - p_ref)
        loss_ip = (w_ip * err_ip).sum(dim=(1, 2)).mean()

        # GD: group delay (frequency difference)
        w_gd_raw = torch.minimum(w_raw[:, 1:, :], w_raw[:, :-1, :])
        w_gd = w_gd_raw / w_gd_raw.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        err_gd = anti_wrap(
            (p_hat[:, 1:, :] - p_hat[:, :-1, :]) - (p_ref[:, 1:, :] - p_ref[:, :-1, :])
        )
        loss_gd = (w_gd * err_gd).sum(dim=(1, 2)).mean()

        # IAF: instantaneous angular frequency (time difference)
        w_iaf_raw = torch.minimum(w_raw[:, :, 1:], w_raw[:, :, :-1])
        w_iaf = w_iaf_raw / w_iaf_raw.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        err_iaf = anti_wrap(
            (p_hat[:, :, 1:] - p_hat[:, :, :-1]) - (p_ref[:, :, 1:] - p_ref[:, :, :-1])
        )
        loss_iaf = (w_iaf * err_iaf).sum(dim=(1, 2)).mean()

        return loss_ip, loss_gd, loss_iaf


class APNetPhaseLoss(nn.Module):
    """Direct ISTFT-head phase losses (IP, GD, IAF) against reference STFT phase."""

    def __init__(
        self,
        n_fft: int = 960,
        hop_length: int = 240,
        win_length: int = 960,
        silence_db: float = -60.0,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.silence_db = silence_db
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def forward(
        self,
        pred_phase: torch.Tensor,
        ref_wav: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if ref_wav.ndim == 3:
            ref_wav = ref_wav.squeeze(1)
        with torch.amp.autocast(device_type=pred_phase.device.type, enabled=False):
            ref_f32 = ref_wav.float()
            spec = torch.stft(
                ref_f32,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(dtype=torch.float32, device=ref_f32.device),
                center=True,
                return_complex=True,
            )
            ref_mag = spec.abs()
            ref_phase = torch.angle(spec)
            return compute_phase_losses(
                pred_phase=pred_phase,
                ref_phase=ref_phase,
                ref_mag=ref_mag,
                silence_db=self.silence_db,
            )
