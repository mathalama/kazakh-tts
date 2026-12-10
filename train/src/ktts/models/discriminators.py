"""Multi-Period (MPD) and Multi-Resolution (MRD) discriminators for audio GAN training."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class PeriodDiscriminator(nn.Module):
    """Single-period 2D convolutional discriminator operating on reshaped waveform."""

    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3) -> None:
        super().__init__()
        self.period = period
        pad = (kernel_size - 1) // 2
        channels = (1, 32, 128, 512, 1024, 1024)
        strides = (stride, stride, stride, stride, 1)
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        channels[i],
                        channels[i + 1],
                        kernel_size=(kernel_size, 1),
                        stride=(strides[i], 1),
                        padding=(pad, 0),
                    )
                )
                for i in range(len(strides))
            ]
        )
        self.post_conv = weight_norm(nn.Conv2d(1024, 1, kernel_size=(3, 1), padding=(1, 0)))

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if wav.ndim == 2:
            wav = wav.unsqueeze(1)
        b, c, t = wav.shape
        rem = t % self.period
        if rem != 0:
            wav = F.pad(wav, (0, self.period - rem), mode="reflect")
            t = wav.shape[-1]
        x = wav.view(b, c, t // self.period, self.period)

        fmaps: list[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), negative_slope=0.1)
            fmaps.append(x)
        x = self.post_conv(x)
        fmaps.append(x)
        return torch.flatten(x, 1, -1), fmaps


class MultiPeriodDiscriminator(nn.Module):
    """Ensemble of period discriminators with periods (2, 3, 5, 7, 11)."""

    def __init__(self, periods: Sequence[int] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[list[torch.Tensor]],
        list[list[torch.Tensor]],
    ]:
        real_scores: list[torch.Tensor] = []
        fake_scores: list[torch.Tensor] = []
        real_fmaps: list[list[torch.Tensor]] = []
        fake_fmaps: list[list[torch.Tensor]] = []
        for disc in self.discriminators:
            rs, rf = disc(real)
            fs, ff = disc(fake)
            real_scores.append(rs)
            fake_scores.append(fs)
            real_fmaps.append(rf)
            fake_fmaps.append(ff)
        return real_scores, fake_scores, real_fmaps, fake_fmaps


class ResolutionDiscriminator(nn.Module):
    """Single-resolution STFT magnitude spectrogram 2D discriminator."""

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        win_length: int,
        channels: int = 32,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, channels, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
            ]
        )
        self.post_conv = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def _spectrogram(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            spec = torch.stft(
                wav.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(dtype=torch.float32, device=wav.device),
                center=True,
                return_complex=True,
            )
            mag = torch.abs(spec)
        return mag.unsqueeze(1)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self._spectrogram(wav)
        fmaps: list[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), negative_slope=0.1)
            fmaps.append(x)
        x = self.post_conv(x)
        fmaps.append(x)
        return torch.flatten(x, 1, -1), fmaps


class MultiResolutionDiscriminator(nn.Module):
    """Ensemble of STFT magnitude discriminators across multiple resolutions."""

    DEFAULT_RESOLUTIONS: tuple[tuple[int, int, int], ...] = (
        (1024, 256, 1024),
        (2048, 512, 2048),
        (512, 128, 512),
    )

    def __init__(
        self,
        resolutions: Sequence[tuple[int, int, int]] = DEFAULT_RESOLUTIONS,
        channels: int = 32,
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                ResolutionDiscriminator(n_fft, hop, win, channels=channels)
                for n_fft, hop, win in resolutions
            ]
        )

    def forward(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[list[torch.Tensor]],
        list[list[torch.Tensor]],
    ]:
        real_scores: list[torch.Tensor] = []
        fake_scores: list[torch.Tensor] = []
        real_fmaps: list[list[torch.Tensor]] = []
        fake_fmaps: list[list[torch.Tensor]] = []
        for disc in self.discriminators:
            rs, rf = disc(real)
            fs, ff = disc(fake)
            real_scores.append(rs)
            fake_scores.append(fs)
            real_fmaps.append(rf)
            fake_fmaps.append(ff)
        return real_scores, fake_scores, real_fmaps, fake_fmaps


class MultiDiscriminator(nn.Module):
    """Combined MPD + MRD module."""

    def __init__(
        self,
        periods: Sequence[int] = (2, 3, 5, 7, 11),
        resolutions: Sequence[tuple[int, int, int]] = (
            MultiResolutionDiscriminator.DEFAULT_RESOLUTIONS
        ),
        mrd_channels: int = 32,
    ) -> None:
        super().__init__()
        self.mpd = MultiPeriodDiscriminator(periods=periods)
        self.mrd = MultiResolutionDiscriminator(resolutions=resolutions, channels=mrd_channels)
