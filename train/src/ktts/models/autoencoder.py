"""VAE audio autoencoder with ConvNeXt backbone and Vocos-style ISTFT decoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


@dataclass(frozen=True)
class AutoencoderConfig:
    sample_rate: int = 24000
    n_fft: int = 960
    hop_length: int = 240
    win_length: int = 960
    n_mels: int = 100
    f_min: float = 0.0
    f_max: float = 12000.0
    latent_rate_hz: float = 12.5
    latent_dim: int = 64
    encoder_dim: int = 512
    encoder_intermediate_dim: int = 1536
    encoder_blocks_per_stage: int = 2
    decoder_dim: int = 512
    decoder_intermediate_dim: int = 1536
    decoder_num_layers: int = 8
    decoder_istft_impl: str = "torch"
    decoder_mag_clamp: float = 100.0

    @property
    def mel_frame_rate_hz(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def downsample_factor(self) -> int:
        ratio = self.mel_frame_rate_hz / self.latent_rate_hz
        factor = int(round(ratio))
        if abs(ratio - factor) > 1e-6 or factor < 1 or (factor & (factor - 1)) != 0:
            raise ValueError(
                f"mel_frame_rate_hz ({self.mel_frame_rate_hz}) / latent_rate_hz "
                f"({self.latent_rate_hz}) must be a power of 2"
            )
        return factor

    @property
    def num_downsamples(self) -> int:
        return self.downsample_factor.bit_length() - 1

    @property
    def frame_size(self) -> int:
        return self.hop_length * self.downsample_factor


class ConvNeXtBlock(nn.Module):
    """1D ConvNeXt residual block with layer scale."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwconv(x)
        h = h.transpose(1, 2)
        h = self.norm(h)
        h = self.pwconv1(h)
        h = self.act(h)
        h = self.pwconv2(h)
        h = h * self.gamma
        h = h.transpose(1, 2)
        return residual + h


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channel dimension of (B, C, T) tensors."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class LogMelExtractor(nn.Module):
    """Log-mel spectrogram computed strictly in float32."""

    def __init__(self, cfg: AutoencoderConfig, eps: float = 1e-5) -> None:
        super().__init__()
        self.hop_length = cfg.hop_length
        self.eps = eps
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            n_mels=cfg.n_mels,
            power=1.0,
            center=True,
            pad_mode="reflect",
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            wav_f32 = wav.float()
            mel = self.mel(wav_f32)
            n_frames = wav_f32.shape[-1] // self.hop_length
            mel = mel[..., :n_frames]
            return torch.log(torch.clamp(mel, min=self.eps))


class AudioEncoder(nn.Module):
    """Log-mel -> ConvNeXt stages with stride-2 downsampling -> (mean, logvar)."""

    def __init__(self, cfg: AutoencoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mel_extractor = LogMelExtractor(cfg)
        dim = cfg.encoder_dim
        inter = cfg.encoder_intermediate_dim
        n_stages = cfg.num_downsamples + 1
        total_blocks = max(1, n_stages * cfg.encoder_blocks_per_stage)
        ls_init = 1.0 / total_blocks

        self.in_conv = nn.Conv1d(cfg.n_mels, dim, kernel_size=7, padding=3)
        self.in_norm = ChannelLayerNorm(dim)
        self.pre_blocks = nn.Sequential(
            *[
                ConvNeXtBlock(dim, inter, layer_scale_init=ls_init)
                for _ in range(cfg.encoder_blocks_per_stage)
            ]
        )

        down_stages: list[nn.Module] = []
        for _ in range(cfg.num_downsamples):
            stage = nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=4, stride=2, padding=1),
                ChannelLayerNorm(dim),
                *[
                    ConvNeXtBlock(dim, inter, layer_scale_init=ls_init)
                    for _ in range(cfg.encoder_blocks_per_stage)
                ],
            )
            down_stages.append(stage)
        self.down_stages = nn.ModuleList(down_stages)
        self.final_norm = ChannelLayerNorm(dim)
        self.proj = nn.Conv1d(dim, 2 * cfg.latent_dim, kernel_size=1)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        mel = self.mel_extractor(wav)
        x = self.in_norm(self.in_conv(mel))
        x = self.pre_blocks(x)
        for stage in self.down_stages:
            x = stage(x)
        x = self.final_norm(x)
        stats = self.proj(x)
        mean, logvar = stats.chunk(2, dim=1)
        logvar = torch.clamp(logvar, min=-30.0, max=20.0)
        return mean, logvar


class MatmulISTFT(nn.Module):
    """ONNX-exportable ISTFT using matrix inverse DFT and conv_transpose1d overlap-add."""

    def __init__(self, n_fft: int, hop_length: int, win_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.pad = n_fft // 2

        window = torch.hann_window(win_length, dtype=torch.float32)
        if win_length < n_fft:
            left = (n_fft - win_length) // 2
            right = n_fft - win_length - left
            window = F.pad(window, (left, right))
        elif win_length > n_fft:
            raise ValueError(f"win_length ({win_length}) must be <= n_fft ({n_fft})")

        n_freqs = n_fft // 2 + 1
        n = torch.arange(n_fft, dtype=torch.float64).unsqueeze(1)  # (N, 1)
        k = torch.arange(n_freqs, dtype=torch.float64).unsqueeze(0)  # (1, F)
        angles = 2.0 * torch.pi * n * k / float(n_fft)

        scale = torch.full((1, n_freqs), 2.0 / float(n_fft), dtype=torch.float64)
        scale[0, 0] = 1.0 / float(n_fft)
        if n_fft % 2 == 0:
            scale[0, -1] = 1.0 / float(n_fft)

        win_col = window.to(torch.float64).unsqueeze(1)
        cos_basis = (win_col * scale * torch.cos(angles)).to(torch.float32)  # (N, F)
        sin_basis = (-win_col * scale * torch.sin(angles)).to(torch.float32)  # (N, F)
        basis = torch.cat([cos_basis, sin_basis], dim=1)  # (N, 2F)

        ola_kernel = torch.eye(n_fft, dtype=torch.float32).unsqueeze(1)  # (N, 1, N)
        window_sq = (window * window).view(1, 1, n_fft)  # (1, 1, N)

        self.register_buffer("basis", basis, persistent=False)
        self.register_buffer("ola_kernel", ola_kernel, persistent=False)
        self.register_buffer("window_sq", window_sq, persistent=False)

    def forward(
        self,
        real: torch.Tensor,
        imag: torch.Tensor,
        length: int | None = None,
    ) -> torch.Tensor:
        # real, imag: (B, F, T)
        ri = torch.cat([real, imag], dim=1)  # (B, 2F, T)
        frames = torch.matmul(self.basis, ri)  # (B, N, T)
        wav = F.conv_transpose1d(frames, self.ola_kernel, stride=self.hop_length).squeeze(1)

        ones = torch.ones_like(real[:1, :1, :])
        env = F.conv_transpose1d(ones, self.window_sq, stride=self.hop_length).squeeze(0).squeeze(0)

        start = self.pad
        if length is not None:
            wav = wav[:, start : start + length]
            env = env[start : start + length].clamp_min(1e-8)
        else:
            wav = wav[:, start:-start]
            env = env[start:-start].clamp_min(1e-8)
        return wav / env


class ISTFTHead(nn.Module):
    """Vocos-style ISTFT head predicting log-magnitude and phase in float32."""

    def __init__(
        self,
        dim: int,
        n_fft: int,
        hop_length: int,
        win_length: int,
        istft_impl: str = "torch",
        mag_clamp: float = 100.0,
    ) -> None:
        super().__init__()
        if istft_impl not in ("torch", "matmul"):
            raise ValueError(f"Unsupported decoder_istft_impl={istft_impl!r}; use 'torch'|'matmul'")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.istft_impl = istft_impl
        self.mag_clamp = float(mag_clamp)
        self.out_proj = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.matmul_istft = MatmulISTFT(n_fft, hop_length, win_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) at 100 Hz -> pad 1 frame so center=True ISTFT yields exact T * hop samples.
        t_frames = x.shape[-1]
        target_len = t_frames * self.hop_length
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f32 = F.pad(x.float(), (0, 1), mode="replicate")
            proj = self.out_proj(x_f32.transpose(1, 2)).transpose(1, 2)
            log_mag, phase = proj.chunk(2, dim=1)
            mag = torch.exp(log_mag).clamp(max=self.mag_clamp)
            real = mag * torch.cos(phase)
            imag = mag * torch.sin(phase)
            if self.istft_impl == "matmul":
                return self.matmul_istft(
                    real,
                    imag,
                    length=None if self.n_fft % 2 == 0 else target_len,
                )
            spec = torch.complex(real, imag)
            wav = torch.istft(
                spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(dtype=torch.float32, device=x.device),
                center=True,
                length=target_len,
            )
            return wav

    def forward_with_spec(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (wav, log_mag, phase) in float32 without modifying forward/ONNX path."""
        t_frames = x.shape[-1]
        target_len = t_frames * self.hop_length
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f32 = F.pad(x.float(), (0, 1), mode="replicate")
            proj = self.out_proj(x_f32.transpose(1, 2)).transpose(1, 2)
            log_mag, phase = proj.chunk(2, dim=1)
            mag = torch.exp(log_mag).clamp(max=self.mag_clamp)
            real = mag * torch.cos(phase)
            imag = mag * torch.sin(phase)
            if self.istft_impl == "matmul":
                wav = self.matmul_istft(
                    real,
                    imag,
                    length=None if self.n_fft % 2 == 0 else target_len,
                )
                return wav, log_mag, phase
            spec = torch.complex(real, imag)
            wav = torch.istft(
                spec,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(dtype=torch.float32, device=x.device),
                center=True,
                length=target_len,
            )
            return wav, log_mag, phase


class AudioDecoder(nn.Module):
    """Latents -> ConvTranspose1d upsampling -> 8 ConvNeXt blocks -> ISTFT head."""

    def __init__(self, cfg: AutoencoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dim = cfg.decoder_dim
        inter = cfg.decoder_intermediate_dim
        ls_init = 1.0 / max(1, cfg.decoder_num_layers)

        self.in_conv = nn.Conv1d(cfg.latent_dim, dim, kernel_size=7, padding=3)
        self.in_norm = ChannelLayerNorm(dim)

        up_stages: list[nn.Module] = []
        for _ in range(cfg.num_downsamples):
            up_stages.append(
                nn.Sequential(
                    nn.ConvTranspose1d(dim, dim, kernel_size=4, stride=2, padding=1),
                    ChannelLayerNorm(dim),
                    nn.GELU(),
                )
            )
        self.up_stages = nn.ModuleList(up_stages)
        self.blocks = nn.Sequential(
            *[
                ConvNeXtBlock(dim, inter, layer_scale_init=ls_init)
                for _ in range(cfg.decoder_num_layers)
            ]
        )
        self.final_norm = ChannelLayerNorm(dim)
        self.head = ISTFTHead(
            dim,
            cfg.n_fft,
            cfg.hop_length,
            cfg.win_length,
            istft_impl=cfg.decoder_istft_impl,
            mag_clamp=cfg.decoder_mag_clamp,
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(self.in_conv(z))
        for stage in self.up_stages:
            x = stage(x)
        x = self.blocks(x)
        x = self.final_norm(x)
        return self.head(x)

    def decode_with_spec(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode latents and return (wav, log_mag, phase)."""
        x = self.in_norm(self.in_conv(z))
        for stage in self.up_stages:
            x = stage(x)
        x = self.blocks(x)
        x = self.final_norm(x)
        return self.head.forward_with_spec(x)


class AudioAutoencoder(nn.Module):
    """VAE audio autoencoder with configurable 12.5 Hz or 25 Hz latent frame rate."""

    def __init__(self, cfg: AutoencoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AutoencoderConfig()
        self.encoder = AudioEncoder(self.cfg)
        self.decoder = AudioDecoder(self.cfg)

    @property
    def frame_size(self) -> int:
        return self.cfg.frame_size

    def encode(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode waveform of length divisible by frame_size into (mean, logvar)."""
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.shape[-1] % self.frame_size != 0:
            raise ValueError(
                f"Waveform length {wav.shape[-1]} must be divisible by frame_size={self.frame_size}"
            )
        return self.encoder(wav)

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mean + std * torch.randn_like(std)
        return mean

    def decode(
        self, z: torch.Tensor, return_spec: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode latent sequence (B, latent_dim, T_z) into waveform (or (wav, log_mag, phase))."""
        if return_spec:
            return self.decoder.decode_with_spec(z)
        return self.decoder(z)

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, logvar = self.encode(wav)
        z = self.reparameterize(mean, logvar)
        recon = self.decode(z)
        return recon, mean, logvar

    def encode_padded(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Zero-pad arbitrary-length waveform to a multiple of frame_size and encode."""
        squeeze = wav.ndim == 1
        if squeeze:
            wav = wav.unsqueeze(0)
        orig_len = wav.shape[-1]
        pad = (-orig_len) % self.frame_size
        if pad > 0:
            wav = F.pad(wav, (0, pad))
        mean, logvar = self.encode(wav)
        return mean, logvar, orig_len

    def reconstruct(
        self,
        wav: torch.Tensor,
        sample: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode and decode arbitrary-length waveform, trimming back to original length."""
        squeeze = wav.ndim == 1
        if squeeze:
            wav = wav.unsqueeze(0)
        mean, logvar, orig_len = self.encode_padded(wav)
        if sample:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean
        recon = self.decode(z)[..., :orig_len]
        if squeeze:
            recon = recon.squeeze(0)
        return recon, mean, logvar
