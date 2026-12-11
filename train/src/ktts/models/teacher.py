"""Teacher TTS model: RoPE TextEncoder, 4x text folding, Voicebox-style DiT with flow matching,
auxiliary mid-layer alignment head, and Transformer duration predictor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TeacherConfig:
    vocab_size: int = 52
    pad_id: int = 0
    latent_dim: int = 64
    frames_per_latent: int = 4

    # Text encoder
    text_dim: int = 512
    text_layers: int = 6
    text_heads: int = 8
    text_ffn_mult: int = 4

    # DiT backbone
    dit_dim: int = 512
    dit_layers: int = 16
    dit_heads: int = 8
    dit_ffn_mult: int = 4
    conv_pos_kernel: int = 31
    conv_pos_layers: int = 2

    # Duration predictor
    dur_dim: int = 256
    dur_layers: int = 4
    dur_heads: int = 4
    dur_ffn_mult: int = 4

    # Masking and flow matching
    mask_min_ratio: float = 0.7
    mask_max_ratio: float = 1.0
    p_uncond_ctx: float = 0.3
    p_uncond_all: float = 0.2
    t_sampling: str = "logit_normal"  # "logit_normal" or "uniform"
    t_mean: float = 0.0
    t_std: float = 1.0

    # Speaker conditioning (0 disables speaker embeddings for backward compatibility)
    num_speakers: int = 0
    p_speaker_drop: float = 0.2


def _prepare_speaker_ids(
    speaker: int | torch.Tensor | None,
    bsz: int,
    device: torch.device,
) -> torch.Tensor:
    if speaker is None:
        return torch.zeros(bsz, dtype=torch.long, device=device)
    if isinstance(speaker, int):
        return torch.full((bsz,), speaker, dtype=torch.long, device=device)
    t = speaker.to(device=device, dtype=torch.long)
    if t.ndim == 0:
        return t.expand(bsz).clone()
    return t


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos().to(dtype)[None, None, :, :]  # (1, 1, T, half)
    sin = freqs.sin().to(dtype)[None, None, :, :]
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RoPESelfAttention(nn.Module):
    """Multi-head self-attention with 1D RoPE and key padding mask."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = _build_rope_cache(seq_len, self.head_dim, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_mask: torch.Tensor | None = None
        if valid_mask is not None:
            # Boolean mask: True means attend, shape (B, 1, 1, T)
            attn_mask = valid_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block with RoPE."""

    def __init__(self, dim: int, num_heads: int, ffn_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RoPESelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Linear(dim * ffn_mult, dim),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), valid_mask=valid_mask)
        x = x + self.ffn(self.norm2(x))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class TextEncoder(nn.Module):
    """Character embedding + RoPE Transformer encoder."""

    def __init__(self, cfg: TeacherConfig) -> None:
        super().__init__()
        self.emb = nn.Embedding(cfg.vocab_size, cfg.text_dim, padding_idx=cfg.pad_id)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.text_dim, cfg.text_heads, cfg.text_ffn_mult)
                for _ in range(cfg.text_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.text_dim)

    def forward(self, text_ids: torch.Tensor, text_lens: torch.Tensor) -> torch.Tensor:
        max_l = text_ids.shape[1]
        valid = torch.arange(max_l, device=text_ids.device).unsqueeze(0) < text_lens.unsqueeze(1)
        x = self.emb(text_ids) * valid.unsqueeze(-1).to(self.emb.weight.dtype)
        for blk in self.blocks:
            x = blk(x, valid_mask=valid)
        x = self.final_norm(x)
        return x * valid.unsqueeze(-1).to(x.dtype)


class ConvPosEmbed(nn.Module):
    """Two-layer residual depthwise Conv1d positional encoding."""

    def __init__(self, dim: int, kernel_size: int = 31, num_layers: int = 2) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
                for _ in range(num_layers)
            ]
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, T, D)
        h = x
        for conv in self.convs:
            if valid_mask is not None:
                h = h * valid_mask.unsqueeze(-1).to(h.dtype)
            h = h + self.act(conv(h.transpose(1, 2)).transpose(1, 2))
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        return h


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time t in [0, 1] followed by MLP."""

    def __init__(self, dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * 1000.0 * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """DiT block with adaLN-Zero time conditioning and RoPE self-attention."""

    def __init__(self, dim: int, num_heads: int, ffn_mult: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = RoPESelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Linear(dim * ffn_mult, dim),
        )
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.ada_ln[1].weight)
        nn.init.zeros_(self.ada_ln[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(t_emb).chunk(
            6, dim=-1
        )
        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(h, valid_mask=valid_mask)
        h = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.ffn(h)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class DurationPredictor(nn.Module):
    """4-layer Transformer predicting log(1 + duration) with Voicebox-style span masking."""

    def __init__(self, cfg: TeacherConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.dur_dim, padding_idx=cfg.pad_id)
        self.ctx_proj = nn.Linear(2, cfg.dur_dim)
        self.speaker_emb: nn.Embedding | None = (
            nn.Embedding(cfg.num_speakers + 1, cfg.dur_dim) if cfg.num_speakers > 0 else None
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.dur_dim, cfg.dur_heads, cfg.dur_ffn_mult)
                for _ in range(cfg.dur_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.dur_dim)
        self.out_proj = nn.Linear(cfg.dur_dim, 1)

    def forward(
        self,
        text_ids: torch.Tensor,
        text_lens: torch.Tensor,
        context_log_dur: torch.Tensor,
        mask: torch.Tensor,
        speaker_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict log(1 + duration) per character.

        context_log_dur: (B, L) log(1 + dur) on unmasked chars, 0 on masked/pad.
        mask: (B, L) float/bool where 1 = masked (to predict), 0 = context/pad.
        """
        max_l = text_ids.shape[1]
        valid = torch.arange(max_l, device=text_ids.device).unsqueeze(0) < text_lens.unsqueeze(1)
        ctx_in = torch.stack([context_log_dur, mask.to(context_log_dur.dtype)], dim=-1)
        x = self.emb(text_ids) + self.ctx_proj(ctx_in)
        if self.speaker_emb is not None:
            spk = _prepare_speaker_ids(speaker_ids, text_ids.shape[0], text_ids.device)
            x = x + self.speaker_emb(spk).unsqueeze(1)
        x = x * valid.unsqueeze(-1).to(x.dtype)
        for blk in self.blocks:
            x = blk(x, valid_mask=valid)
        x = self.final_norm(x)
        pred = self.out_proj(x).squeeze(-1)
        return pred * valid.to(pred.dtype)

    @torch.inference_mode()
    def predict(
        self,
        text_ids: torch.Tensor,
        text_lens: torch.Tensor,
        prompt_durations: torch.Tensor | None = None,
        prompt_lens: torch.Tensor | None = None,
        speaker: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict integer durations >= 1 per char, preserving prompt durations if given."""
        bsz, max_l = text_ids.shape
        device = text_ids.device
        ctx_log_dur = torch.zeros((bsz, max_l), device=device, dtype=torch.float32)
        mask = torch.arange(max_l, device=device).unsqueeze(0) < text_lens.unsqueeze(1)

        if prompt_durations is not None and prompt_lens is not None:
            for b in range(bsz):
                pl = int(prompt_lens[b].item())
                if pl > 0:
                    ctx_log_dur[b, :pl] = torch.log1p(prompt_durations[b, :pl].float())
                    mask[b, :pl] = False

        speaker_ids = (
            _prepare_speaker_ids(speaker, bsz, device) if self.speaker_emb is not None else None
        )
        pred_log = self.forward(
            text_ids, text_lens, ctx_log_dur, mask.float(), speaker_ids=speaker_ids
        )
        pred_dur = torch.expm1(pred_log.float()).round().clamp(min=1.0).long()

        if prompt_durations is not None and prompt_lens is not None:
            for b in range(bsz):
                pl = int(prompt_lens[b].item())
                if pl > 0:
                    pred_dur[b, :pl] = prompt_durations[b, :pl].long()

        valid = torch.arange(max_l, device=device).unsqueeze(0) < text_lens.unsqueeze(1)
        return pred_dur * valid.long()


def sample_span_mask(
    lengths: torch.Tensor,
    max_len: int,
    min_ratio: float = 0.7,
    max_ratio: float = 1.0,
    p_full_mask: float = 0.3,
) -> torch.Tensor:
    """Sample a contiguous masked span of 70-100% of each item's valid length.

    With probability `p_full_mask`, masks 100% of valid positions (zero context).
    Returns bool tensor of shape (B, max_len) where True = masked.
    """
    device = lengths.device
    lens = lengths.long().clamp(min=0)
    bsz = lens.shape[0]
    ratio = min_ratio + (max_ratio - min_ratio) * torch.rand(bsz, device=device)
    span = torch.round(ratio * lens.float()).long()
    span = torch.minimum(span.clamp(min=1), lens)
    full = torch.rand(bsz, device=device) < p_full_mask
    span = torch.where(full, lens, span)
    start = torch.floor(torch.rand(bsz, device=device) * (lens - span + 1).float()).long()
    start = torch.minimum(start, lens - span)
    pos = torch.arange(max_len, device=device).unsqueeze(0)
    return (pos >= start.unsqueeze(1)) & (pos < (start + span).unsqueeze(1))


def expand_by_durations_4x(
    text_enc: torch.Tensor,
    text_ids: torch.Tensor,
    durations: torch.Tensor,
    text_lens: torch.Tensor,
    frames_per_latent: int = 4,
    target_latent_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repeat text representations at 100 Hz by durations and fold every 4 frames into 25 Hz.

    Returns:
      folded: (B, T_z, 4 * D)
      char_targets: (B, T_z, 4) character IDs per 100 Hz sub-frame
      latent_lens: (B,) valid 25 Hz frame counts
    """
    bsz, _, dim = text_enc.shape
    device = text_enc.device
    dtype = text_enc.dtype

    mel_lens_list: list[int] = []
    lat_lens_list: list[int] = []
    for b in range(bsz):
        tl = int(text_lens[b].item())
        total_mel = int(durations[b, :tl].sum().item()) if tl > 0 else 0
        lat_len = (total_mel + frames_per_latent - 1) // frames_per_latent
        mel_lens_list.append(total_mel)
        lat_lens_list.append(lat_len)

    max_lat = target_latent_len if target_latent_len is not None else max(1, max(lat_lens_list))
    max_mel = max_lat * frames_per_latent

    expanded = torch.zeros((bsz, max_mel, dim), device=device, dtype=dtype)
    char_targets = torch.zeros((bsz, max_mel), device=device, dtype=torch.long)

    for b in range(bsz):
        tl = int(text_lens[b].item())
        if tl <= 0:
            continue
        d = durations[b, :tl].clamp(min=0)
        rep_enc = torch.repeat_interleave(text_enc[b, :tl], d, dim=0)
        rep_ids = torch.repeat_interleave(text_ids[b, :tl], d, dim=0)
        n_mel = rep_enc.shape[0]
        if n_mel > max_mel:
            rep_enc = rep_enc[:max_mel]
            rep_ids = rep_ids[:max_mel]
            n_mel = max_mel
        expanded[b, :n_mel] = rep_enc
        char_targets[b, :n_mel] = rep_ids
        # Pad remainder up to multiple of frames_per_latent with last char
        rem = (-n_mel) % frames_per_latent
        if rem > 0 and n_mel > 0 and n_mel + rem <= max_mel:
            expanded[b, n_mel : n_mel + rem] = rep_enc[-1:]
            char_targets[b, n_mel : n_mel + rem] = rep_ids[-1:]

    folded = expanded.view(bsz, max_lat, frames_per_latent * dim)
    char_targets_4x = char_targets.view(bsz, max_lat, frames_per_latent)
    latent_lens = torch.tensor(lat_lens_list, device=device, dtype=torch.long)
    return folded, char_targets_4x, latent_lens


def make_time_grid(n_steps: int, sway_coef: float = 0.0) -> list[float]:
    """Build flow-matching time grid on [0, 1] with F5-TTS sway sampling."""
    n = max(1, n_steps)
    if sway_coef == 0.0:
        dt = 1.0 / float(n)
        return [*(float(i) * dt for i in range(n)), 1.0]
    return [
        (u := float(i) / float(n)) + sway_coef * (math.cos(0.5 * math.pi * u) - 1.0 + u)
        for i in range(n + 1)
    ]


class TeacherModel(nn.Module):
    """Full teacher: TextEncoder + 4x folding + Voicebox DiT + Aux head + DurationPredictor."""

    def __init__(self, cfg: TeacherConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TeacherConfig()
        dim = self.cfg.dit_dim

        self.text_encoder = TextEncoder(self.cfg)
        self.fold_proj = nn.Linear(self.cfg.frames_per_latent * self.cfg.text_dim, dim)

        self.in_proj = nn.Linear(2 * self.cfg.latent_dim + dim, dim)
        self.conv_pos = ConvPosEmbed(
            dim=dim,
            kernel_size=self.cfg.conv_pos_kernel,
            num_layers=self.cfg.conv_pos_layers,
        )
        self.time_emb = SinusoidalTimeEmbedding(dim)
        self.speaker_emb: nn.Embedding | None = (
            nn.Embedding(self.cfg.num_speakers + 1, dim) if self.cfg.num_speakers > 0 else None
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(dim, self.cfg.dit_heads, self.cfg.dit_ffn_mult)
                for _ in range(self.cfg.dit_layers)
            ]
        )

        # Mid-layer auxiliary alignment head (after block depth // 2)
        self.aux_layer_idx = max(0, (self.cfg.dit_layers // 2) - 1)
        self.aux_head = nn.Linear(dim, self.cfg.frames_per_latent * self.cfg.vocab_size)

        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)
        self.out_proj = nn.Linear(dim, self.cfg.latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.duration_predictor = DurationPredictor(self.cfg)

    def sample_t(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.cfg.t_sampling == "logit_normal":
            n = torch.randn(batch_size, device=device, dtype=torch.float32)
            return torch.sigmoid(n * self.cfg.t_std + self.cfg.t_mean)
        if self.cfg.t_sampling == "uniform":
            return torch.rand(batch_size, device=device, dtype=torch.float32)
        raise ValueError(f"Unknown t_sampling: {self.cfg.t_sampling!r}")

    def forward_dit(
        self,
        x_t: torch.Tensor,
        context: torch.Tensor,
        text_cond: torch.Tensor,
        t: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        speaker_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run DiT velocity prediction (B, T_z, C) and optional mid-layer aux logits."""
        h = self.in_proj(torch.cat([x_t, context, text_cond], dim=-1))
        h = self.conv_pos(h, valid_mask=valid_mask)
        t_emb = self.time_emb(t)
        if self.speaker_emb is not None:
            spk = _prepare_speaker_ids(speaker_ids, x_t.shape[0], x_t.device)
            t_emb = t_emb + self.speaker_emb(spk)

        aux_logits: torch.Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            h = blk(h, t_emb, valid_mask=valid_mask)
            if return_aux and idx == self.aux_layer_idx:
                bsz, t_len, _ = h.shape
                aux_logits = self.aux_head(h).view(
                    bsz, t_len, self.cfg.frames_per_latent, self.cfg.vocab_size
                )

        shift, scale = self.final_ada(t_emb).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift, scale)
        v_pred = self.out_proj(h)
        v_pred = v_pred * valid_mask.unsqueeze(-1).to(v_pred.dtype)
        return v_pred, aux_logits

    def compute_loss(
        self,
        text_ids: torch.Tensor,
        text_lens: torch.Tensor,
        durations: torch.Tensor,
        latents: torch.Tensor,
        latent_lens: torch.Tensor,
        *,
        speaker_ids: torch.Tensor | None = None,
        dur_weight: float = 1.0,
        aux_weight: float = 0.1,
        use_aux: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Joint training loss: rectified flow MSE + duration L1 + optional mid-layer aux CE."""
        bsz, max_t, _ = latents.shape
        max_l = text_ids.shape[1]
        device = latents.device

        # 1. Text encoder + 4x folding
        text_enc = self.text_encoder(text_ids, text_lens)
        folded, char_targets, _ = expand_by_durations_4x(
            text_enc,
            text_ids,
            durations,
            text_lens,
            frames_per_latent=self.cfg.frames_per_latent,
            target_latent_len=max_t,
        )
        text_cond = self.fold_proj(folded)

        valid_lat = torch.arange(max_t, device=device).unsqueeze(0) < latent_lens.unsqueeze(1)

        # 2. Voicebox-style span masking + CFG dropout
        span_mask = sample_span_mask(
            latent_lens,
            max_t,
            min_ratio=self.cfg.mask_min_ratio,
            max_ratio=self.cfg.mask_max_ratio,
            p_full_mask=self.cfg.p_uncond_ctx,
        )
        drop_all = torch.rand(bsz, device=device) < self.cfg.p_uncond_all
        # When dropping both context and text for CFG, zero context and text_cond
        drop_all_mask = drop_all.view(bsz, 1, 1)
        context = torch.where(
            (span_mask | drop_all.unsqueeze(1)).unsqueeze(-1),
            torch.zeros_like(latents),
            latents,
        )
        context = context * valid_lat.unsqueeze(-1).to(context.dtype)
        text_cond_in = torch.where(drop_all_mask, torch.zeros_like(text_cond), text_cond)
        text_cond_in = text_cond_in * valid_lat.unsqueeze(-1).to(text_cond_in.dtype)

        # 3. Rectified flow matching
        dit_spk: torch.Tensor | None = None
        dur_spk: torch.Tensor | None = None
        if self.speaker_emb is not None:
            spk_base = _prepare_speaker_ids(speaker_ids, bsz, device)
            drop_spk = torch.rand(bsz, device=device) < self.cfg.p_speaker_drop
            dit_spk = torch.where(drop_spk | drop_all, torch.zeros_like(spk_base), spk_base)
            dur_spk = torch.where(drop_spk, torch.zeros_like(spk_base), spk_base)

        t = self.sample_t(bsz, device=device)
        noise = torch.randn_like(latents)
        t_view = t.view(bsz, 1, 1).to(latents.dtype)
        x_t = (1.0 - t_view) * noise + t_view * latents
        target_v = latents - noise

        if dit_spk is not None:
            v_pred, aux_logits = self.forward_dit(
                x_t=x_t,
                context=context,
                text_cond=text_cond_in,
                t=t,
                valid_mask=valid_lat,
                speaker_ids=dit_spk,
                return_aux=use_aux,
            )
        else:
            v_pred, aux_logits = self.forward_dit(
                x_t=x_t,
                context=context,
                text_cond=text_cond_in,
                t=t,
                valid_mask=valid_lat,
                return_aux=use_aux,
            )

        # MSE loss strictly on masked non-padding frames
        loss_mask = (span_mask & valid_lat).unsqueeze(-1).float()
        sq_err = (v_pred.float() - target_v.float()).pow(2) * loss_mask
        denom = (loss_mask.sum() * self.cfg.latent_dim).clamp(min=1.0)
        loss_fm = sq_err.sum() / denom

        # 4. Auxiliary mid-layer alignment loss (cross-entropy over all non-padding frames)
        if use_aux and aux_logits is not None:
            # Items with dropped text have nothing to predict characters from
            aux_valid = valid_lat & ~drop_all.unsqueeze(1)
            valid_sub = aux_valid.unsqueeze(-1).expand(-1, -1, self.cfg.frames_per_latent)
            flat_logits = aux_logits.float()[valid_sub]
            flat_targets = char_targets[valid_sub]
            if flat_targets.numel() > 0:
                loss_aux = F.cross_entropy(flat_logits, flat_targets)
                with torch.no_grad():
                    aux_acc = (flat_logits.argmax(dim=-1) == flat_targets).float().mean()
            else:
                loss_aux = aux_logits.float().sum() * 0.0
                aux_acc = torch.zeros((), device=device, dtype=torch.float32)
        else:
            loss_aux = torch.zeros((), device=device, dtype=torch.float32)
            aux_acc = torch.zeros((), device=device, dtype=torch.float32)

        # 5. Duration predictor loss (L1 on log1p(dur) on masked non-padding chars)
        valid_text = torch.arange(max_l, device=device).unsqueeze(0) < text_lens.unsqueeze(1)
        dur_mask = sample_span_mask(
            text_lens,
            max_l,
            min_ratio=self.cfg.mask_min_ratio,
            max_ratio=self.cfg.mask_max_ratio,
            p_full_mask=self.cfg.p_uncond_ctx,
        )
        log_dur = torch.log1p(durations.float())
        ctx_log_dur = torch.where(dur_mask | ~valid_text, torch.zeros_like(log_dur), log_dur)
        pred_log_dur = self.duration_predictor(
            text_ids,
            text_lens,
            ctx_log_dur,
            (dur_mask & valid_text).float(),
            speaker_ids=dur_spk,
        )
        dur_loss_mask = (dur_mask & valid_text).float()
        loss_dur = (
            (pred_log_dur.float() - log_dur).abs() * dur_loss_mask
        ).sum() / dur_loss_mask.sum().clamp(min=1.0)

        total = loss_fm + dur_weight * loss_dur + (aux_weight * loss_aux if use_aux else 0.0)
        return {
            "loss_total": total,
            "loss_fm": loss_fm,
            "loss_dur": loss_dur,
            "loss_aux": loss_aux,
            "aux_acc": aux_acc,
        }

    @torch.inference_mode()
    def sample(
        self,
        text_ids: torch.Tensor,
        text_lens: torch.Tensor,
        durations: torch.Tensor,
        *,
        prompt_latents: torch.Tensor | None = None,
        prompt_latent_lens: torch.Tensor | None = None,
        speaker: int | torch.Tensor | None = None,
        n_steps: int = 32,
        cfg_scale: float = 2.0,
        sway_coef: float = 0.0,
        noise_temp: float = 1.0,
        cfg_t_min: float = 0.0,
        cfg_t_max: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate normalized latents (B, T_z, C) via Euler ODE with batched CFG."""
        bsz = text_ids.shape[0]
        device = text_ids.device

        text_enc = self.text_encoder(text_ids, text_lens)
        folded, _, latent_lens = expand_by_durations_4x(
            text_enc,
            text_ids,
            durations,
            text_lens,
            frames_per_latent=self.cfg.frames_per_latent,
        )
        text_cond = self.fold_proj(folded)
        max_t = text_cond.shape[1]
        valid_lat = torch.arange(max_t, device=device).unsqueeze(0) < latent_lens.unsqueeze(1)
        text_cond = text_cond * valid_lat.unsqueeze(-1).to(text_cond.dtype)

        context = torch.zeros(
            (bsz, max_t, self.cfg.latent_dim), device=device, dtype=text_cond.dtype
        )
        if prompt_latents is not None and prompt_latent_lens is not None:
            for b in range(bsz):
                pl = min(int(prompt_latent_lens[b].item()), max_t)
                if pl > 0:
                    context[b, :pl] = prompt_latents[b, :pl].to(text_cond.dtype)

        x = torch.randn(
            (bsz, max_t, self.cfg.latent_dim),
            device=device,
            dtype=text_cond.dtype,
            generator=generator,
        )
        if noise_temp != 1.0:
            x = x * noise_temp
        x = x * valid_lat.unsqueeze(-1).to(x.dtype)

        n = max(1, n_steps)
        if sway_coef == 0.0:
            dt_fixed = 1.0 / float(n)
            t_vals = [float(i) * dt_fixed for i in range(n)]
            dts = [dt_fixed] * n
        else:
            t_grid = make_time_grid(n, sway_coef)
            t_vals = t_grid[:-1]
            dts = [t_grid[i + 1] - t_grid[i] for i in range(n)]

        spk_1b: torch.Tensor | None = (
            _prepare_speaker_ids(speaker, bsz, device) if self.speaker_emb is not None else None
        )
        spk_2b: torch.Tensor | None = None
        use_cfg_any = cfg_t_min < cfg_t_max
        if use_cfg_any:
            zeros_ctx = torch.zeros_like(context)
            zeros_txt = torch.zeros_like(text_cond)
            valid_2b = torch.cat([valid_lat, valid_lat], dim=0)
            ctx_2b = torch.cat([context, zeros_ctx], dim=0)
            txt_2b = torch.cat([text_cond, zeros_txt], dim=0)
            if spk_1b is not None:
                spk_2b = torch.cat([spk_1b, torch.zeros_like(spk_1b)], dim=0)

        for t_val, dt in zip(t_vals, dts, strict=True):
            if use_cfg_any and cfg_t_min <= t_val <= cfg_t_max:
                t_2b = torch.full((2 * bsz,), t_val, device=device, dtype=torch.float32)
                x_2b = torch.cat([x, x], dim=0)
                if spk_2b is not None:
                    v_2b, _ = self.forward_dit(
                        x_2b, ctx_2b, txt_2b, t_2b, valid_2b, speaker_ids=spk_2b, return_aux=False
                    )
                else:
                    v_2b, _ = self.forward_dit(
                        x_2b, ctx_2b, txt_2b, t_2b, valid_2b, return_aux=False
                    )
                v_cond, v_uncond = v_2b.chunk(2, dim=0)
                v = v_cond + cfg_scale * (v_cond - v_uncond)
            else:
                t_1b = torch.full((bsz,), t_val, device=device, dtype=torch.float32)
                if spk_1b is not None:
                    v, _ = self.forward_dit(
                        x, context, text_cond, t_1b, valid_lat, speaker_ids=spk_1b, return_aux=False
                    )
                else:
                    v, _ = self.forward_dit(
                        x, context, text_cond, t_1b, valid_lat, return_aux=False
                    )
            x = (x + dt * v) * valid_lat.unsqueeze(-1).to(x.dtype)

        return x, latent_lens
