"""RAD-TTS / One-TTS-Alignment style neural aligner on 100 Hz mel spectrograms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


@dataclass(frozen=True)
class AlignerConfig:
    vocab_size: int = 52
    pad_id: int = 0
    sample_rate: int = 24000
    n_fft: int = 960
    hop_length: int = 240
    win_length: int = 960
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 12000.0
    dim: int = 256
    temperature: float = 0.0005
    beta_binomial_scaling: float = 1.0


# Log-probability of the CTC blank before renormalization (RAD-TTS uses -1).
BLANK_LOGPROB = -1.0


class AlignerMelExtractor(nn.Module):
    """80-bin log-mel spectrogram at 100 Hz (hop 240, 24 kHz), strictly float32."""

    def __init__(self, cfg: AlignerConfig, eps: float = 1e-5) -> None:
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
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            wav_f32 = wav.float()
            mel = self.mel(wav_f32)
            n_frames = wav_f32.shape[-1] // self.hop_length
            mel = mel[..., :n_frames]
            return torch.log(torch.clamp(mel, min=self.eps))


def _lbetaln(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def beta_binomial_log_prior(
    mel_lens: torch.Tensor,
    text_lens: torch.Tensor,
    max_mel_len: int,
    max_text_len: int,
    scaling: float = 1.0,
) -> torch.Tensor:
    """Compute log beta-binomial alignment prior of shape (B, T_max, L_max)."""
    device = mel_lens.device
    t_idx = torch.arange(max_mel_len, device=device, dtype=torch.float32)  # (T,)
    k_idx = torch.arange(max_text_len, device=device, dtype=torch.float32)  # (L,)

    t_len = mel_lens.float().view(-1, 1, 1).clamp(min=1.0)  # (B, 1, 1)
    l_len = text_lens.float().view(-1, 1, 1).clamp(min=1.0)  # (B, 1, 1)

    t_grid = t_idx.view(1, max_mel_len, 1).clamp(max=t_len - 1.0)
    k_grid = k_idx.view(1, 1, max_text_len).clamp(max=l_len - 1.0)

    alpha = scaling * (t_grid + 1.0)
    beta = scaling * (t_len - t_grid)

    # log C(L-1, k) + log B(k + alpha, L - 1 - k + beta) - log B(alpha, beta)
    log_comb = (
        torch.lgamma(l_len)
        - torch.lgamma(k_grid + 1.0)
        - torch.lgamma((l_len - k_grid).clamp(min=1.0))
    )
    log_num = _lbetaln(k_grid + alpha, (l_len - 1.0 - k_grid).clamp(min=0.0) + beta)
    log_den = _lbetaln(alpha, beta)
    log_prior = log_comb + log_num - log_den

    valid_t = t_idx.view(1, max_mel_len, 1) < mel_lens.view(-1, 1, 1)
    valid_k = k_idx.view(1, 1, max_text_len) < text_lens.view(-1, 1, 1)
    log_prior = log_prior.masked_fill(~(valid_t & valid_k), -1e9)
    return log_prior


@torch.no_grad()
def monotonic_alignment_search(
    log_attn: torch.Tensor,
    text_lens: torch.Tensor,
    mel_lens: torch.Tensor,
) -> torch.Tensor:
    """MAS returning binary hard alignment (B, T_max, L_max), on the same device as log_attn.

    Each character gets at least 1 frame and durations sum strictly to mel_len.
    Runs on CPU in numpy: the frame loop is sequential, and per-frame GPU kernel
    launches make it several times slower.
    """
    if torch.any(mel_lens < text_lens):
        raise ValueError(
            "MAS requires mel_len >= text_len for every item in batch "
            f"(min mel_len={int(mel_lens.min().item())}, "
            f"max text_len={int(text_lens.max().item())})"
        )

    scores = log_attn.detach().float().cpu().numpy()
    t_lens = text_lens.detach().cpu().numpy().astype(np.int64)
    m_lens = mel_lens.detach().cpu().numpy().astype(np.int64)
    bsz, max_t, max_l = scores.shape
    neg_inf = np.float32(-1e9)

    # dp holds the best cumulative score ending at (t, k) for the current frame t
    dp = np.full((bsz, max_l), neg_inf, dtype=np.float32)
    dp[:, 0] = scores[:, 0, 0]
    # came_from_prev[b, t, k]: True if transition was (t-1, k-1) -> (t, k)
    came_from_prev = np.zeros((bsz, max_t, max_l), dtype=bool)
    k_range = np.arange(max_l)[None, :]
    valid_k = k_range < t_lens[:, None]
    shifted = np.empty_like(dp)

    for t in range(1, max_t):
        shifted[:, 0] = neg_inf
        shifted[:, 1:] = dp[:, :-1]
        take_prev_char = shifted > dp
        cur = scores[:, t, :] + np.where(take_prev_char, shifted, dp)
        # Feasibility: k <= t and remaining frames >= remaining chars
        min_k = np.clip(t_lens - (m_lens - t), 0, None)[:, None]
        feasible = valid_k & (k_range <= t) & (k_range >= min_k)
        dp = np.where(feasible, cur, neg_inf).astype(np.float32)
        came_from_prev[:, t, :] = take_prev_char

    hard = np.zeros((bsz, max_t, max_l), dtype=np.float32)
    cur_k = np.clip(t_lens - 1, 0, max_l - 1)
    batch_idx = np.arange(bsz)
    for t in range(max_t - 1, -1, -1):
        active = t < m_lens
        hard[batch_idx[active], t, cur_k[active]] = 1.0
        if t > 0:
            step_back = active & came_from_prev[batch_idx, t, cur_k]
            cur_k = np.where(step_back, cur_k - 1, cur_k)

    return torch.from_numpy(hard).to(log_attn.device)


class AlignmentModel(nn.Module):
    """Neural text-mel aligner trained with CTC forward-sum + binarization loss."""

    def __init__(self, cfg: AlignerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AlignerConfig()
        dim = self.cfg.dim

        self.text_emb = nn.Embedding(self.cfg.vocab_size, dim, padding_idx=self.cfg.pad_id)
        self.text_convs = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(dim, dim, kernel_size=1),
        )

        self.mel_convs = nn.Sequential(
            nn.Conv1d(self.cfg.n_mels, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(dim, dim, kernel_size=1),
        )

    def encode_text(self, text_ids: torch.Tensor) -> torch.Tensor:
        # (B, L) -> (B, L, D)
        x = self.text_emb(text_ids).transpose(1, 2)
        return self.text_convs(x).transpose(1, 2)

    def encode_mel(self, mel: torch.Tensor) -> torch.Tensor:
        # (B, n_mels, T) -> (B, T, D)
        return self.mel_convs(mel).transpose(1, 2)

    def forward(
        self,
        text_ids: torch.Tensor,
        mel: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor,
        prior_weight: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Compute soft log-attention (B, T, L) and raw pairwise log-attention."""
        text_enc = self.encode_text(text_ids)  # (B, L, D)
        mel_enc = self.encode_mel(mel)  # (B, T, D)

        bsz, max_t, _ = mel_enc.shape
        max_l = text_enc.shape[1]

        with torch.amp.autocast(device_type=mel.device.type, enabled=False):
            t_f32 = text_enc.float()
            m_f32 = mel_enc.float()

            # Squared L2 distance: (B, T, L)
            m_sq = (m_f32 * m_f32).sum(dim=-1, keepdim=True)  # (B, T, 1)
            t_sq = (t_f32 * t_f32).sum(dim=-1).unsqueeze(1)  # (B, 1, L)
            sq_dist = (m_sq + t_sq - 2.0 * torch.bmm(m_f32, t_f32.transpose(1, 2))).clamp(min=0.0)

            logits = -self.cfg.temperature * sq_dist

            text_mask = torch.arange(max_l, device=mel.device).unsqueeze(0) >= text_lens.unsqueeze(
                1
            )
            logits = logits.masked_fill(text_mask.unsqueeze(1), -1e9)
            log_attn_raw = F.log_softmax(logits, dim=-1)

            if prior_weight > 0.0:
                log_prior = beta_binomial_log_prior(
                    mel_lens=mel_lens,
                    text_lens=text_lens,
                    max_mel_len=max_t,
                    max_text_len=max_l,
                    scaling=self.cfg.beta_binomial_scaling,
                )
                combined = log_attn_raw + prior_weight * log_prior
                combined = combined.masked_fill(text_mask.unsqueeze(1), -1e9)
                log_attn = F.log_softmax(combined, dim=-1)
            else:
                log_attn = log_attn_raw

        return {
            "log_attn": log_attn,
            "log_attn_raw": log_attn_raw,
        }

    def compute_loss(
        self,
        text_ids: torch.Tensor,
        mel: torch.Tensor,
        text_lens: torch.Tensor,
        mel_lens: torch.Tensor,
        *,
        prior_weight: float = 0.0,
        bin_weight: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Compute CTC forward-sum loss and optional MAS binarization loss."""
        out = self.forward(text_ids, mel, text_lens, mel_lens, prior_weight=prior_weight)
        log_attn = out["log_attn"]  # (B, T, L)

        with torch.amp.autocast(device_type=mel.device.type, enabled=False):
            bsz, max_t, max_l = log_attn.shape
            # Blank column at index 0, renormalized together with the characters (as in
            # RAD-TTS). Blank frames absorb transitions and noise; with a near-zero blank
            # probability every frame must go to a character and spaces turn into sinks.
            blank_col = torch.full(
                (bsz, max_t, 1), BLANK_LOGPROB, device=mel.device, dtype=torch.float32
            )
            ctc_log_probs = F.log_softmax(torch.cat([blank_col, log_attn.float()], dim=-1), dim=-1)
            ctc_log_probs = ctc_log_probs.transpose(0, 1)

            # Distinct target labels 1..L_b for each item in the batch
            targets = torch.arange(1, max_l + 1, device=mel.device, dtype=torch.long).unsqueeze(0)
            targets = targets.expand(bsz, max_l)

            ctc_per_item = F.ctc_loss(
                ctc_log_probs,
                targets,
                input_lengths=mel_lens.long(),
                target_lengths=text_lens.long(),
                blank=0,
                reduction="none",
                zero_infinity=True,
            )
            forward_sum_loss = (ctc_per_item / text_lens.float().clamp(min=1.0)).mean()

            if bin_weight > 0.0:
                hard_attn = monotonic_alignment_search(log_attn, text_lens, mel_lens)
                # KL(hard || soft) = -sum(hard * log_soft) averaged over valid frames
                mel_mask = (
                    torch.arange(max_t, device=mel.device).unsqueeze(0) < mel_lens.unsqueeze(1)
                ).float()
                per_frame_kl = -(hard_attn * log_attn.float()).sum(dim=-1) * mel_mask
                bin_loss = (per_frame_kl.sum(dim=-1) / mel_lens.float().clamp(min=1.0)).mean()
            else:
                hard_attn = None
                bin_loss = torch.zeros((), device=mel.device, dtype=torch.float32)

            total_loss = forward_sum_loss + bin_weight * bin_loss

        result: dict[str, torch.Tensor] = {
            "loss_total": total_loss,
            "loss_ctc": forward_sum_loss,
            "loss_bin": bin_loss,
            "log_attn": log_attn,
        }
        if hard_attn is not None:
            result["hard_attn"] = hard_attn
        return result

    @torch.inference_mode()
    def durations(
        self,
        text_ids: torch.Tensor,
        mel: torch.Tensor,
        text_lens: torch.Tensor | None = None,
        mel_lens: torch.Tensor | None = None,
        prior_weight: float = 1.0,
    ) -> torch.Tensor:
        """Compute hard character durations in 100 Hz mel frames via MAS.

        The beta-binomial prior is on by default, as in training.

        Supports unbatched (text_ids: (L,), mel: (n_mels, T)) or batched inputs.
        Sum of durations strictly equals the mel frame count.
        """
        unbatched = text_ids.ndim == 1
        if unbatched:
            text_ids = text_ids.unsqueeze(0)
            mel = mel.unsqueeze(0)
        if text_lens is None:
            text_lens = torch.full(
                (text_ids.shape[0],), text_ids.shape[1], device=text_ids.device, dtype=torch.long
            )
        if mel_lens is None:
            mel_lens = torch.full(
                (mel.shape[0],), mel.shape[-1], device=mel.device, dtype=torch.long
            )

        out = self.forward(text_ids, mel, text_lens, mel_lens, prior_weight=prior_weight)
        hard = monotonic_alignment_search(out["log_attn"], text_lens, mel_lens)
        durs = hard.sum(dim=1).long()
        return durs.squeeze(0) if unbatched else durs
