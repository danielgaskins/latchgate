"""Per-Timestep Standardizer, 16k STE JumpReLU SAE, Buffer-Replay Sizing, and Confounder-Weighted Training.

Implements:
1. ``TimestepStandardizer``: Removes rectified-flow / AdaLN noise-coordinate shift across denoising steps.
2. ``JumpReLUSAE``: Pure-PyTorch Straight-Through Estimator (STE) JumpReLU Sparse Autoencoder with
   unit-norm decoder projection, parallel-gradient removal, and token-first sparse encoding
   (enforcing E[JumpReLU(h)] != JumpReLU(E[h]) before spatial or temporal pooling).
3. ``compute_replay_buffer_budget`` & ``ActivationReplayBuffer``: Buffer-replay saturation sizing
   following Koriagin et al. (2026, arXiv:2611.07756) to decorrelate sequential tokens on a single GPU.
4. ``train_jumprelu_sae``: Fast single-GPU trainer with optional WSAE-inspired variance/confounder
   channel reweighting so dominant motion or verbosity covariance axes do not starve low-variance
   contact or sabotage features.
5. ``load_base_sae``: Zero-retraining loader for frozen base dictionaries (.safetensors, .lgate,
   Gemma Scope .npz, and SAELens / Llama Scope checkpoints).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from .exceptions import LatchGateError


class TimestepStandardizer(nn.Module):
    """Per-timestep channelwise standardizer removing AdaLN and flow-schedule drift."""

    def __init__(
        self,
        bins: tuple[float, ...] = (0.0,),
        hidden_dim: int = 2048,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if not bins:
            raise LatchGateError("TimestepStandardizer requires at least one bin.")
        self.eps = float(eps)
        self.register_buffer("bins", torch.tensor(bins, dtype=torch.float32))
        self.register_buffer("means", torch.zeros(len(bins), hidden_dim, dtype=torch.float32))
        self.register_buffer("stds", torch.ones(len(bins), hidden_dim, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @property
    def num_bins(self) -> int:
        return int(self.bins.numel())

    @property
    def hidden_dim(self) -> int:
        return int(self.means.shape[1])

    def nearest_bin_idx(self, timestep: float | torch.Tensor) -> torch.Tensor:
        if not isinstance(timestep, torch.Tensor):
            t_tensor = torch.tensor([float(timestep)], device=self.bins.device, dtype=torch.float32)
        else:
            t_tensor = timestep.to(device=self.bins.device, dtype=torch.float32)
        diffs = torch.abs(t_tensor.unsqueeze(-1) - self.bins.unsqueeze(0))
        return torch.argmin(diffs, dim=-1)

    @torch.no_grad()
    def fit(self, activations: torch.Tensor, bin_indices: torch.Tensor | None = None) -> None:
        acts_f32 = activations.reshape(-1, activations.shape[-1]).to(torch.float32)
        if acts_f32.shape[0] < 2:
            raise LatchGateError("TimestepStandardizer.fit requires at least 2 activation rows.")
        global_mu = acts_f32.mean(dim=0)
        global_sd = acts_f32.std(dim=0, unbiased=False).clamp_min(self.eps)
        if bin_indices is None or self.num_bins == 1:
            self.means[0] = global_mu
            self.stds[0] = global_sd
            self.fitted.fill_(True)
            return
        b_idx = bin_indices.reshape(-1).to(acts_f32.device)
        for b in range(self.num_bins):
            mask = b_idx == b
            if int(mask.sum().item()) >= 16:
                sub = acts_f32[mask]
                self.means[b] = sub.mean(dim=0)
                self.stds[b] = sub.std(dim=0, unbiased=False).clamp_min(self.eps)
            else:
                self.means[b] = global_mu
                self.stds[b] = global_sd
        self.fitted.fill_(True)

    def normalize(self, h: torch.Tensor, bin_idx: int | torch.Tensor = 0) -> torch.Tensor:
        orig_dtype = h.dtype
        h_f = h.to(torch.float32)
        if isinstance(bin_idx, int):
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
        else:
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
            while mu.ndim < h_f.ndim:
                mu = mu.unsqueeze(1)
                sd = sd.unsqueeze(1)
        return ((h_f - mu) / (sd + self.eps)).to(orig_dtype)

    def denormalize(self, h_norm: torch.Tensor, bin_idx: int | torch.Tensor = 0) -> torch.Tensor:
        orig_dtype = h_norm.dtype
        h_f = h_norm.to(torch.float32)
        if isinstance(bin_idx, int):
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
        else:
            mu = self.means[bin_idx]
            sd = self.stds[bin_idx]
            while mu.ndim < h_f.ndim:
                mu = mu.unsqueeze(1)
                sd = sd.unsqueeze(1)
        return (h_f * (sd + self.eps) + mu).to(orig_dtype)


class _JumpReLUFunction(torch.autograd.Function):
    """JumpReLU(z, theta) = z * H(z - theta) with rectangular STE bandwidth on log_theta."""

    @staticmethod
    def forward(ctx, z: torch.Tensor, log_theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        theta = torch.exp(log_theta)
        active = (z > theta).to(z.dtype)
        ctx.save_for_backward(z, theta, active)
        ctx.bandwidth = bandwidth
        return z * active

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z, theta, active = ctx.saved_tensors
        bw = ctx.bandwidth
        grad_z = grad_out * active
        in_window = (torch.abs(z - theta) <= (bw * 0.5)).to(z.dtype)
        grad_log_theta = -(theta / bw) * (grad_out * z * in_window).sum(dim=0)
        return grad_z, grad_log_theta, None


class _HeavisideSTEFunction(torch.autograd.Function):
    """Differentiable L0 surrogate H(z - theta) with rectangular STE window."""

    @staticmethod
    def forward(ctx, z: torch.Tensor, log_theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
        theta = torch.exp(log_theta)
        active = (z > theta).to(z.dtype)
        ctx.save_for_backward(z, theta)
        ctx.bandwidth = bandwidth
        return active

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z, theta = ctx.saved_tensors
        bw = ctx.bandwidth
        in_window = (torch.abs(z - theta) <= (bw * 0.5)).to(z.dtype)
        rect = in_window / bw
        grad_z = grad_out * rect
        grad_log_theta = -(theta * (grad_out * rect).sum(dim=0))
        return grad_z, grad_log_theta, None


class JumpReLUSAE(nn.Module):
    """JumpReLU Sparse Autoencoder with integrated TimestepStandardizer and token-first pooling."""

    def __init__(
        self,
        d_in: int = 2048,
        d_sae: int = 16384,
        bins: tuple[float, ...] = (0.0,),
        init_threshold: float = 0.50,
        ste_bandwidth: float = 0.15,
        apply_b_dec_to_input: bool = True,
    ) -> None:
        super().__init__()
        if d_in < 2 or d_sae < 2:
            raise LatchGateError("d_in and d_sae must both be >= 2.")
        self.d_in = int(d_in)
        self.d_sae = int(d_sae)
        self.ste_bandwidth = float(ste_bandwidth)
        self.apply_b_dec_to_input = bool(apply_b_dec_to_input)

        self.standardizer = TimestepStandardizer(bins=bins, hidden_dim=self.d_in)
        self.b_dec = nn.Parameter(torch.zeros(self.d_in, dtype=torch.float32))
        self.W_enc = nn.Parameter(torch.empty(self.d_in, self.d_sae, dtype=torch.float32))
        self.b_enc = nn.Parameter(torch.zeros(self.d_sae, dtype=torch.float32))
        self.W_dec = nn.Parameter(torch.empty(self.d_sae, self.d_in, dtype=torch.float32))
        self.log_theta = nn.Parameter(
            torch.full((self.d_sae,), math.log(max(1e-4, init_threshold)), dtype=torch.float32)
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
            enc_scale = min(0.85, 5.0 / math.sqrt(float(self.d_in)))
            self.W_enc.data.copy_(self.W_dec.data.T * enc_scale)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

    @torch.no_grad()
    def remove_parallel_decoder_grads_(self) -> None:
        if self.W_dec.grad is not None:
            proj = (self.W_dec.grad * self.W_dec.data).sum(dim=-1, keepdim=True) * self.W_dec.data
            self.W_dec.grad.sub_(proj)

    def encode_standardized(self, h_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = h_std.to(torch.float32)
        if self.apply_b_dec_to_input:
            x = x - self.b_dec
        z = F.relu(x @ self.W_enc.to(torch.float32) + self.b_enc.to(torch.float32))
        orig_shape = z.shape
        f_flat = _JumpReLUFunction.apply(
            z.reshape(-1, self.d_sae), self.log_theta.to(torch.float32), self.ste_bandwidth
        )
        return f_flat.reshape(orig_shape), z

    def decode_standardized(self, f_sparse: torch.Tensor) -> torch.Tensor:
        return f_sparse.to(torch.float32) @ self.W_dec.to(torch.float32) + self.b_dec.to(torch.float32)

    def forward_standardized(self, h_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = h_std.to(torch.float32)
        if self.apply_b_dec_to_input:
            x = x - self.b_dec
        z = F.relu(x @ self.W_enc + self.b_enc)
        f = _JumpReLUFunction.apply(z, self.log_theta, self.ste_bandwidth)
        active = _HeavisideSTEFunction.apply(z, self.log_theta, self.ste_bandwidth)
        h_hat = f @ self.W_dec + self.b_dec
        l0 = active.sum(dim=-1)
        return h_hat, f, l0

    @torch.no_grad()
    def encode(self, h_raw: torch.Tensor, timestep: float | torch.Tensor = 0.0) -> torch.Tensor:
        if bool(self.standardizer.fitted.item()):
            b_idx = int(self.standardizer.nearest_bin_idx(timestep).item())
            h_std = self.standardizer.normalize(h_raw, b_idx)
        else:
            h_std = h_raw.to(torch.float32)
        f_sparse, _ = self.encode_standardized(h_std)
        return f_sparse

    @torch.no_grad()
    def encode_tokens_then_pool(
        self,
        tokens: torch.Tensor,
        *,
        timestep: float = 0.0,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode individual tokens BEFORE spatial/temporal pooling (`E[JumpReLU(h)] != JumpReLU(E[h])`).

        Accepts ``(N_tokens, D)`` or ``(B, N_tokens, D)`` and returns ``(D_sae,)`` or ``(B, D_sae)``.
        """
        if tokens.ndim == 1:
            return self.encode(tokens.unsqueeze(0), timestep=timestep).squeeze(0)
        f_tok = self.encode(tokens, timestep=timestep)
        if weights is None:
            return f_tok.mean(dim=-2)
        w = weights.to(device=f_tok.device, dtype=torch.float32)
        if w.ndim < f_tok.ndim:
            w = w.unsqueeze(-1)
        return (f_tok * w).sum(dim=-2) / w.sum(dim=-2).clamp_min(1e-5)

    def save_safetensors(self, path: str | Path, *, fp16_weights: bool = True) -> Path:
        out = Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "standardizer.bins": self.standardizer.bins.detach().cpu().to(torch.float32),
            "standardizer.means": self.standardizer.means.detach().cpu().to(torch.float32),
            "standardizer.stds": self.standardizer.stds.detach().cpu().to(torch.float32),
            "standardizer.fitted": self.standardizer.fitted.detach().cpu(),
            "b_dec": self.b_dec.detach().cpu().to(torch.float32),
            "b_enc": self.b_enc.detach().cpu().to(torch.float32),
            "log_theta": self.log_theta.detach().cpu().to(torch.float32),
            "W_enc": self.W_enc.detach().cpu().to(torch.float16 if fp16_weights else torch.float32),
            "W_dec": self.W_dec.detach().cpu().to(torch.float16 if fp16_weights else torch.float32),
        }
        metadata = {
            "format": "latchgate.sae.v1",
            "d_in": str(self.d_in),
            "d_sae": str(self.d_sae),
            "ste_bandwidth": str(self.ste_bandwidth),
            "apply_b_dec_to_input": json.dumps(self.apply_b_dec_to_input),
        }
        save_file(tensors, str(out), metadata=metadata)
        return out


@dataclass(frozen=True)
class ReplayBufferBudget:
    """Optimal activation replay-buffer sizing following Koriagin et al. (arXiv:2611.07756)."""

    buffer_tokens: int
    replay_factor: int
    batch_size: int
    decorrelation_ratio: float
    estimated_fp16_megabytes: float


def compute_replay_buffer_budget(
    *,
    d_in: int,
    d_sae: int = 16384,
    tokens_per_rollout: int = 1024,
    batch_size: int = 2048,
    max_buffer_mb: float = 1024.0,
) -> ReplayBufferBudget:
    """Compute buffer capacity and replay factor where sequential-token correlation saturates.

    Koriagin et al. (2026) show that JumpReLU/TopK SAE reconstruction quality saturates once the
    in-RAM shuffle buffer spans ``>= max(32 * tokens_per_rollout, 4 * d_sae)`` tokens with a
    bounded replay factor ``R in [2, 8]``, allowing fast single-GPU training without 2B-token streams.
    """
    if d_in < 1 or d_sae < 1 or tokens_per_rollout < 1 or batch_size < 1:
        raise LatchGateError("All replay buffer sizing inputs must be positive integers.")
    bytes_per_tok = d_in * 2  # fp16 storage in replay buffer
    max_tokens_by_mem = max(batch_size * 2, int((max_buffer_mb * 1024 * 1024) // max(1, bytes_per_tok)))
    ideal_tokens = max(32 * tokens_per_rollout, 4 * d_sae, 8 * batch_size)
    buf_tokens = min(ideal_tokens, max_tokens_by_mem)
    # Align to a clean multiple of batch_size
    buf_tokens = max(batch_size, (buf_tokens // batch_size) * batch_size)
    decorr_ratio = round(buf_tokens / float(max(1, tokens_per_rollout)), 2)
    # Replay factor scales inversely with available unique rollout diversity, clamped to [2, 8]
    replay_factor = min(8, max(2, int(round(8.0 / max(1.0, decorr_ratio / 16.0)))))
    est_mb = round((buf_tokens * bytes_per_tok) / (1024.0 * 1024.0), 2)
    return ReplayBufferBudget(
        buffer_tokens=int(buf_tokens),
        replay_factor=int(replay_factor),
        batch_size=int(batch_size),
        decorrelation_ratio=decorr_ratio,
        estimated_fp16_megabytes=est_mb,
    )


class ActivationReplayBuffer:
    """Ring/reservoir activation shuffle buffer for decorrelated single-GPU SAE training."""

    def __init__(self, capacity_tokens: int, d_in: int, seed: int = 42) -> None:
        self.capacity = int(capacity_tokens)
        self.d_in = int(d_in)
        self.data = torch.empty((self.capacity, self.d_in), dtype=torch.float16, device="cpu")
        self.bins = torch.zeros((self.capacity,), dtype=torch.long, device="cpu")
        self.size = 0
        self._cursor = 0
        self._gen = torch.Generator().manual_seed(seed)

    def push(self, acts: torch.Tensor, bin_indices: torch.Tensor | None = None) -> None:
        flat = acts.detach().reshape(-1, self.d_in).to(dtype=torch.float16, device="cpu")
        n = flat.shape[0]
        b_flat = (
            torch.zeros((n,), dtype=torch.long)
            if bin_indices is None
            else bin_indices.detach().reshape(-1).to(dtype=torch.long, device="cpu")
        )
        start = 0
        while start < n:
            take = min(n - start, self.capacity - self._cursor)
            self.data[self._cursor : self._cursor + take] = flat[start : start + take]
            self.bins[self._cursor : self._cursor + take] = b_flat[start : start + take]
            self._cursor = (self._cursor + take) % self.capacity
            self.size = min(self.capacity, self.size + take)
            start += take

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise LatchGateError("Cannot sample from an empty ActivationReplayBuffer.")
        idx = torch.randint(0, self.size, (batch_size,), generator=self._gen)
        return self.data[idx].to(torch.float32), self.bins[idx]


def compute_wsae_channel_weights(
    standardized_acts: torch.Tensor,
    standardized_confounders: torch.Tensor | None = None,
    *,
    gamma: float = 0.50,
    min_weight: float = 0.25,
    max_weight: float = 4.00,
) -> torch.Tensor:
    """Compute per-channel reconstruction weights down-weighting high-variance confounder axes.

    Inspired by Weighted Sparse Autoencoders (*On the Limits of Sparse Autoencoders*, ICLR),
    preventing high-energy camera motion, robot arm velocity, or formatting boilerplate from
    dominating MSE at the expense of subtle contact or pre-action commitment features.
    """
    var_all = standardized_acts.to(torch.float32).var(dim=0, unbiased=False).clamp_min(1e-5)
    if standardized_confounders is not None and standardized_confounders.numel() >= standardized_acts.shape[-1] * 4:
        var_conf = standardized_confounders.to(torch.float32).var(dim=0, unbiased=False).clamp_min(1e-5)
        raw_w = torch.pow(var_all / var_conf, gamma)
    else:
        # Inverse variance tempering on standardized coordinates equalizes residual tail channels
        raw_w = torch.pow(1.0 / var_all, 0.25 * gamma)
    clamped = raw_w.clamp(min=min_weight, max=max_weight)
    return clamped / clamped.mean().clamp_min(1e-6)


def train_jumprelu_sae(
    *,
    token_acts: torch.Tensor,
    token_bins: torch.Tensor | None = None,
    bins: tuple[float, ...] = (0.0,),
    confounder_acts: torch.Tensor | None = None,
    confounder_bins: torch.Tensor | None = None,
    d_sae: int = 16384,
    init_threshold: float = 0.55,
    ste_bandwidth: float = 0.16,
    l0_coeff: float = 1.1e-3,
    wsae_gamma: float = 0.50,
    lr: float = 8.0e-4,
    epochs: int | None = None,
    batch_size: int = 2048,
    tokens_per_rollout: int = 512,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> tuple[JumpReLUSAE, dict[str, float]]:
    """Train a standardized JumpReLU SAE with Koriagin replay sizing and WSAE confounder reweighting."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    flat_acts = token_acts.reshape(-1, token_acts.shape[-1])
    n_tok, d_in = int(flat_acts.shape[0]), int(flat_acts.shape[1])
    if n_tok < 8:
        raise LatchGateError("train_jumprelu_sae requires at least 8 activation vectors.")

    budget = compute_replay_buffer_budget(
        d_in=d_in,
        d_sae=d_sae,
        tokens_per_rollout=tokens_per_rollout,
        batch_size=min(batch_size, n_tok),
    )
    eff_epochs = int(epochs) if epochs is not None else max(6, budget.replay_factor * 2)
    eff_bs = min(batch_size, n_tok)

    sae = JumpReLUSAE(
        d_in=d_in,
        d_sae=d_sae,
        bins=bins,
        init_threshold=init_threshold,
        ste_bandwidth=ste_bandwidth,
    ).to(dev)

    b_idx_all = (
        torch.zeros((n_tok,), dtype=torch.long)
        if token_bins is None
        else token_bins.reshape(-1).to(torch.long)
    )
    sae.standardizer.fit(flat_acts.to(dev), b_idx_all.to(dev))

    h_std_all = torch.empty((n_tok, d_in), dtype=torch.float16, device="cpu")
    with torch.no_grad():
        for start in range(0, n_tok, 16384):
            end = min(start + 16384, n_tok)
            chunk = flat_acts[start:end].to(dev, dtype=torch.float32)
            bi = b_idx_all[start:end].to(dev)
            h_std_all[start:end] = sae.standardizer.normalize(chunk, bi).to(torch.float16).cpu()
        sae.b_dec.data.copy_(h_std_all[: min(32768, n_tok)].to(dev, dtype=torch.float32).mean(dim=0))

        sample_std = h_std_all[: min(16384, n_tok)].to(dev, dtype=torch.float32)
        if confounder_acts is not None and confounder_acts.numel() > 0:
            c_flat = confounder_acts.reshape(-1, d_in)[:16384].to(dev, dtype=torch.float32)
            cb = (
                torch.zeros((c_flat.shape[0],), dtype=torch.long, device=dev)
                if confounder_bins is None
                else confounder_bins.reshape(-1)[: c_flat.shape[0]].to(dev, dtype=torch.long)
            )
            c_std = sae.standardizer.normalize(c_flat, cb)
        else:
            c_std = None
        channel_weights = compute_wsae_channel_weights(
            sample_std, c_std, gamma=wsae_gamma
        ).to(dev)

    opt = torch.optim.AdamW(sae.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    n_batches = max(1, (n_tok + eff_bs - 1) // eff_bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, eff_epochs * n_batches), eta_min=lr * 0.125
    )
    ever_fired = torch.zeros(d_sae, dtype=torch.bool, device=dev)
    gen = torch.Generator().manual_seed(seed)
    revive_epochs = {max(1, eff_epochs // 3), max(2, (2 * eff_epochs) // 3)}

    for ep in range(eff_epochs):
        perm = torch.randperm(n_tok, generator=gen)
        epoch_fired = torch.zeros(d_sae, dtype=torch.bool, device=dev)
        l0_scale = min(1.0, (ep + 1) / 3.0)
        for start in range(0, n_tok, eff_bs):
            idx = perm[start : start + eff_bs]
            batch = h_std_all[idx].to(dev, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            h_hat, f_sp, l0 = sae.forward_standardized(batch)
            sq_err = (h_hat - batch) ** 2
            weighted_mse = (sq_err * channel_weights.unsqueeze(0)).mean()
            loss = weighted_mse + (l0_coeff * l0_scale) * l0.mean()
            loss.backward()
            sae.remove_parallel_decoder_grads_()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sched.step()
            sae.normalize_decoder_()
            with torch.no_grad():
                sae.log_theta.data.clamp_(math.log(0.03), math.log(3.0))
                fired_now = (f_sp > 0).any(dim=0)
                epoch_fired |= fired_now
                ever_fired |= fired_now

        if ep in revive_epochs and ep < eff_epochs - 1:
            with torch.no_grad():
                dead_mask = ~epoch_fired
                n_dead = int(dead_mask.sum().item())
                if n_dead > 0:
                    sub = h_std_all[perm[: min(8192, n_tok)]].to(dev, dtype=torch.float32)
                    h_hat_s, _, _ = sae.forward_standardized(sub)
                    res = (sub - h_hat_s) * torch.sqrt(channel_weights).unsqueeze(0)
                    top_idx = torch.topk(res.norm(dim=-1), k=min(n_dead, sub.shape[0])).indices
                    if top_idx.numel() < n_dead:
                        reps = (n_dead + top_idx.numel() - 1) // top_idx.numel()
                        top_idx = top_idx.repeat(reps)[:n_dead]
                    dirs = F.normalize(res[top_idx], dim=-1)
                    dead_ids = torch.nonzero(dead_mask, as_tuple=False).squeeze(-1)
                    rev_scale = min(0.75, 5.0 / math.sqrt(float(d_in)))
                    sae.W_dec.data[dead_ids] = dirs
                    sae.W_enc.data[:, dead_ids] = dirs.T * rev_scale
                    sae.b_enc.data[dead_ids] = 0.0
                    sae.log_theta.data[dead_ids] = math.log(max(0.05, init_threshold * 0.85))

    with torch.no_grad():
        ev = h_std_all[: min(16384, n_tok)].to(dev, dtype=torch.float32)
        f_ev, _ = sae.encode_standardized(ev)
        h_hat_ev = sae.decode_standardized(f_ev)
        tot_var = ((ev - ev.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-8)
        res_var = ((ev - h_hat_ev) ** 2).sum()
        r2 = float(1.0 - (res_var / tot_var).item())
        mean_l0 = float((f_ev > 0).to(torch.float32).sum(dim=-1).mean().item())
        live_frac = float(ever_fired.to(torch.float32).mean().item())

    stats = {
        "explained_variance_r2": round(r2, 4),
        "mean_l0": round(mean_l0, 2),
        "live_dictionary_fraction": round(live_frac, 5),
        "dead_dictionary_fraction": round(1.0 - live_frac, 5),
        "num_tokens_trained": int(n_tok),
        "replay_buffer_tokens": int(budget.buffer_tokens),
        "replay_factor": int(budget.replay_factor),
    }
    return sae, stats


def load_base_sae(
    path_or_repo: str | Path,
    *,
    filename: str | None = None,
    device: str | torch.device = "cpu",
) -> JumpReLUSAE:
    """Load a frozen JumpReLU SAE from a local .safetensors/.lgate/.npz/.pt file or Hugging Face repo."""
    candidate = Path(path_or_repo).expanduser()
    if candidate.exists():
        local_path = candidate.resolve()
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise LatchGateError(
                f"Path '{path_or_repo}' does not exist locally and huggingface-hub is not installed."
            ) from exc
        target_file = filename or "params.npz"
        local_path = Path(hf_hub_download(repo_id=str(path_or_repo), filename=target_file))

    dev = torch.device(device)
    suffix = local_path.suffix.lower()

    if suffix in {".safetensors", ".lgate"}:
        tensors = load_file(str(local_path), device="cpu")
        w_enc = tensors["W_enc"].to(torch.float32)
        w_dec = tensors["W_dec"].to(torch.float32)
        if w_enc.shape[0] > w_enc.shape[1] and w_dec.shape[0] < w_dec.shape[1]:
            # Transpose if stored as (d_sae, d_in)
            w_enc = w_enc.T.contiguous()
        d_in, d_sae = int(w_enc.shape[0]), int(w_enc.shape[1])
        bins_t = tensors.get("standardizer.bins", torch.tensor([0.0], dtype=torch.float32))
        bins = tuple(float(x) for x in bins_t.tolist())
        sae = JumpReLUSAE(d_in=d_in, d_sae=d_sae, bins=bins)
        sae.W_enc.data.copy_(w_enc)
        sae.W_dec.data.copy_(w_dec)
        if "b_enc" in tensors:
            sae.b_enc.data.copy_(tensors["b_enc"].to(torch.float32))
        if "b_dec" in tensors:
            sae.b_dec.data.copy_(tensors["b_dec"].to(torch.float32))
        if "log_theta" in tensors:
            sae.log_theta.data.copy_(tensors["log_theta"].to(torch.float32))
        elif "threshold" in tensors:
            sae.log_theta.data.copy_(torch.log(tensors["threshold"].to(torch.float32).clamp_min(1e-6)))
        if "standardizer.means" in tensors and "standardizer.stds" in tensors:
            sae.standardizer.means.copy_(tensors["standardizer.means"].to(torch.float32))
            sae.standardizer.stds.copy_(tensors["standardizer.stds"].to(torch.float32))
            sae.standardizer.fitted.fill_(
                bool(tensors["standardizer.fitted"].item())
                if "standardizer.fitted" in tensors
                else True
            )
        return sae.to(dev).eval()

    if suffix == ".npz":
        # Gemma Scope JumpReLU params.npz convention (raw activations without b_dec input subtraction)
        raw = np.load(local_path)
        w_enc = torch.from_numpy(raw["W_enc"].astype(np.float32))
        w_dec = torch.from_numpy(raw["W_dec"].astype(np.float32))
        b_enc = torch.from_numpy(raw["b_enc"].astype(np.float32))
        b_dec = torch.from_numpy(raw["b_dec"].astype(np.float32))
        thresh = torch.from_numpy(raw["threshold"].astype(np.float32)).clamp_min(1e-6)
        sae = JumpReLUSAE(
            d_in=int(w_enc.shape[0]),
            d_sae=int(w_enc.shape[1]),
            bins=(0.0,),
            apply_b_dec_to_input=False,
        )
        sae.W_enc.data.copy_(w_enc)
        sae.W_dec.data.copy_(w_dec)
        sae.b_enc.data.copy_(b_enc)
        sae.b_dec.data.copy_(b_dec)
        sae.log_theta.data.copy_(torch.log(thresh))
        sae.standardizer.fitted.fill_(False)
        return sae.to(dev).eval()

    if suffix in {".pt", ".pth"}:
        blob = torch.load(local_path, map_location="cpu", weights_only=True)
        sd = blob.get("sae_state_dict") or blob.get("state_dict") or blob
        w_enc = sd["W_enc"].to(torch.float32)
        w_dec = sd["W_dec"].to(torch.float32)
        bins_t = sd.get("standardizer.t_bins")
        if bins_t is None:
            bins_t = sd.get("standardizer.sigma_bins")
        if bins_t is None:
            bins_t = sd.get("standardizer.bins", torch.tensor([0.0], dtype=torch.float32))
        bins = tuple(float(x) for x in bins_t.tolist())
        sae = JumpReLUSAE(d_in=int(w_enc.shape[0]), d_sae=int(w_enc.shape[1]), bins=bins)
        sae.W_enc.data.copy_(w_enc)
        sae.W_dec.data.copy_(w_dec)
        sae.b_enc.data.copy_(sd["b_enc"].to(torch.float32))
        sae.b_dec.data.copy_(sd["b_dec"].to(torch.float32))
        sae.log_theta.data.copy_(sd["log_theta"].to(torch.float32))
        if "standardizer.means" in sd and "standardizer.stds" in sd:
            sae.standardizer.means.copy_(sd["standardizer.means"].to(torch.float32))
            sae.standardizer.stds.copy_(sd["standardizer.stds"].to(torch.float32))
            sae.standardizer.fitted.fill_(True)
        return sae.to(dev).eval()

    raise LatchGateError(f"Unsupported base SAE checkpoint extension: {suffix}")
