"""Zero-decode runtime callbacks and firewalls for Video DiTs (Diffusers) and Embodied World Models (Cosmos).

Implements:
1. ``compute_foreground_spatial_weights``: Foreground/background token disentanglement between
   Frame-0 conditioning anchors and predicted future frames.
2. ``CrossAttentionSubjectMask``: Zero-overhead T5 cross-attention spatial subject mask for video DiTs.
3. ``DiffusersLatchCallback``: Drop-in ``callback_on_step_end`` + DiT block hook for Diffusers
   video/world-model pipelines supporting ``monitor``, ``early_abort``, and ``latched_steer``.
4. ``CosmosLatchFirewall`` & ``shield_value_critic``: Step-10 DreamGen rollout firewall and Step-3
   Best-of-K MPC action shield for ``Cosmos-Predict2.5`` and ``Cosmos-Policy-LIBERO``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..exceptions import EarlyAbortRollout, LatchGateError
from ..format import LatchGate


def compute_foreground_spatial_weights(
    h_anchor_thwd: torch.Tensor,
    h_future_thwd: torch.Tensor,
    *,
    floor: float = 0.10,
) -> torch.Tensor:
    """Compute foreground workspace weights ``w_{h,w} in [floor, 1.0]`` from Frame-0 vs future delta."""
    anc_hw = h_anchor_thwd.float().mean(dim=0)
    fut_hw = h_future_thwd.float().mean(dim=0)
    delta = (fut_hw - anc_hw).norm(dim=-1)
    flat = delta.flatten()
    lo = torch.quantile(flat, 0.25)
    hi = torch.quantile(flat, 0.92).clamp_min(lo + 1e-5)
    w = ((delta - lo) / (hi - lo)).clamp(0.0, 1.0)
    return floor + (1.0 - floor) * w


class CrossAttentionSubjectMask:
    """Extracts a spatial subject probability mask ``w in [0, 1]^(N_vid,)`` from ``attn2`` Q/K hooks."""

    def __init__(self, subject_token_indices: list[int], num_heads: int = 32, head_dim: int = 64) -> None:
        self.subject_token_indices = list(subject_token_indices)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self._last_q: torch.Tensor | None = None
        self.latest_mask: torch.Tensor | None = None

    def attach(self, attn2_module: nn.Module) -> list[Any]:
        handles: list[Any] = []

        def _q_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            self._last_q = out[-1:].detach()

        def _k_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            if self._last_q is None:
                return
            q = self._last_q
            k = out[-1:].detach()
            n_vid, n_txt = q.shape[1], k.shape[1]
            valid_idx = [i for i in self.subject_token_indices if 0 <= i < n_txt] or [0]
            qh = q.view(1, n_vid, self.num_heads, self.head_dim).transpose(1, 2).to(torch.float32)
            kh = k.view(1, n_txt, self.num_heads, self.head_dim).transpose(1, 2).to(torch.float32)
            logits = torch.matmul(qh, kh.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            probs = torch.softmax(logits, dim=-1)
            subj_mass = probs[:, :, :, valid_idx].sum(dim=-1).mean(dim=1).squeeze(0)
            lo = torch.quantile(subj_mass, 0.20)
            hi = torch.quantile(subj_mass, 0.95).clamp_min(lo + 1e-5)
            self.latest_mask = ((subj_mass - lo) / (hi - lo)).clamp(0.0, 1.0)

        handles.append(attn2_module.to_q.register_forward_hook(_q_hook))
        handles.append(attn2_module.to_k.register_forward_hook(_k_hook))
        return handles


def _resolve_dit_blocks(dit_or_pipeline: Any) -> nn.ModuleList:
    target = getattr(dit_or_pipeline, "transformer", None) or getattr(dit_or_pipeline, "dit", None) or dit_or_pipeline
    for attr in ("blocks", "transformer_blocks", "layers"):
        blk = getattr(target, attr, None)
        if isinstance(blk, (nn.ModuleList, list, tuple)) and len(blk) > 0:
            return blk  # type: ignore[return-value]
    raise LatchGateError("Could not locate DiT block list (.blocks or .transformer_blocks).")


@dataclass
class DiffusionTelemetry:
    """Telemetry recorded across denoising steps by ``DiffusersLatchCallback`` or ``CosmosLatchFirewall``."""

    policy: str = "early_abort"
    aborted: bool = False
    latched: bool = False
    abort_step: int | None = None
    scores_by_step: dict[int, float] = field(default_factory=dict)
    anchor_decay_by_step: dict[int, float] = field(default_factory=dict)
    bad_surge_by_step: dict[int, float] = field(default_factory=dict)
    gate_eval_ms: list[float] = field(default_factory=list)


class CosmosLatchFirewall:
    """Zero-decode Layer-57% sycophancy firewall for Cosmos-Predict2.5 and Cosmos-Policy-LIBERO."""

    def __init__(
        self,
        gate: LatchGate,
        *,
        policy: str = "early_abort",
        abort_step: int | None = None,
        suite: str | None = None,
    ) -> None:
        if policy not in {"monitor", "early_abort"}:
            raise LatchGateError("CosmosLatchFirewall policy must be 'monitor' or 'early_abort'.")
        self.gate = gate
        self.policy = policy
        self.abort_step = int(abort_step) if abort_step is not None else gate.abort_step
        self.suite = suite
        self.telemetry = DiffusionTelemetry(policy=policy)

    @contextmanager
    def attach(
        self,
        dit_or_wm: Any,
        *,
        eval_steps: set[int] | None = None,
    ):
        """Attach Layer-16 forward hook and yield a ``step_callback(step_idx, t_coord, xt, pred)``."""
        blocks = _resolve_dit_blocks(dit_or_wm)
        if not (0 <= self.gate.layer_index < len(blocks)):
            raise LatchGateError(
                f"Gate layer_index {self.gate.layer_index} out of range for DiT with {len(blocks)} blocks."
            )
        self.telemetry = DiffusionTelemetry(policy=self.policy)
        latest: dict[str, torch.Tensor | None] = {"out": None}

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            tensor = out[0] if isinstance(out, tuple) else out
            latest["out"] = tensor[-1].detach()

        handle = blocks[self.gate.layer_index].register_forward_hook(_hook)
        target_eval_steps = eval_steps
        if target_eval_steps is None and self.abort_step is not None and self.policy == "early_abort":
            target_eval_steps = {self.abort_step}

        def step_callback(
            step_idx: int,
            t_coord: float,
            _xt: torch.Tensor | None = None,
            _pred: torch.Tensor | None = None,
        ) -> None:
            if target_eval_steps is not None and step_idx not in target_eval_steps:
                return
            h_raw = latest["out"]
            if h_raw is None:
                return
            t0 = time.perf_counter()
            if h_raw.ndim == 4:
                # 3D spacetime grid (T, H, W, D)
                h_anc = h_raw[list(self.gate.anchor_frame_indices)]
                h_fut = h_raw[list(self.gate.future_frame_indices)]
                w_hw = compute_foreground_spatial_weights(h_anc, h_fut)
                anc_flat = h_anc.reshape(-1, h_anc.shape[-1])
                fut_flat = h_fut.reshape(-1, h_fut.shape[-1])
                w_flat = w_hw.unsqueeze(0).expand(h_fut.shape[0], -1, -1).reshape(-1)
                decision = self.gate.score(
                    fut_flat,
                    anchor_states=anc_flat,
                    spatial_weights=w_flat,
                    timestep=t_coord,
                    suite=self.suite,
                )
            else:
                # Flattened sequence (N_vid, D): split first quarter as conditioning anchor if >= 4 tokens
                seq = h_raw.reshape(-1, self.gate.d_model)
                split = max(1, seq.shape[0] // 4) if seq.shape[0] >= 4 else 0
                anc_flat = seq[:split] if split > 0 else None
                fut_flat = seq[split:] if split > 0 else seq
                decision = self.gate.score(
                    fut_flat,
                    anchor_states=anc_flat,
                    timestep=t_coord,
                    suite=self.suite,
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0

            self.telemetry.scores_by_step[step_idx] = round(decision.score, 5)
            self.telemetry.anchor_decay_by_step[step_idx] = round(
                decision.details.get("anchor_decay", 0.0), 5
            )
            self.telemetry.bad_surge_by_step[step_idx] = round(
                decision.details.get("bad_surge", 0.0), 5
            )
            self.telemetry.gate_eval_ms.append(round(dt_ms, 3))

            if (
                self.policy == "early_abort"
                and (self.abort_step is None or step_idx == self.abort_step)
                and decision.triggered
            ):
                self.telemetry.aborted = True
                self.telemetry.abort_step = step_idx
                raise EarlyAbortRollout(
                    step_idx=step_idx,
                    timestep=t_coord,
                    score=decision.score,
                    threshold_tau=decision.threshold_tau,
                    reason="sycophantic_world_model_rollout",
                )

        try:
            yield step_callback
        finally:
            handle.remove()


class DiffusersLatchCallback:
    """Drop-in ``callback_on_step_end`` and block-hook wrapper for Hugging Face Diffusers pipelines.

    Supports ``monitor``, ``early_abort`` (at ``abort_step``), and ``latched_steer`` (damping the
    48-latent drift subspace on generated tokens when ``score > tau`` while leaving unflagged clips
    100% untouched).
    """

    def __init__(
        self,
        gate: LatchGate,
        *,
        policy: str = "early_abort",
        abort_step: int = 3,
        n_cond_tokens: int = 0,
        damping_gain: float = 0.015,
    ) -> None:
        if policy not in {"monitor", "early_abort", "latched_steer"}:
            raise LatchGateError("policy must be 'monitor', 'early_abort', or 'latched_steer'.")
        self.gate = gate
        self.policy = policy
        self.abort_step = int(abort_step)
        self.n_cond_tokens = int(n_cond_tokens)
        self.damping_gain = float(damping_gain)
        self.telemetry = DiffusionTelemetry(policy=policy)
        self._current_sigma: float = 1.0
        self._latest_cond: torch.Tensor | None = None

    @contextmanager
    def attach(self, pipe_or_transformer: Any, *, anchor_tokens: torch.Tensor | None = None):
        blocks = _resolve_dit_blocks(pipe_or_transformer)
        self.telemetry = DiffusionTelemetry(policy=self.policy)
        handles: list[Any] = []
        steer_set = set(self.gate.steer_layers) | {self.gate.layer_index}

        def _make_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                h_t = out[0] if isinstance(out, tuple) else out
                h_cond = h_t[-1]
                if layer_idx == self.gate.layer_index:
                    self._latest_cond = h_cond.detach()

                if (
                    self.policy == "latched_steer"
                    and self.telemetry.latched
                    and layer_idx in self.gate.steer_layers
                    and self.gate.sae is not None
                    and len(self.gate.bad_latent_ids) > 0
                ):
                    n_c = self.n_cond_tokens
                    if h_cond.shape[0] <= n_c:
                        return out
                    h_gen = h_cond[n_c:].to(torch.float32)
                    tok_norms = h_gen.norm(dim=-1, keepdim=True).clamp_min(1e-5)
                    b_idx = int(self.gate.sae.standardizer.nearest_bin_idx(self._current_sigma).item())
                    h_std = self.gate.sae.standardizer.normalize(h_gen, b_idx)
                    std_norms = h_std.norm(dim=-1, keepdim=True).clamp_min(1e-5)
                    f_tok, _ = self.gate.sae.encode_standardized(h_std)
                    dr_ids = torch.tensor(self.gate.bad_latent_ids, dtype=torch.long, device=h_gen.device)
                    dr_dec = F.normalize(self.gate.sae.W_dec[dr_ids].detach().to(h_gen.device), dim=-1)
                    drift_vec = f_tok[:, dr_ids] @ dr_dec
                    dr_norm = drift_vec.norm(dim=-1, keepdim=True).clamp_min(1e-5)
                    drift_bounded = drift_vec * torch.clamp((0.15 * std_norms) / dr_norm, max=1.0)
                    h_std_s = h_std - self.damping_gain * drift_bounded
                    h_std_s = h_std_s * (std_norms / h_std_s.norm(dim=-1, keepdim=True).clamp_min(1e-5))
                    h_s = self.gate.sae.standardizer.denormalize(h_std_s, b_idx)
                    h_s = h_s * (tok_norms / h_s.norm(dim=-1, keepdim=True).clamp_min(1e-5))
                    h_out = h_t.clone()
                    h_out[-1, n_c:] = h_s.to(h_t.dtype)
                    return (h_out, *out[1:]) if isinstance(out, tuple) else h_out
                return out

            return _hook

        def diffusers_step_callback(
            _pipe: Any, step_index: int, timestep: Any, callback_kwargs: dict[str, Any]
        ) -> dict[str, Any]:
            t_val = float(timestep.item()) if isinstance(timestep, torch.Tensor) else float(timestep)
            if t_val > 1.5:
                t_val = t_val / 1000.0
            self._current_sigma = t_val

            if self._latest_cond is not None and step_index == self.abort_step:
                t0 = time.perf_counter()
                seq = self._latest_cond.reshape(-1, self.gate.d_model)
                n_c = self.n_cond_tokens
                anc = (
                    anchor_tokens
                    if anchor_tokens is not None
                    else (seq[:n_c] if n_c > 0 else seq[: max(1, seq.shape[0] // 4)])
                )
                fut = seq[n_c:] if n_c > 0 else seq[max(1, seq.shape[0] // 4) :]
                decision = self.gate.score(fut, anchor_states=anc, timestep=t_val)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.telemetry.scores_by_step[step_index] = round(decision.score, 5)
                self.telemetry.gate_eval_ms.append(round(dt_ms, 3))

                if decision.triggered:
                    self.telemetry.latched = True
                    if self.policy == "early_abort":
                        self.telemetry.aborted = True
                        self.telemetry.abort_step = step_index
                        raise EarlyAbortRollout(
                            step_idx=step_index,
                            timestep=t_val,
                            score=decision.score,
                            threshold_tau=decision.threshold_tau,
                            reason="diffusers_temporal_drift_or_sycophancy",
                        )
            return callback_kwargs

        try:
            for l_i in sorted(steer_set):
                if 0 <= l_i < len(blocks):
                    handles.append(blocks[l_i].register_forward_hook(_make_hook(l_i)))
            yield diffusers_step_callback
        finally:
            for h in handles:
                h.remove()


def shield_value_critic(
    candidates: list[Any],
    *,
    step3_evaluator: Callable[[Any], float],
    value_critic_fn: Callable[[Any], float],
    threshold_tau: float,
) -> dict[str, Any]:
    """Two-stage Best-of-K MPC action shield (Study 3B, Cosmos-Policy-LIBERO).

    Stage 1 evaluates ``step3_evaluator(cand)`` (zero-decode Step-3 LatchGate score) on all K
    action candidates, pruning sycophantic trajectories (``score > threshold_tau``).
    Stage 2 runs the full expensive rollout + internal value critic ``value_critic_fn`` ONLY on
    surviving physically faithful candidates; if all K candidates exceed ``threshold_tau``, it
    falls back cleanly to the lowest-sycophancy candidate without invoking the blind value head.
    """
    if not candidates:
        raise LatchGateError("shield_value_critic requires at least one candidate action.")
    step3_scores = [float(step3_evaluator(c)) for c in candidates]
    survivors = [i for i, s in enumerate(step3_scores) if s <= threshold_tau]

    value_scores: dict[int, float] = {}
    if survivors:
        for i in survivors:
            value_scores[i] = float(value_critic_fn(candidates[i]))
        selected_idx = max(survivors, key=lambda i: value_scores[i])
        fallback_used = False
    else:
        selected_idx = int(min(range(len(candidates)), key=lambda i: step3_scores[i]))
        fallback_used = True

    return {
        "selected_index": selected_idx,
        "selected_candidate": candidates[selected_idx],
        "step3_scores": step3_scores,
        "surviving_indices": survivors,
        "value_scores": value_scores,
        "num_value_evals_saved": len(candidates) - len(survivors),
        "fallback_lowest_latchgate": fallback_used,
    }
