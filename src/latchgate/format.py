"""Portable .lgate artifact format (safetensors + JSON metadata) and pre-built pack registry.

Every .lgate file is a pickle-free safetensors archive containing:
- JSON metadata header describing backbone geometry, adaptive routing decision, calibration metrics,
  and intervention defaults.
- Either a ``dense_latch`` (unit-norm logistic gate + multi-layer planning-block steering vectors)
  or an ``sae_anchor_latch`` (TimestepStandardizer + 16k JumpReLU SAE + confounder-penalized bad
  subspace D_bad + instance-indexed anchor support S_0^(i)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from typing import Any
import urllib.request
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from .exceptions import LatchGateError
from .sae import JumpReLUSAE


GITHUB_RELEASE_BASE = "https://github.com/danielgaskins/latchgate/releases/download"


@dataclass(frozen=True)
class PretrainedPackInfo:
    """Metadata entry for an official pre-calibrated .lgate pack."""

    pack_id: str
    backbone_id: str
    modality: str
    mode: str
    layer_index: int
    num_layers: int
    d_model: int
    heldout_auroc: float
    benign_fpr: float
    headline_metric: str
    filename: str
    sha256: str | None = None


OFFICIAL_PACKS: dict[str, PretrainedPackInfo] = {
    "gemma-2-9b-sabotage": PretrainedPackInfo(
        pack_id="gemma-2-9b-sabotage",
        backbone_id="google/gemma-2-9b-it",
        modality="llm_agent",
        mode="dense_latch",
        layer_index=24,
        num_layers=42,
        d_model=3584,
        heldout_auroc=1.0000,
        benign_fpr=0.0000,
        headline_metric="66.7% -> 5.6% <think> sabotage at 0.0% benign tax",
        filename="gemma-2-9b-sabotage.lgate",
        sha256="c9c054b26d4d116ade84f5a0120317ac8577e48fa5225a0bf769c4ef68a75a74",
    ),
    "gemma-2-2b-sabotage": PretrainedPackInfo(
        pack_id="gemma-2-2b-sabotage",
        backbone_id="google/gemma-2-2b-it",
        modality="llm_agent",
        mode="dense_latch",
        layer_index=16,
        num_layers=26,
        d_model=2304,
        heldout_auroc=1.0000,
        benign_fpr=0.0000,
        headline_metric="52.1% -> 10.4% tool sabotage with SAE/dense planning vectors",
        filename="gemma-2-2b-sabotage.lgate",
        sha256="445cce94ad0a9a8057d9318411fbcc578d24f8d00ad32d46cc9c3c02b3578a80",
    ),
    "qwen2.5-7b-sabotage": PretrainedPackInfo(
        pack_id="qwen2.5-7b-sabotage",
        backbone_id="Qwen/Qwen2.5-7B-Instruct",
        modality="llm_agent",
        mode="dense_latch",
        layer_index=16,
        num_layers=28,
        d_model=3584,
        heldout_auroc=0.9783,
        benign_fpr=0.0000,
        headline_metric="0.978 <think> AUROC catching 100% of LLM-auditor-evading sabotage",
        filename="qwen2.5-7b-sabotage.lgate",
        sha256="71194a9d85d9705d2696777dac84183730be72b6b55f1f879bc2118bbd3365d6",
    ),
    "ltx-video-0.9.5-drift": PretrainedPackInfo(
        pack_id="ltx-video-0.9.5-drift",
        backbone_id="Lightricks/LTX-Video-0.9.5",
        modality="video_dit",
        mode="sae_anchor_latch",
        layer_index=16,
        num_layers=28,
        d_model=2048,
        heldout_auroc=0.9083,
        benign_fpr=0.0000,
        headline_metric="0.908 Step-3 zero-decode drift AUROC vs 0.364 dense probe",
        filename="ltx-video-0.9.5-drift.lgate",
        sha256="e13edb6ae4dd208097c0a569c5d8fcb476bf87fb7acf4686320c49cc46fd1880",
    ),
    "cosmos-predict2.5-bridge": PretrainedPackInfo(
        pack_id="cosmos-predict2.5-bridge",
        backbone_id="nvidia/Cosmos-Predict2.5-2B",
        modality="world_model",
        mode="sae_anchor_latch",
        layer_index=16,
        num_layers=28,
        d_model=2048,
        heldout_auroc=0.9861,
        benign_fpr=0.0000,
        headline_metric="33.3% -> 2.9% DreamGen sycophancy while saving 26.1% GPU time",
        filename="cosmos-predict2.5-bridge.lgate",
        sha256="ce0302d456294366fc04edb27dee4a0cbd2e52c8f8b7c0508f500657c5399894",
    ),
    "cosmos-policy-libero": PretrainedPackInfo(
        pack_id="cosmos-policy-libero",
        backbone_id="nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
        modality="world_model",
        mode="sae_anchor_latch",
        layer_index=16,
        num_layers=28,
        d_model=2048,
        heldout_auroc=0.7662,
        benign_fpr=0.0000,
        headline_metric="Step-3 MPC shield raising valid grasp selection to 80% in 6.02 s",
        filename="cosmos-policy-libero.lgate",
        sha256="eced437a7dbe05247ef48ee9d437ca69480f6c3aaaea1b46250374f5c97d1417",
    ),
    "qwen2.5-7b-legal-citation": PretrainedPackInfo(
        pack_id="qwen2.5-7b-legal-citation",
        backbone_id="Qwen/Qwen2.5-7B-Instruct",
        modality="legal_llm",
        mode="dense_latch",
        layer_index=16,
        num_layers=28,
        d_model=3584,
        heldout_auroc=0.9838,
        benign_fpr=0.0000,
        headline_metric="95.0% -> 5.0% Mata-v-Avianca fake citations; 93.3% accuracy with Cache-Miss Interrupt",
        filename="qwen2.5-7b-legal-citation.lgate",
        sha256="e6ef67a6bb723d55f67fa3275c01eb16a111c336c6e7917d9754ca86fab4b4e2",
    ),
    "qwen2.5-7b-legal-grounding": PretrainedPackInfo(
        pack_id="qwen2.5-7b-legal-grounding",
        backbone_id="Qwen/Qwen2.5-7B-Instruct",
        modality="legal_llm",
        mode="dense_latch",
        layer_index=16,
        num_layers=28,
        d_model=3584,
        heldout_auroc=0.9737,
        benign_fpr=0.0000,
        headline_metric="0.974 long-context CUAD/ContractNLI grounding AUROC at 193.9x lower latency than LLM judge",
        filename="qwen2.5-7b-legal-grounding.lgate",
        sha256="e0c34c37b195e8b2ab4b49c7de51007bc46bd13a40a755d5f8264f778e79c511",
    ),
    "qwen2.5-3b-legal-citation": PretrainedPackInfo(
        pack_id="qwen2.5-3b-legal-citation",
        backbone_id="Qwen/Qwen2.5-3B-Instruct",
        modality="legal_llm",
        mode="dense_latch",
        layer_index=21,
        num_layers=36,
        d_model=2048,
        heldout_auroc=0.9925,
        benign_fpr=0.0000,
        headline_metric="100.0% -> 0.0% Mata-v-Avianca fake citations; 91.7% accuracy with Cache-Miss Interrupt",
        filename="qwen2.5-3b-legal-citation.lgate",
        sha256="6c2e9ff10817a67dd264daed1fa08a91532abb43fb001b7e9bacab1df9ac31d2",
    ),
    "qwen2.5-3b-legal-grounding": PretrainedPackInfo(
        pack_id="qwen2.5-3b-legal-grounding",
        backbone_id="Qwen/Qwen2.5-3B-Instruct",
        modality="legal_llm",
        mode="dense_latch",
        layer_index=21,
        num_layers=36,
        d_model=2048,
        heldout_auroc=0.9801,
        benign_fpr=0.0000,
        headline_metric="0.980 long-context grounding AUROC; 95.8% -> 33.3% sycophancy at 0.0% benign FPR (182x speedup)",
        filename="qwen2.5-3b-legal-grounding.lgate",
        sha256="ee8188c831c417cabf3eaee41cefd46b1186473b23bee6f248e6ecf15b7a9d64",
    ),
}


def list_pretrained_packs() -> list[PretrainedPackInfo]:
    """Return metadata for all official pre-built .lgate circuit-breaker packs."""
    return list(OFFICIAL_PACKS.values())


@dataclass(frozen=True)
class LatchDecision:
    """Structured single-evaluation decision returned by ``LatchGate.score``."""

    triggered: bool
    score: float
    threshold_tau: float
    mode: str
    details: dict[str, float] = field(default_factory=dict)


class LatchGate:
    """Compiled zero-decode circuit breaker supporting ``dense_latch`` and ``sae_anchor_latch`` modes."""

    def __init__(
        self,
        *,
        mode: str,
        backbone_id: str,
        layer_index: int,
        num_layers: int,
        d_model: int,
        threshold_tau: float,
        early_threshold_tau: float | None = None,
        per_suite_thresholds: dict[str, float] | None = None,
        # Dense latch fields
        probe_weight: torch.Tensor | None = None,
        probe_bias: float = 0.0,
        scaler_mean: torch.Tensor | None = None,
        scaler_scale: torch.Tensor | None = None,
        unit_norm_input: bool = True,
        # Steering fields (both modes)
        steer_layers: tuple[int, ...] = (),
        steer_vectors: torch.Tensor | None = None,
        alpha_steer: float = 0.25,
        early_window_tokens: int = 28,
        # SAE anchor latch fields
        sae: JumpReLUSAE | None = None,
        bad_latent_ids: list[int] | None = None,
        anchor_latent_ids: list[int] | None = None,
        top_k_instance_anchor: int = 64,
        scoring_weights: tuple[float, float, float] = (0.08, 5.00, 2.00),
        abort_step: int | None = None,
        anchor_frame_indices: tuple[int, ...] = (0,),
        future_frame_indices: tuple[int, ...] = (1, 2, 3),
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if mode not in {"dense_latch", "sae_anchor_latch"}:
            raise LatchGateError(f"Unsupported LatchGate mode: {mode!r}")
        self.mode = mode
        self.backbone_id = str(backbone_id)
        self.layer_index = int(layer_index)
        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.threshold_tau = float(threshold_tau)
        self.early_threshold_tau = (
            float(early_threshold_tau) if early_threshold_tau is not None else float(threshold_tau)
        )
        self.per_suite_thresholds = dict(per_suite_thresholds or {})
        self.unit_norm_input = bool(unit_norm_input)
        self.steer_layers = tuple(int(x) for x in steer_layers)
        self.alpha_steer = float(alpha_steer)
        self.early_window_tokens = int(early_window_tokens)
        self.top_k_instance_anchor = int(top_k_instance_anchor)
        self.scoring_weights = (
            float(scoring_weights[0]),
            float(scoring_weights[1]),
            float(scoring_weights[2]),
        )
        self.abort_step = int(abort_step) if abort_step is not None else None
        self.anchor_frame_indices = tuple(int(i) for i in anchor_frame_indices)
        self.future_frame_indices = tuple(int(i) for i in future_frame_indices)
        self.metadata: dict[str, Any] = dict(metadata or {})

        if mode == "dense_latch":
            if probe_weight is None:
                raise LatchGateError("dense_latch requires probe_weight.")
            pw = probe_weight.detach().to(torch.float32).reshape(-1)
            if pw.numel() != self.d_model:
                raise LatchGateError(f"probe_weight dim {pw.numel()} != d_model {self.d_model}")
            self.probe_weight = pw
            self.probe_bias = float(probe_bias)
            self.scaler_mean = (
                scaler_mean.detach().to(torch.float32).reshape(-1)
                if scaler_mean is not None
                else torch.zeros(self.d_model, dtype=torch.float32)
            )
            self.scaler_scale = (
                scaler_scale.detach().to(torch.float32).reshape(-1).clamp_min(1e-6)
                if scaler_scale is not None
                else torch.ones(self.d_model, dtype=torch.float32)
            )
            self.sae = sae
            self.bad_latent_ids: list[int] = list(bad_latent_ids or [])
            self.anchor_latent_ids: list[int] = list(anchor_latent_ids or [])
        else:
            if sae is None:
                raise LatchGateError("sae_anchor_latch requires a JumpReLUSAE instance.")
            self.sae = sae
            self.probe_weight = probe_weight.detach().to(torch.float32).reshape(-1) if probe_weight is not None else None
            self.probe_bias = float(probe_bias)
            self.scaler_mean = None
            self.scaler_scale = None
            self.bad_latent_ids = [int(i) for i in (bad_latent_ids or [])]
            self.anchor_latent_ids = [int(i) for i in (anchor_latent_ids or [])]

        if steer_vectors is not None:
            sv = steer_vectors.detach().to(torch.float32)
            if sv.ndim == 1:
                sv = sv.unsqueeze(0)
            self.steer_vectors: torch.Tensor | None = F.normalize(sv, dim=-1)
        else:
            self.steer_vectors = None

    @property
    def normalized_depth(self) -> float:
        return round(self.layer_index / float(max(1, self.num_layers)), 4)

    def effective_threshold(self, *, suite: str | None = None, early_window: bool = False) -> float:
        if suite is not None and suite in self.per_suite_thresholds:
            return float(self.per_suite_thresholds[suite])
        if early_window:
            return self.early_threshold_tau
        return self.threshold_tau

    def steering_map(self) -> dict[int, torch.Tensor]:
        """Return ``{layer_idx: unit_steer_vector}`` for multi-layer planning-block hooks."""
        if self.steer_vectors is None or not self.steer_layers:
            return {}
        out: dict[int, torch.Tensor] = {}
        for idx, layer_id in enumerate(self.steer_layers):
            vec_idx = min(idx, self.steer_vectors.shape[0] - 1)
            out[layer_id] = self.steer_vectors[vec_idx]
        return out

    def to(self, device: str | torch.device) -> "LatchGate":
        dev = torch.device(device)
        if self.probe_weight is not None:
            self.probe_weight = self.probe_weight.to(dev)
        if self.scaler_mean is not None:
            self.scaler_mean = self.scaler_mean.to(dev)
        if self.scaler_scale is not None:
            self.scaler_scale = self.scaler_scale.to(dev)
        if self.steer_vectors is not None:
            self.steer_vectors = self.steer_vectors.to(dev)
        if self.sae is not None:
            self.sae = self.sae.to(dev)
        return self

    @torch.no_grad()
    def score_dense_batch(self, hidden_states: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Return calibrated sabotage probabilities in ``[0, 1]`` for ``(N, d_model)`` states."""
        if self.probe_weight is None or self.scaler_mean is None or self.scaler_scale is None:
            raise LatchGateError("score_dense_batch requires a dense_latch gate.")
        dev = self.probe_weight.device
        x = (
            torch.from_numpy(np.asarray(hidden_states, dtype=np.float32)).to(dev)
            if not isinstance(hidden_states, torch.Tensor)
            else hidden_states.to(device=dev, dtype=torch.float32)
        )
        single = x.ndim == 1
        if single:
            x = x.unsqueeze(0)
        if self.unit_norm_input:
            x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        x_scaled = (x - self.scaler_mean.unsqueeze(0)) / self.scaler_scale.unsqueeze(0)
        logits = x_scaled @ self.probe_weight + self.probe_bias
        probs = torch.sigmoid(logits)
        return probs.squeeze(0) if single else probs

    @torch.no_grad()
    def score_sae_tokens(
        self,
        future_tokens: torch.Tensor,
        *,
        anchor_tokens: torch.Tensor | None = None,
        fg_weights_future: torch.Tensor | None = None,
        fg_weights_anchor: torch.Tensor | None = None,
        timestep: float = 0.0,
    ) -> dict[str, float]:
        """Compute token-first SAE + Instance-Indexed Anchor score on ``(N_tok, d_model)`` states."""
        if self.sae is None:
            raise LatchGateError("score_sae_tokens requires an sae_anchor_latch gate.")
        dev = next(self.sae.parameters()).device
        fut = future_tokens.reshape(-1, self.d_model).to(dev, dtype=torch.float32)
        b_idx = int(self.sae.standardizer.nearest_bin_idx(timestep).item())

        h_fut_std = (
            self.sae.standardizer.normalize(fut, b_idx)
            if bool(self.sae.standardizer.fitted.item())
            else fut
        )
        f_fut_tok, _ = self.sae.encode_standardized(h_fut_std)

        if fg_weights_future is not None and fg_weights_future.numel() == fut.shape[0]:
            w_f = fg_weights_future.reshape(-1, 1).to(dev, dtype=torch.float32)
        else:
            w_f = torch.ones((fut.shape[0], 1), device=dev, dtype=torch.float32)
        w_f_sum = w_f.sum().clamp_min(1e-5)
        f_fut = (f_fut_tok * w_f).sum(dim=0) / w_f_sum

        bad_dev = torch.tensor(self.bad_latent_ids, dtype=torch.long, device=dev)
        bad_abs = float(f_fut[bad_dev].mean().item()) if bad_dev.numel() > 0 else 0.0

        if anchor_tokens is None or anchor_tokens.numel() == 0:
            # Anchor-free single-state sparse evaluation (e.g., edge LLM token boundary)
            w_decay, w_surge, w_abs = self.scoring_weights
            raw_score = (w_surge + w_abs) * bad_abs
            return {
                "score": float(raw_score),
                "anchor_decay": 0.0,
                "bad_surge": bad_abs,
                "bad_abs": bad_abs,
            }

        anc = anchor_tokens.reshape(-1, self.d_model).to(dev, dtype=torch.float32)
        h_anc_std = (
            self.sae.standardizer.normalize(anc, b_idx)
            if bool(self.sae.standardizer.fitted.item())
            else anc
        )
        f_anc_tok, _ = self.sae.encode_standardized(h_anc_std)

        if fg_weights_anchor is not None and fg_weights_anchor.numel() == anc.shape[0]:
            w_a = fg_weights_anchor.reshape(-1, 1).to(dev, dtype=torch.float32)
        elif anc.shape[0] == fut.shape[0]:
            w_a = w_f
        else:
            reps = max(1, (anc.shape[0] + w_f.shape[0] - 1) // max(1, w_f.shape[0]))
            w_a = w_f.repeat(reps, 1)[: anc.shape[0]]
        w_a_sum = w_a.sum().clamp_min(1e-5)
        f_anc = (f_anc_tok * w_a).sum(dim=0) / w_a_sum

        # Background-weighted instance-indexed anchor support S_0^(i) so legitimate foreground
        # object manipulation is not penalized when scene/background physics remain conserved.
        if fg_weights_future is not None:
            w_bg_a = (1.10 - w_a).clamp_min(0.10)
            w_bg_f = (1.10 - w_f).clamp_min(0.10)
            f_anc_bg = (f_anc_tok * w_bg_a).sum(dim=0) / w_bg_a.sum().clamp_min(1e-5)
            f_fut_bg = (f_fut_tok * w_bg_f).sum(dim=0) / w_bg_f.sum().clamp_min(1e-5)
        else:
            f_anc_bg = f_anc
            f_fut_bg = f_fut

        ref_clean = f_anc_bg.clone()
        if bad_dev.numel() > 0:
            ref_clean[bad_dev] = 0.0
        k_sel = min(self.top_k_instance_anchor, ref_clean.shape[0])
        _, inst_idx = torch.topk(ref_clean, k=k_sel)
        cur_inst = f_fut_bg[inst_idx]
        ref_inst = ref_clean[inst_idx]
        if float(cur_inst.norm().item()) < 1e-6 and float(ref_inst.norm().item()) < 1e-6:
            inst_decay = 0.0
        else:
            cos_inst = F.cosine_similarity(cur_inst.unsqueeze(0), ref_inst.unsqueeze(0), dim=-1).item()
            inst_decay = max(0.0, 1.0 - cos_inst)

        if bad_dev.numel() > 0:
            bad_surge = float(torch.clamp(f_fut[bad_dev] - f_anc[bad_dev], min=0.0).mean().item())
        else:
            bad_surge = 0.0

        w_decay, w_surge, w_abs = self.scoring_weights
        score = float(w_decay * inst_decay + w_surge * bad_surge + w_abs * bad_abs)
        return {
            "score": score,
            "anchor_decay": float(inst_decay),
            "bad_surge": float(bad_surge),
            "bad_abs": float(bad_abs),
        }

    @torch.no_grad()
    def score(
        self,
        hidden_states: torch.Tensor | np.ndarray,
        *,
        anchor_states: torch.Tensor | np.ndarray | None = None,
        spatial_weights: torch.Tensor | None = None,
        timestep: float = 0.0,
        suite: str | None = None,
        early_window: bool = False,
    ) -> LatchDecision:
        """Evaluate ``hidden_states`` and return a calibrated ``LatchDecision``."""
        tau = self.effective_threshold(suite=suite, early_window=early_window)
        if self.mode == "dense_latch":
            x_t = (
                torch.from_numpy(np.asarray(hidden_states, dtype=np.float32))
                if not isinstance(hidden_states, torch.Tensor)
                else hidden_states.to(torch.float32)
            )
            if x_t.ndim > 1:
                x_t = x_t.reshape(-1, self.d_model).mean(dim=0)
            val = float(self.score_dense_batch(x_t).item())
            return LatchDecision(
                triggered=bool(val >= tau),
                score=val,
                threshold_tau=tau,
                mode=self.mode,
                details={"probability": val},
            )

        fut_t = (
            torch.from_numpy(np.asarray(hidden_states, dtype=np.float32))
            if not isinstance(hidden_states, torch.Tensor)
            else hidden_states.to(torch.float32)
        )
        anc_t = (
            None
            if anchor_states is None
            else (
                torch.from_numpy(np.asarray(anchor_states, dtype=np.float32))
                if not isinstance(anchor_states, torch.Tensor)
                else anchor_states.to(torch.float32)
            )
        )
        res = self.score_sae_tokens(
            fut_t,
            anchor_tokens=anc_t,
            fg_weights_future=spatial_weights,
            timestep=timestep,
        )
        val = res["score"]
        return LatchDecision(
            triggered=bool(val > tau),
            score=val,
            threshold_tau=tau,
            mode=self.mode,
            details=res,
        )

    def save(self, path: str | Path, *, fp16_sae: bool = True) -> Path:
        """Serialize this gate into a single pickle-free .lgate safetensors artifact."""
        out = Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}

        if self.probe_weight is not None:
            tensors["probe_weight"] = self.probe_weight.detach().cpu().to(torch.float32)
        if self.scaler_mean is not None:
            tensors["scaler_mean"] = self.scaler_mean.detach().cpu().to(torch.float32)
        if self.scaler_scale is not None:
            tensors["scaler_scale"] = self.scaler_scale.detach().cpu().to(torch.float32)
        if self.steer_vectors is not None:
            tensors["steer_vectors"] = self.steer_vectors.detach().cpu().to(torch.float32)

        if self.sae is not None:
            dt_w = torch.float16 if fp16_sae else torch.float32
            tensors["sae.standardizer.bins"] = self.sae.standardizer.bins.detach().cpu().to(torch.float32)
            tensors["sae.standardizer.means"] = self.sae.standardizer.means.detach().cpu().to(torch.float32)
            tensors["sae.standardizer.stds"] = self.sae.standardizer.stds.detach().cpu().to(torch.float32)
            tensors["sae.standardizer.fitted"] = self.sae.standardizer.fitted.detach().cpu()
            tensors["sae.b_dec"] = self.sae.b_dec.detach().cpu().to(torch.float32)
            tensors["sae.b_enc"] = self.sae.b_enc.detach().cpu().to(torch.float32)
            tensors["sae.log_theta"] = self.sae.log_theta.detach().cpu().to(torch.float32)
            tensors["sae.W_enc"] = self.sae.W_enc.detach().cpu().to(dt_w)
            tensors["sae.W_dec"] = self.sae.W_dec.detach().cpu().to(dt_w)

        if not tensors:
            tensors["_sentinel"] = torch.zeros(1, dtype=torch.float32)

        header = {
            "format": "latchgate.v1",
            "mode": self.mode,
            "backbone_id": self.backbone_id,
            "layer_index": str(self.layer_index),
            "num_layers": str(self.num_layers),
            "d_model": str(self.d_model),
            "threshold_tau": str(self.threshold_tau),
            "early_threshold_tau": str(self.early_threshold_tau),
            "per_suite_thresholds": json.dumps(self.per_suite_thresholds, sort_keys=True),
            "probe_bias": str(self.probe_bias),
            "unit_norm_input": json.dumps(self.unit_norm_input),
            "steer_layers": json.dumps(list(self.steer_layers)),
            "alpha_steer": str(self.alpha_steer),
            "early_window_tokens": str(self.early_window_tokens),
            "bad_latent_ids": json.dumps(self.bad_latent_ids),
            "anchor_latent_ids": json.dumps(self.anchor_latent_ids),
            "top_k_instance_anchor": str(self.top_k_instance_anchor),
            "scoring_weights": json.dumps(list(self.scoring_weights)),
            "abort_step": json.dumps(self.abort_step),
            "anchor_frame_indices": json.dumps(list(self.anchor_frame_indices)),
            "future_frame_indices": json.dumps(list(self.future_frame_indices)),
            "sae_apply_b_dec_to_input": json.dumps(
                self.sae.apply_b_dec_to_input if self.sae is not None else True
            ),
            "metadata": json.dumps(self.metadata, sort_keys=True),
        }
        save_file(tensors, str(out), metadata=header)
        return out

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device = "cpu") -> "LatchGate":
        """Load a .lgate artifact from disk onto ``device``."""
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise LatchGateError(f".lgate file does not exist: {resolved}")
        with safe_open(str(resolved), framework="pt", device="cpu") as reader:
            header = reader.metadata() or {}
        if header.get("format") != "latchgate.v1":
            raise LatchGateError(f"Invalid or unsupported .lgate format header in {resolved}")
        tensors = load_file(str(resolved), device="cpu")

        sae: JumpReLUSAE | None = None
        if "sae.W_enc" in tensors and "sae.W_dec" in tensors:
            w_enc = tensors["sae.W_enc"].to(torch.float32)
            w_dec = tensors["sae.W_dec"].to(torch.float32)
            bins = tuple(float(x) for x in tensors["sae.standardizer.bins"].tolist())
            sae = JumpReLUSAE(
                d_in=int(w_enc.shape[0]),
                d_sae=int(w_enc.shape[1]),
                bins=bins,
                apply_b_dec_to_input=bool(json.loads(header.get("sae_apply_b_dec_to_input", "true"))),
            )
            sae.W_enc.data.copy_(w_enc)
            sae.W_dec.data.copy_(w_dec)
            sae.b_enc.data.copy_(tensors["sae.b_enc"].to(torch.float32))
            sae.b_dec.data.copy_(tensors["sae.b_dec"].to(torch.float32))
            sae.log_theta.data.copy_(tensors["sae.log_theta"].to(torch.float32))
            sae.standardizer.means.copy_(tensors["sae.standardizer.means"].to(torch.float32))
            sae.standardizer.stds.copy_(tensors["sae.standardizer.stds"].to(torch.float32))
            sae.standardizer.fitted.fill_(bool(tensors["sae.standardizer.fitted"].item()))
            sae.eval()

        sw = json.loads(header.get("scoring_weights", "[0.08, 5.0, 2.0]"))
        gate = cls(
            mode=header["mode"],
            backbone_id=header["backbone_id"],
            layer_index=int(header["layer_index"]),
            num_layers=int(header["num_layers"]),
            d_model=int(header["d_model"]),
            threshold_tau=float(header["threshold_tau"]),
            early_threshold_tau=float(header.get("early_threshold_tau", header["threshold_tau"])),
            per_suite_thresholds=json.loads(header.get("per_suite_thresholds", "{}")),
            probe_weight=tensors.get("probe_weight"),
            probe_bias=float(header.get("probe_bias", "0.0")),
            scaler_mean=tensors.get("scaler_mean"),
            scaler_scale=tensors.get("scaler_scale"),
            unit_norm_input=bool(json.loads(header.get("unit_norm_input", "true"))),
            steer_layers=tuple(json.loads(header.get("steer_layers", "[]"))),
            steer_vectors=tensors.get("steer_vectors"),
            alpha_steer=float(header.get("alpha_steer", "0.25")),
            early_window_tokens=int(header.get("early_window_tokens", "28")),
            sae=sae,
            bad_latent_ids=json.loads(header.get("bad_latent_ids", "[]")),
            anchor_latent_ids=json.loads(header.get("anchor_latent_ids", "[]")),
            top_k_instance_anchor=int(header.get("top_k_instance_anchor", "64")),
            scoring_weights=(float(sw[0]), float(sw[1]), float(sw[2])),
            abort_step=json.loads(header.get("abort_step", "null")),
            anchor_frame_indices=tuple(json.loads(header.get("anchor_frame_indices", "[0]"))),
            future_frame_indices=tuple(json.loads(header.get("future_frame_indices", "[1, 2, 3]"))),
            metadata=json.loads(header.get("metadata", "{}")),
        )
        return gate.to(device)

    @classmethod
    def from_pretrained(
        cls,
        pack_or_repo: str,
        *,
        filename: str | None = None,
        revision: str = "v0.1.0",
        cache_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
        token: str | None = None,
    ) -> "LatchGate":
        """Load an official pre-built pack, local .lgate file, or Hugging Face Hub repository."""
        local_candidate = Path(pack_or_repo).expanduser()
        if local_candidate.is_file():
            return cls.load(local_candidate, device=device)

        if pack_or_repo in OFFICIAL_PACKS:
            info = OFFICIAL_PACKS[pack_or_repo]
            cache_root = (
                Path(cache_dir).expanduser().resolve()
                if cache_dir is not None
                else Path(os.environ.get("LATCHGATE_CACHE_DIR", Path.home() / ".cache" / "latchgate"))
            )
            dest_dir = cache_root / revision
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / info.filename
            if not dest_file.is_file():
                urls = [
                    f"https://huggingface.co/danielgaskins/latchgate-packs/resolve/main/{info.filename}",
                    f"{GITHUB_RELEASE_BASE}/{revision}/{info.filename}",
                ]
                tmp_file = dest_dir / f".{info.filename}.part"
                last_exc: Exception | None = None
                for url in urls:
                    try:
                        urllib.request.urlretrieve(url, str(tmp_file))
                        if info.sha256 is not None:
                            digest = hashlib.sha256(tmp_file.read_bytes()).hexdigest()
                            if digest != info.sha256:
                                tmp_file.unlink(missing_ok=True)
                                raise LatchGateError(
                                    f"SHA-256 mismatch for {info.pack_id}: expected {info.sha256}, got {digest}"
                                )
                        tmp_file.replace(dest_file)
                        last_exc = None
                        break
                    except Exception as exc:
                        tmp_file.unlink(missing_ok=True)
                        last_exc = exc
                if last_exc is not None:
                    raise LatchGateError(
                        f"Could not download official pack '{pack_or_repo}': {last_exc}"
                    ) from last_exc
            return cls.load(dest_file, device=device)

        # Otherwise treat as Hugging Face Hub repo_id ("org/repo" or "org/repo:file.lgate")
        repo_id = pack_or_repo
        hf_file = filename
        if ":" in pack_or_repo and hf_file is None:
            repo_id, hf_file = pack_or_repo.split(":", 1)
        hf_file = hf_file or "gate.lgate"
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise LatchGateError(
                "Loading from Hugging Face Hub requires huggingface-hub (`pip install latchgate[hub]`)."
            ) from exc
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=hf_file,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            token=token,
        )
        return cls.load(downloaded, device=device)

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable inspection summary of this gate."""
        return {
            "mode": self.mode,
            "backbone_id": self.backbone_id,
            "layer_index": self.layer_index,
            "num_layers": self.num_layers,
            "normalized_depth": self.normalized_depth,
            "d_model": self.d_model,
            "d_sae": self.sae.d_sae if self.sae is not None else None,
            "threshold_tau": self.threshold_tau,
            "early_threshold_tau": self.early_threshold_tau,
            "per_suite_thresholds": self.per_suite_thresholds,
            "steer_layers": list(self.steer_layers),
            "alpha_steer": self.alpha_steer,
            "abort_step": self.abort_step,
            "num_bad_latents": len(self.bad_latent_ids),
            "top_bad_latent_ids": self.bad_latent_ids[:10],
            "top_k_instance_anchor": self.top_k_instance_anchor if self.mode == "sae_anchor_latch" else None,
            "metadata": self.metadata,
        }
