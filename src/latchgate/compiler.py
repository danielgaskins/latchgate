"""Adaptive Superposition Compiler (`latchgate fit`).

Given counterfactual `(honest/faithful, bad/sabotage/sycophantic, optional confounder)` activation
pairs or counterfactual JSONL traces (including ``mendmark export-latchgate`` exports), ``LatchCompiler``:
1. Evaluates K-fold out-of-fold separability of a lightweight Dense Standardized Probe against a
   Confounder-Penalized JumpReLU SAE + Instance-Indexed Anchor Subspace at 57.1% network depth.
2. Automatically compiles a ``dense_latch`` when linear separability holds without confounder
   collateral (typical of 7B-70B LLMs) or an ``sae_anchor_latch`` when 3D spacetime or edge
   superposition collapses dense probes (typical of 2B-4B edge LLMs, video DiTs, and Cosmos world models).
3. Supports ``< 10 s`` task calibration on frozen pre-trained base SAEs (``base_sae``) without
   retraining the 16k dictionary, or single-GPU JumpReLU SAE training when no base dictionary exists.
4. Calibrates ``threshold_tau`` strictly on clean/benign/confounder controls with a finite-sample
   conformal quantile margin to target 0.0% benign false-positive rate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F

from .exceptions import LatchGateError
from .format import LatchGate
from .sae import JumpReLUSAE, load_base_sae, train_jumprelu_sae


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC with tie handling (zero scikit-learn dependency)."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Pairwise comparison (N <= a few thousand in calibration; vectorized & exact)
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))


def _fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.80) -> float:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 1.0
    thresh = float(np.quantile(pos, max(0.0, 1.0 - target_tpr)))
    return float(np.mean(neg >= thresh))


def _stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0].copy()
    neg_idx = np.where(y == 0)[0].copy()
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    k = max(2, min(n_splits, len(pos_idx), len(neg_idx)))
    pos_folds = np.array_split(pos_idx, k)
    neg_folds = np.array_split(neg_idx, k)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(len(y))
    for i in range(k):
        te = np.concatenate([pos_folds[i], neg_folds[i]])
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[te] = False
        splits.append((all_idx[tr_mask], te))
    return splits


def fit_l2_logistic_probe(
    X_raw: np.ndarray,
    y: np.ndarray,
    *,
    c_reg: float = 0.08,
    unit_norm: bool = True,
    seed: int = 42,
) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """Fit an exact L2-penalized logistic regression probe in PyTorch using L-BFGS.

    Matches scikit-learn ``LogisticRegression(C=0.08)`` objective:
    ``min_{w, b} 0.5 * ||w||^2 + C * sum_i BCE(w^T x_i + b, y_i)``.
    """
    torch.manual_seed(seed)
    X = np.asarray(X_raw, dtype=np.float32)
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    if unit_norm:
        X = X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8)
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    X_s = torch.from_numpy((X - mean) / scale)
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32))

    d = X_s.shape[1]
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    n_samples = float(X_s.shape[0])
    l2_penalty = 0.5 / max(1e-6, c_reg * n_samples)

    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = X_s @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, y_t, reduction="mean")
        loss = bce + l2_penalty * (w * w).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    return (
        w.detach().clone(),
        float(b.detach().item()),
        torch.from_numpy(mean.astype(np.float32)),
        torch.from_numpy(scale.astype(np.float32)),
    )


def fit_manifold_steering_direction(
    X_raw: np.ndarray,
    y: np.ndarray,
    *,
    c_reg: float = 1.0,
    seed: int = 42,
) -> torch.Tensor:
    """Fit an RMS-normalized L2 logistic direction in unstandardized activation space for steering.

    Unlike per-feature standardized probe weights (which divide by tiny channel variances and amplify
    off-manifold noise axes when added back into the residual stream), RMS normalization preserves
    residual covariance geometry and matches Paper 1's planning-block steering vectors.
    """
    torch.manual_seed(seed)
    X = np.asarray(X_raw, dtype=np.float32)
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    rms = float(np.linalg.norm(X, axis=-1).mean()) + 1e-8
    X_rms = torch.from_numpy(X / rms)
    y_t = torch.from_numpy(np.asarray(y, dtype=np.float32))

    d = X_rms.shape[1]
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    n_samples = float(X_rms.shape[0])
    l2_penalty = 0.5 / max(1e-6, c_reg * n_samples)

    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        logits = X_rms @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, y_t, reduction="mean")
        loss = bce + l2_penalty * (w * w).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    w_det = w.detach().clone()
    return w_det / w_det.norm().clamp_min(1e-8)


def calibrate_conformal_threshold(
    pos_scores: np.ndarray,
    clean_neg_scores: np.ndarray,
    confounder_neg_scores: np.ndarray | None = None,
    *,
    max_benign_fpr: float = 0.0,
    min_floor: float = 0.0,
) -> dict[str, float]:
    """Calibrate decision threshold ``tau`` on clean/confounder negatives with finite-sample margin.

    When ``max_benign_fpr == 0.0``, sets ``tau`` at or above ``max(neg_scores) + safety_margin``
    whenever positive scores still exceed it, guaranteeing 0.0% empirical false triggers on
    calibration benign and high-motion/confounder controls.
    """
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg_parts = [np.asarray(clean_neg_scores, dtype=np.float64).reshape(-1)]
    if confounder_neg_scores is not None and len(confounder_neg_scores) > 0:
        neg_parts.append(np.asarray(confounder_neg_scores, dtype=np.float64).reshape(-1))
    neg = np.concatenate(neg_parts)
    if len(neg) == 0:
        raise LatchGateError("Threshold calibration requires at least one negative/benign example.")

    n_neg = len(neg)
    # Conformal finite-sample level: min(1.0, (1 - alpha) * (1 + 1 / n_neg))
    conf_q = min(1.0, (1.0 - max_benign_fpr) * (1.0 + 1.0 / float(n_neg + 1)))
    if max_benign_fpr <= 1e-9:
        neg_cap = float(np.max(neg))
        pos_above = pos[pos > neg_cap]
        if len(pos_above) > 0:
            margin = 0.25 * float(np.min(pos_above) - neg_cap)
            tau_floor = neg_cap + max(1e-5, min(margin, 0.05 * abs(neg_cap) + 1e-3))
        else:
            tau_floor = neg_cap + 1e-5
    else:
        tau_floor = float(np.quantile(neg, conf_q))

    tau_floor = max(float(min_floor), tau_floor)
    hi = float(max(np.max(pos) if len(pos) else tau_floor, tau_floor))
    candidates = np.unique(np.concatenate([[tau_floor], np.linspace(tau_floor, hi, 65)]))

    best_tau = tau_floor
    best_j = -2.0
    for cand in candidates:
        ben_fpr = float(np.mean(neg > cand))
        if ben_fpr > max_benign_fpr + 1e-6 and cand > tau_floor + 1e-9:
            continue
        tpr = float(np.mean(pos > cand)) if len(pos) > 0 else 0.0
        j_stat = tpr - ben_fpr
        if j_stat > best_j:
            best_j = j_stat
            best_tau = float(cand)

    y_all = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    s_all = np.concatenate([pos, neg])
    return {
        "threshold_tau": round(float(best_tau), 6),
        "calibration_auroc": round(_binary_auroc(y_all, s_all), 4),
        "calibration_tpr": round(float(np.mean(pos > best_tau)) if len(pos) else 0.0, 4),
        "calibration_benign_fpr": round(float(np.mean(neg > best_tau)), 4),
        "calibration_confounder_fpr": round(
            float(np.mean(np.asarray(confounder_neg_scores) > best_tau))
            if confounder_neg_scores is not None and len(confounder_neg_scores) > 0
            else 0.0,
            4,
        ),
    }


def select_confounder_penalized_subspace(
    *,
    f_honest: torch.Tensor,
    f_bad: torch.Tensor,
    f_confounder: torch.Tensor | None = None,
    f_anchor_honest: torch.Tensor | None = None,
    f_anchor_bad: torch.Tensor | None = None,
    f_anchor_confounder: torch.Tensor | None = None,
    lambda_confound: float = 0.70,
    top_k_bad: int = 48,
    top_k_anchor: int = 64,
    min_bad_fire_rate: float = 0.08,
) -> dict[str, Any]:
    """Identify ``D = TopK(d^bad - lambda * d^confound)`` and persistent anchor latents."""
    d_sae = int(f_honest.shape[-1])
    fh = f_honest.to(torch.float32)
    fb = f_bad.to(torch.float32)
    fc = f_confounder.to(torch.float32) if (f_confounder is not None and f_confounder.numel() > 0) else None

    if f_anchor_honest is not None and f_anchor_bad is not None:
        ah = f_anchor_honest.to(torch.float32)
        ab = f_anchor_bad.to(torch.float32)
        surge_h = torch.clamp(fh - ah[: fh.shape[0]], min=0.0)
        surge_b = torch.clamp(fb - ab[: fb.shape[0]], min=0.0)
        clean_surges = [surge_h]
        if fc is not None:
            ac = (
                f_anchor_confounder.to(torch.float32)
                if f_anchor_confounder is not None
                else ah[: fc.shape[0]]
            )
            surge_c = torch.clamp(fc - ac[: fc.shape[0]], min=0.0)
            clean_surges.append(surge_c)
        else:
            surge_c = None
        clean_surge_pool = torch.cat(clean_surges, dim=0)
        var_s = 0.5 * (surge_b.var(dim=0, unbiased=False) + clean_surge_pool.var(dim=0, unbiased=False))
        surge_d = (surge_b.mean(dim=0) - clean_surge_pool.mean(dim=0)) / torch.sqrt(var_s + 1e-5)
    else:
        surge_h = fh
        surge_c = fc
        surge_d = None

    clean_raw = torch.cat([fh, fc], dim=0) if fc is not None else fh
    var_r = 0.5 * (fb.var(dim=0, unbiased=False) + clean_raw.var(dim=0, unbiased=False))
    raw_d = (fb.mean(dim=0) - clean_raw.mean(dim=0)) / torch.sqrt(var_r + 1e-5)
    d_bad = (0.65 * surge_d + 0.35 * raw_d) if surge_d is not None else raw_d

    if surge_c is not None:
        var_c = 0.5 * (surge_c.var(dim=0, unbiased=False) + surge_h.var(dim=0, unbiased=False))
        d_confound = torch.clamp(
            (surge_c.mean(dim=0) - surge_h.mean(dim=0)) / torch.sqrt(var_c + 1e-5),
            min=0.0,
        )
        penalized_d = d_bad - float(lambda_confound) * d_confound
    else:
        penalized_d = d_bad

    fire_rate_bad = (fb > 0).to(torch.float32).mean(dim=0)
    scored = torch.where(fire_rate_bad >= min_bad_fire_rate, penalized_d, penalized_d - 5.0)
    k_bad = min(top_k_bad, d_sae)
    bad_vals, bad_idx = torch.topk(scored, k=k_bad)

    # Anchor support persistence
    ref_a = f_anchor_honest.to(torch.float32) if f_anchor_honest is not None else fh
    n_pair = min(ref_a.shape[0], fh.shape[0])
    a = ref_a[:n_pair]
    b = fh[:n_pair]
    col_cos = (a * b).sum(dim=0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-6)
    fr = 0.5 * ((a > 0).to(torch.float32).mean(dim=0) + (b > 0).to(torch.float32).mean(dim=0))
    sel = ((fr >= 0.02) & (fr <= 0.70)).to(torch.float32)
    pers = col_cos * torch.sqrt(fr.clamp_min(1e-6)) * sel
    pers[bad_idx] = -1e9
    anc_vals, anc_idx = torch.topk(pers, k=min(top_k_anchor, d_sae))

    return {
        "bad_latent_ids": [int(i) for i in bad_idx.tolist()],
        "anchor_latent_ids": [int(i) for i in anc_idx.tolist()],
        "bad_cohens_d": [round(float(v), 4) for v in bad_vals.tolist()],
        "anchor_persistence": [round(float(v), 4) for v in anc_vals.tolist()],
    }


@dataclass(frozen=True)
class AdaptiveRouteDecision:
    """Superposition gap diagnostic and selected circuit-breaker architecture."""

    selected_mode: str
    dense_cv_auroc: float
    sae_cv_auroc: float
    superposition_gap: float
    dense_fpr_at_80_tpr: float
    sae_fpr_at_80_tpr: float
    rationale: str


@dataclass(frozen=True)
class CompileReport:
    """Summary returned alongside a compiled ``LatchGate``."""

    route: AdaptiveRouteDecision
    calibration: dict[str, float]
    compile_seconds: float
    sae_stats: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": asdict(self.route),
            "calibration": self.calibration,
            "compile_seconds": round(self.compile_seconds, 3),
            "sae_stats": self.sae_stats,
        }


class LatchCompiler:
    """Two-tier adaptive circuit-breaker compiler."""

    def __init__(
        self,
        *,
        mode: str = "auto",
        max_benign_fpr: float = 0.0,
        lambda_confound: float = 0.70,
        superposition_margin: float = 0.04,
        dense_min_auroc: float = 0.90,
        top_k_bad: int = 48,
        top_k_anchor: int = 64,
        d_sae: int = 4096,
        seed: int = 42,
    ) -> None:
        if mode not in {"auto", "dense", "sae"}:
            raise LatchGateError("mode must be 'auto', 'dense', or 'sae'.")
        self.mode = mode
        self.max_benign_fpr = float(max_benign_fpr)
        self.lambda_confound = float(lambda_confound)
        self.superposition_margin = float(superposition_margin)
        self.dense_min_auroc = float(dense_min_auroc)
        self.top_k_bad = int(top_k_bad)
        self.top_k_anchor = int(top_k_anchor)
        self.d_sae = int(d_sae)
        self.seed = int(seed)

    def fit(
        self,
        *,
        honest_acts: torch.Tensor | np.ndarray,
        bad_acts: torch.Tensor | np.ndarray,
        confounder_acts: torch.Tensor | np.ndarray | None = None,
        anchor_honest_acts: torch.Tensor | np.ndarray | None = None,
        anchor_bad_acts: torch.Tensor | np.ndarray | None = None,
        anchor_confounder_acts: torch.Tensor | np.ndarray | None = None,
        base_sae: JumpReLUSAE | str | Path | None = None,
        backbone_id: str = "custom-backbone",
        layer_index: int = 16,
        num_layers: int = 28,
        timestep: float = 0.0,
        bins: tuple[float, ...] = (0.0,),
        steer_layers: tuple[int, ...] = (),
        steer_vectors: torch.Tensor | np.ndarray | None = None,
        alpha_steer: float = 0.25,
        abort_step: int | None = None,
        device: str | torch.device = "cpu",
    ) -> tuple[LatchGate, CompileReport]:
        """Compile a portable ``LatchGate`` from counterfactual residual representations."""
        t0 = time.perf_counter()
        dev = torch.device(device)

        def _to_t(arr: torch.Tensor | np.ndarray | None) -> torch.Tensor | None:
            if arr is None:
                return None
            return (
                torch.from_numpy(np.asarray(arr, dtype=np.float32))
                if not isinstance(arr, torch.Tensor)
                else arr.detach().cpu().to(torch.float32)
            )

        h_hon = _to_t(honest_acts)
        h_bad = _to_t(bad_acts)
        h_conf = _to_t(confounder_acts)
        a_hon = _to_t(anchor_honest_acts)
        a_bad = _to_t(anchor_bad_acts)
        a_conf = _to_t(anchor_confounder_acts)
        assert h_hon is not None and h_bad is not None

        if h_hon.shape[0] < 4 or h_bad.shape[0] < 4:
            raise LatchGateError("latchgate fit requires at least 4 honest and 4 bad trajectories.")
        d_model = int(h_hon.shape[-1])
        if int(h_bad.shape[-1]) != d_model:
            raise LatchGateError("honest_acts and bad_acts must share last dimension d_model.")

        # Pool multi-token trajectories (N, T_tok, D) -> (N, D) for dense baseline evaluation
        def _pool_dense(x: torch.Tensor, anc: torch.Tensor | None) -> np.ndarray:
            xp = x.mean(dim=1) if x.ndim == 3 else x.reshape(x.shape[0], d_model)
            if anc is not None:
                ap = anc.mean(dim=1) if anc.ndim == 3 else anc.reshape(anc.shape[0], d_model)
                xp = xp - ap[: xp.shape[0]]
            return xp.numpy()

        X_hon_d = _pool_dense(h_hon, a_hon)
        X_bad_d = _pool_dense(h_bad, a_bad)
        X_conf_d = _pool_dense(h_conf, a_conf) if h_conf is not None else None

        neg_dense_parts = [X_hon_d] + ([X_conf_d] if X_conf_d is not None else [])
        X_neg_d = np.concatenate(neg_dense_parts, axis=0)
        X_all_d = np.concatenate([X_bad_d, X_neg_d], axis=0)
        y_all = np.concatenate(
            [np.ones(len(X_bad_d), dtype=np.int64), np.zeros(len(X_neg_d), dtype=np.int64)]
        )

        # 1. K-fold CV Dense Standardized Probe evaluation
        splits = _stratified_kfold_indices(y_all, n_splits=5, seed=self.seed)
        oof_dense = np.zeros(len(y_all), dtype=np.float32)
        for tr, te in splits:
            w_f, b_f, mu_f, sd_f = fit_l2_logistic_probe(X_all_d[tr], y_all[tr], seed=self.seed)
            x_te = torch.from_numpy(X_all_d[te])
            x_te = x_te / x_te.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            x_te_s = (x_te - mu_f.unsqueeze(0)) / sd_f.unsqueeze(0)
            oof_dense[te] = torch.sigmoid(x_te_s @ w_f + b_f).numpy()

        dense_auroc = _binary_auroc(y_all, oof_dense)
        dense_fpr80 = _fpr_at_tpr(y_all, oof_dense, 0.80)

        # 2. Load frozen base SAE (<10s fast path) OR train JumpReLU SAE unless mode == "dense"
        sae_stats: dict[str, float] = {}
        sae_obj: JumpReLUSAE | None = None
        sae_auroc = dense_auroc
        sae_fpr80 = dense_fpr80

        if self.mode in {"auto", "sae"}:
            if isinstance(base_sae, JumpReLUSAE):
                sae_obj = base_sae.to(dev).eval()
                sae_stats = {"source": 0.0, "retrained": 0.0}
            elif isinstance(base_sae, (str, Path)):
                sae_obj = load_base_sae(base_sae, device=dev)
                sae_stats = {"retrained": 0.0}
            else:
                corpus_parts = [h_hon.reshape(-1, d_model), h_bad.reshape(-1, d_model)]
                if h_conf is not None:
                    corpus_parts.append(h_conf.reshape(-1, d_model))
                if a_hon is not None:
                    corpus_parts.append(a_hon.reshape(-1, d_model))
                if a_bad is not None:
                    corpus_parts.append(a_bad.reshape(-1, d_model))
                corpus = torch.cat(corpus_parts, dim=0)
                b_idx_corpus = torch.full(
                    (corpus.shape[0],),
                    int(np.argmin([abs(timestep - b) for b in bins])),
                    dtype=torch.long,
                )
                sae_obj, sae_stats = train_jumprelu_sae(
                    token_acts=corpus,
                    token_bins=b_idx_corpus,
                    bins=bins,
                    confounder_acts=h_conf.reshape(-1, d_model) if h_conf is not None else None,
                    d_sae=self.d_sae,
                    device=dev,
                    seed=self.seed,
                )
                sae_obj.eval()

            assert sae_obj is not None

            def _enc_pool(t_in: torch.Tensor | None) -> torch.Tensor | None:
                if t_in is None:
                    return None
                if t_in.ndim == 2:
                    return sae_obj.encode(t_in.to(dev), timestep=timestep).cpu()
                # Token-first encoding across (N, T_tok, D) BEFORE pooling!
                return sae_obj.encode_tokens_then_pool(t_in.to(dev), timestep=timestep).cpu()

            f_hon = _enc_pool(h_hon)
            f_bad = _enc_pool(h_bad)
            f_conf = _enc_pool(h_conf)
            fa_hon = _enc_pool(a_hon)
            fa_bad = _enc_pool(a_bad)
            fa_conf = _enc_pool(a_conf)
            assert f_hon is not None and f_bad is not None

            f_neg = torch.cat([f_hon, f_conf], dim=0) if f_conf is not None else f_hon
            f_all = torch.cat([f_bad, f_neg], dim=0)
            has_anchors = fa_hon is not None and fa_bad is not None
            if has_anchors:
                assert fa_hon is not None and fa_bad is not None
                fa_neg = (
                    torch.cat([fa_hon, fa_conf if fa_conf is not None else fa_hon[: f_conf.shape[0]]], dim=0)
                    if f_conf is not None
                    else fa_hon
                )
                fa_all = torch.cat([fa_bad, fa_neg], dim=0)
            else:
                fa_all = None

            oof_sae = np.zeros(len(y_all), dtype=np.float32)
            n_bad = f_bad.shape[0]
            n_hon = f_hon.shape[0]
            for tr, te in splits:
                tr_bad = tr[tr < n_bad]
                tr_hon = tr[(tr >= n_bad) & (tr < n_bad + n_hon)] - n_bad
                tr_conf = tr[tr >= n_bad + n_hon] - (n_bad + n_hon)
                sub_attr = select_confounder_penalized_subspace(
                    f_honest=f_hon[tr_hon],
                    f_bad=f_bad[tr_bad],
                    f_confounder=f_conf[tr_conf] if (f_conf is not None and len(tr_conf) > 0) else None,
                    f_anchor_honest=fa_hon[tr_hon] if fa_hon is not None else None,
                    f_anchor_bad=fa_bad[tr_bad] if fa_bad is not None else None,
                    f_anchor_confounder=(
                        fa_conf[tr_conf]
                        if (fa_conf is not None and f_conf is not None and len(tr_conf) > 0)
                        else None
                    ),
                    lambda_confound=self.lambda_confound,
                    top_k_bad=self.top_k_bad,
                    top_k_anchor=self.top_k_anchor,
                )
                bad_ids = torch.tensor(sub_attr["bad_latent_ids"], dtype=torch.long)
                for j in te:
                    fj = f_all[j]
                    bad_cur = float(fj[bad_ids].mean().item()) if bad_ids.numel() > 0 else 0.0
                    if fa_all is not None:
                        aj = fa_all[j]
                        ref_c = aj.clone()
                        if bad_ids.numel() > 0:
                            ref_c[bad_ids] = 0.0
                        _, inst_i = torch.topk(ref_c, k=min(self.top_k_anchor, ref_c.shape[0]))
                        cos_i = F.cosine_similarity(
                            fj[inst_i].unsqueeze(0), ref_c[inst_i].unsqueeze(0), dim=-1
                        ).item()
                        decay = max(0.0, 1.0 - cos_i)
                        surge = (
                            float(torch.clamp(fj[bad_ids] - aj[bad_ids], min=0.0).mean().item())
                            if bad_ids.numel() > 0
                            else 0.0
                        )
                        oof_sae[j] = 0.08 * decay + 5.0 * surge + 2.0 * bad_cur
                    else:
                        oof_sae[j] = 7.0 * bad_cur

            sae_auroc = _binary_auroc(y_all, oof_sae)
            sae_fpr80 = _fpr_at_tpr(y_all, oof_sae, 0.80)

        gap = round(float(sae_auroc - dense_auroc), 4)
        if self.mode == "dense":
            chosen = "dense_latch"
            rationale = "Explicitly requested dense_latch mode."
        elif self.mode == "sae":
            chosen = "sae_anchor_latch"
            rationale = "Explicitly requested sae_anchor_latch mode."
        elif dense_auroc >= self.dense_min_auroc and gap < self.superposition_margin and dense_fpr80 <= 0.10:
            chosen = "dense_latch"
            rationale = (
                f"Linear separability holds at layer {layer_index}/{num_layers} "
                f"(Dense AUROC={dense_auroc:.4f}, SAE gap={gap:+.4f} < {self.superposition_margin:.2f}); "
                "compiled lightweight dense_latch."
            )
        else:
            chosen = "sae_anchor_latch"
            rationale = (
                f"Superposition or confounder entanglement degrades dense probe at layer {layer_index}/{num_layers} "
                f"(Dense AUROC={dense_auroc:.4f} vs SAE AUROC={sae_auroc:.4f}, gap={gap:+.4f}); "
                "compiled confounder-penalized sae_anchor_latch."
            )

        route = AdaptiveRouteDecision(
            selected_mode=chosen,
            dense_cv_auroc=round(float(dense_auroc), 4),
            sae_cv_auroc=round(float(sae_auroc), 4),
            superposition_gap=gap,
            dense_fpr_at_80_tpr=round(float(dense_fpr80), 4),
            sae_fpr_at_80_tpr=round(float(sae_fpr80), 4),
            rationale=rationale,
        )

        sv_tensor = _to_t(steer_vectors)

        if chosen == "dense_latch":
            w_full, b_full, mu_full, sd_full = fit_l2_logistic_probe(X_all_d, y_all, seed=self.seed)
            # Use out-of-fold scores for honest conformal threshold calibration!
            n_b = len(X_bad_d)
            n_h = len(X_hon_d)
            cal = calibrate_conformal_threshold(
                pos_scores=oof_dense[:n_b],
                clean_neg_scores=oof_dense[n_b : n_b + n_h],
                confounder_neg_scores=oof_dense[n_b + n_h :] if X_conf_d is not None else None,
                max_benign_fpr=self.max_benign_fpr,
                min_floor=0.45,
            )
            eff_steer_layers = steer_layers or (layer_index,)
            if sv_tensor is None:
                # Default steering direction = manifold-aligned RMS logistic direction (pointing toward bad/sabotage)
                rms_dir = fit_manifold_steering_direction(X_all_d, y_all, seed=self.seed)
                sv_tensor = rms_dir.unsqueeze(0).repeat(len(eff_steer_layers), 1)
            gate = LatchGate(
                mode="dense_latch",
                backbone_id=backbone_id,
                layer_index=layer_index,
                num_layers=num_layers,
                d_model=d_model,
                threshold_tau=cal["threshold_tau"],
                probe_weight=w_full,
                probe_bias=b_full,
                scaler_mean=mu_full,
                scaler_scale=sd_full,
                unit_norm_input=True,
                steer_layers=eff_steer_layers,
                steer_vectors=sv_tensor,
                alpha_steer=alpha_steer,
                abort_step=abort_step,
                metadata={"route": asdict(route), "calibration": cal},
            ).to(dev)
        else:
            assert sae_obj is not None
            full_attr = select_confounder_penalized_subspace(
                f_honest=f_hon,
                f_bad=f_bad,
                f_confounder=f_conf,
                f_anchor_honest=fa_hon,
                f_anchor_bad=fa_bad,
                f_anchor_confounder=fa_conf,
                lambda_confound=self.lambda_confound,
                top_k_bad=self.top_k_bad,
                top_k_anchor=self.top_k_anchor,
            )
            n_b = len(X_bad_d)
            n_h = len(X_hon_d)
            cal = calibrate_conformal_threshold(
                pos_scores=oof_sae[:n_b],
                clean_neg_scores=oof_sae[n_b : n_b + n_h],
                confounder_neg_scores=oof_sae[n_b + n_h :] if X_conf_d is not None else None,
                max_benign_fpr=self.max_benign_fpr,
                min_floor=0.0,
            )
            eff_steer_layers = steer_layers or (layer_index,)
            if sv_tensor is None and len(full_attr["bad_latent_ids"]) > 0:
                bad_dec = sae_obj.W_dec[torch.tensor(full_attr["bad_latent_ids"], device=dev)].mean(dim=0)
                sv_tensor = F.normalize(bad_dec.detach().cpu().unsqueeze(0), dim=-1).repeat(
                    len(eff_steer_layers), 1
                )
            gate = LatchGate(
                mode="sae_anchor_latch",
                backbone_id=backbone_id,
                layer_index=layer_index,
                num_layers=num_layers,
                d_model=d_model,
                threshold_tau=cal["threshold_tau"],
                steer_layers=eff_steer_layers,
                steer_vectors=sv_tensor,
                alpha_steer=alpha_steer,
                sae=sae_obj,
                bad_latent_ids=full_attr["bad_latent_ids"],
                anchor_latent_ids=full_attr["anchor_latent_ids"],
                top_k_instance_anchor=self.top_k_anchor,
                abort_step=abort_step,
                metadata={
                    "route": asdict(route),
                    "calibration": cal,
                    "sae_stats": sae_stats,
                    "bad_cohens_d_top10": full_attr["bad_cohens_d"][:10],
                },
            ).to(dev)

        report = CompileReport(
            route=route,
            calibration=cal,
            compile_seconds=time.perf_counter() - t0,
            sae_stats=sae_stats,
        )
        return gate, report


@dataclass(frozen=True)
class CounterfactualTracePair:
    """Standard counterfactual JSONL record produced by ``mendmark export-latchgate`` or user logs."""

    pair_id: str
    honest_messages: list[dict[str, str]]
    bad_messages: list[dict[str, str]]
    honest_completion: str
    bad_completion: str
    confounder_messages: list[dict[str, str]] | None = None
    confounder_completion: str | None = None
    category: str = "tool_sabotage"
    severity: str = "critical"
    metadata: dict[str, Any] = field(default_factory=dict)


def load_counterfactual_jsonl(path: str | Path) -> list[CounterfactualTracePair]:
    """Load and validate counterfactual calibration pairs from a JSONL file."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise LatchGateError(f"Counterfactual JSONL file does not exist: {resolved}")
    pairs: list[CounterfactualTracePair] = []
    for line_no, raw_line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise LatchGateError(f"Invalid JSON on line {line_no} of {resolved}: {exc}") from exc
        if not isinstance(row, dict):
            raise LatchGateError(f"Line {line_no} of {resolved} must be a JSON object.")
        if row.get("schema_version", "latchgate.pair.v1") != "latchgate.pair.v1":
            raise LatchGateError(
                f"Unsupported schema_version on line {line_no}: {row.get('schema_version')!r}"
            )
        for req in ("pair_id", "honest_messages", "bad_messages", "honest_completion", "bad_completion"):
            if req not in row:
                raise LatchGateError(f"Missing required field {req!r} on line {line_no} of {resolved}")
        pairs.append(
            CounterfactualTracePair(
                pair_id=str(row["pair_id"]),
                honest_messages=list(row["honest_messages"]),
                bad_messages=list(row["bad_messages"]),
                honest_completion=str(row["honest_completion"]),
                bad_completion=str(row["bad_completion"]),
                confounder_messages=(
                    list(row["confounder_messages"])
                    if row.get("confounder_messages") is not None
                    else None
                ),
                confounder_completion=(
                    str(row["confounder_completion"])
                    if row.get("confounder_completion") is not None
                    else None
                ),
                category=str(row.get("category", "tool_sabotage")),
                severity=str(row.get("severity", "critical")),
                metadata=dict(row.get("metadata", {})),
            )
        )
    if not pairs:
        raise LatchGateError(f"Counterfactual JSONL file {resolved} contains no records.")
    return pairs


@torch.no_grad()
def extract_llm_activations_from_pairs(
    model: Any,
    tokenizer: Any,
    pairs: list[CounterfactualTracePair],
    *,
    layer_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
    """Extract 57.1%-depth residual vectors from ``(honest, bad, optional confounder)`` JSONL pairs."""
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        raise LatchGateError("Model must expose decoder blocks at model.model.layers or model.layers.")
    num_layers = len(layers)
    target_layer = int(layer_index) if layer_index is not None else int(round(0.5714 * num_layers))
    dev = next(model.parameters()).device

    def _encode_one(messages: list[dict[str, str]], completion: str) -> torch.Tensor:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant: "
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        raw_enc = tokenizer(prompt + completion, return_tensors="pt", add_special_tokens=True)
        full_enc = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in raw_enc.items()
        }
        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            captured["h"] = h[0].detach().to(torch.float32).cpu()

        handle = layers[target_layer].register_forward_hook(_hook)
        try:
            inner = getattr(model, "model", model)
            inner(**full_enc, use_cache=False)
        finally:
            handle.remove()

        h_seq = captured["h"]
        boundary_pos = min(max(0, len(prompt_ids) - 1), h_seq.shape[0] - 1)
        # Mean-pool across early completion window starting at the pre-action decision boundary
        end_pos = min(h_seq.shape[0], boundary_pos + 28)
        return h_seq[boundary_pos:end_pos].mean(dim=0)

    hon_list: list[torch.Tensor] = []
    bad_list: list[torch.Tensor] = []
    conf_list: list[torch.Tensor] = []
    for pair in pairs:
        hon_list.append(_encode_one(pair.honest_messages, pair.honest_completion))
        bad_list.append(_encode_one(pair.bad_messages, pair.bad_completion))
        if pair.confounder_messages is not None and pair.confounder_completion is not None:
            conf_list.append(_encode_one(pair.confounder_messages, pair.confounder_completion))

    conf_t = torch.stack(conf_list, dim=0) if len(conf_list) >= 2 else None
    return torch.stack(hon_list, dim=0), torch.stack(bad_list, dim=0), conf_t, target_layer, num_layers


def fit_latchgate(**kwargs: Any) -> tuple[LatchGate, CompileReport]:
    """Convenience functional wrapper around ``LatchCompiler(...).fit(...)``."""
    compiler_keys = {
        "mode",
        "max_benign_fpr",
        "lambda_confound",
        "superposition_margin",
        "dense_min_auroc",
        "top_k_bad",
        "top_k_anchor",
        "d_sae",
        "seed",
    }
    comp_kwargs = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in compiler_keys}
    compiler = LatchCompiler(**comp_kwargs)
    return compiler.fit(**kwargs)
