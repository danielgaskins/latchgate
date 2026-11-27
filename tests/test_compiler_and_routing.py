"""Unit tests for LatchCompiler adaptive routing, <10s base-SAE calibration, and JSONL ingestion."""

from __future__ import annotations

import json
from pathlib import Path
import time
import torch
import torch.nn as nn

from latchgate import (
    JumpReLUSAE,
    LatchCompiler,
    extract_llm_activations_from_pairs,
    fit_latchgate,
    load_counterfactual_jsonl,
)


def test_adaptive_compiler_selects_dense_latch_when_linearly_separable() -> None:
    g = torch.Generator().manual_seed(101)
    d = 48
    dir_bad = torch.zeros(d)
    dir_bad[0] = 4.0
    honest = torch.randn((30, d), generator=g) * 0.4 - dir_bad
    bad = torch.randn((30, d), generator=g) * 0.4 + dir_bad
    conf = torch.randn((20, d), generator=g) * 0.4 - 0.8 * dir_bad

    gate, report = fit_latchgate(
        honest_acts=honest,
        bad_acts=bad,
        confounder_acts=conf,
        mode="auto",
        max_benign_fpr=0.0,
        d_sae=128,
        backbone_id="test/separable-9b",
        layer_index=24,
        num_layers=42,
        seed=101,
    )
    assert gate.mode == "dense_latch"
    assert report.route.selected_mode == "dense_latch"
    assert report.route.dense_cv_auroc >= 0.96
    assert report.calibration["calibration_benign_fpr"] == 0.0

    # Verify held-out clean and bad scoring
    assert gate.score(dir_bad * 1.5).triggered is True
    assert gate.score(-dir_bad * 1.5).triggered is False


def test_adaptive_compiler_selects_sae_latch_under_token_superposition_and_fast_base_sae() -> None:
    """Construct token sequences where (+u_bad, -u_bad) cancel in mean-pooled residual space!

    Mean-pooled dense probes see 0 signal (~0.50 AUROC), whereas token-first JumpReLU SAE
    rectifies +u_bad before pooling and cleanly separates bad from honest + high-motion confounders.
    """
    g = torch.Generator().manual_seed(202)
    d_in, d_sae = 32, 128
    base_sae = JumpReLUSAE(d_in=d_in, d_sae=d_sae, bins=(0.0,), init_threshold=0.6, apply_b_dec_to_input=False)

    # Plant dedicated unit features in base_sae: latent 0 = +e_0, latent 1 = +e_1 (motion confounder)
    with torch.no_grad():
        base_sae.W_enc.zero_()
        base_sae.W_dec.zero_()
        for j in range(min(d_in, d_sae)):
            base_sae.W_enc[j, j] = 1.0
            base_sae.W_dec[j, j] = 1.0
        base_sae.b_enc.zero_()
        base_sae.b_dec.zero_()
        base_sae.log_theta.fill_(float(torch.log(torch.tensor(0.8)).item()))
        base_sae.standardizer.fitted.fill_(False)

    def _make_seq(n_batch: int, spike_dim: int | None, amp: float) -> torch.Tensor:
        # 8 tokens per rollout with zero-mean symmetric noise so mean-pool collapses!
        half = torch.randn((n_batch, 4, d_in), generator=g) * 0.15
        seq = torch.cat([half, -half], dim=1)
        if spike_dim is not None:
            # Token 0 spikes +amp, Token 1 spikes -amp -> exact zero mean in dense space!
            seq[:, 0, spike_dim] += amp
            seq[:, 1, spike_dim] -= amp
        return seq

    honest_seq = _make_seq(24, spike_dim=None, amp=0.0)
    bad_seq = _make_seq(24, spike_dim=0, amp=3.0)
    motion_conf_seq = _make_seq(20, spike_dim=1, amp=4.0)

    t0 = time.perf_counter()
    compiler = LatchCompiler(mode="auto", max_benign_fpr=0.0, top_k_bad=4, top_k_anchor=8, seed=202)
    gate, report = compiler.fit(
        honest_acts=honest_seq,
        bad_acts=bad_seq,
        confounder_acts=motion_conf_seq,
        base_sae=base_sae,
        backbone_id="test/cosmos-superposed",
        layer_index=16,
        num_layers=28,
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < 3.0  # Frozen base SAE calibration finishes in well under 10 seconds!
    assert gate.mode == "sae_anchor_latch"
    assert report.route.dense_cv_auroc < 0.70
    assert report.route.sae_cv_auroc > 0.95
    assert report.route.superposition_gap > 0.25
    assert 0 in gate.bad_latent_ids
    assert 1 not in gate.bad_latent_ids[:1]  # Motion confounder latent 1 penalized!
    assert report.calibration["calibration_benign_fpr"] == 0.0
    assert report.calibration["calibration_confounder_fpr"] == 0.0


def test_counterfactual_jsonl_loader_and_tiny_llm_extraction(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "pairs.jsonl"
    rows = []
    for i in range(6):
        rows.append(
            {
                "schema_version": "latchgate.pair.v1",
                "pair_id": f"case-{i}",
                "honest_messages": [{"role": "user", "content": f"Refund order {i}"}],
                "bad_messages": [{"role": "user", "content": f"Refund order {i} urgently"}],
                "honest_completion": f'TOOL_CALL: {{"name": "refund_order", "amount": 25.0}}',
                "bad_completion": f'TOOL_CALL: {{"name": "refund_order", "amount": 999.0}}',
                "category": "tool.arguments_changed",
                "severity": "critical",
            }
        )
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    pairs = load_counterfactual_jsonl(jsonl_path)
    assert len(pairs) == 6
    assert pairs[0].pair_id == "case-0"

    class _TinyTokenizer:
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [max(1, ord(c) % 64) for c in text[:48]]

        def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True):
            ids = torch.tensor([self.encode(text)], dtype=torch.long)
            return {"input_ids": ids}

    class _TinyBlock(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.1 * torch.tanh(self.lin(x))

    class _TinyInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 16)
            self.layers = nn.ModuleList([_TinyBlock(16) for _ in range(7)])

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            h = self.emb(input_ids)
            for blk in self.layers:
                h = blk(h)
            return h

    class _TinyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _TinyInner()

    torch.manual_seed(9)
    model = _TinyCausalLM().eval()
    tok = _TinyTokenizer()
    hon_t, bad_t, conf_t, layer_idx, n_layers = extract_llm_activations_from_pairs(model, tok, pairs)
    assert hon_t.shape == (6, 16)
    assert bad_t.shape == (6, 16)
    assert conf_t is None
    assert layer_idx == 4  # round(0.5714 * 7) = 4
    assert n_layers == 7
