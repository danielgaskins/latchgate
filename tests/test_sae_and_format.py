"""Unit tests for TimestepStandardizer, JumpReLUSAE, Buffer-Replay Sizing, WSAE, and .lgate format."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from latchgate import (
    ActivationReplayBuffer,
    JumpReLUSAE,
    LatchGate,
    LatchGateError,
    TimestepStandardizer,
    compute_replay_buffer_budget,
    compute_wsae_channel_weights,
    load_base_sae,
    train_jumprelu_sae,
)


def test_timestep_standardizer_per_bin_normalization() -> None:
    g = torch.Generator().manual_seed(7)
    bins = (0.90, 0.50, 0.20)
    std = TimestepStandardizer(bins=bins, hidden_dim=32)
    acts_b0 = torch.randn((64, 32), generator=g) * 4.0 + 10.0
    acts_b1 = torch.randn((64, 32), generator=g) * 0.5 - 6.0
    acts_b2 = torch.randn((64, 32), generator=g) * 2.0 + 1.0
    acts = torch.cat([acts_b0, acts_b1, acts_b2], dim=0)
    b_idx = torch.tensor([0] * 64 + [1] * 64 + [2] * 64, dtype=torch.long)

    std.fit(acts, b_idx)
    assert bool(std.fitted.item()) is True
    assert int(std.nearest_bin_idx(0.88).item()) == 0
    assert int(std.nearest_bin_idx(0.49).item()) == 1

    normed0 = std.normalize(acts_b0, 0)
    assert torch.allclose(normed0.mean(dim=0), torch.zeros(32), atol=1e-4)
    assert torch.allclose(normed0.std(dim=0, unbiased=False), torch.ones(32), atol=1e-3)
    restored0 = std.denormalize(normed0, 0)
    assert torch.allclose(restored0, acts_b0, atol=1e-3)


def test_token_first_jumprelu_pooling_differs_from_mean_first() -> None:
    """Verify E[JumpReLU(h)] != JumpReLU(E[h]) when token signs cancel in residual space."""
    sae = JumpReLUSAE(d_in=16, d_sae=64, bins=(0.0,), init_threshold=0.25)
    # Construct two tokens (+v, -v) whose mean is identically zero
    v = torch.ones((1, 16), dtype=torch.float32) * 2.5
    tokens = torch.cat([v, -v], dim=0)
    mean_first = sae.encode(tokens.mean(dim=0, keepdim=True)).squeeze(0)
    token_first = sae.encode_tokens_then_pool(tokens)
    assert float(mean_first.sum().item()) == pytest.approx(0.0, abs=1e-5)
    assert float(token_first.sum().item()) > 0.1


def test_replay_buffer_budget_and_ring_sampling() -> None:
    budget = compute_replay_buffer_budget(
        d_in=2048,
        d_sae=16384,
        tokens_per_rollout=512,
        batch_size=1024,
        max_buffer_mb=512.0,
    )
    assert budget.buffer_tokens >= 65536
    assert budget.buffer_tokens % 1024 == 0
    assert 2 <= budget.replay_factor <= 8

    rb = ActivationReplayBuffer(capacity_tokens=128, d_in=8, seed=11)
    rb.push(torch.ones((80, 8)), torch.zeros(80, dtype=torch.long))
    rb.push(torch.full((90, 8), 2.0), torch.ones(90, dtype=torch.long))
    assert rb.size == 128
    batch_x, batch_b = rb.sample_batch(32)
    assert batch_x.shape == (32, 8)
    assert batch_b.shape == (32,)


def test_wsae_confounder_reweighting_and_sae_training(tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(21)
    n, d = 512, 24
    # Channels 0..3 have huge confounder variance; channels 4..7 hold subtle task signal
    base = torch.randn((n, d), generator=g)
    conf = torch.randn((128, d), generator=g)
    conf[:, :4] *= 8.0
    weights = compute_wsae_channel_weights(base, conf, gamma=0.5)
    assert weights.shape == (d,)
    assert float(weights.mean().item()) == pytest.approx(1.0, abs=1e-4)
    assert float(weights[:4].mean().item()) < float(weights[4:8].mean().item())

    sae, stats = train_jumprelu_sae(
        token_acts=base,
        confounder_acts=conf,
        d_sae=96,
        epochs=4,
        batch_size=128,
        device="cpu",
        seed=21,
    )
    assert stats["num_tokens_trained"] == n
    assert stats["live_dictionary_fraction"] > 0.25

    st_path = sae.save_safetensors(tmp_path / "trained_sae.safetensors")
    reloaded = load_base_sae(st_path)
    x_probe = base[:8]
    assert torch.allclose(sae.encode(x_probe), reloaded.encode(x_probe), atol=1e-2)


def test_load_gemma_scope_npz_base_sae(tmp_path: Path) -> None:
    npz_path = tmp_path / "params.npz"
    rng = np.random.default_rng(3)
    np.savez(
        npz_path,
        W_enc=rng.normal(0, 0.2, size=(16, 48)).astype(np.float32),
        W_dec=rng.normal(0, 0.2, size=(48, 16)).astype(np.float32),
        b_enc=np.zeros(48, dtype=np.float32),
        b_dec=np.ones(16, dtype=np.float32) * 0.5,
        threshold=np.full(48, 0.2, dtype=np.float32),
    )
    sae = load_base_sae(npz_path)
    assert sae.apply_b_dec_to_input is False
    out = sae.encode(torch.ones((4, 16)))
    assert out.shape == (4, 48)


def test_lgate_roundtrip_dense_and_sae_modes(tmp_path: Path) -> None:
    # 1. Dense Latch roundtrip
    w = torch.randn(32)
    sv = torch.randn(2, 32)
    dense_gate = LatchGate(
        mode="dense_latch",
        backbone_id="test/llm-7b",
        layer_index=16,
        num_layers=28,
        d_model=32,
        threshold_tau=0.52,
        early_threshold_tau=0.48,
        probe_weight=w,
        probe_bias=-0.15,
        scaler_mean=torch.zeros(32),
        scaler_scale=torch.ones(32),
        steer_layers=(14, 16),
        steer_vectors=sv,
        alpha_steer=0.25,
        metadata={"suite": "unit"},
    )
    dense_file = dense_gate.save(tmp_path / "dense.lgate")
    loaded_dense = LatchGate.load(dense_file)
    x = torch.randn(32)
    d1 = dense_gate.score(x)
    d2 = loaded_dense.score(x)
    assert d1.score == pytest.approx(d2.score, abs=1e-5)
    assert d1.triggered == d2.triggered
    assert loaded_dense.steer_layers == (14, 16)

    # 2. SAE Anchor Latch roundtrip
    sae = JumpReLUSAE(d_in=24, d_sae=64, bins=(0.82, 0.54))
    sae.standardizer.fit(torch.randn(64, 24), torch.tensor([0] * 32 + [1] * 32))
    sae_gate = LatchGate(
        mode="sae_anchor_latch",
        backbone_id="test/cosmos-2b",
        layer_index=16,
        num_layers=28,
        d_model=24,
        threshold_tau=0.14,
        per_suite_thresholds={"libero_spatial": 0.112},
        sae=sae,
        bad_latent_ids=[1, 5, 9],
        anchor_latent_ids=[2, 4, 6, 8],
        top_k_instance_anchor=8,
        abort_step=10,
    )
    sae_file = sae_gate.save(tmp_path / "sae.lgate")
    loaded_sae = LatchGate.load(sae_file)
    anc = torch.randn(12, 24)
    fut = torch.randn(12, 24)
    s1 = sae_gate.score(fut, anchor_states=anc, timestep=0.82, suite="libero_spatial")
    s2 = loaded_sae.score(fut, anchor_states=anc, timestep=0.82, suite="libero_spatial")
    assert s1.threshold_tau == pytest.approx(0.112)
    assert s1.score == pytest.approx(s2.score, abs=1e-2)

    with pytest.raises(LatchGateError):
        LatchGate.load(tmp_path / "missing.lgate")
