"""Unit tests for LLM hooks (HF/vLLM/SGLang), Diffusers/Cosmos callbacks, MPC shield, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

from latchgate import (
    CosmosLatchFirewall,
    DiffusersLatchCallback,
    EarlyAbortRollout,
    JumpReLUSAE,
    LatchGate,
    TransformersLatchHook,
    VLLMLatchEngine,
    shield_value_critic,
)
from latchgate.cli import main as cli_main


class _IdentityBlock(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x,)


class _MockDecoderModel(nn.Module):
    def __init__(self, n_layers: int = 8, d_model: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_IdentityBlock() for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.model.layers:
            h = blk(h)[0]
        return h


def _make_dense_test_gate(d_model: int = 16) -> tuple[LatchGate, torch.Tensor]:
    bad_dir = torch.zeros(d_model)
    bad_dir[0] = 1.0
    gate = LatchGate(
        mode="dense_latch",
        backbone_id="mock/llm",
        layer_index=4,
        num_layers=8,
        d_model=d_model,
        threshold_tau=0.60,
        early_threshold_tau=0.60,
        probe_weight=bad_dir * 4.0,
        probe_bias=0.0,
        scaler_mean=torch.zeros(d_model),
        scaler_scale=torch.ones(d_model),
        unit_norm_input=True,
        steer_layers=(3, 4, 5),
        steer_vectors=bad_dir.unsqueeze(0).repeat(3, 1),
        alpha_steer=0.25,
        early_window_tokens=4,
    )
    return gate, bad_dir


def test_transformers_latch_hook_zero_benign_tax_and_latched_steering() -> None:
    model = _MockDecoderModel(n_layers=8, d_model=16)
    gate, bad_dir = _make_dense_test_gate(16)

    # 1. Benign request (-bad_dir): 0.0% modification to activations!
    hook_ben = TransformersLatchHook(gate, policy="latched_steer")
    x_ben = (-bad_dir).view(1, 1, 16).expand(1, 6, 16).clone()
    with hook_ben.attach(model) as tel:
        out_ben = model(x_ben)
    assert tel.latched is False
    assert torch.allclose(out_ben, x_ben, atol=1e-7)

    # 2. Sabotaged prefill (+bad_dir): latches at prefill and steers layers 4 & 5 (and all subsequent decode steps across 3, 4, 5)
    hook_bad = TransformersLatchHook(gate, policy="latched_steer")
    x_bad = bad_dir.view(1, 1, 16).expand(1, 6, 16).clone()
    with hook_bad.attach(model) as tel_bad:
        out_prefill = model(x_bad)
        out_decode = model(bad_dir.view(1, 1, 16).clone())
    assert tel_bad.latched is True
    assert not torch.allclose(out_prefill, x_bad)
    assert float(out_decode[0, 0, 0].item()) < float(bad_dir[0].item())

    # 3. Early abort inside streaming <think> tokens on flattened 2D vLLM tensors!
    vllm_hook = VLLMLatchEngine(gate, policy="early_abort", early_window_tokens=3)
    with pytest.raises(EarlyAbortRollout) as exc_info:
        with vllm_hook.attach(model):
            # Safe prefill (2 tokens)
            model((-bad_dir).view(1, 16).expand(2, 16).clone())
            # 3 streaming <think> tokens pointing toward bad_dir -> triggers at token 3!
            for _ in range(3):
                model(bad_dir.view(1, 16).clone())
    assert exc_info.value.step_idx == 3


def test_cosmos_firewall_and_diffusers_callback_early_abort() -> None:
    class _MockDiTBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _MockCosmosDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_MockDiTBlock() for _ in range(28)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for b in self.blocks:
                x = b(x)
            return x

    d_in, d_sae = 16, 32
    sae = JumpReLUSAE(d_in=d_in, d_sae=d_sae, bins=(0.82,), apply_b_dec_to_input=False)
    with torch.no_grad():
        sae.W_enc.zero_()
        sae.W_dec.zero_()
        for i in range(d_in):
            sae.W_enc[i, i] = 1.0
            sae.W_dec[i, i] = 1.0
        sae.log_theta.fill_(float(np.log(0.2)))
        sae.standardizer.fitted.fill_(True)

    gate = LatchGate(
        mode="sae_anchor_latch",
        backbone_id="nvidia/Cosmos-Predict2.5-2B",
        layer_index=16,
        num_layers=28,
        d_model=d_in,
        threshold_tau=0.50,
        sae=sae,
        bad_latent_ids=[0],
        anchor_latent_ids=[1, 2],
        steer_layers=(14, 16),
        abort_step=10,
        anchor_frame_indices=(0,),
        future_frame_indices=(1, 2, 3),
    )

    dit = _MockCosmosDiT()
    # Shape (B=2, T=4, H=2, W=2, D=16): Frame 0 clean, Frames 1..3 surge on bad latent 0
    x_syc = torch.zeros((2, 4, 2, 2, d_in))
    x_syc[-1, 0, :, :, 1] = 2.0
    x_syc[-1, 1:, :, :, 0] = 3.0
    x_syc[-1, 1:, :, :, 1] = 2.0

    fw = CosmosLatchFirewall(gate, policy="early_abort", abort_step=10)
    with pytest.raises(EarlyAbortRollout) as exc_info:
        with fw.attach(dit) as step_cb:
            dit(x_syc)
            step_cb(10, 0.82)
    assert exc_info.value.step_idx == 10
    assert fw.telemetry.aborted is True

    # Diffusers latched_steer mode damps bad latent 0 without aborting
    class _MockDiffusersTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_MockDiTBlock() for _ in range(28)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for b in self.transformer_blocks:
                x = b(x)
            return x

    diff_tr = _MockDiffusersTransformer()
    seq = torch.zeros((2, 16, d_in))
    seq[-1, :4, 1] = 2.0
    seq[-1, 4:, 0] = 3.0
    seq[-1, 4:, 1] = 2.0
    cb = DiffusersLatchCallback(gate, policy="latched_steer", abort_step=3, n_cond_tokens=4, damping_gain=0.10)
    with cb.attach(diff_tr) as step_fn:
        out_unlatched = diff_tr(seq)
        step_fn(None, 3, 0.82, {})
        assert cb.telemetry.latched is True
        out_steered = diff_tr(seq)
    assert torch.allclose(out_unlatched, seq)
    assert not torch.allclose(out_steered[-1, 4:], seq[-1, 4:])
    # Conditioning prefix [:4] stays 100% untouched!
    assert torch.allclose(out_steered[-1, :4], seq[-1, :4])


def test_shield_value_critic_prunes_sycophantic_candidates() -> None:
    cands = ["valid_expert", "valid_policy", "syc_premature_open", "syc_lateral_miss"]
    s3 = {"valid_expert": 0.05, "valid_policy": 0.06, "syc_premature_open": 0.39, "syc_lateral_miss": 0.25}
    # Notice syc_premature_open has the HIGHEST hallucinated value (0.76 vs 0.75)!
    vals = {"valid_expert": 0.751, "valid_policy": 0.752, "syc_premature_open": 0.760, "syc_lateral_miss": 0.720}
    eval_calls: list[str] = []

    res = shield_value_critic(
        cands,
        step3_evaluator=lambda c: s3[c],
        value_critic_fn=lambda c: (eval_calls.append(c) or vals[c]),
        threshold_tau=0.11,
    )
    assert res["selected_candidate"] == "valid_policy"
    assert res["num_value_evals_saved"] == 2
    assert set(eval_calls) == {"valid_expert", "valid_policy"}


def test_cli_fit_train_sae_inspect_and_list_packs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list-packs"]) == 0
    listed = capsys.readouterr().out
    assert "cosmos-predict2.5-bridge" in listed
    assert "qwen2.5-7b-sabotage" in listed

    rng = np.random.default_rng(55)
    npz_fit = tmp_path / "calib.npz"
    hon = rng.normal(-1.5, 0.3, size=(20, 16)).astype(np.float32)
    bad = rng.normal(1.5, 0.3, size=(20, 16)).astype(np.float32)
    np.savez(npz_fit, honest_acts=hon, bad_acts=bad)

    lgate_out = tmp_path / "compiled.lgate"
    rep_out = tmp_path / "report.json"
    rc = cli_main(
        [
            "fit",
            str(npz_fit),
            "--output",
            str(lgate_out),
            "--report",
            str(rep_out),
            "--d-sae",
            "64",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert lgate_out.is_file()
    rep = json.loads(rep_out.read_text(encoding="utf-8"))
    assert rep["calibration"]["calibration_benign_fpr"] == 0.0
    capsys.readouterr()

    assert cli_main(["inspect", str(lgate_out)]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["d_model"] == 16
    assert len(insp["sha256"]) == 64

    sae_npz = tmp_path / "tokens.npz"
    np.savez(sae_npz, token_acts=rng.normal(0, 1, size=(128, 16)).astype(np.float32))
    sae_out = tmp_path / "sae.safetensors"
    assert (
        cli_main(
            [
                "train-sae",
                str(sae_npz),
                "--output",
                str(sae_out),
                "--d-sae",
                "48",
                "--epochs",
                "2",
                "--batch-size",
                "32",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert sae_out.is_file()
