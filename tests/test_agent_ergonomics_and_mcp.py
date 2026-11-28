"""Tests for agent ergonomics: recommend_guardrail, verify_gate, equip_project, CLI --json, and MCP stdio server."""

from __future__ import annotations

import io
import json
from pathlib import Path
import numpy as np
import torch

from latchgate import (
    JumpReLUSAE,
    LatchCompiler,
    LatchGate,
    equip_project,
    recommend_guardrail,
    serve_mcp_stdio,
    verify_gate,
)
from latchgate.cli import main as cli_main


def test_recommend_guardrail_honest_routing() -> None:
    closed = recommend_guardrail(model_id="gpt-4o", failure_mode="hallucinated refund tool call")
    assert closed["regime"] == "closed_api"
    assert closed["latchgate_applicable"] is False
    assert "mendmark-evals" in closed["recommended_packages"]

    open_llm = recommend_guardrail(model_id="Qwen/Qwen2.5-7B-Instruct", failure_mode="503 fabrication")
    assert open_llm["regime"] == "open_weights_llm"
    assert open_llm["latchgate_applicable"] is True
    assert open_llm["recommended_pack"] == "qwen2.5-7b-sabotage"

    legal_llm = recommend_guardrail(model_id="Qwen/Qwen2.5-7B-Instruct", failure_mode="legal citation hallucination")
    assert legal_llm["regime"] == "open_weights_legal_llm"
    assert legal_llm["recommended_pack"] == "qwen2.5-7b-legal-citation"

    cosmos = recommend_guardrail(model_id="nvidia/Cosmos-Policy-LIBERO-Predict2-2B", failure_mode="missed grasp")
    assert cosmos["regime"] == "world_model_or_video_dit"
    assert cosmos["recommended_pack"] == "cosmos-policy-libero"


def test_verify_gate_dense_and_sae(tmp_path: Path) -> None:
    rng = torch.Generator().manual_seed(101)
    d_model = 32
    axis = torch.randn(d_model, generator=rng)
    axis = axis / axis.norm()
    hon = 0.25 * torch.randn(40, d_model, generator=rng) - 1.8 * axis
    bad = 0.25 * torch.randn(40, d_model, generator=rng) + 1.8 * axis

    dense_gate, _ = LatchCompiler(mode="dense", max_benign_fpr=0.0, seed=7).fit(
        honest_acts=hon, bad_acts=bad, backbone_id="unit-llm", layer_index=8, num_layers=14
    )
    dense_path = dense_gate.save(tmp_path / "dense.lgate")
    rep_dense = verify_gate(dense_path, n_samples=12)
    assert rep_dense["passed"] is True
    assert rep_dense["benign_false_positive_rate"] == 0.0
    assert rep_dense["synthetic_bad_recall"] == 1.0

    # Also verify SAE anchor latch mode
    sae = JumpReLUSAE(d_in=16, d_sae=64, bins=(0.0, 0.7))
    sae.standardizer.fit(torch.randn(128, 16, generator=rng), torch.zeros(128, dtype=torch.long))
    sae_gate = LatchGate(
        mode="sae_anchor_latch",
        backbone_id="unit-dit",
        layer_index=16,
        num_layers=28,
        d_model=16,
        threshold_tau=0.5,
        sae=sae,
        bad_latent_ids=[0, 1, 2],
        anchor_latent_ids=[3, 4, 5],
    )
    sae_path = sae_gate.save(tmp_path / "sae.lgate")
    rep_sae = verify_gate(sae_path, n_samples=8)
    assert rep_sae["passed"] is True
    assert rep_sae["benign_false_positive_rate"] == 0.0


def test_equip_and_cli_json(tmp_path: Path, capsys) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["vllm>=0.6"]\n', encoding="utf-8")
    (tmp_path / ".claude").mkdir()

    rc = cli_main(["equip", str(tmp_path), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "vllm" in out["runtimes"]
    assert "claude-code" in out["agent_hosts"]
    assert (tmp_path / ".latchgate" / "mcp.json").is_file()
    assert (tmp_path / ".claude" / "skills" / "latchgate" / "SKILL.md").is_file()

    # Idempotent re-run leaves files unchanged
    res2 = equip_project(tmp_path)
    assert res2["created"] == []
    assert len(res2["unchanged"]) >= 4

    rc_lp = cli_main(["list-packs", "--json"])
    assert rc_lp == 0
    lp_json = json.loads(capsys.readouterr().out)
    assert lp_json["huggingface_repo"] == "danielgaskins/latchgate-packs"
    assert len(lp_json["packs"]) == 10

    rc_rec = cli_main(["recommend", "--model", "claude-3-7-sonnet", "--json"])
    assert rc_rec == 0
    rec_json = json.loads(capsys.readouterr().out)
    assert rec_json["latchgate_applicable"] is False


def test_mcp_stdio_jsonrpc_newline_and_framed(tmp_path: Path) -> None:
    npz_path = tmp_path / "pairs.npz"
    rng = np.random.default_rng(19)
    axis = rng.standard_normal(24).astype(np.float32)
    hon = (0.2 * rng.standard_normal((32, 24)) - 2.0 * axis).astype(np.float32)
    bad = (0.2 * rng.standard_normal((32, 24)) + 2.0 * axis).astype(np.float32)
    np.savez(npz_path, honest_acts=hon, bad_acts=bad)
    out_lgate = tmp_path / "mcp_compiled.lgate"

    # 1. Newline-delimited JSON-RPC session
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "compile_gate_from_npz",
                "arguments": {"input_npz": str(npz_path), "output_lgate": str(out_lgate), "mode": "dense"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "verify_gate", "arguments": {"target": str(out_lgate), "n_samples": 8}},
        },
    ]
    stdin_buf = io.BytesIO(("\n".join(json.dumps(r) for r in requests) + "\n").encode("utf-8"))
    stdout_buf = io.BytesIO()
    assert serve_mcp_stdio(stdin=stdin_buf, stdout=stdout_buf) == 0

    lines = [json.loads(line) for line in stdout_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert len(lines) == 4  # notification produced no response
    assert lines[0]["result"]["serverInfo"]["name"] == "latchgate"
    assert len(lines[1]["result"]["tools"]) == 5
    assert lines[2]["result"]["isError"] is False
    assert out_lgate.is_file()
    assert lines[3]["result"]["structuredContent"]["passed"] is True

    # 2. Content-Length framed JSON-RPC message
    ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
    framed_in = io.BytesIO(f"Content-Length: {len(ping_bytes)}\r\n\r\n".encode("ascii") + ping_bytes)
    framed_out = io.BytesIO()
    assert serve_mcp_stdio(stdin=framed_in, stdout=framed_out) == 0
    raw_reply = framed_out.getvalue()
    assert raw_reply.startswith(b"Content-Length:")
    body = json.loads(raw_reply.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
    assert body["id"] == 99
