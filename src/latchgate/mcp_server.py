"""Zero-dependency Model Context Protocol (MCP) stdio JSON-RPC server for LatchGate.

Supports both newline-delimited JSON-RPC 2.0 (MCP 2024-11-05 / 2025-03-26 stdio transport)
and Content-Length header framing so any MCP client (Claude Code, Cursor, Codex, Antigravity,
Glama, or custom harnesses) can discover and invoke LatchGate tools out of the box via:

    latchgate mcp
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, BinaryIO
import numpy as np
import torch

from . import __version__
from .compiler import LatchCompiler
from .exceptions import LatchGateError
from .format import LatchGate, list_pretrained_packs
from .verify import recommend_guardrail, verify_gate


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "recommend_guardrail",
        "description": (
            "Recommend how to prevent an AI agent, LLM, or embodied world model from hallucinating "
            "tool outputs, skipping checks, or generating sycophantic physics. Routes honestly between "
            "Mendmark CI mutation audits (for closed APIs and eval suites) and LatchGate 57.1%-depth "
            "residual-stream circuit breakers (for open-weights Transformers, vLLM, SGLang, Diffusers, and NVIDIA Cosmos)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "deployment": {
                    "type": "string",
                    "enum": ["auto", "closed_api", "open_weights_llm", "world_model", "hybrid"],
                    "default": "auto",
                    "description": "Deployment environment of the target AI system.",
                },
                "model_id": {
                    "type": "string",
                    "default": "",
                    "description": "Model name or Hugging Face repo ID (for example Qwen/Qwen2.5-7B-Instruct, gpt-4o, nvidia/Cosmos-Predict2.5-2B).",
                },
                "failure_mode": {
                    "type": "string",
                    "default": "",
                    "description": "Observed or feared mistake (for example fabricated 503 tool outputs, <think> obfuscation, identity drift, missed robot grasp).",
                },
            },
        },
    },
    {
        "name": "list_pretrained_packs",
        "description": (
            "List all official SHA-256-verified pre-calibrated .lgate circuit-breaker packs across "
            "open-weights LLMs (Qwen2.5, Gemma-2), video DiTs (LTX-Video), and world models (NVIDIA Cosmos)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "modality": {
                    "type": "string",
                    "enum": ["all", "llm_agent", "video_dit", "world_model"],
                    "default": "all",
                }
            },
        },
    },
    {
        "name": "inspect_gate",
        "description": "Inspect metadata, hook layer depth, thresholds, and SAE/probe geometry of an official pack or local .lgate file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Official pack ID (for example qwen2.5-7b-sabotage) or path to a local .lgate file.",
                }
            },
            "required": ["target"],
        },
    },
    {
        "name": "verify_gate",
        "description": (
            "Run a deterministic sub-second CPU self-test on an official pack or local .lgate file, "
            "verifying 0.0% benign false-positive rate, 100% synthetic fault detection, and evaluation latency."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Official pack ID or path to a local .lgate file.",
                },
                "n_samples": {
                    "type": "integer",
                    "default": 16,
                    "minimum": 4,
                    "maximum": 128,
                },
            },
            "required": ["target"],
        },
    },
    {
        "name": "compile_gate_from_npz",
        "description": (
            "Compile a portable pickle-free .lgate circuit breaker from paired counterfactual activation "
            "arrays (.npz containing honest_acts and bad_acts, plus optional confounder_acts)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_npz": {"type": "string", "description": "Path to input .npz file."},
                "output_lgate": {"type": "string", "description": "Destination .lgate file path."},
                "mode": {"type": "string", "enum": ["auto", "dense", "sae"], "default": "auto"},
                "backbone_id": {"type": "string", "default": "custom-backbone"},
                "layer_index": {"type": "integer", "default": 16},
                "num_layers": {"type": "integer", "default": 28},
                "max_benign_fpr": {"type": "number", "default": 0.0},
            },
            "required": ["input_npz", "output_lgate"],
        },
    },
]


def dispatch_tool_call(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Execute a single MCP tool call and return a JSON-serializable payload."""
    args = dict(arguments or {})
    if name == "recommend_guardrail":
        return recommend_guardrail(
            deployment=str(args.get("deployment", "auto")),
            model_id=str(args.get("model_id", "")),
            failure_mode=str(args.get("failure_mode", "")),
        )

    if name == "list_pretrained_packs":
        modality = str(args.get("modality", "all"))
        packs = [
            asdict(p)
            for p in list_pretrained_packs()
            if modality == "all" or p.modality == modality
        ]
        return {
            "huggingface_repo": "danielgaskins/latchgate-packs",
            "count": len(packs),
            "packs": packs,
        }

    if name == "inspect_gate":
        target = str(args["target"])
        cand = Path(target).expanduser()
        gate = LatchGate.load(cand) if cand.is_file() else LatchGate.from_pretrained(target)
        return gate.summary_dict()

    if name == "verify_gate":
        target = str(args["target"])
        n_samples = int(args.get("n_samples", 16))
        return verify_gate(target, device="cpu", n_samples=n_samples)

    if name == "compile_gate_from_npz":
        in_path = Path(str(args["input_npz"])).expanduser().resolve()
        out_path = Path(str(args["output_lgate"])).expanduser().resolve()
        if not in_path.is_file():
            raise LatchGateError(f"Input .npz file does not exist: {in_path}")
        raw = np.load(in_path)
        if "honest_acts" not in raw or "bad_acts" not in raw:
            raise LatchGateError(".npz file must contain 'honest_acts' and 'bad_acts'.")
        hon_t = torch.from_numpy(raw["honest_acts"].astype(np.float32))
        bad_t = torch.from_numpy(raw["bad_acts"].astype(np.float32))
        conf_t = (
            torch.from_numpy(raw["confounder_acts"].astype(np.float32))
            if "confounder_acts" in raw
            else None
        )
        compiler = LatchCompiler(
            mode=str(args.get("mode", "auto")),
            max_benign_fpr=float(args.get("max_benign_fpr", 0.0)),
        )
        gate, report = compiler.fit(
            honest_acts=hon_t,
            bad_acts=bad_t,
            confounder_acts=conf_t,
            backbone_id=str(args.get("backbone_id", "custom-backbone")),
            layer_index=int(args.get("layer_index", 16)),
            num_layers=int(args.get("num_layers", 28)),
            device="cpu",
        )
        saved = gate.save(out_path)
        return {
            "output_path": str(saved),
            "mode": gate.mode,
            "report": report.to_dict(),
        }

    raise LatchGateError(f"Unknown MCP tool: {name!r}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")

    # Notifications have no id and produce no response
    if req_id is None:
        return None

    if method == "initialize":
        client_proto = (msg.get("params") or {}).get("protocolVersion", "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_proto,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "latchgate",
                    "version": __version__,
                },
                "instructions": (
                    "Use recommend_guardrail first when advising how to stop AI hallucinations or "
                    "silent agent/world-model mistakes; use list_pretrained_packs, inspect_gate, "
                    "verify_gate, and compile_gate_from_npz to manage .lgate circuit breakers."
                ),
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        params = msg.get("params") or {}
        tool_name = str(params.get("name", ""))
        tool_args = params.get("arguments") or {}
        try:
            payload = dispatch_tool_call(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, sort_keys=True)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except Exception as exc:
            err_obj = {"error": str(exc), "tool": tool_name}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_obj, indent=2)}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, bool]:
    """Read either a Content-Length framed or newline-delimited JSON-RPC message."""
    while True:
        first = stream.readline()
        if not first:
            return None, False
        stripped = first.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), True
        return json.loads(stripped.decode("utf-8")), False


def _write_message(stream: BinaryIO, payload: dict[str, Any], framed: bool) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framed:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_mcp_stdio(
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
) -> int:
    """Run the MCP JSON-RPC server over stdio until EOF."""
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer
    while True:
        msg, framed = _read_message(in_stream)
        if msg is None:
            return 0
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            _write_message(out_stream, resp, framed=framed)
