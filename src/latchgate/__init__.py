"""LatchGate: Zero-Decode Circuit-Breaker Compiler and Runtime."""

from __future__ import annotations

__version__ = "0.1.2"

from .compiler import (
    AdaptiveRouteDecision,
    CompileReport,
    CounterfactualTracePair,
    LatchCompiler,
    extract_llm_activations_from_pairs,
    fit_latchgate,
    fit_manifold_steering_direction,
    load_counterfactual_jsonl,
)
from .equip import agent_prompt, build_skill_markdown, equip_project
from .exceptions import EarlyAbortRollout, LatchGateError
from .format import (
    OFFICIAL_PACKS,
    LatchDecision,
    LatchGate,
    PretrainedPackInfo,
    list_pretrained_packs,
)
from .mcp_server import dispatch_tool_call, handle_jsonrpc_message, serve_mcp_stdio
from .runtime.diffusion import (
    CosmosLatchFirewall,
    CrossAttentionSubjectMask,
    DiffusersLatchCallback,
    compute_foreground_spatial_weights,
    shield_value_critic,
)
from .runtime.llm import (
    LLMTelemetry,
    SGLangLatchHook,
    TransformersLatchHook,
    VLLMLatchEngine,
)
from .sae import (
    ActivationReplayBuffer,
    JumpReLUSAE,
    ReplayBufferBudget,
    TimestepStandardizer,
    compute_replay_buffer_budget,
    compute_wsae_channel_weights,
    load_base_sae,
    train_jumprelu_sae,
)
from .verify import recommend_guardrail, verify_gate

__all__ = [
    "__version__",
    "ActivationReplayBuffer",
    "AdaptiveRouteDecision",
    "CompileReport",
    "CounterfactualTracePair",
    "CosmosLatchFirewall",
    "CrossAttentionSubjectMask",
    "DiffusersLatchCallback",
    "EarlyAbortRollout",
    "JumpReLUSAE",
    "LLMTelemetry",
    "LatchCompiler",
    "LatchDecision",
    "LatchGate",
    "LatchGateError",
    "OFFICIAL_PACKS",
    "PretrainedPackInfo",
    "ReplayBufferBudget",
    "SGLangLatchHook",
    "TimestepStandardizer",
    "TransformersLatchHook",
    "VLLMLatchEngine",
    "agent_prompt",
    "build_skill_markdown",
    "compute_foreground_spatial_weights",
    "compute_replay_buffer_budget",
    "compute_wsae_channel_weights",
    "dispatch_tool_call",
    "equip_project",
    "extract_llm_activations_from_pairs",
    "fit_latchgate",
    "fit_manifold_steering_direction",
    "handle_jsonrpc_message",
    "list_pretrained_packs",
    "load_base_sae",
    "load_counterfactual_jsonl",
    "recommend_guardrail",
    "serve_mcp_stdio",
    "shield_value_critic",
    "train_jumprelu_sae",
    "verify_gate",
]
