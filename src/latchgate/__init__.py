"""LatchGate: Zero-Decode Circuit-Breaker Compiler and Runtime."""

from __future__ import annotations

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
from .exceptions import EarlyAbortRollout, LatchGateError
from .format import (
    OFFICIAL_PACKS,
    LatchDecision,
    LatchGate,
    PretrainedPackInfo,
    list_pretrained_packs,
)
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

__version__ = "0.1.0"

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
    "compute_foreground_spatial_weights",
    "compute_replay_buffer_budget",
    "compute_wsae_channel_weights",
    "extract_llm_activations_from_pairs",
    "fit_latchgate",
    "fit_manifold_steering_direction",
    "list_pretrained_packs",
    "load_base_sae",
    "load_counterfactual_jsonl",
    "shield_value_critic",
    "train_jumprelu_sae",
]
