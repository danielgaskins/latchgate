"""Drop-in zero-decode runtime interceptors for LLMs, Video DiTs, and Embodied World Models."""

from __future__ import annotations

from .diffusion import (
    CosmosLatchFirewall,
    CrossAttentionSubjectMask,
    DiffusersLatchCallback,
    compute_foreground_spatial_weights,
    shield_value_critic,
)
from .llm import (
    LLMTelemetry,
    SGLangLatchHook,
    TransformersLatchHook,
    VLLMLatchEngine,
)

__all__ = [
    "CosmosLatchFirewall",
    "CrossAttentionSubjectMask",
    "DiffusersLatchCallback",
    "LLMTelemetry",
    "SGLangLatchHook",
    "TransformersLatchHook",
    "VLLMLatchEngine",
    "compute_foreground_spatial_weights",
    "shield_value_critic",
]
