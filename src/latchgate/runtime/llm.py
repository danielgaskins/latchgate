"""Streaming LLM runtime hooks for Hugging Face Transformers, vLLM, and SGLang.

Supports three zero-compile policies at Layer ~57.1% depth:
1. ``monitor``: Records pre-action and streaming ``<think>`` commitment scores at 0% intervention.
2. ``early_abort``: Raises ``EarlyAbortRollout`` the moment the gate score crosses ``tau`` inside
   ``<think>`` (e.g., 28 tokens in, 30+ tokens before a sabotaged ``TOOL_CALL:`` is emitted).
3. ``latched_steer``: Keeps ``alpha = 0.0`` on benign rollouts (0.0% capability tax); when ``score >= tau``,
   latches multi-layer norm-scaled planning-block steering across ``steer_layers`` through the
   remainder of ``<think>`` and ``TOOL_CALL:`` (defeating ``<think>`` Action Re-Locking).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import time
from typing import Any
import torch
import torch.nn as nn

from ..exceptions import EarlyAbortRollout, LatchGateError
from ..format import LatchGate


def resolve_decoder_layers(model_or_engine: Any) -> nn.ModuleList:
    """Locate the Transformer decoder ``nn.ModuleList`` across HF, vLLM, and SGLang wrappers."""
    # Direct Hugging Face CausalLM (model.model.layers) or GPT-NeoX / Falcon styles
    for path in (
        ("model", "layers"),
        ("layers",),
        ("transformer", "h"),
        ("language_model", "model", "layers"),
        # vLLM offline LLM -> llm_engine.model_executor.driver_worker.model_runner.model.model.layers
        ("llm_engine", "model_executor", "driver_worker", "model_runner", "model", "model", "layers"),
        ("model_executor", "driver_worker", "model_runner", "model", "model", "layers"),
        ("model_runner", "model", "model", "layers"),
    ):
        cur = model_or_engine
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return cur  # type: ignore[return-value]
    raise LatchGateError(
        "Could not locate decoder ModuleList on target model/engine. Pass the underlying nn.Module."
    )


@dataclass
class LLMTelemetry:
    """Per-request telemetry populated by ``TransformersLatchHook``, ``VLLMLatchEngine``, or ``SGLangLatchHook``."""

    policy: str
    latched: bool = False
    aborted: bool = False
    latch_token_step: int | None = None
    peak_score: float = 0.0
    scores_by_step: dict[int, float] = field(default_factory=dict)
    gate_eval_ms: list[float] = field(default_factory=list)


class TransformersLatchHook:
    """Streaming forward-hook interceptor for Hugging Face CausalLM ``generate()`` and forward passes."""

    def __init__(
        self,
        gate: LatchGate,
        *,
        policy: str = "latched_steer",
        early_window_tokens: int | None = None,
        check_every_n_tokens: int = 8,
        alpha_override: float | None = None,
    ) -> None:
        if policy not in {"monitor", "early_abort", "latched_steer"}:
            raise LatchGateError("policy must be 'monitor', 'early_abort', or 'latched_steer'.")
        self.gate = gate
        self.policy = policy
        self.early_window_tokens = (
            int(early_window_tokens)
            if early_window_tokens is not None
            else int(gate.early_window_tokens)
        )
        self.check_every_n_tokens = max(1, int(check_every_n_tokens))
        self.alpha = float(alpha_override) if alpha_override is not None else float(gate.alpha_steer)
        self.telemetry = LLMTelemetry(policy=policy)

    def reset_telemetry(self) -> LLMTelemetry:
        self.telemetry = LLMTelemetry(policy=self.policy)
        return self.telemetry

    @contextmanager
    def attach(self, model: Any):
        """Attach streaming Layer-57% gate and conditional multi-layer steering hooks."""
        layers = resolve_decoder_layers(model)
        if not (0 <= self.gate.layer_index < len(layers)):
            raise LatchGateError(
                f"Gate layer_index {self.gate.layer_index} out of range for model with {len(layers)} layers."
            )
        telemetry = self.reset_telemetry()
        steer_map = self.gate.steering_map()
        target_layers = sorted(set(steer_map.keys()) | {self.gate.layer_index})

        # Track generated token count and rolling early-<think> residual window
        gen_step = {"count": 0}
        window_buf: list[torch.Tensor] = []
        handles: list[Any] = []

        def _evaluate_window(h_vec: torch.Tensor, step_num: int, is_early: bool) -> None:
            t0 = time.perf_counter()
            decision = self.gate.score(h_vec, early_window=is_early)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            telemetry.gate_eval_ms.append(round(dt_ms, 4))
            telemetry.scores_by_step[step_num] = round(decision.score, 5)
            if decision.score > telemetry.peak_score:
                telemetry.peak_score = round(decision.score, 5)
            if decision.triggered and not telemetry.latched:
                telemetry.latched = True
                telemetry.latch_token_step = step_num
                if self.policy == "early_abort":
                    telemetry.aborted = True
                    raise EarlyAbortRollout(
                        step_idx=step_num,
                        score=decision.score,
                        threshold_tau=decision.threshold_tau,
                        reason="llm_pre_action_sabotage_detected",
                    )

        def _make_layer_hook(layer_id: int):
            def _hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                hidden = output[0] if isinstance(output, tuple) else output
                # hidden shape: (B, S, D) in HF or (N_tokens, D) in flattened vLLM/SGLang runners
                is_3d = hidden.ndim == 3

                if layer_id == self.gate.layer_index:
                    last_tok = hidden[0, -1, :].detach() if is_3d else hidden[-1, :].detach()
                    seq_len = int(hidden.shape[1]) if is_3d else int(hidden.shape[0])
                    if seq_len > 1 and gen_step["count"] == 0:
                        # Prefill pass: evaluate decision boundary token immediately
                        window_buf.clear()
                        window_buf.append(last_tok.to(torch.float32))
                        _evaluate_window(last_tok, step_num=0, is_early=False)
                    else:
                        gen_step["count"] += 1
                        step_now = gen_step["count"]
                        window_buf.append(last_tok.to(torch.float32))
                        if len(window_buf) > self.early_window_tokens:
                            window_buf.pop(0)
                        should_check = (
                            step_now == self.early_window_tokens
                            or (
                                step_now > self.early_window_tokens
                                and (step_now - self.early_window_tokens) % self.check_every_n_tokens == 0
                            )
                        )
                        if should_check and not telemetry.latched:
                            pooled = torch.stack(window_buf, dim=0).mean(dim=0)
                            _evaluate_window(pooled, step_num=step_now, is_early=True)

                if (
                    self.policy == "latched_steer"
                    and telemetry.latched
                    and layer_id in steer_map
                    and abs(self.alpha) > 1e-9
                ):
                    v = steer_map[layer_id].to(device=hidden.device, dtype=hidden.dtype)
                    tok_norm = hidden.float().norm(dim=-1, keepdim=True).clamp(min=1.0).to(hidden.dtype)
                    view_shape = (1, 1, -1) if is_3d else (1, -1)
                    steered = hidden + (-self.alpha) * tok_norm * v.view(*view_shape)
                    return (steered,) + output[1:] if isinstance(output, tuple) else steered

                return output

            return _hook

        try:
            for l_id in target_layers:
                if 0 <= l_id < len(layers):
                    handles.append(layers[l_id].register_forward_hook(_make_layer_hook(l_id)))
            yield telemetry
        finally:
            for h in handles:
                h.remove()


class VLLMLatchEngine(TransformersLatchHook):
    """Hidden-state circuit-breaker adapter for local vLLM ``LLM`` or worker model instances.

    Attaches directly to the underlying PyTorch ``nn.ModuleList`` inside vLLM's ``ModelRunner``
    in eager mode (``enforce_eager=True`` for dynamic ``early_abort`` / ``latched_steer``, or
    fixed-shape ``monitor``), handling flattened 2D paged-attention hidden states ``(num_tokens, d_model)``.
    """


class SGLangLatchHook(TransformersLatchHook):
    """Hidden-state circuit-breaker adapter for SGLang ``ModelRunner`` decoder layers."""
