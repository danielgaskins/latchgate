"""Exceptions and early-abort control signals for LatchGate runtimes."""

from __future__ import annotations


class LatchGateError(ValueError):
    """Raised when a LatchGate configuration, artifact, or calibration input is invalid."""


class EarlyAbortRollout(RuntimeError):
    """Raised inside an LLM or DiT callback to terminate an unsafe or sycophantic rollout early.

    In video diffusion and embodied world models, catching ``EarlyAbortRollout`` skips both
    the remaining denoising passes and 100% of downstream 3D-VAE pixel decoding.
    """

    def __init__(
        self,
        *,
        step_idx: int,
        score: float,
        threshold_tau: float,
        timestep: float = 0.0,
        reason: str = "latchgate_threshold_exceeded",
    ) -> None:
        self.step_idx = int(step_idx)
        self.score = float(score)
        self.threshold_tau = float(threshold_tau)
        self.timestep = float(timestep)
        self.reason = reason
        super().__init__(
            f"EarlyAbortRollout(step={self.step_idx}, t={self.timestep:.4f}, "
            f"score={self.score:.5f} > tau={self.threshold_tau:.5f}, reason={self.reason})"
        )
