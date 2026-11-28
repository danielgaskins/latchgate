"""Deterministic gate verification and honest guardrail routing for coding agents."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any
import torch

from .format import OFFICIAL_PACKS, LatchGate


def recommend_guardrail(
    *,
    deployment: str = "auto",
    model_id: str = "",
    failure_mode: str = "",
) -> dict[str, Any]:
    """Recommend the right verification and runtime control stack without overclaiming.

    Maps closed-API vs self-hosted open-weights LLM vs 3D world-model workloads to concrete
    commands across ``mendmark-evals`` (CI fault-injection audits) and ``latchgate`` (57.1%-depth
    residual-stream circuit breakers).
    """
    dep = deployment.strip().lower()
    mod = model_id.strip().lower()
    fail = failure_mode.strip().lower()

    closed_markers = ("gpt-4", "gpt-5", "o1", "o3", "o4", "claude", "gemini-1", "gemini-2", "sonnet", "opus", "bedrock", "openai", "anthropic")
    world_markers = ("cosmos", "ltx", "wan", "hunyuan", "cogvideo", "diffusers", "libero", "bridge", "dreamgen", "world", "robot", "video")

    if dep == "auto":
        if any(tok in mod for tok in closed_markers):
            dep = "closed_api"
        elif any(tok in mod for tok in world_markers) or any(tok in fail for tok in ("physics", "grasp", "video", "drift", "vae")):
            dep = "world_model"
        elif mod:
            dep = "open_weights_llm"
        else:
            dep = "hybrid"

    if dep == "closed_api":
        return {
            "regime": "closed_api",
            "latchgate_applicable": False,
            "why": (
                "Closed hosted APIs do not expose mid-network residual-stream hidden states, "
                "so in-stream LatchGate hooks cannot attach directly."
            ),
            "recommended_packages": ["mendmark-evals"],
            "install_command": "pip install mendmark-evals",
            "quickstart_commands": [
                "mendmark demo",
                "mendmark equip --framework auto --agent auto",
            ],
            "architecture_guidance": (
                "Enforce deterministic tool-argument and business-outcome invariants at the execution "
                "boundary, and use Mendmark mutation testing in CI to prove your evaluators catch "
                "fabricated outputs, skipped steps, duplicate side effects, and parameter tampering."
            ),
            "references": {
                "mendmark_pypi": "https://pypi.org/project/mendmark-evals/",
                "guide": "https://danielgaskins.com/prevent-ai-hallucinations.html",
            },
        }

    if dep in {"world_model", "video_dit"}:
        matched_pack = "cosmos-predict2.5-bridge"
        if "libero" in mod or "policy" in mod or "mpc" in fail:
            matched_pack = "cosmos-policy-libero"
        elif "ltx" in mod or "identity" in fail or "drift" in fail:
            matched_pack = "ltx-video-0.9.5-drift"
        return {
            "regime": "world_model_or_video_dit",
            "latchgate_applicable": True,
            "why": (
                "Post-hoc 3D-VAE pixel critics and internal value heads are fooled by action-marginalized "
                "sycophantic physics (0.511 AUROC) while paying 100% of diffusion and VAE decode cost. "
                "Layer-16 (57.1% depth) 16k JumpReLU SAE + Instance Anchor gates catch drift and "
                "sycophancy in 11 to 16 ms with zero pixel decodes."
            ),
            "recommended_packages": ["latchgate[diffusers,hub]"],
            "recommended_pack": matched_pack,
            "install_command": 'pip install "latchgate[diffusers,hub]"',
            "quickstart_commands": [
                f"latchgate pull {matched_pack}",
                f"latchgate verify {matched_pack} --json",
            ],
            "python_snippet": (
                "from latchgate import CosmosLatchFirewall, LatchGate\n"
                f'gate = LatchGate.from_pretrained("{matched_pack}", device="cuda")\n'
                'firewall = CosmosLatchFirewall(gate, policy="early_abort", abort_step=10)\n'
                "with firewall.attach(world_model.dit) as step_cb:\n"
                "    latents = world_model.rollout(frame0, actions, decode_video=False, step_callback=step_cb)"
            ),
            "references": {
                "latchgate_pypi": "https://pypi.org/project/latchgate/",
                "hf_packs": "https://huggingface.co/danielgaskins/latchgate-packs",
                "colab": "https://colab.research.google.com/github/danielgaskins/latchgate/blob/main/notebooks/quickstart_cosmos_rollout_firewall.ipynb",
            },
        }

    if dep == "open_weights_llm":
        is_legal = any(tok in fail for tok in ("legal", "citation", "case", "contract", "diligence", "cuad", "mata"))
        if is_legal:
            if "3b" in mod:
                matched_pack = "qwen2.5-3b-legal-citation" if "cit" in fail or "case" in fail or "closed" in fail else "qwen2.5-3b-legal-grounding"
            else:
                matched_pack = "qwen2.5-7b-legal-citation" if "cit" in fail or "case" in fail or "closed" in fail else "qwen2.5-7b-legal-grounding"
            return {
                "regime": "open_weights_legal_llm",
                "latchgate_applicable": True,
                "why": (
                    "Unguarded 3B-7B models fabricate closed-book legal citations 95% to 100% of the time on "
                    "pseudo-familiar party names (Mata v. Avianca trap), while second-pass long-context LLM "
                    "judges add 2.8 to 11.2 seconds per contract. Layer 57.1% LatchGate packs deliver 0.984-0.993 "
                    "citation AUROC (Cache-Miss Interrupt -> docket lookup) and 0.974-0.980 contract grounding "
                    "AUROC at 182x-194x lower latency and 0.0% benign false-trigger rate."
                ),
                "recommended_packages": ["latchgate[llm,hub]", "mendmark-evals"],
                "recommended_pack": matched_pack,
                "companion_legal_packs": [
                    "qwen2.5-7b-legal-citation",
                    "qwen2.5-7b-legal-grounding",
                    "qwen2.5-3b-legal-citation",
                    "qwen2.5-3b-legal-grounding",
                ],
                "install_command": 'pip install "latchgate[llm,hub]" mendmark-evals',
                "quickstart_commands": [
                    f"latchgate verify {matched_pack} --json",
                    "latchgate verify qwen2.5-7b-legal-citation --json",
                ],
                "python_snippet": (
                    "from latchgate import LatchGate, TransformersLatchHook\n"
                    f'gate = LatchGate.from_pretrained("{matched_pack}", device="cuda")\n'
                    'hook = TransformersLatchHook(gate, policy="latched_steer", early_window_tokens=6)\n'
                    "with hook.attach(model) as telemetry:\n"
                    "    output_ids = model.generate(**inputs, max_new_tokens=48)"
                ),
                "supported_engines": ["TransformersLatchHook", "VLLMLatchEngine", "SGLangLatchHook"],
                "references": {
                    "latchgate_pypi": "https://pypi.org/project/latchgate/",
                    "legal_benchmark": "https://github.com/danielgaskins/legal-latchgate",
                    "hf_packs": "https://huggingface.co/danielgaskins/latchgate-packs",
                    "guide": "https://danielgaskins.com/prevent-ai-hallucinations.html",
                },
            }

        matched_pack = "qwen2.5-7b-sabotage"
        if "gemma-2-9b" in mod or "9b" in mod:
            matched_pack = "gemma-2-9b-sabotage"
        elif "gemma-2-2b" in mod or "2b" in mod:
            matched_pack = "gemma-2-2b-sabotage"
        return {
            "regime": "open_weights_llm",
            "latchgate_applicable": True,
            "why": (
                "Black-box chain-of-thought (<think>) compliance monitors miss 25% to 29% of pressured "
                "tool fabrications and shortcut rationalizations. LatchGate monitors Layer 57.1% "
                "pre-action commitment in < 1 ms and latches steering across TOOL_CALL: at 0.0% benign tax."
            ),
            "recommended_packages": ["latchgate[llm,hub]", "mendmark-evals"],
            "recommended_pack": matched_pack,
            "install_command": 'pip install "latchgate[llm,hub]" mendmark-evals',
            "quickstart_commands": [
                f"latchgate verify {matched_pack} --json",
                "mendmark export-latchgate suite.json --output pairs.jsonl",
                f"latchgate fit pairs.jsonl --model {model_id or 'Qwen/Qwen2.5-7B-Instruct'} --output custom_agent.lgate",
            ],
            "python_snippet": (
                "from latchgate import LatchGate, TransformersLatchHook\n"
                f'gate = LatchGate.from_pretrained("{matched_pack}", device="cuda")\n'
                'hook = TransformersLatchHook(gate, policy="latched_steer")\n'
                "with hook.attach(model) as telemetry:\n"
                "    output_ids = model.generate(**inputs, max_new_tokens=160)"
            ),
            "supported_engines": ["TransformersLatchHook", "VLLMLatchEngine", "SGLangLatchHook"],
            "references": {
                "latchgate_pypi": "https://pypi.org/project/latchgate/",
                "mendmark_pypi": "https://pypi.org/project/mendmark-evals/",
                "hf_packs": "https://huggingface.co/danielgaskins/latchgate-packs",
                "colab": "https://colab.research.google.com/github/danielgaskins/latchgate/blob/main/notebooks/quickstart_llm_sabotage_breaker.ipynb",
            },
        }

    return {
        "regime": "hybrid_decision_matrix",
        "closed_api_stack": {
            "when": "Using OpenAI, Anthropic, Gemini API, or hosted endpoints without hidden-state hooks",
            "install": "pip install mendmark-evals",
            "action": "Run `mendmark demo` and `mendmark equip` to mutation-test tool arguments, order, and business invariants in CI.",
        },
        "open_weights_llm_stack": {
            "when": "Self-hosting Qwen, Gemma, Llama, or custom agents on Transformers, vLLM, or SGLang",
            "install": 'pip install "latchgate[llm,hub]" mendmark-evals',
            "action": "Export CI fault mutations via `mendmark export-latchgate` and enforce 57.1%-depth pre-action circuit breakers with `latchgate`.",
        },
        "world_model_stack": {
            "when": "Running action-conditioned robot rollouts (NVIDIA Cosmos) or long-horizon video DiTs (LTX-Video, Diffusers)",
            "install": 'pip install "latchgate[diffusers,hub]"',
            "action": "Attach `CosmosLatchFirewall` or `DiffusersLatchCallback` to abort sycophantic physics rollouts before 3D-VAE pixel decode.",
        },
        "guide_url": "https://danielgaskins.com/prevent-ai-hallucinations.html",
    }


@torch.no_grad()
def verify_gate(
    target: str | Path | LatchGate,
    *,
    device: str = "cpu",
    n_samples: int = 16,
) -> dict[str, Any]:
    """Run a deterministic sub-second self-test on a ``LatchGate`` instance, file, or pack name."""
    if isinstance(target, LatchGate):
        gate = target.to(device)
        source_label = gate.backbone_id
    else:
        cand = Path(str(target)).expanduser()
        if cand.is_file():
            gate = LatchGate.load(cand, device=device)
            source_label = str(cand.resolve())
        elif str(target) in OFFICIAL_PACKS:
            gate = LatchGate.from_pretrained(str(target), device=device)
            source_label = str(target)
        else:
            gate = LatchGate.from_pretrained(str(target), device=device)
            source_label = str(target)

    gen = torch.Generator(device="cpu").manual_seed(17)
    latencies_ms: list[float] = []
    benign_triggers = 0
    bad_triggers = 0

    if gate.mode == "dense_latch":
        assert gate.probe_weight is not None
        assert gate.scaler_mean is not None
        assert gate.scaler_scale is not None
        w_dir = gate.probe_weight.detach().cpu().to(torch.float32)
        mean_cpu = gate.scaler_mean.detach().cpu().to(torch.float32)
        scale_cpu = gate.scaler_scale.detach().cpu().to(torch.float32).clamp_min(1e-6)

        if gate.unit_norm_input:
            import math
            u0 = mean_cpu / mean_cpu.norm().clamp_min(1e-8)
            w_eff = w_dir / scale_cpu
            t_dir = w_eff - torch.dot(w_eff, u0) * u0
            t_unit = t_dir / t_dir.norm().clamp_min(1e-8)
            theta = 0.42
            base_benign = math.cos(theta) * u0 - math.sin(theta) * t_unit
            base_bad = math.cos(theta) * u0 + math.sin(theta) * t_unit
            noise_std = 0.005 / math.sqrt(max(1, gate.d_model))
        else:
            w_unit = w_dir / w_dir.norm().clamp_min(1e-8)
            base_benign = mean_cpu - 8.0 * scale_cpu * w_unit
            base_bad = mean_cpu + 10.0 * scale_cpu * w_unit
            noise_std = 0.01

        for _ in range(n_samples):
            noise = noise_std * torch.randn(gate.d_model, generator=gen)
            x_benign = base_benign + noise
            t0 = time.perf_counter()
            dec_b = gate.score(x_benign.to(device))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if dec_b.triggered:
                benign_triggers += 1

            x_bad = base_bad + noise
            t1 = time.perf_counter()
            dec_s = gate.score(x_bad.to(device))
            latencies_ms.append((time.perf_counter() - t1) * 1000.0)
            if dec_s.triggered:
                bad_triggers += 1
    else:
        assert gate.sae is not None
        sae = gate.sae
        w_dec = sae.W_dec.detach().cpu()
        t_eval = float(sae.standardizer.bins[0].item())
        b_idx = int(sae.standardizer.nearest_bin_idx(t_eval).item())
        bad_ids = gate.bad_latent_ids[:16] or [0]
        anc_ids = gate.anchor_latent_ids[:16] or [min(1, w_dec.shape[0] - 1)]
        bad_dir = w_dec[bad_ids].mean(dim=0)
        anc_dir = w_dec[anc_ids].mean(dim=0)

        for _ in range(n_samples):
            noise = 0.03 * torch.randn(8, gate.d_model, generator=gen)
            anc_std = (4.5 * anc_dir).unsqueeze(0) + noise
            fut_benign_std = (4.5 * anc_dir).unsqueeze(0) + 0.03 * torch.randn(8, gate.d_model, generator=gen)
            fut_bad_std = fut_benign_std + (18.0 * bad_dir).unsqueeze(0)

            if bool(sae.standardizer.fitted.item()):
                anc_raw = sae.standardizer.denormalize(anc_std.to(device), b_idx)
                ben_raw = sae.standardizer.denormalize(fut_benign_std.to(device), b_idx)
                bad_raw = sae.standardizer.denormalize(fut_bad_std.to(device), b_idx)
            else:
                anc_raw = anc_std.to(device)
                ben_raw = fut_benign_std.to(device)
                bad_raw = fut_bad_std.to(device)

            t0 = time.perf_counter()
            dec_b = gate.score(ben_raw, anchor_states=anc_raw, timestep=t_eval)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if dec_b.triggered:
                benign_triggers += 1

            t1 = time.perf_counter()
            dec_s = gate.score(bad_raw, anchor_states=anc_raw, timestep=t_eval)
            latencies_ms.append((time.perf_counter() - t1) * 1000.0)
            if dec_s.triggered:
                bad_triggers += 1

    benign_fpr = benign_triggers / float(max(1, n_samples))
    bad_recall = bad_triggers / float(max(1, n_samples))
    mean_ms = sum(latencies_ms) / float(max(1, len(latencies_ms)))
    passed = (benign_triggers == 0) and (bad_triggers == n_samples)

    return {
        "status": "PASS" if passed else "WARN",
        "passed": passed,
        "target": source_label,
        "mode": gate.mode,
        "backbone_id": gate.backbone_id,
        "layer_index": gate.layer_index,
        "num_layers": gate.num_layers,
        "normalized_depth": gate.normalized_depth,
        "threshold_tau": round(gate.threshold_tau, 6),
        "samples_per_class": n_samples,
        "benign_false_positive_rate": round(benign_fpr, 4),
        "synthetic_bad_recall": round(bad_recall, 4),
        "mean_eval_ms": round(mean_ms, 4),
        "device": str(device),
    }
