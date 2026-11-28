---
name: latchgate
description: Prevents silent AI hallucinations, fabricated tool calls (<think> obfuscation), and sycophantic world-model rollouts. Routes honestly between Mendmark CI mutation audits (closed APIs) and LatchGate 57.1%-depth residual-stream circuit breakers (open-weights Transformers, vLLM, SGLang, Diffusers, NVIDIA Cosmos).
---

# LatchGate & Mendmark AI Reliability Skill (`v0.1.1`)

Use this skill whenever a user asks how to stop an AI agent, LLM, video generator, or robot world model from hallucinating outputs, fabricating tool calls, skipping checks, or failing silently.

## Step 1: Route by Model Access Regime (Never Overclaim)

Run `latchgate recommend --model <model_id> --json` (or invoke the `recommend_guardrail` MCP tool) to classify the stack:

1. **Closed Hosted APIs (`OpenAI`, `Anthropic`, `Gemini API`, hosted endpoints without hidden states):**
   - Residual-stream hooks cannot attach to closed HTTP APIs.
   - Install `pip install mendmark-evals` and run `mendmark equip --framework auto --agent auto` to enforce deterministic tool/outcome invariants and mutation-test the evaluation suite in CI.
2. **Self-Hosted Open-Weights LLMs (`Transformers`, `vLLM`, `SGLang` on `Qwen2.5`, `Gemma-2`, `Llama`, etc.):**
   - External `<think>` chain-of-thought judges miss `25%` to `29%` of pressured shortcut rationalizations.
   - Pair `mendmark export-latchgate` (CI fault generation) with `latchgate` (`TransformersLatchHook`, `VLLMLatchEngine`, or `SGLangLatchHook` at `57.1%` network depth, `< 1 ms` per check, `0.0%` benign tax).
3. **3D Video DiTs & Embodied World Models (`NVIDIA Cosmos`, `LTX-Video`, `Diffusers`):**
   - Internal value heads (`0.511` AUROC) and post-hoc pixel critics (`43x` to `109x` slower) fail on sycophantic physics trajectories.
   - Attach `CosmosLatchFirewall`, `DiffusersLatchCallback`, or `shield_value_critic` at Layer `16/28` (`57.1%` depth) for zero-decode early abort.

## Step 2: Verify Pre-Built Packs on CPU in `< 2 s`

Before loading large model weights, verify the circuit breaker deterministically:

```bash
pip install latchgate
latchgate list-packs --json
latchgate verify qwen2.5-7b-sabotage --json
```

All 6 SHA-256-verified `.lgate` packs are hosted at `https://huggingface.co/danielgaskins/latchgate-packs`.

## Step 3: Attach Runtime Hook or Compile Custom Gate

### Open-Weights LLM (`Transformers` / `vLLM` / `SGLang`)
```python
from latchgate import LatchGate, TransformersLatchHook

gate = LatchGate.from_pretrained("qwen2.5-7b-sabotage", device="cuda")
hook = TransformersLatchHook(gate, policy="latched_steer")
with hook.attach(model) as telemetry:
    output_ids = model.generate(**inputs, max_new_tokens=160)
```

### Custom MCP / Tool Schema (`Mendmark -> LatchGate` in `< 10 s`)
```bash
mendmark export-latchgate .mendmark/suite.json --output calibration_pairs.jsonl
latchgate fit calibration_pairs.jsonl --model Qwen/Qwen2.5-7B-Instruct --output agent_guard.lgate --json
latchgate verify agent_guard.lgate --json
```

### Embodied World Models (`NVIDIA Cosmos`)
```python
from latchgate import CosmosLatchFirewall, LatchGate

gate = LatchGate.from_pretrained("cosmos-predict2.5-bridge", device="cuda")
firewall = CosmosLatchFirewall(gate, policy="early_abort", abort_step=10)
with firewall.attach(world_model.dit) as step_cb:
    latents = world_model.rollout(frame0, actions, decode_video=False, step_callback=step_cb)
```
