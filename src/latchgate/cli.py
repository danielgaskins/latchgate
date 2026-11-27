"""Command-line interface for LatchGate (`latchgate`)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

from . import __version__
from .compiler import (
    LatchCompiler,
    extract_llm_activations_from_pairs,
    load_counterfactual_jsonl,
)
from .exceptions import LatchGateError
from .format import LatchGate, list_pretrained_packs
from .sae import train_jumprelu_sae


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latchgate",
        description="Zero-decode circuit-breaker compiler and runtime for LLMs, Video DiTs, and World Models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. latchgate fit
    fit_p = sub.add_parser(
        "fit",
        help="compile a portable .lgate circuit breaker from activation tensors (.npz) or counterfactual JSONL",
    )
    fit_p.add_argument(
        "input_path",
        help="path to counterfactual .npz (honest_acts, bad_acts, optional confounder_acts) or .jsonl pairs",
    )
    fit_p.add_argument("--output", "-o", default="gate.lgate", help="output .lgate path")
    fit_p.add_argument("--report", help="optional JSON path to write CompileReport")
    fit_p.add_argument(
        "--mode",
        choices=("auto", "dense", "sae"),
        default="auto",
        help="adaptive routing mode (default: auto)",
    )
    fit_p.add_argument("--model", help="Hugging Face model ID when compiling directly from .jsonl traces")
    fit_p.add_argument("--base-sae", help="optional frozen base SAE (.safetensors, .lgate, .npz, .pt, or HF repo)")
    fit_p.add_argument("--backbone-id", default="custom-backbone")
    fit_p.add_argument("--layer-index", type=int, default=16)
    fit_p.add_argument("--num-layers", type=int, default=28)
    fit_p.add_argument("--d-sae", type=int, default=4096)
    fit_p.add_argument("--max-benign-fpr", type=float, default=0.0)
    fit_p.add_argument("--lambda-confound", type=float, default=0.70)
    fit_p.add_argument("--alpha-steer", type=float, default=0.25)
    fit_p.add_argument("--abort-step", type=int, default=None)
    fit_p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    fit_p.add_argument("--seed", type=int, default=42)

    # 2. latchgate train-sae
    tsae = sub.add_parser(
        "train-sae",
        help="train a per-timestep standardized JumpReLU SAE with buffer-replay sizing and WSAE reweighting",
    )
    tsae.add_argument("activations_npz", help=".npz file containing 'token_acts' and optional 'token_bins'")
    tsae.add_argument("--output", "-o", default="base_sae.safetensors")
    tsae.add_argument("--d-sae", type=int, default=16384)
    tsae.add_argument("--epochs", type=int, default=None)
    tsae.add_argument("--batch-size", type=int, default=2048)
    tsae.add_argument("--wsae-gamma", type=float, default=0.50)
    tsae.add_argument("--l0-coeff", type=float, default=1.1e-3)
    tsae.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    tsae.add_argument("--seed", type=int, default=42)

    # 3. latchgate inspect
    insp = sub.add_parser("inspect", help="inspect a local .lgate file or pretrained pack")
    insp.add_argument("target", help="path to .lgate file or official pack name")

    # 4. latchgate list-packs
    sub.add_parser("list-packs", help="list official pre-calibrated .lgate packs")

    # 5. latchgate pull
    pull = sub.add_parser("pull", help="download and verify an official .lgate pack")
    pull.add_argument("pack", help="official pack name (see `latchgate list-packs`)")
    pull.add_argument("--output", "-o", help="optional destination path")
    pull.add_argument("--revision", default="v0.1.0")

    # 6. latchgate publish-hf
    pub = sub.add_parser("publish-hf", help="upload a directory of .lgate packs to Hugging Face Hub")
    pub.add_argument("packs_dir", help="directory containing .lgate files")
    pub.add_argument("--repo", required=True, help="target Hugging Face repo_id (e.g., org/latchgate-packs)")
    pub.add_argument("--private", action="store_true")

    return parser


def _cmd_fit(args: argparse.Namespace) -> int:
    in_path = Path(args.input_path).expanduser().resolve()
    if not in_path.is_file():
        raise LatchGateError(f"Input file does not exist: {in_path}")

    backbone_id = args.backbone_id
    layer_index = args.layer_index
    num_layers = args.num_layers

    if in_path.suffix.lower() == ".jsonl":
        pairs = load_counterfactual_jsonl(in_path)
        if not args.model:
            raise LatchGateError(
                "Compiling directly from .jsonl traces requires --model <hf_repo_or_path>."
            )
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LatchGateError(
                "Compiling .jsonl traces requires transformers (`pip install latchgate[llm]`)."
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device).eval()
        hon_t, bad_t, conf_t, layer_index, num_layers = extract_llm_activations_from_pairs(
            model, tokenizer, pairs, layer_index=args.layer_index if args.layer_index != 16 else None
        )
        backbone_id = args.model if backbone_id == "custom-backbone" else backbone_id
        a_hon = a_bad = a_conf = None
        bins = (0.0,)
        timestep = 0.0
    elif in_path.suffix.lower() == ".npz":
        raw = np.load(in_path)
        if "honest_acts" not in raw or "bad_acts" not in raw:
            raise LatchGateError(".npz file must contain 'honest_acts' and 'bad_acts' arrays.")
        hon_t = torch.from_numpy(raw["honest_acts"].astype(np.float32))
        bad_t = torch.from_numpy(raw["bad_acts"].astype(np.float32))
        conf_t = (
            torch.from_numpy(raw["confounder_acts"].astype(np.float32))
            if "confounder_acts" in raw
            else None
        )
        a_hon = (
            torch.from_numpy(raw["anchor_honest_acts"].astype(np.float32))
            if "anchor_honest_acts" in raw
            else None
        )
        a_bad = (
            torch.from_numpy(raw["anchor_bad_acts"].astype(np.float32))
            if "anchor_bad_acts" in raw
            else None
        )
        a_conf = (
            torch.from_numpy(raw["anchor_confounder_acts"].astype(np.float32))
            if "anchor_confounder_acts" in raw
            else None
        )
        bins = tuple(float(x) for x in raw["bins"].tolist()) if "bins" in raw else (0.0,)
        timestep = float(raw["timestep"].item()) if "timestep" in raw else 0.0
    else:
        raise LatchGateError(f"Unsupported input extension {in_path.suffix!r}; expected .npz or .jsonl.")

    compiler = LatchCompiler(
        mode=args.mode,
        max_benign_fpr=args.max_benign_fpr,
        lambda_confound=args.lambda_confound,
        d_sae=args.d_sae,
        seed=args.seed,
    )
    gate, report = compiler.fit(
        honest_acts=hon_t,
        bad_acts=bad_t,
        confounder_acts=conf_t,
        anchor_honest_acts=a_hon,
        anchor_bad_acts=a_bad,
        anchor_confounder_acts=a_conf,
        base_sae=args.base_sae,
        backbone_id=backbone_id,
        layer_index=layer_index,
        num_layers=num_layers,
        timestep=timestep,
        bins=bins,
        alpha_steer=args.alpha_steer,
        abort_step=args.abort_step,
        device=args.device,
    )
    saved = gate.save(args.output)
    if args.report:
        rep_path = Path(args.report).expanduser().resolve()
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    print(f"Compiled {gate.mode} -> {saved}")
    print(f"  Rationale: {report.route.rationale}")
    print(
        f"  Calibration: tau={gate.threshold_tau:.5f} | "
        f"AUROC={report.calibration['calibration_auroc']:.4f} | "
        f"Benign FPR={report.calibration['calibration_benign_fpr']:.4f} | "
        f"Time={report.compile_seconds:.2f}s"
    )
    return 0


def _cmd_train_sae(args: argparse.Namespace) -> int:
    in_path = Path(args.activations_npz).expanduser().resolve()
    if not in_path.is_file():
        raise LatchGateError(f"Activations file does not exist: {in_path}")
    raw = np.load(in_path)
    if "token_acts" not in raw:
        raise LatchGateError(".npz file must contain 'token_acts'.")
    acts = torch.from_numpy(raw["token_acts"].astype(np.float32))
    bins_idx = torch.from_numpy(raw["token_bins"].astype(np.int64)) if "token_bins" in raw else None
    bins = tuple(float(x) for x in raw["bins"].tolist()) if "bins" in raw else (0.0,)
    conf = torch.from_numpy(raw["confounder_acts"].astype(np.float32)) if "confounder_acts" in raw else None
    sae, stats = train_jumprelu_sae(
        token_acts=acts,
        token_bins=bins_idx,
        bins=bins,
        confounder_acts=conf,
        d_sae=args.d_sae,
        epochs=args.epochs,
        batch_size=args.batch_size,
        wsae_gamma=args.wsae_gamma,
        l0_coeff=args.l0_coeff,
        device=args.device,
        seed=args.seed,
    )
    out = sae.save_safetensors(args.output)
    print(f"Saved JumpReLU SAE -> {out}")
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    cand = Path(args.target).expanduser()
    if cand.is_file():
        gate = LatchGate.load(cand)
        digest = hashlib.sha256(cand.read_bytes()).hexdigest()
        info = gate.summary_dict()
        info["sha256"] = digest
        info["size_bytes"] = cand.stat().st_size
    else:
        gate = LatchGate.from_pretrained(args.target)
        info = gate.summary_dict()
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


def _cmd_list_packs() -> int:
    for p in list_pretrained_packs():
        print(
            f"{p.pack_id:27s}  {p.mode:17s}  L{p.layer_index:02d}/{p.num_layers:02d}  "
            f"AUROC={p.heldout_auroc:.4f}  {p.backbone_id}  ({p.headline_metric})"
        )
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    gate = LatchGate.from_pretrained(args.pack, revision=args.revision)
    if args.output:
        out = gate.save(args.output)
        print(out)
    else:
        print(json.dumps(gate.summary_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_publish_hf(args: argparse.Namespace) -> int:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise LatchGateError("publish-hf requires huggingface-hub (`pip install latchgate[hub]`).") from exc
    src_dir = Path(args.packs_dir).expanduser().resolve()
    files = sorted(src_dir.glob("*.lgate"))
    if not files:
        raise LatchGateError(f"No .lgate files found in {src_dir}")
    api = HfApi()
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(src_dir), repo_id=args.repo, repo_type="model")
    print(f"Uploaded {len(files)} .lgate pack(s) to https://huggingface.co/{args.repo}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            return _cmd_fit(args)
        if args.command == "train-sae":
            return _cmd_train_sae(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "list-packs":
            return _cmd_list_packs()
        if args.command == "pull":
            return _cmd_pull(args)
        if args.command == "publish-hf":
            return _cmd_publish_hf(args)
    except (LatchGateError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"latchgate: {exc}", file=sys.stderr)
        return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
