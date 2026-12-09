"""Rank static floating-point activation overrides from native Qwen CFG traces."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


def rms(torch, values):
    return torch.stack(values).square().mean().sqrt().item()


def score_layer(torch, observed, target, labels, stages, guidance):
    residual = observed.float() - target
    token_errors, guided_errors = [], []
    for step in stages:
        at_step = labels[:, 0] == step
        if not at_step.any():
            raise ValueError("A captured layer is missing a denoising phase.")
        signal = target[at_step].square().mean().sqrt().clamp_min(1e-6)
        token_errors.append(residual[at_step].square().mean().sqrt() / signal)
        positive, negative = (at_step & (labels[:, 1] == branch) for branch in (0, 1))
        if positive.any() and negative.any():
            cond, uncond = (residual[mask].mean(dim=0) for mask in (positive, negative))
            guided = guidance * cond - (guidance - 1) * uncond
            guided_errors.append(guided.square().mean().sqrt() / signal)
    local = rms(torch, token_errors)
    guided = rms(torch, guided_errors) if guided_errors else None
    return {"local_activation_rmse": local, "guidance_residual_rmse": guided, "matched_phases": len(guided_errors),
            "score": local if guided is None else math.hypot(local, guided) / math.sqrt(2)}


def evaluate_layer(torch, kitchen, packed, name, prompts, labels, device, stages, guidance):
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation

    matrix = packed.get_slice(name)
    stem = name.removesuffix(".weight")
    scales = packed.get_slice(stem + ".weight_scale")
    marker = packed.get_tensor(stem + ".comfy_quant")
    if marker.numel() > 4096:
        raise ValueError(f"Unexpected quantization metadata for {name}.")
    flags = json.loads(bytes(marker.tolist()))
    rows, columns = matrix.get_shape()
    group = int(flags.get("convrot_groupsize", 256))
    if (flags.get("format") != "int8_tensorwise" or flags.get("convrot") is not True or group not in (16, 64, 256)
            or matrix.get_dtype() != "I8" or columns % group or scales.get_shape() != [rows, 1]):
        raise ValueError(f"Unexpected packed linear layout for {name}.")
    count = min(rows, 64)
    chosen = [index * rows // count for index in range(count)]
    weights = torch.cat([matrix[index:index + 1] for index in chosen]).to(device).contiguous()
    scale = torch.cat([scales[index:index + 1] for index in chosen]).to(device).float().contiguous()
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"Nonfinite or invalid scales in {name}.")
    transform = _build_hadamard(group, device=device, dtype=torch.float32)
    rows = []
    for case in range(3):
        x, tags = prompts[case].to(device).contiguous(), labels[case].to(device)
        if x.ndim != 2 or x.shape[1] != columns or tags.shape != (x.shape[0], 2):
            raise ValueError(f"Capture dimensions do not match {name}.")
        dense = _rotate_activation(x, transform, group).float() @ weights.float().T * scale.T
        native = kitchen.int8_linear(x, weights, scale, out_dtype=x.dtype, convrot=True, convrot_groupsize=group)
        result = score_layer(torch, native, dense, tags, stages, guidance)
        if not math.isfinite(result["score"]):
            raise ValueError(f"Nonfinite activation-sensitivity score for {name}.")
        rows.append(result)
    return {"name": name, "score": sum(row["score"] for row in rows[:2]) / 2,
            "calibration_prompts": rows[:2], "third_prompt": rows[-1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--site-packages", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    sys.path.insert(0, str(args.site_packages.resolve(strict=True)))
    import torch
    import comfy_kitchen as kitchen
    from safetensors import safe_open

    receipt = json.loads((args.baseline / "report.json").read_text(encoding="utf-8-sig"))
    if receipt["target"] != "Int8ConvRot" or receipt["artifactFile"] != "model.safetensors":
        raise ValueError("Start with a verified native Qwen INT8 ConvRot export.")
    if args.capture.stat().st_size > 800 << 20:
        raise ValueError("The activation capture exceeds its size limit.")
    capture = torch.load(args.capture, map_location="cpu", weights_only=True)
    if (capture["schema"] != "mfc-convrot-activations/v1" or capture["family"] != "qwen"
            or len(capture["seeds"]) != 3 or len(set(capture["stages"])) != 3
            or capture["baseline_sha256"] != receipt["artifactSha256"]):
        raise ValueError("Use three labeled Qwen calibration prompts from the same tuned artifact.")
    device = torch.device(args.device)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    scores = []
    with torch.inference_mode(), safe_open(args.baseline / "model.safetensors", framework="pt", device="cpu") as packed:
        for name, prompts in capture["activations"].items():
            if set(prompts) == {0, 1, 2}:
                scores.append(evaluate_layer(torch, kitchen, packed, name, prompts, capture["phase_rows"][name],
                                             device, capture["stages"], 4.0))
    scores.sort(key=lambda item: (-item["score"], item["name"]))
    if len(scores) < 48 or not any(sample["matched_phases"] for score in scores for sample in score["calibration_prompts"]):
        raise ValueError("The Qwen capture lacks eligible layers or matched guidance branches.")
    with args.capture.open("rb") as stream:
        capture_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"schema": "mfc-convrot-activation-ranking/v1", "mode": "token and guidance projection residuals",
                   "baseline_sha256": receipt["artifactSha256"], "capture_sha256": capture_sha,
                   "seeds": capture["seeds"], "stages": capture["stages"], "guidance": 4.0,
                   "selection": {str(count): [layer["name"] for layer in scores[:count]] for count in (16, 48)},
                   "layers": scores}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
