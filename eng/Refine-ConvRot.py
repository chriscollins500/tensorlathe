"""Fit bounded adjacent-code changes on the existing native INT8 ConvRot grid."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import time


SCHEMA = "mfc-convrot-refinement/v1"
MAX_LAYERS = 128
MAX_ELEMENTS = 2_000_000_000
MAX_PATCH_BYTES = 64 << 20
ROW_BATCH = 256
MOVES = 8
RIDGE = 0.125
VALIDATION_GAIN = 0.005
CONDITIONING = re.compile(r"adaLN|modulation|(?:img|txt)_mod\.|time_embed|time_projection")
ATTENTION = re.compile(r"attn|attention")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve(names, key):
    for prefix in ("", "model.diffusion_model.", "diffusion_model."):
        name = prefix + key
        if name in names:
            return name
    return None


def select_layers(capture, original, packed, receipt):
    original_names, packed_names = set(original.keys()), set(packed.keys())
    errors = {row["tensor"]: row["relativeRmse"] for row in receipt["weightEvidence"]}
    available = []
    for module, prompts in capture.items():
        if set(prompts) != {0, 1, 2}:
            continue
        key, dense = resolve(packed_names, module), resolve(original_names, module)
        if key is None or dense is None:
            continue
        stem = key.removesuffix(".weight")
        marker, scale = stem + ".comfy_quant", stem + ".weight_scale"
        if marker not in packed_names or scale not in packed_names:
            continue
        data = packed.get_tensor(marker)
        if data.numel() > 4096:
            raise ValueError(f"Unexpected ConvRot marker length for {key}.")
        flag = json.loads(bytes(data.tolist()))
        if flag.get("format") != "int8_tensorwise" or flag.get("convrot") is not True or flag.get("full_precision_matrix_mult"):
            continue
        layout = packed.get_slice(key)
        shape = layout.get_shape()
        source = original.get_slice(dense)
        group = int(flag.get("convrot_groupsize", 256))
        if (group not in (16, 64, 256) or len(shape) != 2 or not shape[0]
                or not 32 <= shape[1] <= 16384 or shape[1] % group
                or layout.get_dtype() != "I8" or source.get_dtype() not in ("F16", "BF16", "F32")
                or source.get_shape() != shape or packed.get_slice(scale).get_shape() != [shape[0], 1]):
            continue
        if any(x.ndim != 2 or x.shape[-1] != shape[1] or not 1 <= x.shape[0] <= 96 for x in prompts.values()):
            raise ValueError(f"Capture dimensions do not match {key}.")
        importance = 2.0 if CONDITIONING.search(module) else 1.25 if ATTENTION.search(module) else 1.0
        score = importance * errors.get(dense, errors.get(key, 0.005))
        available.append((score, key, dense, scale, group, module, shape))
    chosen, inspected = [], 0
    for entry in sorted(available, key=lambda row: (-row[0], row[1])):
        elements = math.prod(entry[-1])
        if inspected + elements <= MAX_ELEMENTS:
            inspected += elements
            chosen.append(entry)
        if len(chosen) == MAX_LAYERS:
            break
    if not chosen:
        raise ValueError("No captured matrix matches the original and packed ConvRot layouts.")
    return chosen, len(available), inspected


def fit_codes(torch, codes, desired, residual, design, moves=MOVES):
    """Minimize projection residual and a rotated-weight ridge penalty in code units."""
    current = codes.to(torch.float32)
    ridge = RIDGE * design.square().sum(0).mean().clamp(min=1e-12)
    diagonal = design.square().sum(0) + ridge
    available = torch.ones_like(current, dtype=torch.bool)
    rows = torch.arange(current.shape[0], device=current.device)
    for _ in range(moves):
        gradient = residual @ design + ridge * (desired - current)
        delta = torch.where(gradient >= 0, 1., -1.)
        gain = 2 * gradient.abs() - diagonal
        allowed = available & (((delta > 0) & (current < 127)) | ((delta < 0) & (current > -127)))
        value, selected = gain.masked_fill(~allowed, -torch.inf).max(dim=1)
        step = delta[rows, selected] * (value > 1e-9)
        current[rows, selected] += step
        residual -= design[:, selected].T * step[:, None]
        available[rows, selected] = False
    return current.to(torch.int8)


def normalization(x):
    rms = x.float().square().mean(dim=1, keepdim=True).sqrt()
    return rms.clamp(min=(rms.median() * 0.25).clamp(min=1e-6)).reciprocal()


def projection_loss(result, target, importance):
    return ((result.float() - target) * importance).square().sum(dim=0)


def timed_importance(torch, kitchen, inputs, weights, codes, scales, transform_group, labels, stages, importance):
    if labels.shape != (inputs.shape[0], 2) or set(labels[:, 0].tolist()) != set(stages):
        raise ValueError("The phase labels do not match the calibration activation rows.")
    row_count, _ = codes.get_shape()
    count = min(row_count, 64)
    positions = torch.arange(count, device=inputs.device) * row_count // count
    selected = positions.cpu().tolist()
    # Read at most 64 short rows from each mapped matrix for the sensitivity estimate.
    dense_rows = torch.cat([weights[row:row + 1] for row in selected]).to(inputs.device).float()
    code_rows = torch.cat([codes[row:row + 1] for row in selected]).to(inputs.device).contiguous()
    expected = inputs.float() @ dense_rows.T
    observed = kitchen.int8_linear(inputs, code_rows, scales[positions].contiguous(),
                                   out_dtype=inputs.dtype, convrot=True, convrot_groupsize=transform_group).float()
    normalized = expected * importance
    squared_error = ((observed - expected) * importance).square().sum(dim=1)
    squared_signal = normalized.square().sum(dim=1)
    masks = [(labels[:, 0] == step).to(inputs.device) for step in stages]
    risk = torch.stack([(squared_error[mask].sum() / squared_signal[mask].sum().clamp_min(1e-12)).sqrt()
                        for mask in masks])
    if not torch.isfinite(risk).all():
        raise ValueError("The phase profile contains nonfinite projection errors.")
    # Temper the local signal and bound the effect of any one phase.
    factors = (risk.clamp_min(1e-8) / risk.median().clamp_min(1e-8)).sqrt().clamp(0.5, 2.0)
    weights_by_row = torch.zeros(inputs.shape[0], device=inputs.device)
    for mask, factor in zip(masks, factors, strict=True):
        weights_by_row[mask] = factor * (inputs.shape[0] / len(stages)) / mask.sum()
    weights_by_row /= weights_by_row.mean()
    profile = [{"step": step, "projection_relative_rmse": error, "relative_weight": weight}
               for step, error, weight in zip(stages, risk.tolist(), (factors / factors.mean()).tolist(), strict=True)]
    return importance * weights_by_row.sqrt()[:, None], profile


def refine_layer(torch, kitchen, original, packed, prompts, entry, device, phase_labels=None, stages=None):
    _, key, dense_key, scale_key, group, _, shape = entry
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation, _rotate_weight

    train = torch.cat([prompts[i] for i in (0, 1)]).to(device).contiguous()
    test = prompts[2].to(device).contiguous()
    transform = _build_hadamard(group, device=device, dtype=torch.float32)
    rotated = _rotate_activation(train, transform, group)
    quantized, activation_scale = kitchen.quantize_int8_rowwise(rotated)
    # For the installed CUDA path use its fused activation quantizer when available.
    if device.type == "cuda" and torch.version.hip is None and group == 256:
        from comfy_kitchen.backends import cuda

        if (getattr(cuda, "_C", None) is not None and getattr(cuda, "quantize_int8_rowwise_convrot64", None) is not None
                and train.dtype in (torch.float16, torch.bfloat16)
                and cuda._convrot_fused_shared_memory_fits(train, train.shape[-1], group)):
            quantized, activation_scale = cuda.quantize_int8_rowwise_convrot64(train, group)
    fit_weight, check_weight = normalization(train), normalization(test)
    dense, codes = original.get_slice(dense_key), packed.get_slice(key)
    scales = packed.get_tensor(scale_key).to(device).float().contiguous()
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError(f"Invalid weight scales for {key}.")
    phase_profile = None
    if phase_labels is not None:
        fit_weight, phase_profile = timed_importance(torch, kitchen, train, dense, codes, scales, group,
                                                     torch.cat([phase_labels[i] for i in (0, 1)]), stages, fit_weight)
    design = (quantized.float() * activation_scale * fit_weight).contiguous()
    train_float, test_float = train.float(), test.float()
    before, after, trained, blocks = 0., 0., 0, []
    rows, cols = shape
    for start in range(0, rows, ROW_BATCH):
        span = slice(start, min(start + ROW_BATCH, rows))
        w = dense[span].to(device).float()
        q = codes[span].to(device).contiguous()
        s = scales[span]
        desired = _rotate_weight(w, transform, group) / s
        target = (train_float @ w.T) * fit_weight
        residual = (target / s.T).T.contiguous() - q.float() @ design.T
        candidate = fit_codes(torch, q, desired, residual, design)

        target = test_float @ w.T
        attributes = {"out_dtype": test.dtype, "convrot": True, "convrot_groupsize": group}
        old = projection_loss(kitchen.int8_linear(test, q, s, **attributes), target, check_weight)
        new = projection_loss(kitchen.int8_linear(test, candidate, s, **attributes), target, check_weight)
        if not torch.isfinite(old).all() or not torch.isfinite(new).all():
            raise ValueError(f"Nonfinite validation projection for {key}.")
        accept = new < old * (1 - VALIDATION_GAIN)
        accepted = torch.where(accept[:, None], candidate, q)
        changed = torch.nonzero((accepted != q).flatten(), as_tuple=False).flatten()
        steps = accepted.flatten()[changed].to(torch.int64)
        before += old.sum().item()
        after += torch.where(accept, new, old).sum().item()
        trained += accept.sum().item()
        if changed.numel():
            packed_edits = ((changed + start * cols) << 8) | (steps & 0xff)
            blocks.append(packed_edits.cpu().numpy().astype("<u8", copy=False).tobytes())
    return b"".join(blocks), {"rows_changed": trained, "validation_sse_before": before,
                              "validation_sse_after": after, "training_tokens": train.shape[0],
                              "local_holdout_tokens": test.shape[0], "rotation_group": group,
                              "phase_profile": phase_profile}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site-packages", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--exclude-attention", action="store_true",
                        help="Apply the tuned ranking and fit codes only outside attention projections.")
    parser.add_argument("--weight-phases", action="store_true",
                        help="Fit with bounded weights derived from each layer's phase projection errors.")
    args = parser.parse_args()
    sys.path.insert(0, str(args.site_packages.resolve(strict=True)))
    import torch
    import comfy_kitchen as kitchen
    from safetensors import safe_open

    receipt = read_json(args.baseline / "report.json")
    if receipt["target"] != "Int8ConvRot" or receipt["artifactFile"] != "model.safetensors":
        raise ValueError("Start with a tuned native INT8 ConvRot export.")
    if len(receipt["sources"]) != 1:
        raise ValueError("This optimizer expects a single floating-point checkpoint.")
    if args.capture.stat().st_size > 800 << 20:
        raise ValueError("The activation capture exceeds its size limit.")
    capture = torch.load(args.capture, weights_only=True, map_location="cpu")
    if (capture["schema"] != "mfc-convrot-activations/v1" or len(capture["seeds"]) != 3
            or capture["baseline_sha256"] != receipt["artifactSha256"]):
        raise ValueError("The capture belongs to a different ConvRot baseline.")
    if capture.get("family") == "z_image" and "/auraflow-v2/" not in capture["protocol"]:
        raise ValueError("Capture new Z-Image activations with the corrected AuraFlow sampler.")
    phase_rows = capture.get("phase_rows") if args.weight_phases else None
    if args.weight_phases and (not phase_rows or len(set(capture["stages"])) != 3):
        raise ValueError("Phase weighting requires a fresh capture with three labeled denoising steps.")
    source = Path(receipt["sources"][0]["file"])
    if digest(source) != receipt["sources"][0]["sha256"]:
        raise ValueError("The original checkpoint differs from the export receipt.")
    started = time.perf_counter()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("The configured PyTorch environment did not provide a CUDA-compatible device.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    payload, layers, stats, total_bytes = [], [], [], 0
    with (
        torch.inference_mode(),
        safe_open(source, framework="pt", device="cpu") as original,
        safe_open(args.baseline / "model.safetensors", framework="pt", device="cpu") as packed,
    ):
        matrix_list, eligible, elements = select_layers(capture["activations"], original, packed, receipt)
        if args.exclude_attention:
            # Keep the unrestricted ranking and budget so the result is a strict layer subset.
            matrix_list = [entry for entry in matrix_list if not ATTENTION.search(entry[1])]
            elements = sum(math.prod(entry[-1]) for entry in matrix_list)
        for entry in matrix_list:
            _, key, _, _, _, module, _ = entry
            labels = phase_rows[module] if phase_rows is not None else None
            changes, report = refine_layer(torch, kitchen, original, packed, capture["activations"][module],
                                           entry, device, labels, capture["stages"])
            count = len(changes) // 8
            stats.append(report | {"name": key, "changed_codes": count})
            if not count:
                continue
            total_bytes += len(changes)
            if total_bytes > MAX_PATCH_BYTES:
                raise ValueError("The sparse patch exceeded the declared limit.")
            layers.append({"name": key, "count": count})
            payload.append(changes)
            print(f"{key}: {count} codes", flush=True)

    manifest = {"schema": SCHEMA, "baselineSha256": receipt["artifactSha256"],
                "sourceSha256": receipt["sources"][0]["sha256"], "captureSha256": digest(args.capture),
                "tensors": layers}
    with args.evidence.open("x", encoding="utf-8") as file:
        method = "phase-weighted adjacent-code least squares" if args.weight_phases else "regularized adjacent-code least squares"
        json.dump(manifest | {"method": method,
                              "device": str(device), "seeds": capture["seeds"], "stages": capture["stages"],
                              "capture_tokens_per_call": capture.get("tokens_per_call", 8),
                              "attention_excluded": args.exclude_attention,
                              "rows_per_batch": ROW_BATCH, "ridge": RIDGE, "moves": MOVES,
                              "native_validation_gain": VALIDATION_GAIN, "captured_layers": len(capture["activations"]),
                              "eligible_layers": eligible, "inspected_elements": elements, "patch_bytes": total_bytes,
                              "elapsed_seconds": time.perf_counter() - started, "layers": stats},
                  file, indent=2, allow_nan=False)
    if not layers:
        raise ValueError("No code changes passed the independent layer validation.")
    encoded = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    with args.out.open("xb") as file:
        file.write(struct.pack("<Q", len(encoded)))
        file.write(encoded)
        file.writelines(payload)


if __name__ == "__main__":
    main()
