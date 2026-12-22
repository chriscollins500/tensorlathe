"""Compare plain and group-local GPTQ-style W4A8 across a complete Qwen3 encoder."""

import argparse
import json
import runpy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from paired_native import comfy_runtime, mapped_weights
from reference_evaluation import difference, fingerprint

PROMPTS = runpy.run_path(str(Path(__file__).with_name("Check-CalibratedInt4.py")))
CALIBRATION = PROMPTS["CALIBRATION"]
HOLDOUT = PROMPTS["HOLDOUT"]
GROUP = 16
ROTATION = 256
FORMAT = "asym_w4a8_int8"


def collect(clip, prompts):
    return [clip.encode_from_tokens_scheduled(clip.tokenize(prompt))[0][0].detach().cpu().float() for prompt in prompts]


def calibrated_codes(weight, activation, packed, block, torch):
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight
    from comfy_kitchen.backends.eager.w4a8_int8 import _pack_codes

    out, width = weight.shape
    blocks = width // block
    work = rotate_int8_convrot_weight(weight, ROTATION).reshape(out, blocks, block).contiguous()
    activations = rotate_int8_convrot_weight(activation, ROTATION).reshape(-1, blocks, block).permute(1, 2, 0)
    hessian = activations @ activations.mT / activation.shape[0]
    diagonal = hessian.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(0.01 * diagonal.mean(dim=-1, keepdim=True).clamp_min(1e-8))
    upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True)
    params = packed.params
    grid = (params.scale.float().unsqueeze(-1) * params.codebook.float().reshape(1, 1, -1)).round().clamp(-127, 127)
    grid = grid * params.s_channel.float().reshape(-1, 1, 1)
    grid = grid.reshape(out, blocks, block // GROUP, -1)
    codes = torch.empty_like(work, dtype=torch.uint8)
    for column in range(block):
        current = work[..., column:column + 1]
        choices = grid[:, :, column // GROUP]
        index = (choices - current).abs().argmin(dim=-1, keepdim=True)
        codes[..., column:column + 1] = index
        if column + 1 < block:
            error = (current - choices.gather(-1, index)) / upper[:, column, column:column + 1]
            work[..., column + 1:] -= error * upper[:, column, column + 1:]
    return _pack_codes(codes.reshape(out, width).long(), 4)


def capture(clip, tensors, torch):
    inputs = {}
    handles = []
    for name, module in clip.cond_stage_model.named_modules():
        _, found, key = name.partition(".transformer.")
        if not found or not any(part in key for part in (".self_attn.", ".mlp.")) or key + ".weight" not in tensors:
            continue
        weight = tensors[key + ".weight"]
        if weight.ndim != 2 or weight.shape[1] % ROTATION:
            continue
        inputs[key] = []

        def sample(_module, args, groups=inputs[key]):
            value = args[0]
            groups.append(value.detach().reshape(-1, value.shape[-1])[:96].cpu().float().clone())

        handles.append(module.register_forward_pre_hook(sample))
    try:
        if not 100 <= len(inputs) <= 256:
            raise ValueError(f"Expected bounded, full Qwen3 transformer coverage, got {len(inputs)} projections.")
        collect(clip, CALIBRATION)
    finally:
        for handle in handles:
            handle.remove()
    return {key: torch.cat(rows) for key, rows in inputs.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hessian-block", type=int, choices=(16, 32, 64), default=16)
    args = parser.parse_args()
    args.device, args.dependency_overlay = "cpu", None
    _, _, sd, torch, comfy = comfy_runtime(args)
    from comfy.ops import mixed_precision_ops
    from comfy_kitchen.tensor import QuantizedTensor
    from safetensors.torch import save_file

    torch.set_num_threads(4)
    args.out.mkdir()
    state, metadata = mapped_weights(args.source, torch)
    spec = torch.tensor(list(json.dumps({"format": FORMAT, "group_size": GROUP, "convrot_groupsize": ROTATION}).encode()),
                        dtype=torch.uint8)
    backend = mixed_precision_ops(compute_dtype=torch.float32)
    begin = time.monotonic()
    with torch.inference_mode():
        float_clip = sd.load_clip([str(args.source)], clip_type=sd.CLIPType.STABLE_DIFFUSION)
        calibration = capture(float_clip, state, torch)
        reference = collect(float_clip, HOLDOUT)
        del float_clip
        plain_state, calibrated_state = dict(state), dict(state)
        projection_rows = []
        for index, (key, activation) in enumerate(calibration.items(), 1):
            value = state[key + ".weight"].float()
            packed = QuantizedTensor.from_float(value, "AsymW4A8Int8Layout",
                                                group_size=GROUP, convrot_groupsize=ROTATION)
            plain = {name: tensor.clone() for name, tensor in packed.state_dict("weight").items()}
            plain["comfy_quant"] = spec.clone()
            challenger = plain | {"weight": calibrated_codes(value, activation, packed, args.hessian_block, torch)}
            bias = state.get(key + ".bias")
            expected = torch.nn.functional.linear(activation, value, None if bias is None else bias.float())
            native = backend.Linear(value.shape[1], value.shape[0], bias=bias is not None, device="cpu")

            def error(tensors, *, native=native, bias=bias, expected=expected, activation=activation):
                native.load_state_dict(tensors if bias is None else tensors | {"bias": bias.float()})
                return difference(expected, native(activation))["relative_rmse"]

            initial, updated = error(plain), error(challenger)
            accepted = updated < initial
            plain_state.update({f"{key}.{name}": tensor.contiguous() for name, tensor in plain.items()})
            calibrated_state.update({f"{key}.{name}": tensor.contiguous()
                                     for name, tensor in (challenger if accepted else plain).items()})
            projection_rows.append({"name": key, "samples": len(activation), "calibration_plain": initial,
                                    "calibration_gptq": updated, "accepted": accepted})
            if index % 28 == 0:
                print(f"Calibrated {index} of {len(calibration)} projections", flush=True)
        reports = {}
        for name, tensors in (("plain", plain_state), ("calibrated", calibrated_state)):
            output = args.out / f"qwen3-{name}-w4a8.safetensors"
            save_file(tensors, output, metadata=metadata)
            clip = sd.load_clip([str(output)], clip_type=sd.CLIPType.STABLE_DIFFUSION)
            loaded = 0
            for key in calibration:
                module = next(m for n, m in clip.cond_stage_model.named_modules() if n.endswith(f".transformer.{key}"))
                if isinstance(module.weight, QuantizedTensor) and module.quant_format == FORMAT:
                    loaded += 1
            if loaded != len(calibration):
                raise ValueError(f"The native consumer loaded only {loaded} of {len(calibration)} packed projections.")
            started = time.monotonic()
            encodings = collect(clip, HOLDOUT)
            elapsed = time.monotonic() - started
            reports[name] = {"artifact_sha256": fingerprint(output), "bytes": output.stat().st_size,
                             "packed_projections": loaded, "encoding_seconds": elapsed,
                             "holdout": [difference(a, b) for a, b in zip(reference, encodings, strict=True)]}
            del clip, module
    baseline = [row["relative_rmse"] for row in reports["plain"]["holdout"]]
    challenger = [row["relative_rmse"] for row in reports["calibrated"]["holdout"]]
    better = sum(challenger) < 0.95 * sum(baseline) and max(challenger) <= max(baseline)
    result = {"schema": "model-format-converter/full-encoder-calibration/v1", "comfyui": comfy,
              "source_sha256": fingerprint(args.source), "source_bytes": args.source.stat().st_size,
              "device": "CPU", "group_size": GROUP, "hessian_block": args.hessian_block,
              "calibration_prompts": CALIBRATION, "holdout_prompts": HOLDOUT,
              "gate": "At least 5% lower average held-out embedding RMSE and no increase in worst held-out RMSE.",
              "accepted_projections": sum(row["accepted"] for row in projection_rows), "projections": projection_rows,
              "artifacts": reports, "promote": better and reports["plain"]["bytes"] == reports["calibrated"]["bytes"],
              "wall_seconds": time.monotonic() - begin}
    with (args.out / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
