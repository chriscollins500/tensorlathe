"""Compare AWQ smoothing and GPTQ error feedback in real ComfyUI linear layouts."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from paired_native import comfy_runtime
from reference_evaluation import difference, fingerprint


CALIBRATION = (
    "A brass compass beside a paper map on a wooden desk, overhead sunlight.",
    "A busy open-air market with striped awnings and baskets of oranges.",
    "An architectural photograph of a concrete staircase with a long shadow.",
    "A watercolor sketch of a lighthouse and two sailboats on a misty bay.",
    "A label that reads NIGHT TRAIN in white text on a blue sign.",
    "Two red cushions and a black cat sitting on an old sofa, afternoon light.",
)
HOLDOUT = (
    "A crocheted yellow bird balanced on the edge of a large green teacup.",
    "A panoramic photograph of a snowy pass with a train crossing a stone bridge.",
    "A wax lemon and a blue glass bottle against a warm gray background.",
)


def capture(clip, torch):
    matches = [(name, module) for name, module in clip.cond_stage_model.named_modules()
               if name.endswith(".q_proj") and hasattr(module, "weight") and module.weight.ndim == 2]
    if not matches:
        raise ValueError("The selected reference encoder has no ordinary attention projections.")
    name, module = matches[len(matches) // 2]
    inputs = []

    def hook(_layer, args):
        values = args[0]
        inputs.append(values.detach().reshape(-1, values.shape[-1]).cpu().float())

    handle = module.register_forward_pre_hook(hook)
    try:
        for prompt in CALIBRATION:
            clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        calibration = torch.cat(inputs)
        inputs.clear()
        for prompt in HOLDOUT:
            clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        holdout = torch.cat(inputs)
    finally:
        handle.remove()
    weight = module.weight.detach().cpu().float().clone()
    bias = None if module.bias is None else module.bias.detach().cpu().float().clone()
    if not 1 <= weight.shape[1] <= 2048 or weight.shape[1] % 256 or not calibration.numel() or not holdout.numel():
        raise ValueError("The selected layer exceeds the calibration budget or lacks aligned inputs.")
    return name, weight, bias, calibration, holdout


def pack_nvfp4(quantized, weight, scale):
    packed = quantized.from_float(weight * scale, "TensorCoreNVFP4Layout")
    state = packed.state_dict("weight")
    state["pre_quant_scale"] = scale.reciprocal()
    return state


def gptq_codes(weight, activations, base, torch):
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight
    from comfy_kitchen.backends.eager.w4a8_int8 import _pack_codes

    group, rotation, block = 16, 256, 128
    work = rotate_int8_convrot_weight(weight, rotation).contiguous()
    projected = rotate_int8_convrot_weight(activations, rotation)
    hessian = projected.T @ projected / projected.shape[0]
    hessian.diagonal().add_(0.01 * hessian.diagonal().mean().clamp_min(1e-8))
    upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True)
    parameters = base.params
    levels = parameters.codebook.float().reshape(1, 1, -1)
    grid = (parameters.scale.float().unsqueeze(-1) * levels).round().clamp(-127, 127)
    grid = grid * parameters.s_channel.float().reshape(-1, 1, 1)
    codes = torch.empty_like(work, dtype=torch.int64)
    for start in range(0, work.shape[1], block):
        stop = min(start + block, work.shape[1])
        residual = torch.empty_like(work[:, start:stop])
        for col in range(start, stop):
            targets = grid[:, col // group]
            index = (targets - work[:, col:col + 1]).abs().argmin(dim=1, keepdim=True)
            codes[:, col:col + 1] = index
            error = (work[:, col:col + 1] - targets.gather(1, index)) / upper[col, col]
            residual[:, col - start:col - start + 1] = error
            if col + 1 < stop:
                work[:, col + 1:stop] -= error * upper[col, col + 1:stop]
        if stop < work.shape[1]:
            work[:, stop:] -= residual @ upper[start:stop, stop:]
    return _pack_codes(codes, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("encoder", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.device, args.dependency_overlay = "cpu", None
    _, _, sd, torch, comfy = comfy_runtime(args)
    from comfy.ops import mixed_precision_ops
    from comfy_kitchen.tensor import QuantizedTensor
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(5)
    args.out.mkdir()
    clip = sd.load_clip([str(args.encoder)], clip_type=sd.CLIPType.STABLE_DIFFUSION)
    with torch.inference_mode():
        name, weight, bias, calibration, holdout = capture(clip, torch)
        del clip
        # CPU uses ComfyUI's native NVFP4 dequantization path. Its packed GEMM needs a supported GPU.
        backend = mixed_precision_ops(compute_dtype=torch.float32, disabled=["nvfp4"])
        expected = [torch.nn.functional.linear(values, weight, bias) for values in (calibration, holdout)]

        def make_layer(state, config):
            state = dict(state, comfy_quant=torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8))
            if bias is not None:
                state["bias"] = bias
            layer = backend.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device="cpu")
            layer.load_state_dict(state)
            return state, layer

        def report(state, config, filename=None):
            state, layer = make_layer(state, config)
            sha256 = None
            if filename:
                path = args.out / (filename + ".safetensors")
                save_file({key: value.contiguous() for key, value in state.items()}, path)
                layer.load_state_dict(load_file(path, device="cpu"))
                sha256 = fingerprint(path)
            return {"calibration": difference(expected[0], layer(calibration)),
                    "holdout": difference(expected[1], layer(holdout)), "artifact_sha256": sha256}

        nv = {"format": "nvfp4"}
        scale_stat = calibration.abs().mean(dim=0).clamp_min(1e-5)
        awq_trials = []
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            scale = scale_stat.pow(alpha)
            scale /= (scale.max() * scale.min()).sqrt()
            packed = pack_nvfp4(QuantizedTensor, weight, scale)
            awq_trials.append((alpha, packed, report(packed, nv)["calibration"]["relative_rmse"]))
        winner = min(awq_trials, key=lambda row: (row[2], row[0]))
        baseline, smoothed = report(awq_trials[0][1], nv, "nvfp4-baseline"), report(winner[1], nv, "nvfp4-calibrated")

        spec = {"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}
        packed = QuantizedTensor.from_float(weight, "AsymW4A8Int8Layout", group_size=16, convrot_groupsize=256)
        plain = packed.state_dict("weight")
        fitted = dict(plain, weight=gptq_codes(weight, calibration, packed, torch))
        grouped = report(plain, spec, "w4a8-baseline")
        gptq = report(fitted, spec, "w4a8-gptq")
    result = {"schema": "model-format-converter/int4-calibration-pilot/v1", "comfyui": comfy,
              "device": "CPU", "source_sha256": fingerprint(args.encoder), "module": name,
              "weight_shape": list(weight.shape), "calibration_rows": calibration.shape[0], "holdout_rows": holdout.shape[0],
              "calibration_prompts": CALIBRATION, "holdout_prompts": HOLDOUT,
              "awq_style_nvfp4": {"baseline": baseline, "calibrated": smoothed, "alpha": winner[0]},
              "gptq_style_w4a8": {"baseline": grouped, "calibrated": gptq}}
    with (args.out / "calibration.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
