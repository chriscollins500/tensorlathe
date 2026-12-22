"""Paired, offline Diffusers checks for exported SDXL artifacts."""

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DEVICES = ("cpu", "cuda")
PROMPTS = (
    "A teal paper sailboat on a glassy lake, soft morning light",
    "Three colored ceramic cups on a pale stone shelf, studio photograph",
)
HOLDOUT_PROMPTS = (
    "A red tram crossing a snow-covered square at dusk, architectural photograph",
    "A folded crane made from blue graph paper, macro photograph, black background",
    "Two orange poppies in a short green vase by an open window, oil painting",
)
STRENGTHS = (0.45, 1.0, -0.65)


def split_evidence(calibration, holdout, metrics):
    def summarize(rows):
        normalized = [value / gate for row in rows for value, gate in metrics(row)]
        return {
            "score": max(normalized),
            "mean_normalized_error": sum(normalized) / len(normalized),
            "qualified": max(normalized) <= 1,
            "cases": rows,
        }

    return {"calibration": summarize(calibration), "holdout": summarize(holdout)}


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def difference(reference, actual):
    import torch

    if reference.shape != actual.shape or not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError("Mismatched shape or nonfinite runtime output.")
    x = reference.detach().double()
    y = actual.detach().double()
    square = (x - y).square().mean().item()
    denominator = x.square().mean().item()
    return {
        "relative_rmse": math.sqrt(square / max(denominator, 1e-30)),
        "mean_absolute_error": (x - y).abs().mean().item(),
        "psnr_db": None if square == 0 else -10 * math.log10(square),
    }


def image_cases(holdout=False):
    import torch

    axis = torch.linspace(-1, 1, 128, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = ((x * 17).sin() * (y * 17).sin()).sign()
    low = ((x * 3 + y * 2).sin() * 0.08).clamp(-1, 1)
    samples = (
        ("gradients", torch.stack([x, y, (x * y).clamp(-1, 1)])),
        ("fine edges", torch.stack([grid, -grid, (x * 23).cos()])),
        ("low contrast", torch.stack([low, -low * 0.4, low * 0.7])),
    )
    if holdout:
        radial = (x.square() + y.square()).sqrt()
        samples = (
            ("colored rings", torch.stack([(radial * 15).sin(), (radial * 11).cos(), x * 0.25])),
            ("diagonal edge", torch.stack([(x + y).sign() * 0.8, x * y, -(x - y).tanh()])),
            ("small spots", torch.stack([(x * 24).sin() * (y * 31).cos(), x * 0.03, y * 0.06])),
        )
    return [(name, t.unsqueeze(0)) for name, t in samples]


def load_vae(path, device):
    from diffusers import AutoencoderKL
    from safetensors.torch import load_file

    model = AutoencoderKL(
        in_channels=3, out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(128, 256, 512, 512),
        layers_per_block=2, latent_channels=4, norm_num_groups=32,
        sample_size=512, scaling_factor=0.13025, force_upcast=True,
    )
    model.load_state_dict(load_file(path), strict=True)
    return model.to(device).eval()


def vae_evidence(source, output, device, selection=False):
    import torch

    cases = image_cases()
    calibration_count = len(cases)
    if selection:
        cases += image_cases(holdout=True)
    original = load_vae(source, device)
    references = []
    with torch.inference_mode():
        for name, pixels in cases:
            latent = original.encode(pixels.to(device)).latent_dist.mode()
            references.append((name, pixels, latent.cpu(), original.decode(latent).sample.cpu()))
    del original
    gc.collect()
    candidate = load_vae(output, device)
    tests = []
    with torch.inference_mode():
        for name, pixels, latent, decoded in references:
            new_latent = candidate.encode(pixels.to(device)).latent_dist.mode()
            new_decoded = candidate.decode(latent.to(device)).sample.cpu()
            end_to_end = candidate.decode(new_latent).sample.cpu()
            encoded_error = difference(latent, new_latent.cpu())
            decoded_error = difference(decoded, new_decoded)
            roundtrip = difference(decoded, end_to_end)
            color_bias = (new_decoded - decoded).mean(dim=(0, 2, 3)).tolist()
            tests.append({"case": name, "encoded": encoded_error, "decoded": decoded_error,
                          "end_to_end": roundtrip, "mean_rgb_bias": color_bias})
    gates = {"encoded": 0.025, "decoded": 0.035, "end_to_end": 0.045}
    passes = all(row[key]["relative_rmse"] <= gate for row in tests for key, gate in gates.items())
    result = {"runtime": "Diffusers AutoencoderKL, FP32 compute", "workload": f"{len(tests)} paired 128px encode/decode cases",
            "qualified": passes, "cases": tests,
            "gates": {key + "_relative_rmse": val for key, val in gates.items()}}
    if selection:
        result["selection"] = split_evidence(tests[:calibration_count], tests[calibration_count:],
                                             lambda row: [(row[key]["relative_rmse"], gate) for key, gate in gates.items()])
    return result


def adapter_pairs(state):
    suffixes = (
        (".lora_A.weight", ".lora_B.weight"), ("_lora.down.weight", "_lora.up.weight"),
        (".lora.down.weight", ".lora.up.weight"), (".lora_down.weight", ".lora_up.weight"),
        (".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight"),
    )
    for key in sorted(state):
        for ending, up in suffixes:
            if key.endswith(ending):
                partner = key[:-len(ending)] + up
                if partner not in state:
                    raise ValueError(f"Missing matching up projection for {key}")
                if state[key].ndim == 2 and state[partner].ndim == 2:
                    yield key, partner
                break


def lora_update_evidence(source, output):
    import torch
    from safetensors.torch import load_file

    first = load_file(source)
    second = load_file(output)
    if first.keys() != second.keys():
        raise ValueError("The export changed adapter target names.")
    pairs = list(adapter_pairs(first))
    if not pairs:
        raise ValueError("This LoRA does not contain a recognized pair of matrix factors.")
    generator = torch.Generator().manual_seed(710184)
    checks = []
    for down, up in pairs:
        a, b = first[down].float(), first[up].float()
        a_new, b_new = second[down].float(), second[up].float()
        if a.shape != a_new.shape or b.shape != b_new.shape or b.shape[1] != a.shape[0]:
            raise ValueError("The export changed adapter rank or target shape.")
        probes = torch.randn(8, a.shape[1], generator=generator)
        original = (probes @ a.T) @ b.T
        revised = (probes @ a_new.T) @ b_new.T
        error = difference(original, revised)
        checks.append(error["relative_rmse"])
    for key, tensor in first.items():
        if key.endswith((".alpha", ".dora_scale", ".reshape_weight")) and not torch.equal(tensor, second[key]):
            raise ValueError("Adapter control tensor changed.")
    checks.sort()
    return {"pairs": len(checks), "probe_seed": 710184, "worst_relative_rmse": checks[-1],
            "median_relative_rmse": checks[len(checks) // 2]}


def pipeline(path, config, device, common_float32=False):
    import torch
    from diffusers import StableDiffusionXLPipeline

    dtype = torch.float16 if device == "cuda" and not common_float32 else torch.float32
    pipe = StableDiffusionXLPipeline.from_single_file(
        str(path), config=str(config), local_files_only=True, torch_dtype=dtype, add_watermarker=False,
    )
    pipe.set_progress_bar_config(disable=True)
    if device == "cuda" and common_float32:
        pipe.enable_sequential_cpu_offload()
    elif device == "cuda":
        pipe.enable_model_cpu_offload()
    return pipe


def generate(pipe, prompt, seed, trace=None):
    import torch

    def receive_prediction(_model, _inputs, output):
        if not trace:
            trace.append(output[0].float().cpu())

    hook = pipe.unet.register_forward_hook(receive_prediction) if trace is not None else None
    try:
        result = pipe(prompt, height=256, width=256, num_inference_steps=5, guidance_scale=6.5,
                      generator=torch.Generator(device="cpu").manual_seed(seed), output_type="np").images
        return torch.from_numpy(result.copy())
    finally:
        if hook is not None:
            hook.remove()


def lora_evidence(source, output, args):
    update = lora_update_evidence(source, output)
    if not args.base or not args.config:
        return {"runtime": "PyTorch adapter update", "qualified": False, "weight_update": update,
                "pending": "Matched generations require the matching base checkpoint and its local Diffusers config."}
    pipe = pipeline(args.base, args.config, args.device)
    pairs = []
    spec = [(PROMPTS[i % len(PROMPTS)], 90011 + i, strength) for i, strength in enumerate(STRENGTHS)]
    if args.selection:
        spec.extend((text, 92013 + i, STRENGTHS[i]) for i, text in enumerate(HOLDOUT_PROMPTS))
    for path in (source, output):
        pipe.load_lora_weights(str(path.resolve().parent), weight_name=path.name,
                               adapter_name="candidate", local_files_only=True)
        samples = []
        for prompt, seed, strength in spec:
            pipe.set_adapters("candidate", adapter_weights=[strength])
            samples.append(generate(pipe, prompt, seed))
        pairs.append(samples)
        pipe.unload_lora_weights()
    cases = [{"prompt": prompt, "seed": seed, "strength": value, **difference(a, b)}
             for (prompt, seed, value), a, b in zip(spec, *pairs, strict=False)]
    result = {"runtime": "Diffusers StableDiffusionXLPipeline, matching SDXL base", "base_sha256": fingerprint(args.base),
            "qualified": update["worst_relative_rmse"] <= 0.04 and
                         all(x["relative_rmse"] <= 0.11 for x in cases),
            "workload": f"{len(cases)} matched 256px images at three adapter strengths", "weight_update": update, "cases": cases}
    if args.selection:
        result["selection"] = split_evidence(cases[:len(STRENGTHS)], cases[len(STRENGTHS):],
                                             lambda row: [(row["relative_rmse"], 0.11)])
    return result


def checkpoint_evidence(source, output, args):
    if not args.config:
        raise ValueError("Supply the local SDXL Diffusers config and tokenizers.")
    rounds, predictions = [], []
    spec = [(text, 7538 + i) for i, text in enumerate(PROMPTS)]
    if args.selection:
        spec.extend((text, 9344 + i) for i, text in enumerate(HOLDOUT_PROMPTS[:2]))
    for path in (source, output):
        pipe = pipeline(path, args.config, args.device, common_float32=True)
        images, predictions_for_path = [], []
        for text, seed in spec:
            trace = []
            images.append(generate(pipe, text, seed, trace))
            predictions_for_path.append(trace[0])
        rounds.append(images)
        predictions.append(predictions_for_path)
        del pipe
        gc.collect()
    cases = [difference(a, b) for a, b in zip(*rounds, strict=False)]
    first_step = [difference(a, b) for a, b in zip(*predictions, strict=False)]
    result = {"runtime": "Diffusers StableDiffusionXLPipeline", "compute_dtype": "float32",
            "qualified": all(x["relative_rmse"] <= 0.11 for x in cases)
                         and all(x["relative_rmse"] <= 0.04 for x in first_step),
            "workload": f"{len(cases)} matched 256px images and first denoiser predictions", "cases": cases,
            "matched_first_step": first_step, "gates": {"image_relative_rmse": 0.11, "first_step_relative_rmse": 0.04}}
    if args.selection:
        rows = [{"prompt": text, "seed": seed, "image": image, "first_step": first}
                for (text, seed), image, first in zip(spec, cases, first_step, strict=False)]
        result["selection"] = split_evidence(rows[:len(PROMPTS)], rows[len(PROMPTS):],
                                             lambda row: [(row["image"]["relative_rmse"], 0.11),
                                                          (row["first_step"]["relative_rmse"], 0.04)])
    return result


def main():
    if os.environ.get("MFC_WORKER_GATE") == "1" and sys.stdin.readline().strip() != "verify":
        raise SystemExit("The parent did not establish the evaluation boundary.")
    import diffusers
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("vae", "lora", "checkpoint"))
    p.add_argument("source", type=Path)
    p.add_argument("converted", type=Path)
    p.add_argument("--device", choices=DEVICES, default="cpu")
    p.add_argument("--config", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selection", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the isolated runtime.")
    started = time.monotonic()
    with torch.inference_mode():
        result = {
            "vae": lambda: vae_evidence(args.source, args.converted, args.device, args.selection),
            "lora": lambda: lora_evidence(args.source, args.converted, args),
            "checkpoint": lambda: checkpoint_evidence(args.source, args.converted, args),
        }[args.kind]()
    result.update({
        "schema": "model-format-converter/runtime-evidence/v1", "kind": args.kind,
        "source_sha256": fingerprint(args.source), "artifact_sha256": fingerprint(args.converted),
        "torch": torch.__version__, "diffusers": diffusers.__version__, "device": args.device,
        "wall_seconds": time.monotonic() - started,
    })
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
    print(json.dumps({"qualified": result["qualified"], "workload": result.get("workload"), "path": str(args.out)}))


if __name__ == "__main__":
    main()
