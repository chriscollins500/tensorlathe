"""Screen static ConvRot layer pins with stock ComfyUI at multiple denoising steps."""

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from paired_denoisers import runtime as offloaded_runtime
from paired_native import (
    CASES,
    PRESETS,
    comfy_runtime,
    load_state_model,
    mapped_weights,
    prepare_sampler,
    release,
)
from reference_evaluation import difference, fingerprint

LAYERS = {"anima": "net.blocks.", "hidream_o1": "model.language_model.layers.", "qwen_image": "transformer_blocks."}
AUXILIARY = (".comfy_quant", ".weight_scale", ".input_scale")


def partition_layers(prefix, packed):
    identifiers = re.compile(rf"^{re.escape(prefix)}(\d+)\.")
    found = sorted({int(match[1]) for name in packed if name.endswith(".comfy_quant")
                    and (match := identifiers.match(name)) is not None})
    if len(found) < 4:
        raise ValueError("The reference export has fewer than four packed layer groups.")
    return [tuple(f"{prefix}{layer}." for layer in found[start * len(found) // 4:(start + 1) * len(found) // 4])
            for start in range(4)]


def restore(original, packed, prefixes):
    mixed = dict(packed)
    stems = [name.removesuffix(".comfy_quant") for name in packed
             if name.endswith(".comfy_quant") and name.startswith(prefixes)]
    restored_bytes = 0
    for stem in stems:
        name = stem + ".weight"
        if name not in original or not original[name].is_floating_point():
            raise ValueError(f"The source has no original float weight for {name}.")
        restored_bytes += original[name].numel() * original[name].element_size()
        restored_bytes -= packed[name].numel() * packed[name].element_size()
        mixed[name] = original[name]
        for suffix in AUXILIARY:
            removed = mixed.pop(stem + suffix, None)
            if removed is not None:
                restored_bytes -= removed.numel() * removed.element_size()
    if not stems or restored_bytes <= 0:
        raise ValueError("The selection must restore packed weights and increase stored precision.")
    return mixed, len(stems), restored_bytes


def predictions(args, preset, state, metadata, modules, encoded):
    management, sample, sd, torch, _ = modules
    checkpoints = (0, preset.steps // 2, preset.steps - 1)
    collect = {}
    model = clip = vae = generate = None
    try:
        model, clip, vae = load_state_model(args, sd, dict(state), metadata, torch)
        _, seed, prompt = CASES[0]
        if encoded is None:
            encoded = (clip.encode_from_tokens_scheduled(clip.tokenize(prompt)),
                       clip.encode_from_tokens_scheduled(clip.tokenize("")))
        generate = prepare_sampler(args, preset, sample, model, torch, args.width, args.height)

        def after_step(step, denoised, _state, _count):
            if step in checkpoints:
                collect[step] = denoised.detach().cpu().float().clone()

        generate(seed, *encoded, after_step)
        if tuple(collect) != checkpoints:
            raise ValueError("The sampler did not emit all scheduled denoiser predictions.")
        return collect
    finally:
        del model, clip, vae, generate
        release(management)


def compare(expected, actual):
    return {str(step + 1): difference(value, actual[step])["relative_rmse"] for step, value in expected.items()}


def calibration_runtime(args):
    if args.family != "qwen_image":
        return comfy_runtime(args)
    # Use the established Qwen comparison's offload policy for its 40 GB BF16 source.
    options = SimpleNamespace(**(vars(args) | {"family": "qwen"}))
    management, sample, sd, _ = offloaded_runtime(options)
    import torch
    from comfyui_version import __version__

    args.device = management.get_torch_device()
    if args.device.type != "cuda":
        raise ValueError("The Qwen precision screen requires a CUDA device.")
    return management, sample, sd, torch, __version__


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=LAYERS)
    parser.add_argument("source", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--dependency-overlay", type=Path)
    parser.add_argument("--text", type=Path)
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.device = "cuda"
    preset = PRESETS[args.family]
    args.width = preset.pixels
    args.height = 320 if args.family == "qwen_image" else preset.pixels
    modules = calibration_runtime(args)
    management, _, sd, torch, comfy = modules
    encoded = None
    with torch.inference_mode():
        if preset.clip:
            if args.text is None:
                parser.error("Supply the same text encoder used in the reference workflow.")
            _, _, prompt = CASES[0]
            clip = sd.load_clip([str(args.text)], clip_type=getattr(sd.CLIPType, preset.clip))
            encoded = (clip.encode_from_tokens_scheduled(clip.tokenize(prompt)),
                       clip.encode_from_tokens_scheduled(clip.tokenize("")))
            del clip
            release(management)
        original, metadata = mapped_weights(args.source, torch)
        packed, packed_metadata = mapped_weights(args.packed, torch)
        print(f"{args.family} reference and same-seed repeat", flush=True)
        baseline = predictions(args, preset, original, metadata, modules, encoded)
        noise = compare(baseline, predictions(args, preset, original, metadata, modules, encoded))
        if max(noise.values()) > 0.001:
            raise ValueError(f"Reference repeat exceeds 0.1% relative error: {noise}")
        print("Packed baseline", flush=True)
        control = compare(baseline, predictions(args, preset, packed, packed_metadata, modules, encoded))
        trials = []
        for prefixes in partition_layers(LAYERS[args.family], packed):
            print(f"Restoring {prefixes[0]} through {prefixes[-1]}", flush=True)
            mixed, count, cost = restore(original, packed, prefixes)
            metrics = compare(baseline, predictions(args, preset, mixed, packed_metadata, modules, encoded))
            trials.append({"preserve": prefixes, "restored_weights": count, "extra_bytes": cost, "relative_rmse": metrics})
            del mixed
    best = min(trials, key=lambda row: (max(row["relative_rmse"].values()), row["extra_bytes"]))
    improves = max(best["relative_rmse"].values()) + max(noise.values()) < 0.95 * max(control.values())
    result = {"schema": "model-format-converter/precision-screen/v1", "family": args.family,
              "comfyui": comfy, "torch": str(torch.__version__), "adapter": torch.cuda.get_device_properties(args.device).name,
              "workload": {"width": args.width, "height": args.height, "steps": preset.steps, "guidance": preset.cfg,
                           "sampler": preset.sampler, "scheduler": preset.scheduler, "calibration_case": CASES[0]},
              "source_sha256": fingerprint(args.source), "packed_sha256": fingerprint(args.packed),
              "repeat_relative_rmse": noise, "packed_relative_rmse": control, "trials": trials,
              "recommended_preserve": best["preserve"] if improves else [],
              "selection": "At least 5% reduction in the worst measured prediction error, after repeat variance."}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
