"""Measure HiDream O1 layer restoration on the first calibrated denoising step."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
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

LAYER = "model.language_model.layers."
GROUPS = tuple(tuple(range(start, start + 9)) for start in range(0, 36, 9))
QUANT_SUFFIXES = (".comfy_quant", ".weight_scale", ".input_scale")


def restore_layers(original, packed, layers):
    prefixes = tuple(f"{LAYER}{layer}." for layer in layers)
    restored = dict(packed)
    changed = []
    for name in packed:
        if not name.startswith(prefixes):
            continue
        if name in original:
            restored[name] = original[name]
            if restored[name].dtype != packed[name].dtype:
                changed.append(name)
        elif name.endswith(QUANT_SUFFIXES):
            del restored[name]
        else:
            raise ValueError(f"The packed fixture added an unexpected tensor in a restored layer: {name}")
    if {int(name.removeprefix(LAYER).split(".", 1)[0]) for name in changed} != set(layers):
        raise ValueError("Each screened layer must contain quantized weights that can be restored.")
    return restored, changed


def first_step(args, state, metadata, modules):
    model_management, sample, sd, torch, _ = modules
    model = clip = vae = generate = None
    try:
        model, clip, vae = load_state_model(args, sd, dict(state), metadata, torch)
        _, seed, prompt = CASES[0]
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        preset = PRESETS[args.family]
        generate = prepare_sampler(args, preset, sample, model, torch, preset.pixels, preset.pixels, last_step=1)
        trace = []

        def after_step(step, denoised, _current, _total):
            if step == 0:
                trace.append(denoised.detach().cpu().float())

        generate(seed, positive, negative, after_step)
        if len(trace) != 1:
            raise ValueError("Expected one calibrated first-step prediction.")
        return trace[0]
    finally:
        del model, clip, vae, generate
        release(model_management)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--dependency-overlay", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.family, args.device = "hidream_o1", "cuda"
    modules = comfy_runtime(args)
    torch, comfy_version = modules[-2:]
    preset = PRESETS[args.family]
    with torch.inference_mode():
        original, original_metadata = mapped_weights(args.source, torch)
        packed, packed_metadata = mapped_weights(args.converted, torch)
        print("BF16 reference and repeat control", flush=True)
        source = first_step(args, original, original_metadata, modules)
        repeat = difference(source, first_step(args, original, original_metadata, modules))
        if repeat["relative_rmse"] > 0.001:
            raise ValueError("The BF16 repeat exceeded the 0.1% first-step noise ceiling.")
        print("Quick INT8 ConvRot reference", flush=True)
        control = difference(source, first_step(args, packed, packed_metadata, modules))
        trials = []
        for layers in GROUPS:
            print(f"Restoring layers {layers[0]} through {layers[-1]} to source precision", flush=True)
            mixed, changed = restore_layers(original, packed, layers)
            result = difference(source, first_step(args, mixed, packed_metadata, modules))
            trials.append({"layers": layers, "restored_weights": len(changed), "first_denoised": result})
            del mixed
    ranked = sorted(trials, key=lambda row: (row["first_denoised"]["relative_rmse"], row["layers"]))
    best = ranked[0]
    improves = best["first_denoised"]["relative_rmse"] + repeat["relative_rmse"] < control["relative_rmse"]
    _, seed, prompt = CASES[0]
    report = {"schema": "model-format-converter/hidream-precision-screen/v1", "comfyui": comfy_version,
              "torch": torch.__version__, "comfy_kitchen": version("comfy-kitchen"),
              "adapter": torch.cuda.get_device_properties(args.device).name,
              "source_sha256": fingerprint(args.source), "artifact_sha256": fingerprint(args.converted),
              "workload": {"pixels": preset.pixels, "steps": preset.steps, "measured_steps": 1,
                           "sampler": preset.sampler, "scheduler": preset.scheduler, "guidance": preset.cfg,
                           "seed": seed, "prompt": prompt},
              "bf16_repeat": repeat, "convrot_control": control, "trials": trials,
              "recommended_preserve": [f"{LAYER}{layer}." for layer in best["layers"]] if improves else [],
              "acceptance": "Export the selected mixed checkpoint and compare both complete image generations."}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
