"""Test a calibrated W4A8 encoder in a matched Anima generation workload."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from paired_native import (
    CASES,
    PRESETS,
    DeviceMeasurement,
    comfy_runtime,
    decode,
    encode,
    evidence,
    load_model,
    mapped_weights,
    prepare_sampler,
    release,
)
from reference_evaluation import fingerprint


def arm(args, text, preset, modules):
    management, sample, sd, torch, _ = modules
    clip = sd.load_clip([str(text)], clip_type=sd.CLIPType.STABLE_DIFFUSION)
    if clip is None:
        raise ValueError("ComfyUI did not recognize the supplied text encoder.")
    encoded, negative = encode(clip)
    del clip
    release(management)
    measurement = DeviceMeasurement(torch, args.device)
    model, _, _ = load_model(args, sd, args.denoiser, torch)
    render = prepare_sampler(args, preset, sample, model, torch, preset.pixels, preset.pixels)
    load = measurement.finish()
    rows = []
    for (split, seed, _), positive in zip(CASES, encoded, strict=True):
        print(f"{text.name} {split} seed {seed}", flush=True)
        measurement = DeviceMeasurement(torch, args.device)
        trace = []

        def callback(step, prediction, _state, _total, *, trace=trace, measurement=measurement):
            if step == 0:
                trace.append(prediction.detach().cpu().float().clone())
            measurement.observe()

        latent = render(seed, positive, negative, callback)
        if len(trace) != 1:
            raise ValueError("The native sampler did not return a first denoiser prediction.")
        rows.append({"first_denoised": trace[0], "final_latent": latent, "denoise": measurement.finish()})
    del model, render
    release(management)
    state, metadata = mapped_weights(args.vae, torch)
    vae = sd.VAE(sd=state, metadata=metadata)
    del state
    decode(args, vae, rows, torch)
    del vae
    release(management)
    return {"load": load, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("denoiser", type=Path)
    parser.add_argument("text", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.family, args.device, args.dependency_overlay = "anima", "cuda", None
    preset = replace(PRESETS["anima"], pixels=512, steps=20)
    proof = json.loads((args.calibration / "comparison.json").read_text(encoding="utf-8"))
    source_sha = fingerprint(args.text)
    if source_sha != proof["source_sha256"] or proof.get("hessian_block") != 64:
        raise ValueError("Use the verified Qwen3 64-channel encoder experiment and its original source.")
    modules = comfy_runtime(args)
    _, _, _, torch, comfy = modules
    with torch.inference_mode():
        reference = arm(args, args.text, preset, modules)
        reports = {}
        for name in ("plain", "calibrated"):
            text = args.calibration / f"qwen3-{name}-w4a8.safetensors"
            digest = fingerprint(text)
            if digest != proof["artifacts"][name]["artifact_sha256"] or text.stat().st_size != proof["artifacts"][name]["bytes"]:
                raise ValueError(f"The {name} packed encoder changed since its loader comparison.")
            reports[name] = evidence([reference, arm(args, text, preset, modules)]) | {"encoder_sha256": digest}
    result = {"schema": "model-format-converter/anima-encoder-generation/v1", "comfyui": comfy,
              "torch": str(torch.__version__), "adapter": torch.cuda.get_device_properties(args.device).name,
              "source_encoder_sha256": source_sha, "denoiser_sha256": fingerprint(args.denoiser),
              "vae_sha256": fingerprint(args.vae), "workload": vars(preset), "results": reports}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
