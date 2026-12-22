"""Run matched native ComfyUI comparisons for split image and video checkpoints."""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_native import (
    CASES,
    DeviceMeasurement,
    comfy_runtime,
    mapped_weights,
    release,
)
from reference_evaluation import difference, fingerprint, split_evidence


@dataclass(frozen=True)
class Workload:
    model_class: str
    clip: str
    width: int
    height: int
    frames: int
    steps: int
    guidance: float
    sampler: str
    shift: float


WORKLOADS = {
    "z_image": Workload("ZImage", "LUMINA2", 1024, 1024, 1, 8, 1.0, "res_multistep", 3.0),
    "wan22_5b": Workload("WAN22_T2V", "WAN", 512, 288, 17, 20, 5.0, "uni_pc", 8.0),
    "hunyuan_video15": Workload("HunyuanVideo15", "HUNYUAN_VIDEO_15", 512, 288, 17, 50, 1.0, "euler", 5.0),
}
VIDEO_CASES = (
    ("calibration", 603821, ("A red enamel kettle rests on a worn blue wooden counter. Steam curls upward as "
     "the camera slowly moves left. Soft window light, realistic materials, one continuous shot.")),
    ("holdout", 445910, ("Three translucent glass marbles roll slowly over folded ivory linen. "
     "The camera remains still as their colored reflections travel across the fabric, one continuous shot.")),
)
GATES = {"first_denoised": 0.12, "middle_denoised": 0.20, "final_latent": 0.30, "image": 0.30}
VIDEO_GATES = {**GATES, "frame_delta": 0.45}


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=WORKLOADS)
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--dependency-overlay", type=Path)
    parser.add_argument("--text", type=Path, required=True, nargs="+")
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.text) != (2 if args.family == "hunyuan_video15" else 1):
        parser.error("Supply the exact text encoder files for this workflow.")
    return args


def latent_shape(model, workload):
    fmt = model.model.latent_format
    height, width = (workload.height // fmt.spacial_downscale_ratio, workload.width // fmt.spacial_downscale_ratio)
    if workload.frames == 1:
        return 1, fmt.latent_channels, height, width
    return 1, fmt.latent_channels, 1 + (workload.frames - 1) // 4, height, width


def configure_sampling(model, workload):
    if not workload.shift:
        return model
    from comfy_extras.nodes_model_advanced import (
        ModelSamplingAuraFlow,
        ModelSamplingSD3,
    )

    if workload.frames == 1:
        (configured,) = ModelSamplingAuraFlow().patch_aura(model, workload.shift)
    else:
        (configured,) = ModelSamplingSD3().patch(model, workload.shift)
    return configured


def collect(args, workload, cases, path, modules, encoded, negative):
    management, sample, sd, torch, _ = modules

    model = vae = None
    rows = []
    measurement = DeviceMeasurement(torch, args.device)
    try:
        state, metadata = mapped_weights(path, torch)
        model = sd.load_diffusion_model_state_dict(state, metadata=metadata)
        del state
        if model is None or type(model.model.model_config).__name__ != workload.model_class:
            raise ValueError(f"ComfyUI did not load the expected {workload.model_class} checkpoint.")
        if args.family == "hunyuan_video15" and model.model.model_config.unet_config.get("in_channels") != 65:
            raise ValueError("The paired HunyuanVideo 1.5 workload needs a compatible base video denoiser.")
        model = configure_sampling(model, workload)
        latent = torch.zeros(latent_shape(model, workload), dtype=torch.float32)
        ratio = model.model.latent_format.spacial_downscale_ratio
        latent = sample.fix_empty_latent_channels(model, latent, ratio)
        for (split, seed, _), positive in zip(cases, encoded, strict=True):
            print(f"{path.name} {split} seed {seed}, {workload.steps} {workload.sampler} steps", flush=True)
            trace = {}
            started = time.monotonic()

            def callback(step, denoised, _state, _total, *, trace=trace):
                if step == 0 or step == workload.steps // 2:
                    trace[step] = denoised.detach().cpu().float().clone()
                measurement.observe()

            noise = sample.prepare_noise(latent, seed)
            final = sample.sample(model, noise, workload.steps, workload.guidance, workload.sampler, "simple",
                                  positive, negative, latent, callback=callback, disable_pbar=True, seed=seed)
            if set(trace) != {0, workload.steps // 2}:
                raise ValueError("The sampler did not return the requested denoising checkpoints.")
            rows.append({"first_denoised": trace[0], "middle_denoised": trace[workload.steps // 2],
                         "final_latent": final.detach().cpu().float()})
            print(f"{split} denoising took {time.monotonic() - started:.2f}s", flush=True)
        resident, weights = model.loaded_size(), model.model_size()
        model = None
        release(management)
        state, metadata = mapped_weights(args.vae, torch)
        vae = sd.VAE(sd=state, metadata=metadata)
        del state
        vae.throw_exception_if_invalid()
        for row in rows:
            frames = vae.decode(row["final_latent"]).detach().cpu().float()
            if frames.ndim == 5 and frames.shape[0] == 1:
                frames = frames[0]
            if tuple(frames.shape) != (workload.frames, workload.height, workload.width, 3):
                raise ValueError(f"The VAE returned unexpected output dimensions {tuple(frames.shape)}.")
            row["image"] = frames
            if workload.frames > 1:
                row["frame_delta"] = frames[1:] - frames[:-1]
            measurement.observe()
        return rows, measurement.finish() | {"model_weight_bytes": weights, "resident_weight_bytes": resident}
    finally:
        model = vae = None
        release(management)


def main():
    if os.environ.get("MFC_WORKER_GATE") == "1" and sys.stdin.readline().strip() != "verify":
        raise SystemExit("The parent did not establish the evaluation boundary.")
    args = arguments()
    workload = WORKLOADS[args.family]
    cases, gates = (CASES, GATES) if workload.frames == 1 else (VIDEO_CASES, VIDEO_GATES)
    modules = comfy_runtime(args)
    management, _, sd, torch, comfy_version = modules
    with torch.inference_mode():
        clip = sd.load_clip([str(path) for path in args.text], clip_type=getattr(sd.CLIPType, workload.clip))
        if clip is None:
            raise ValueError("ComfyUI did not recognize the configured text encoders.")
        encoded = [clip.encode_from_tokens_scheduled(clip.tokenize(prompt)) for _, _, prompt in cases]
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        del clip
        release(management)
        reference, source_stats = collect(args, workload, cases, args.source, modules, encoded, negative)
        exported, export_stats = collect(args, workload, cases, args.converted, modules, encoded, negative)
        rows = [{"split": split, "seed": seed, "prompt": prompt,
                 **{key: difference(before[key], after[key]) for key in gates}}
                for (split, seed, prompt), before, after in zip(cases, reference, exported, strict=True)]
    splits = split_evidence(rows[:1], rows[1:],
                            lambda row: [(row[key]["relative_rmse"], limit) for key, limit in gates.items()])
    dependencies = {}
    for name in ("comfy-kitchen", "comfy-aimdo"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            pass
    result = {"schema": "model-format-converter/runtime-evidence/v1", "family": args.family,
              "runtime": "ComfyUI native", "comfyui": comfy_version, "torch": str(torch.__version__),
              "device": "hip" if args.device.type == "cuda" and torch.version.hip else args.device.type,
              "dependencies": dependencies, "workload": vars(workload), "scheduler": "simple",
              "source_sha256": fingerprint(args.source), "artifact_sha256": fingerprint(args.converted),
              "references": {path.name: fingerprint(path) for path in [*args.text, args.vae]},
              "performance": {"source": source_stats, "export": export_stats},
              "qualified": all(split["qualified"] for split in splits.values()), "selection": splits, "cases": rows,
              "gates": {key + "_relative_rmse": value for key, value in gates.items()}}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"Paired native {'generation passed' if result['qualified'] else 'generation exceeded a fidelity gate'}", flush=True)


if __name__ == "__main__":
    main()
