"""Compare native ComfyUI image exports with their original weights on the same GPU."""

import argparse
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_denoisers import GATES, mapped_weights, release
from reference_evaluation import difference, fingerprint, split_evidence


@dataclass(frozen=True)
class Preset:
    clip: str | None
    pixels: int
    steps: int
    cfg: float
    sampler: str
    scheduler: str


PRESETS = {
    "sd15": Preset("STABLE_DIFFUSION", 512, 20, 7.0, "euler", "normal"),
    "sd20": Preset("STABLE_DIFFUSION", 512, 20, 7.0, "euler", "normal"),
    "sdxl": Preset("STABLE_DIFFUSION", 1024, 24, 6.0, "euler", "normal"),
    "sd3": Preset("SD3", 768, 24, 4.0, "euler", "simple"),
    "krea2": Preset("KREA2", 1024, 8, 1.0, "euler", "simple"),
    "moss_image": Preset("MOSS_IMAGE", 1024, 25, 2.5, "er_sde", "simple"),
    "flux1_schnell": Preset("FLUX", 1024, 4, 1.0, "euler", "simple"),
    "flux2": Preset("FLUX2", 1024, 4, 1.0, "euler", "flux2"),
    "flux3": Preset("FLUX3", 1024, 16, 1.0, "euler", "simple"),
    "hidream_o1": Preset(None, 2048, 8, 3.0, "dpmpp_2m_sde_gpu", "normal"),
    "anima": Preset("STABLE_DIFFUSION", 768, 30, 4.5, "er_sde", "simple"),
    "qwen_image": Preset("QWEN_IMAGE", 384, 8, 4.0, "euler", "simple"),
    "z_image": Preset("LUMINA2", 1024, 8, 1.0, "res_multistep", "simple"),
}
CLASSIC_CONFIGS = {"sd15": "SD15", "sd20": "SD20", "sdxl": "SDXL", "sd3": "SD3"}

CASES = (
    ("calibration", 603821, ("A close, slightly elevated photograph of a red enamel kettle on a worn blue wooden counter. "
     "The handle and lid are visible. A white window on the left casts soft morning light and a shadow to the right.")),
    ("holdout", 445910, ("A square product photograph of three translucent glass marbles resting on folded ivory linen. "
     "A green marble sits at the left edge of the group, a blue marble is centered, and an amber marble sits to the right. "
     "Soft side lighting shows the woven fabric and draws a narrow reflection in each marble.")),
)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=PRESETS)
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--text", type=Path, action="append", dest="text_encoders")
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dependency-overlay", type=Path)
    args = parser.parse_args()
    args.text = args.text_encoders[-1] if args.text_encoders else None
    if not valid_assets(args):
        parser.error("The split native model requires its matching text encoder and VAE.")
    return args


class DeviceMeasurement:
    def __init__(self, torch, device):
        self.device = device
        self.api = getattr(torch, device.type) if device.type in ("cuda", "xpu") else None
        self.max_used = None
        self.start_used = None
        if self.api:
            self.api.synchronize(device)
            self.api.reset_peak_memory_stats(device)
            self.start_used = self.observe()
        self.started = time.perf_counter()

    def observe(self):
        if self.api and hasattr(self.api, "mem_get_info"):
            free, total = self.api.mem_get_info(self.device)
            used = total - free
            self.max_used = max(self.max_used or 0, used)
            return used
        return None

    def finish(self):
        if self.api:
            self.api.synchronize(self.device)
        duration = time.perf_counter() - self.started
        self.observe()
        result = {"seconds": duration}
        if self.api:
            result.update({
                "peak_allocated_bytes": self.api.max_memory_allocated(self.device),
                "peak_reserved_bytes": self.api.max_memory_reserved(self.device),
                "sampled_device_used_bytes": self.max_used,
                "device_used_before_bytes": self.start_used,
            })
        return result


def uses_split_weights(args):
    return args.text is not None if args.family in CLASSIC_CONFIGS else PRESETS[args.family].clip is not None


def text_encoder_paths(args):
    if args.family == "flux1_schnell" and getattr(args, "text_encoders", None):
        return tuple(args.text_encoders)
    return (args.text,) if args.text is not None else ()


def valid_assets(args):
    if args.family == "flux1_schnell":
        encoders = text_encoder_paths(args)
        return (len(encoders) == len(set(encoders)) == 2 and all(path.is_file() for path in encoders)
                and args.vae is not None and args.vae.is_file())
    if args.family in CLASSIC_CONFIGS:
        return (args.text is None) == (args.vae is None)
    return not uses_split_weights(args) or args.text is not None and args.vae is not None


def encode(clip):
    return [clip.encode_from_tokens_scheduled(clip.tokenize(prompt)) for _, _, prompt in CASES], \
        clip.encode_from_tokens_scheduled(clip.tokenize(""))


def load_model(args, sd, path, torch):
    state, metadata = mapped_weights(path, torch)
    return load_state_model(args, sd, state, metadata, torch)


def load_state_model(args, sd, state, metadata, torch):
    options = {} if args.family in CLASSIC_CONFIGS else {"dtype": torch.bfloat16}
    if not uses_split_weights(args):
        loaded = sd.load_state_dict_guess_config(state, model_options=options, metadata=metadata)
        if not loaded or any(component is None for component in loaded[:3]):
            raise ValueError("ComfyUI did not load the checkpoint with its model, text encoder and decoder.")
        return loaded[0], loaded[1], loaded[2]
    return sd.load_diffusion_model_state_dict(state, metadata=metadata, model_options=options), None, None


def prepare_sampler(args, preset, sample, model, torch, width, height, *, last_step=None):
    config = model.model.model_config if model is not None else None
    classic = CLASSIC_CONFIGS.get(args.family)
    if args.family == "z_image":
        matches = type(config).__name__ == "ZImage"
    elif args.family == "flux1_schnell":
        matches = type(config).__name__ == "FluxSchnell"
    elif classic is not None:
        matches = type(config).__name__ == classic
    else:
        expected = "krea_2" if args.family == "krea2" else args.family
        matches = config is not None and config.unet_config.get("image_model") in {args.family, expected}
    if not matches:
        raise ValueError("ComfyUI did not load the expected native architecture.")
    shift = getattr(args, "aura_shift", None)
    if shift is None and args.family == "z_image":
        from paired_extended import WORKLOADS, configure_sampling

        model = configure_sampling(model, WORKLOADS["z_image"])
    elif shift:
        from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow

        model, = ModelSamplingAuraFlow().patch_aura(model, shift)
    channel = model.model.latent_format.latent_channels
    scale = model.model.latent_format.spacial_downscale_ratio
    shape = (1, channel, height // scale, width // scale)
    latent = sample.fix_empty_latent_channels(model, torch.zeros(shape, dtype=torch.float32), scale)
    sigmas = None
    scheduler = preset.scheduler
    if scheduler == "flux2":
        from comfy_extras.nodes_flux import get_schedule

        sigmas = get_schedule(preset.steps, (width // 16) * (height // 16))
        scheduler = "simple"

    def generate(seed, conditioning, negative, callback):
        if args.family == "hidream_o1":
            import node_helpers

            negative = node_helpers.conditioning_set_values(negative, {"prompt_type": "negative"})
        noise = sample.prepare_noise(latent, seed)
        return sample.sample(model, noise, preset.steps, preset.cfg, preset.sampler, scheduler,
                             conditioning, negative, latent, sigmas=sigmas, last_step=last_step, callback=callback,
                             disable_pbar=True, seed=seed).detach().cpu().float()

    return generate


def sample_pair(args, preset, sample, model, encoded, torch):
    generate = prepare_sampler(args, preset, sample, model, torch, preset.pixels, preset.pixels)
    positive, negative = encoded

    rows = []
    for (split, seed, _), conditioning in zip(CASES, positive, strict=True):
        trace = []
        measurement = DeviceMeasurement(torch, args.device)

        def after_step(step, denoised, _state, _count, *, measurement=measurement, trace=trace):
            if step == 0:
                trace.append(denoised.detach().cpu().float())
            measurement.observe()

        print(f"{split} seed {seed}, {preset.pixels}px, {preset.steps} {preset.sampler} steps", flush=True)
        result = generate(seed, conditioning, negative, after_step)
        metrics = measurement.finish()
        if len(trace) != 1:
            raise ValueError("The native sampler did not return its first denoiser prediction.")
        metrics["model_weight_bytes"] = model.model_size()
        metrics["loaded_weight_bytes"] = model.loaded_size()
        metrics["uses_dynamic_offload"] = model.is_dynamic()
        print(f"{split} denoising took {metrics['seconds']:.2f}s", flush=True)
        rows.append({"first_denoised": trace[0], "final_latent": result, "denoise": metrics})
    return rows


def decode(args, vae, rows, torch):
    vae.throw_exception_if_invalid()
    for row in rows:
        measurement = DeviceMeasurement(torch, args.device)
        row["image"] = vae.decode(row["final_latent"]).detach().cpu().float()
        row["decode"] = measurement.finish()


def compare(args, preset, torch, model_management, sample, sd):
    encoded, conditioning = None, None
    if uses_split_weights(args):
        measurement = DeviceMeasurement(torch, args.device)
        clip = sd.load_clip([str(path) for path in text_encoder_paths(args)], clip_type=getattr(sd.CLIPType, preset.clip))
        if clip is None:
            raise ValueError("ComfyUI did not recognize the reference text encoder.")
        encoded = encode(clip)
        conditioning = measurement.finish()
        del clip
        release(model_management)

    rounds = []
    for path in (args.source, args.converted):
        print(f"Loading {path.name} in stock ComfyUI", flush=True)
        measurement = DeviceMeasurement(torch, args.device)
        model, clip, vae = load_model(args, sd, path, torch)
        load = measurement.finish()
        rows = sample_pair(args, preset, sample, model, encoded if clip is None else encode(clip), torch)
        release(model_management)
        del model, clip
        if vae is not None:
            decode(args, vae, rows, torch)
            release(model_management)
        del vae
        gc.collect()
        rounds.append({"load": load, "rows": rows})
    if uses_split_weights(args):
        state, metadata = mapped_weights(args.vae, torch)
        vae = sd.VAE(sd=state, metadata=metadata)
        for arm in rounds:
            decode(args, vae, arm["rows"], torch)
    return rounds, conditioning


def evidence(rounds, gates=GATES, cohort=CASES):
    baseline, candidate = (arm["rows"] for arm in rounds)
    cases = [{"split": split, "seed": seed, "prompt": prompt,
              **{metric: difference(before[metric], after[metric]) for metric in gates}}
             for (split, seed, prompt), before, after in zip(cohort, baseline, candidate, strict=True)]
    splits = split_evidence(cases[:1], cases[1:],
                            lambda row: [(row[metric]["relative_rmse"], gate) for metric, gate in gates.items()])
    performance = {}
    for label, arm in zip(("source", "export"), rounds, strict=True):
        rows = [{"seed": seed, **{phase: row[phase] for phase in ("denoise", "decode")}}
                for (_, seed, _), row in zip(cohort, arm["rows"], strict=True)]
        performance[label] = {
            "load": arm["load"], "runs": rows,
            "median_denoise_seconds": statistics.median(row["denoise"]["seconds"] for row in rows),
            "max_denoise_peak_allocated_bytes": max(row["denoise"].get("peak_allocated_bytes", 0) for row in rows),
            "max_denoise_sampled_device_used_bytes": max(row["denoise"].get("sampled_device_used_bytes") or 0 for row in rows),
        }
    return {"qualified": all(split["qualified"] for split in splits.values()), "selection": splits, "cases": cases,
            "gates": {name + "_relative_rmse": threshold for name, threshold in gates.items()}, "performance": performance}


def comfy_runtime(args):
    if args.site_packages:
        sys.path.insert(0, str(args.site_packages.resolve(strict=True)))
    if args.dependency_overlay:
        sys.path.insert(0, str(args.dependency_overlay.resolve(strict=True)))
    sys.path.insert(0, str(args.comfy.resolve(strict=True)))
    sys.argv = [sys.argv[0], "--disable-auto-launch", "--disable-metadata"]
    if args.device == "cpu":
        sys.argv.append("--cpu")
    elif getattr(args, "family", None) == "qwen_image":
        sys.argv.extend(["--lowvram", "--disable-dynamic-vram", "--disable-pinned-memory", "--disable-async-offload"])
    from comfy import options

    options.enable_args_parsing()
    import torch
    from comfy import model_management, sample, sd
    from comfyui_version import __version__ as comfy_version

    wanted_device = args.device
    args.device = model_management.get_torch_device()
    if wanted_device == "cuda" and args.device.type != "cuda":
        raise ValueError("The selected ComfyUI runtime did not initialize CUDA-compatible GPU execution.")
    torch.set_num_threads(min(12, os.cpu_count() or 1))
    return model_management, sample, sd, torch, comfy_version


def main():
    if os.environ.get("MFC_WORKER_GATE") == "1" and sys.stdin.readline().strip() != "verify":
        raise SystemExit("The parent did not establish the evaluation boundary.")
    args = arguments()
    preset = PRESETS[args.family]
    model_management, sample, sd, torch, comfy_version = comfy_runtime(args)
    with torch.inference_mode():
        rounds, conditioning = compare(args, preset, torch, model_management, sample, sd)
        result = evidence(rounds)
    api = getattr(torch, args.device.type) if args.device.type in ("cuda", "xpu") else None
    adapter = None if api is None else api.get_device_properties(args.device)
    dependencies = {}
    for package in ("comfy-kitchen", "comfy-aimdo"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            pass
    result.update({
        "schema": "model-format-converter/runtime-evidence/v1", "family": args.family,
        "runtime": "ComfyUI native", "comfyui": comfy_version, "torch": str(torch.__version__), "dependencies": dependencies,
        "device": "hip" if args.device.type == "cuda" and torch.version.hip else args.device.type,
        "adapter": None if adapter is None else {"name": adapter.name, "memory_bytes": adapter.total_memory},
        "source_sha256": fingerprint(args.source), "artifact_sha256": fingerprint(args.converted),
        "references": {p.name: fingerprint(p) for p in (*text_encoder_paths(args), args.vae) if p},
        "conditioning": conditioning, "width": preset.pixels, "height": preset.pixels,
        "sampler": preset.sampler, "scheduler": preset.scheduler, "steps": preset.steps, "guidance": preset.cfg,
        "workload": "fixed text-to-image parity, batch 1",
    })
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"Paired generation {'passed' if result['qualified'] else 'exceeded the gate'}", flush=True)


if __name__ == "__main__":
    main()
