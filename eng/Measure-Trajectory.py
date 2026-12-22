"""Measure native denoiser exports against their floating-point source with fixed inputs."""

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / ("workers" if (root / "workers").is_dir() else "worker")))
from convrot_activations import ActivationCapture, storage_names
from paired_denoisers import mapped_weights, release, runtime
from paired_extended import (
    GATES,
    VIDEO_GATES,
    WORKLOADS,
    Workload,
    configure_sampling,
    latent_shape,
)
from paired_native import DeviceMeasurement, comfy_runtime
from qwen_speed_setup import prepare_cfg, prepare_modulation
from reference_evaluation import difference, fingerprint

WORKLOADS = dict(WORKLOADS, qwen=Workload("QwenImage", "QWEN_IMAGE", 384, 320, 1, 8, 4.0, "euler", 0))
CASES = (
    ("calibration", 127439, ("A green mechanical toy on a scratched copper table. A small wheel spins "
     "as the camera moves slowly closer. Soft daylight, visible fine engraving.")),
    ("holdout", 863170, ("A purple paper boat drifts right under a low stone bridge, reflecting in "
     "the shallow rippling water. The camera follows the boat from the riverbank.")),
    ("holdout", 347092, ("A white owl opens its wings on a moss-covered branch against a dawn sky. "
     "The camera stays still. Fine feather detail, gray mist, warm light on the edges.")),
)
PROTOCOL = "native-trajectory-2026-12-v1"
QWEN_TEACHER_STEPS = (6, 13, 20, 25)
REFINEMENT_CASES = (
    ("calibration", 162731, ("A weathered yellow bicycle stands beside a brick wall after rain. "
     "The camera moves slowly along the wall as raindrops fall from the handlebars.")),
    ("calibration", 893221, ("White porcelain bowls sit on a dark linen table by an open window. "
     "Bright curtains sway gently and bands of sunlight cross the table.")),
    ("calibration", 534309, ("A silver model train passes over a small wooden bridge in a garden. "
     "The camera stays low, with small green leaves moving in the breeze.")),
)
SCREEN_CASES = (
    ("calibration", 640318, ("A blue tram turns onto a wet cobblestone street at dusk. "
     "Streetlights reflect in the wet road and the camera slowly follows its turn.")),
    ("calibration", 920523, ("A close-up of a chipped clay cup on a wooden sill. "
     "Steam drifts sideways in cool daylight while the camera stays still.")),
)
CONFIRMATION_CASES = (
    ("holdout", 582014, ("An orange kayak glides past tall reeds on a quiet lake. "
     "The camera stays at water level as the bow cuts small ripples.")),
    ("holdout", 156103, ("Two pigeons take flight from a stone courtyard at sunrise. "
     "The camera pans right, with soft shadows and pale brick in the background.")),
)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("encode", "measure", "compare", "capture"))
    parser.add_argument("family", choices=WORKLOADS)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--conditioning", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--intervention", type=Path)
    parser.add_argument("--wan-template", type=Path)
    parser.add_argument("--qwen-template", type=Path, help="Use the installed Qwen-Image-2512 template sampler and shift.")
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--refinement-cohort", choices=("calibration", "wan-holdout", "trajectory-screen", "trajectory-confirm"))
    cohort.add_argument("--suite", type=Path, help="A frozen set of benchmark prompts, seeds, and workload dimensions.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--maximum-device-gib", type=int, help="Target this whole-device GPU memory budget for the measured candidate.")
    parser.add_argument("--budget-headroom-mib", type=int, default=256,
                        help="Additional ComfyUI memory reserve below the device budget for this run.")
    parser.add_argument("--qwen-async-offload-streams", type=int, choices=(1, 2),
                        help="Measure a saved Qwen checkpoint with native asynchronous offload and pinned memory.")
    parser.add_argument("--qwen-unpinned-offload", action="store_true",
                        help="Disable pinned host memory during a native asynchronous Qwen offload benchmark.")
    parser.add_argument("--qwen-cache-modulation", action="store_true", help="Cache the fixed stock BF16 modulation schedule.")
    parser.add_argument("--qwen-batch-cfg", action="store_true", help="Allow paired stock Qwen branches to share a denoiser call.")
    parser.add_argument("--rollout-steps", type=int, help="Stop a screening run at this step without decoding.")
    parser.add_argument("--teacher-out", type=Path, help="Save selected pre-update stock Qwen calibration states for native replay.")
    parser.add_argument("--split", choices=("all", "calibration", "holdout"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def read_suite(path, family, workload):
    with path.open("rb") as stream:
        data = stream.read((64 << 10) + 1)
    if len(data) > 64 << 10:
        raise ValueError("The benchmark suite exceeds 64 KiB.")
    suite = json.loads(data)
    if (not isinstance(suite, dict) or suite.get("schema") != "mfc-trajectory-suite/v1"
            or suite.get("family") != family):
        raise ValueError("The benchmark suite belongs to another model family or schema.")
    width, height = (suite.get(key, getattr(workload, key)) for key in ("width", "height"))
    if any(type(n) is not int or n % 32 or not 256 <= n <= 2048 for n in (width, height)):
        raise ValueError("Use benchmark dimensions from 256 to 2048 in multiples of 32.")
    frames = suite.get("frames", workload.frames)
    if (type(frames) is not int or not (frames == 1 if workload.frames == 1 else 5 <= frames <= 65 and frames % 4 == 1)):
        raise ValueError("The benchmark frame count does not match the sampler's latent layout.")
    steps = suite.get("steps", workload.steps)
    if type(steps) is not int or not 4 <= steps <= 64:
        raise ValueError("Use four to 64 denoising steps in the benchmark suite.")
    rows = suite.get("cases")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 16:
        raise ValueError("Use one to 16 benchmark cases.")
    cases = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Invalid benchmark case.")
        split, seed, prompt = (row.get(key) for key in ("split", "seed", "prompt"))
        if (split not in ("calibration", "holdout") or type(seed) is not int or not 0 <= seed < 2**63
                or not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2048):
            raise ValueError("Specify a valid split, seed, and prompt for each benchmark case.")
        cases.append((split, seed, prompt))
    if len({case[1] for case in cases}) != len(cases):
        raise ValueError("Benchmark seeds must be distinct.")
    if len(cases) * width * height * frames * 3 * 4 > 512 << 20:
        raise ValueError("The requested decoded benchmark exceeds 512 MiB.")
    return replace(workload, width=width, height=height, frames=frames, steps=steps), tuple(cases), hashlib.sha256(data).hexdigest()


def save_measurement(torch, data, path):
    with path.open("xb") as stream:
        torch.save(data, stream)


def load_measurement(torch, path, max_bytes):
    if path.stat().st_size > max_bytes:
        raise ValueError(f"The measurement exceeds its size limit: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def to_cpu(torch, obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {key: to_cpu(torch, value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_cpu(torch, value) for value in obj]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise ValueError(f"Unsupported conditioning value {type(obj).__name__}.")


def encode(args, workload, sd, torch):
    clip = sd.load_clip([str(path) for path in args.text], clip_type=getattr(sd.CLIPType, workload.clip))
    if clip is None:
        raise ValueError("ComfyUI could not load the specified text encoder.")
    positives = []
    for split, seed, prompt in args.cases:
        print(f"Encoding {split} seed {seed}", flush=True)
        positives.append(to_cpu(torch, clip.encode_from_tokens_scheduled(clip.tokenize(prompt))))
    negative = to_cpu(torch, clip.encode_from_tokens_scheduled(clip.tokenize(args.negative)))
    save_measurement(torch, {"protocol": args.protocol, "family": args.family, "positive": positives, "negative": negative,
                             "texts": {p.name: fingerprint(p) for p in args.text},
                             "vae": fingerprint(args.vae)}, args.out)


def apply_intervention(args, state, torch, baseline_sha256):
    if args.intervention is None:
        return None
    if args.split != "calibration":
        raise ValueError("In-memory interventions are restricted to calibration.")
    recipe = json.loads(args.intervention.read_text(encoding="utf-8-sig"))
    if recipe["family"] != args.family or recipe["baseline_sha256"] != baseline_sha256:
        raise ValueError("The intervention belongs to another baseline.")
    pins = recipe["preserve"]
    if pins:
        if args.reference is None or recipe["source_sha256"] != fingerprint(args.reference):
            raise ValueError("The intervention belongs to another floating-point source.")
        original, _ = mapped_weights(args.reference, torch)
        for name in pins:
            prefix = name.removesuffix(".weight")
            del state[prefix + ".comfy_quant"], state[prefix + ".weight_scale"]
            state[name] = original[name]
    for name in recipe["full_precision_matmul"]:
        marker = name.removesuffix(".weight") + ".comfy_quant"
        flags = json.loads(bytes(state[marker].tolist()))
        if flags["format"] != "int8_tensorwise":
            raise ValueError(f"Unexpected precision in the calibration tensor {name}.")
        flags["full_precision_matrix_mult"] = True
        state[marker] = torch.tensor(list(json.dumps(flags).encode("utf-8")), dtype=torch.uint8)
    return recipe


def measure(args, workload, management, sample, sd, torch, comfy_version):
    checks = [i for i, case in enumerate(args.cases) if args.split in ("all", case[0])]
    if not checks:
        raise ValueError("The selected split has no cases in this measurement cohort.")
    conditioning = load_measurement(torch, args.conditioning, 128 << 20)
    allowed_protocols = {args.protocol}
    if args.rollout_steps is not None:
        allowed_protocols.add(args.protocol.removesuffix(f"/prefix-{args.rollout_steps}"))
    if conditioning["protocol"] not in allowed_protocols or conditioning["family"] != args.family:
        raise ValueError("Conditioning cache belongs to another protocol or model.")
    if args.family == "qwen" and args.device.type == "cuda":
        _, capacity = torch.cuda.mem_get_info(args.device)
        management.EXTRA_RESERVED_VRAM = max(management.EXTRA_RESERVED_VRAM, capacity // 8)
    if args.maximum_device_gib is not None:
        if args.device.type != "cuda":
            raise ValueError("A CUDA device is required for this measured budget.")
        _, capacity = torch.cuda.mem_get_info(args.device)
        target = args.maximum_device_gib << 30
        if target < capacity:
            management.EXTRA_RESERVED_VRAM = max(management.EXTRA_RESERVED_VRAM,
                                                 capacity - target + (args.budget_headroom_mib << 20))
    baseline_sha256 = fingerprint(args.weights) if args.intervention is not None else None
    measurement = DeviceMeasurement(torch, args.device)
    opened = time.perf_counter()
    print(f"Loading {args.weights}", flush=True)
    state, metadata = mapped_weights(args.weights, torch)
    if args.action == "capture":
        from comfy.model_detection import unet_prefix_from_state_dict

        capture_source, capture_prefix = state.copy(), unet_prefix_from_state_dict(state)
    intervention = apply_intervention(args, state, torch, baseline_sha256)
    options = {"dtype": torch.bfloat16} if args.family == "qwen" else {}
    model = sd.load_diffusion_model_state_dict(state, metadata=metadata, model_options=options)
    del state
    if model is None or type(model.model.model_config).__name__ != workload.model_class:
        raise ValueError(f"Expected a native {workload.model_class} model from {args.weights}.")
    if args.family == "hunyuan_video15" and model.model.model_config.unet_config.get("in_channels") != 65:
        raise ValueError("Expected the base HunyuanVideo 1.5 denoiser.")
    model = configure_sampling(model, workload)
    model_open_seconds = time.perf_counter() - opened
    teacher_rows = None
    modulation_cache = None
    if args.teacher_out is not None or args.qwen_cache_modulation:
        from comfy.samplers import KSampler

        sigmas = KSampler(model, workload.steps, model.load_device, sampler=workload.sampler,
                          scheduler="simple", denoise=1.0, model_options=model.model_options).sigmas.cpu().clone()
        if args.teacher_out is not None:
            teacher_rows = []
        modulation_cache = prepare_modulation(args, model, sigmas, torch)
        measurement.observe()
    latent = torch.zeros(latent_shape(model, workload), dtype=torch.float32)
    ratio = model.model.latent_format.spacial_downscale_ratio
    latent = sample.fix_empty_latent_channels(model, latent, ratio)
    dense_math = sum(getattr(module, "_full_precision_mm_config", False) is True
                     for module in model.model.diffusion_model.modules())
    capture = None
    if args.action == "capture":
        names = storage_names(model.model.model_config, capture_source, capture_prefix, torch)
        del capture_source
        capture = ActivationCapture(torch, model.model.diffusion_model, workload.steps, len(checks), names,
                                    guidance=args.family == "qwen")
    rows = []
    cfg_branches = []
    midpoint = ((args.rollout_steps or workload.steps) if args.family != "qwen" else workload.steps) // 2
    for i in checks:
        split, seed, prompt = args.cases[i]
        print(f"Rendering {split} seed {seed}, {dense_math} marked linears", flush=True)
        trace = {}
        anchors = {}
        if capture is not None:
            capture.begin(i)

        def callback(step, denoised, state, _total, *, anchors=anchors, trace=trace):
            measurement.observe()
            if capture is not None:
                capture.advance(step)
                return
            if step in (0, midpoint):
                trace[step] = denoised.detach().cpu().float().clone()
            if teacher_rows is not None and step in QWEN_TEACHER_STEPS:
                anchors[step] = {"x": state.detach().cpu().clone(), "guided": denoised.detach().cpu().clone()}

        noise = sample.prepare_noise(latent, seed)
        positive, negative, observer = prepare_cfg(args, model, conditioning["positive"][i], conditioning["negative"])
        started = time.perf_counter()
        with observer as branches:
            result = sample.sample(model, noise, workload.steps, workload.guidance, workload.sampler, "simple",
                                   positive, negative, latent, last_step=args.rollout_steps, callback=callback,
                                   disable_pbar=True, seed=seed).detach().cpu().float()
        seconds = time.perf_counter() - started
        if branches is not None:
            cfg_branches.append({"seed": seed, "calls": branches})
        if capture is not None:
            print(f"Captured seed {seed} in {seconds:.2f}s", flush=True)
            continue
        if set(trace) != {0, midpoint}:
            raise ValueError("The sampler missed a requested denoising checkpoint.")
        if teacher_rows is not None:
            if tuple(anchors) != QWEN_TEACHER_STEPS:
                raise ValueError("The sampler missed a Qwen teacher replay anchor.")
            teacher_rows.append({"seed": seed, "index": i, "steps": anchors})
        rows.append({"seed": seed, "split": split, "prompt": prompt, "denoise_seconds": seconds,
                     "first_denoised": trace[0], "middle_denoised": trace[midpoint],
                     "final_latent": result, "decode_seconds": 0.0})
        print(f"Seed {seed} denoise {seconds:.2f}s", flush=True)
    resident, weights = model.loaded_size(), model.model_size()
    if capture is not None:
        capture.close()
    modulation_evidence = modulation_cache.evidence() if modulation_cache is not None else None
    if modulation_cache is not None:
        modulation_cache.release()
        del modulation_cache
    del model
    release(management)
    if capture is not None:
        device_metrics = measurement.finish()
        if args.maximum_device_gib is not None and device_metrics["sampled_device_used_bytes"] > args.maximum_device_gib << 30:
            raise ValueError("The activation capture exceeded the requested device memory budget.")
        activations = capture.result()
        if not activations:
            raise ValueError("The sampler did not call the eligible ConvRot linears.")
        save_measurement(torch, {"schema": "mfc-convrot-activations/v1", "family": args.family,
                                 "protocol": args.protocol, "seeds": [args.cases[i][1] for i in checks],
                                 "stages": list(capture.stages), "tokens_per_call": capture.tokens,
                                 "storage_named": True,
                                 "types": str(torch.__version__),
                                 "baseline_sha256": fingerprint(args.weights),
                                 "conditioning_sha256": fingerprint(args.conditioning),
                                 "activations": activations, "phase_rows": capture.phase_rows(), "device_metrics": device_metrics}, args.out)
        print(f"Captured {len(activations)} packed linears in {capture.bytes / (1 << 20):.1f} MiB", flush=True)
        return
    vae = None
    if args.rollout_steps is None:
        state, metadata = mapped_weights(args.vae, torch)
        vae = sd.VAE(sd=state, metadata=metadata)
        del state
        vae.throw_exception_if_invalid()
        for row in rows:
            started = time.perf_counter()
            image = vae.decode(row["final_latent"]).detach().cpu().float()
            row["decode_seconds"] = time.perf_counter() - started
            if image.ndim == 5 and image.shape[0] == 1:
                image = image[0]
            if tuple(image.shape) != (workload.frames, workload.height, workload.width, 3):
                raise ValueError(f"Unexpected VAE output shape {tuple(image.shape)}.")
            row["image"] = image
            if workload.frames > 1:
                row["frame_delta"] = image[1:] - image[:-1]
            measurement.observe()
    device = measurement.finish()
    del vae
    release(management)
    adapter = torch.cuda.get_device_properties(args.device) if args.device.type == "cuda" else None
    identity = {"protocol": args.protocol, "family": args.family, "workload": asdict(workload),
                "conditioning_sha256": fingerprint(args.conditioning), "vae_sha256": conditioning["vae"],
                "texts": conditioning["texts"], "comfy": comfy_version, "torch": str(torch.__version__),
                "gpu": adapter.name if adapter else str(args.device),
                "capacity_bytes": adapter.total_memory if adapter else None}
    if args.rollout_steps is not None:
        identity["rollout_steps"] = args.rollout_steps
    metrics = device | {"resident_weight_bytes": resident, "model_weight_bytes": weights,
                        "weights_open_seconds": model_open_seconds, "full_precision_matrix_mult_linears": dense_math,
                        "reserved_headroom_bytes": management.EXTRA_RESERVED_VRAM}
    if args.qwen_async_offload_streams is not None:
        metrics["comfy_async_offload_streams"] = management.NUM_STREAMS
        metrics["comfy_pinned_offload"] = not management.DISABLE_PINNED_MEMORY
    if modulation_evidence is not None:
        metrics["qwen_modulation_cache"] = modulation_evidence
    if cfg_branches:
        metrics["qwen_cfg_calls"] = cfg_branches
    if args.maximum_device_gib is not None:
        metrics["maximum_device_bytes"] = args.maximum_device_gib << 30
    artifact_sha256 = baseline_sha256 or fingerprint(args.weights)
    if teacher_rows is not None:
        save_measurement(torch, {"schema": "mfc-qwen-teacher/v1", "identity": identity, "artifact_sha256": artifact_sha256,
                                 "conditioning_sha256": identity["conditioning_sha256"],
                                 "sigmas": sigmas, "anchors": teacher_rows}, args.teacher_out)
    save_measurement(torch, {"identity": identity, "metrics": metrics, "rows": rows, "intervention": intervention,
                             "artifact_bytes": args.weights.stat().st_size, "artifact_sha256": artifact_sha256}, args.out)


def compare(args, workload, torch):
    decoded = len(args.cases) * workload.frames * workload.height * workload.width * 3 * 4
    limit = max(64 << 20, 2 * decoded + (24 << 20))
    source = load_measurement(torch, args.reference, limit)
    export = load_measurement(torch, args.candidate, limit)
    if source["identity"] != export["identity"] or source["identity"]["protocol"] != args.protocol:
        raise ValueError("The reference and candidate used different inputs or runtimes.")
    expected_seeds = {seed for split, seed, _ in args.cases if args.split in ("all", split)}
    for result in (source, export):
        measured_seeds = [row["seed"] for row in result["rows"] if args.split in ("all", row["split"])]
        if not expected_seeds or len(measured_seeds) != len(expected_seeds) or set(measured_seeds) != expected_seeds:
            raise ValueError("The comparison requires one measurement for every frozen seed in the requested split.")
    if args.rollout_steps is not None:
        gates = {key: GATES[key] for key in ("first_denoised", "middle_denoised", "final_latent")}
    else:
        gates = GATES if workload.frames == 1 else VIDEO_GATES
    original = {row["seed"]: row for row in source["rows"]}
    rows = []
    for row in export["rows"]:
        if args.split not in ("all", row["split"]):
            continue
        ref = original[row["seed"]]
        if (ref["prompt"], ref["split"]) != (row["prompt"], row["split"]):
            raise ValueError("The matched seed used different inputs.")
        rows.append({key: row[key] for key in ("split", "seed", "prompt", "denoise_seconds", "decode_seconds")}
                    | {"source_denoise_seconds": ref["denoise_seconds"], "source_decode_seconds": ref["decode_seconds"]}
                    | {key: difference(ref[key], row[key]) for key in gates})
    if not rows:
        raise ValueError("No measurements matched the requested comparison split.")
    splits = {}
    for split in {row["split"] for row in rows}:
        cases = [row for row in rows if row["split"] == split]
        normalized = [row[key]["relative_rmse"] / gate for row in cases for key, gate in gates.items()]
        splits[split] = {"mean_normalized_error": sum(normalized) / len(normalized),
                         "worst_normalized_error": max(normalized), "qualified": max(normalized) <= 1,
                         "worst_relative_rmse": {key: max(row[key]["relative_rmse"] for row in cases) for key in gates}}
    maximum_device_bytes = export["metrics"].get("maximum_device_bytes")
    observed_device_bytes = export["metrics"].get("sampled_device_used_bytes")
    within_device_budget = None if maximum_device_bytes is None else (
        observed_device_bytes is not None and observed_device_bytes <= maximum_device_bytes)
    summary = {"identity": source["identity"], "gates": gates, "scores": splits, "cases": rows,
               "source": {key: source[key] for key in ("artifact_sha256", "artifact_bytes", "metrics")},
               "candidate": {key: export[key] for key in ("artifact_sha256", "artifact_bytes", "metrics")},
               "intervention": export.get("intervention"),
               "qualification": {"passed": all(score["qualified"] for score in splits.values())
                                 and within_device_budget is not False,
                                 "within_device_budget": within_device_budget,
                                 "source_median_seconds": median(row["source_denoise_seconds"] + row["source_decode_seconds"]
                                                                 for row in rows),
                                 "candidate_median_seconds": median(row["denoise_seconds"] + row["decode_seconds"]
                                                                    for row in rows)}}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)


def main():
    args = arguments()
    if args.maximum_device_gib is not None and (args.action not in ("measure", "capture") or not 1 <= args.maximum_device_gib <= 256):
        raise ValueError("Use a GPU budget from 1 to 256 GiB on a candidate measurement or activation capture.")
    if not 0 <= args.budget_headroom_mib <= 4096 or (args.maximum_device_gib is None and args.budget_headroom_mib != 256):
        raise ValueError("Additional GPU headroom must be between zero and 4096 MiB and requires a device budget.")
    if args.qwen_async_offload_streams is not None and (
            args.action != "measure" or args.family != "qwen" or args.device != "cuda" or args.maximum_device_gib is None
            or args.intervention is not None or args.teacher_out is not None):
        raise ValueError("Asynchronous offload benchmarking requires a saved Qwen export, CUDA and a device budget.")
    if args.qwen_unpinned_offload and args.qwen_async_offload_streams is None:
        raise ValueError("Unpinned offload benchmarking requires an asynchronous stream count.")
    if (args.qwen_cache_modulation or args.qwen_batch_cfg) and (
            args.family != "qwen" or args.action != "measure" or args.qwen_template is None or args.device != "cuda"
            or args.maximum_device_gib is None or args.intervention is not None or args.teacher_out is not None):
        raise ValueError("Stock Qwen runtime acceleration requires a saved checkpoint and a measured CUDA memory budget.")
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.teacher_out is not None and (args.teacher_out.exists() or args.teacher_out.resolve() == args.out.resolve()):
        raise FileExistsError(args.teacher_out)
    profile = json.loads(args.profile.read_text(encoding="utf-8-sig"))
    assets = {key.lower(): value for key, value in
              (profile["qwen"] if args.family == "qwen" else profile["native"][args.family]).items()}
    workload = WORKLOADS[args.family]
    args.protocol, args.cases, args.negative = PROTOCOL, CASES, ""
    if args.family == "z_image":
        args.protocol += "/auraflow-v2"
    template_steps = None
    if args.qwen_template is not None:
        if args.family != "qwen" or args.suite is None:
            raise ValueError("The Qwen template check requires a frozen suite.")
        with args.qwen_template.open("rb") as stream:
            template_bytes = stream.read((8 << 20) + 1)
        if len(template_bytes) > 8 << 20:
            raise ValueError("The Qwen template exceeds 8 MiB.")
        template = json.loads(template_bytes)
        nodes = template["nodes"] + [node for subgraph in template.get("definitions", {}).get("subgraphs", [])
                                     for node in subgraph["nodes"]]
        [settings] = [node["widgets_values"] for node in nodes if node["type"] == "KSampler"]
        [shift] = [node["widgets_values"][0] for node in nodes if node["type"] == "ModelSamplingAuraFlow"]
        [args.negative] = [node["widgets_values"][0] for node in nodes if node["type"] == "CLIPTextEncode"
                           and "Negative Prompt" in (node.get("title") or "")]
        template_steps, guidance, sampler_name, scheduler, denoise = settings[2:7]
        if scheduler != "simple" or denoise != 1.0:
            raise ValueError("This Qwen benchmark requires the stock simple full-denoise template.")
        workload = replace(workload, steps=template_steps, guidance=guidance, sampler=sampler_name, shift=shift)
        args.protocol += "/qwen-template-" + fingerprint(args.qwen_template)
    if args.wan_template is not None:
        if args.family != "wan22_5b" or args.intervention is not None:
            raise ValueError("The template check compares actual Wan 2.2 artifacts.")
        template = json.loads(args.wan_template.read_text(encoding="utf-8-sig"))
        negative, = [node["widgets_values"][0] for node in template["nodes"]
                     if node["type"] == "CLIPTextEncode" and "Negative Prompt" in (node.get("title") or "")]
        args.negative = negative
        args.protocol = "wan-template-832-480-33-v1"
        args.cases = (("holdout", 364220, ("A small red ferry crosses a quiet gray river from left to right. "
                       "Gentle ripples trail behind it as the camera watches from the stone embankment. Soft overcast light.")),)
        workload = replace(workload, width=832, height=480, frames=33)
    if args.refinement_cohort == "calibration":
        args.cases = REFINEMENT_CASES
        args.protocol += "/convrot-refinement-calibration-v1"
    elif args.refinement_cohort == "wan-holdout":
        if args.wan_template is None:
            raise ValueError("The larger Wan holdout needs the stock Wan template.")
        args.cases += (("holdout", 201977, ("A long freight train crosses a steel bridge in light snowfall. "
                        "A dark river passes underneath, and a steady camera pans toward the far bank.")),)
        args.protocol += "/convrot-refinement-holdout-v1"
    elif args.refinement_cohort in ("trajectory-screen", "trajectory-confirm"):
        args.cases = SCREEN_CASES if args.refinement_cohort == "trajectory-screen" else CONFIRMATION_CASES
        args.protocol += "/" + args.refinement_cohort + "-v1"
    if args.suite is not None:
        workload, args.cases, suite_digest = read_suite(args.suite, args.family, workload)
        args.protocol += "/suite-" + suite_digest
    if template_steps is not None and workload.steps != template_steps:
        raise ValueError("The frozen Qwen suite must use the template's step count.")
    capture_suite = args.suite is not None and len(args.cases) == 3 and all(case[0] == "calibration" for case in args.cases)
    qwen_calibration = args.qwen_template is not None and args.split == "calibration" and all(
        case[0] == "calibration" for case in args.cases)
    if args.qwen_template is not None and args.intervention is not None and not qwen_calibration:
        raise ValueError("Stock Qwen holdouts require a checkpoint file without in-memory interventions.")
    if args.teacher_out is not None and (not qwen_calibration or args.action != "measure" or args.intervention is not None
                                         or (args.rollout_steps or workload.steps) <= max(QWEN_TEACHER_STEPS)):
        raise ValueError("Teacher replay requires an unmodified stock Qwen calibration run through step 26.")
    if args.action == "capture" and (not (args.refinement_cohort == "calibration" or capture_suite) or args.intervention is not None):
        raise ValueError("Capture needs the dedicated ConvRot calibration cohort and an unmodified baseline.")
    if args.rollout_steps is not None:
        if args.action == "capture" or (workload.frames == 1 and not qwen_calibration) or not 4 <= args.rollout_steps <= workload.steps - 2:
            raise ValueError("Use a short denoising rollout only for video or stock Qwen calibration screening.")
        if args.family == "qwen" and args.rollout_steps <= workload.steps // 2:
            raise ValueError("Stock Qwen screening must include the 50-step workflow midpoint.")
        args.protocol += f"/prefix-{args.rollout_steps}"
    args.site_packages = Path(profile["comfySitePackages"])
    args.comfy = Path(profile["comfyRoot"])
    args.text = [Path(path) for path in assets["text"]]
    args.vae = Path(assets["vae"])
    args.dependency_overlay = None
    requested_device = args.device
    if args.action == "compare":
        sys.path.insert(0, str(args.site_packages))
        import torch

        torch.set_num_threads(6)
        compare(args, workload, torch)
        return
    if requested_device == "auto":
        sys.path.insert(0, str(args.site_packages.resolve(strict=True)))
        import torch

        if not torch.cuda.is_available() and not getattr(torch, "xpu", torch.cuda).is_available():
            args.device = "cpu"
    logging.basicConfig(level=logging.INFO)
    if args.family == "qwen":
        args.isolated_qwen = True
        args.qwen_minimum_residency = False
        management, sample, sd, _ = runtime(args)
        import torch
        from comfyui_version import __version__ as comfy_version

        args.device = management.get_torch_device()
        torch.set_num_threads(8)
    else:
        management, sample, sd, torch, comfy_version = comfy_runtime(args)
    if requested_device == "cuda" and args.device.type != "cuda":
        raise ValueError("The selected runtime did not initialize CUDA.")
    with torch.inference_mode():
        if args.action == "encode":
            encode(args, workload, sd, torch)
        else:
            measure(args, workload, management, sample, sd, torch, comfy_version)


if __name__ == "__main__":
    main()
