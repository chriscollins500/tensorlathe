"""Measure full native text-to-image requests and compare against the source checkpoint."""

import argparse
import json
import math
import os
import re
import statistics
import sys
import threading
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_extended import GATES as TRAJECTORY_GATES
from paired_native import (
    CASES,
    GATES,
    PRESETS,
    comfy_runtime,
    evidence,
    load_model,
    mapped_weights,
    prepare_sampler,
    release,
    text_encoder_paths,
    uses_split_weights,
    valid_assets,
)
from qwen_conditioning import CACHE_NAME, combine_measurements, load_or_prepare
from reference_evaluation import fingerprint

PROTOCOL = "native-gpu-fit/v1"
BASELINE_CACHE_VERSION = 1
WORKFLOW_CASES = (*CASES,
    ("holdout", 591043, ("A small green delivery van at the corner of a brick library in steady rain. Wide-angle "
     "street photograph, suspended raindrops, wet leaves and reflections in the paved courtyard.")),
    ("holdout", 820597, ("A flat-lay field notebook with sketches of constellations, a brass compass and a pencil. "
     "The cover title reads NIGHT SKY. Morning light on cream paper, fine graphite detail.")),
)


class DeviceMeter:
    """Sample whole-device usage during the request and retain the allocator high-water mark."""

    def __init__(self, api, device, capacity):
        self.api, self.device, self.capacity = api, device, capacity
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.samples = []
        self.failed = False

    def observe(self):
        free, total = self.api.mem_get_info(self.device)
        if free < 0 or free > total or total != self.capacity:
            raise ValueError("The GPU driver returned inconsistent memory counters.")
        self.samples.append(total - free)

    def _poll(self):
        try:
            while not self.stop.wait(0.05):
                self.observe()
        except (RuntimeError, ValueError):
            self.failed = True

    def __enter__(self):
        self.api.synchronize(self.device)
        self.api.reset_peak_memory_stats(self.device)
        self.observe()
        self.started = time.perf_counter()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def finish(self):
        self.api.synchronize(self.device)
        duration = time.perf_counter() - self.started
        self.stop.set()
        self.thread.join()
        self.observe()
        reserved = self.api.max_memory_reserved(self.device)
        if self.failed:
            raise ValueError("The GPU driver stopped reporting device memory during the benchmark.")
        return {
            "seconds": duration,
            "peak_allocated_bytes": self.api.max_memory_allocated(self.device),
            "peak_reserved_bytes": reserved,
            "sampled_device_used_bytes": max(self.samples),
            "device_peak_bytes": max(reserved, max(self.samples)),
            "device_used_before_bytes": self.samples[0],
        }


def qualification_gates(family):
    return TRAJECTORY_GATES if family in ("z_image", "qwen_image") else GATES


def encode_request(clip, prompt, negative):
    return (clip.encode_from_tokens_scheduled(clip.tokenize(prompt)),
            clip.encode_from_tokens_scheduled(clip.tokenize(negative)))


def denoise_request(model, generate, seed, conditioning, meter, checkpoints):
    prediction = {}

    def on_step(step, denoised, _current, _total):
        if step in checkpoints:
            prediction[checkpoints[step]] = denoised.detach().cpu().float().clone()
        meter.observe()

    started = time.perf_counter()
    latent = generate(seed, *conditioning, on_step)
    denoise_seconds = time.perf_counter() - started
    if prediction.keys() != set(checkpoints.values()):
        raise ValueError("The native sampler did not return the required denoising checkpoints.")
    return {**prediction, "final_latent": latent,
            "denoise": {"seconds": denoise_seconds, "model_weight_bytes": model.model_size(),
                        "loaded_weight_bytes": model.loaded_size(), "uses_dynamic_offload": model.is_dynamic(),
                        "peak_allocated_bytes": meter.api.max_memory_allocated(meter.device),
                        "sampled_device_used_bytes": max(meter.samples)}}


def decode_request(vae, latent):
    started = time.perf_counter()
    image = vae.decode(latent).detach().cpu().float()
    return {"image": image, "decode": {"seconds": time.perf_counter() - started}}


def record_request(case, row, measured):
    split, seed, _ = case
    print(f"{split} seed {seed}: {measured['seconds']:.2f}s end to end, "
          f"{measured['device_peak_bytes'] / (1 << 30):.2f} GiB peak", flush=True)
    denoise = row["denoise"]
    measured["denoiser_offloaded_bytes"] = max(0, denoise["model_weight_bytes"] - denoise["loaded_weight_bytes"])
    return row | {"workflow": measured}


def render(model, clip, vae, generate, case, meter, checkpoints, negative):
    _, seed, prompt = case
    row = denoise_request(model, generate, seed, encode_request(clip, prompt, negative), meter, checkpoints)
    row.update(decode_request(vae, row["final_latent"]))
    return record_request(case, row, meter.finish())


def summarize_arm(load_seconds, cold, rows, first_is_cold=False):
    warm = [row["workflow"] for row in rows[int(first_is_cold):]]
    return {"load": {"seconds": load_seconds}, "rows": rows, "timings": {
        "cold": cold, "warm": warm, "median_warm_seconds": statistics.median(run["seconds"] for run in warm),
        "peak_device_bytes": max(run["device_peak_bytes"] for run in (cold, *warm)),
        "denoiser_offloaded_bytes": max(run["denoiser_offloaded_bytes"] for run in (cold, *warm)),
    }}


def open_vae(args, sd, torch):
    state, metadata = mapped_weights(args.vae, torch)
    vae = sd.VAE(sd=state, metadata=metadata)
    vae.throw_exception_if_invalid()
    return vae


def qwen_prompts(args):
    return tuple(dict.fromkeys([case[2] for case in args.cohort] + [args.negative]))


def measure_qwen_text(args, preset, management, sd, torch, api, capacity, prompts):
    print("Qwen stage: text encoding", flush=True)
    clip = None
    try:
        with DeviceMeter(api, args.device, capacity) as meter:
            clip = sd.load_clip([str(args.text)], clip_type=getattr(sd.CLIPType, preset.clip))
            load = meter.finish()
        encoded, statistics = {}, {}
        for prompt in prompts:
            with DeviceMeter(api, args.device, capacity) as meter:
                condition = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
                encoded[prompt] = [[embedding.detach().cpu() if torch.is_tensor(embedding) else embedding,
                                    {key: value.detach().cpu() if torch.is_tensor(value) else value
                                     for key, value in fields.items()}]
                                   for embedding, fields in condition]
                del condition
                statistics[prompt] = meter.finish()
        return {"encoded": encoded, "load": load, "prompts": statistics}
    finally:
        clip = None
        release(management)


def run_staged_qwen(args, preset, path, management, sample, sd, torch, api, capacity, checkpoints, prepared):
    cases = args.cohort if args.sampling is not None else (("cold", *args.cohort[0][1:]), *args.cohort)

    def stage(name, load, inputs, execute):
        print(f"Qwen stage: {name}", flush=True)
        resident = None
        results, measurements = [], []
        try:
            for index, value in enumerate(inputs):
                with DeviceMeter(api, args.device, capacity) as meter:
                    if index == 0:
                        started = time.perf_counter()
                        resident = load()
                        load_seconds = time.perf_counter() - started
                    results.append(execute(resident, value, meter))
                    measurements.append(meter.finish())
            return results, measurements, load_seconds
        finally:
            resident = None
            release(management)

    def open_denoiser():
        model, _, _ = load_model(args, sd, path, torch)
        generate = prepare_sampler(args, preset, sample, model, torch, args.width, args.height)
        return model, generate

    def conditioning(prompt):
        return tuple([[embedding, fields.copy()] for embedding, fields in prepared["encoded"][text]]
                     for text in (prompt, args.negative))

    rows, denoise_stats, denoise_load = stage("denoising", open_denoiser,
        ((seed, conditioning(prompt)) for _, seed, prompt in cases),
        lambda loaded, item, meter: denoise_request(*loaded, *item, meter, checkpoints))
    decoded, decode_stats, decode_load = stage("VAE decode", lambda: open_vae(args, sd, torch),
        (row["final_latent"] for row in rows), lambda vae, latent, _: decode_request(vae, latent))

    measured = []
    for index, (case, row, image, denoise, decode) in enumerate(zip(cases, rows, decoded, denoise_stats, decode_stats, strict=True)):
        _, _, prompt = case
        text = combine_measurements(prepared["prompts"][prompt], prepared["prompts"][args.negative])
        if index == 0:
            text = combine_measurements(prepared["load"], text)
        stages = {"text": text, "denoise": denoise, "decode": decode}
        workflow = combine_measurements(*stages.values()) | {"stages": stages}
        measured.append(record_request(case, row | image, workflow))
    first_is_cold = args.sampling is not None
    rows = measured if first_is_cold else measured[1:]
    return summarize_arm(prepared["load"]["seconds"] + denoise_load + decode_load,
                         measured[0]["workflow"], rows, first_is_cold)


def run_arm(args, preset, path, model_management, sample, sd, torch, api, capacity, prepared=None):
    release(model_management)
    print(f"Benchmarking {path} at {args.width}x{args.height}", flush=True)
    model = clip = vae = generate = None
    checkpoints = {0: "first_denoised"}
    if "middle_denoised" in qualification_gates(args.family):
        checkpoints[preset.steps // 2] = "middle_denoised"
    if args.family == "qwen_image":
        if prepared is None:
            prepared = measure_qwen_text(args, preset, model_management, sd, torch, api, capacity, qwen_prompts(args))
        return run_staged_qwen(args, preset, path, model_management, sample, sd, torch, api, capacity, checkpoints, prepared)
    try:
        with DeviceMeter(api, args.device, capacity) as meter:
            started = time.perf_counter()
            model, clip, vae = load_model(args, sd, path, torch)
            generate = prepare_sampler(args, preset, sample, model, torch, args.width, args.height)
            if uses_split_weights(args):
                clip = sd.load_clip([str(path) for path in text_encoder_paths(args)], clip_type=getattr(sd.CLIPType, preset.clip))
                state, metadata = mapped_weights(args.vae, torch)
                vae = sd.VAE(sd=state, metadata=metadata)
                del state
            if clip is None or vae is None:
                raise ValueError("The rendering pipeline could not load its text encoder and decoder.")
            vae.throw_exception_if_invalid()
            load_seconds = time.perf_counter() - started
            first_is_cold = args.sampling is not None
            first = args.cohort[0] if first_is_cold else ("cold", *args.cohort[0][1:])
            cold = render(model, clip, vae, generate, first, meter, checkpoints, args.negative)

        rows = [cold] if first_is_cold else []
        for case in args.cohort[int(first_is_cold):]:
            with DeviceMeter(api, args.device, capacity) as meter:
                rows.append(render(model, clip, vae, generate, case, meter, checkpoints, args.negative))
        return summarize_arm(load_seconds, cold["workflow"], rows, first_is_cold)
    finally:
        generate = model = clip = vae = None
        release(model_management)


def baseline_arm(args, common, run):
    path = args.baseline_cache
    generate = lambda: run_arm(*run[:2], args.source, *run[2:])
    if path is None:
        return generate(), False, None

    gates = qualification_gates(args.family)

    from safetensors import safe_open
    from safetensors.torch import save

    # For HiDream the denoised prediction, latent and decoded RGB are all full size.
    bytes_per_pixel = 72 if args.family == "hidream_o1" else 32
    limit = bytes_per_pixel * (2 if args.sampling is not None else 1) * args.width * args.height + (1 << 20)
    identity = json.dumps({
        "cache_version": BASELINE_CACHE_VERSION, "run": common, "cases": args.cohort, "gates": gates,
        "comfy_root": str(args.comfy.resolve()), "worker": fingerprint(Path(__file__)),
        "native_worker": fingerprint(Path(__file__).with_name("paired_native.py")),
    }, sort_keys=True)
    if path.exists():
        if not path.is_file() or path.stat().st_size > limit:
            raise ValueError("The saved GPU reference is not a bounded tensor file.")
        with safe_open(path, framework="pt", device="cpu") as cached:
            metadata = cached.metadata()
            if metadata is None or metadata.get("identity") != identity:
                raise ValueError("The saved GPU reference belongs to a different workload or runtime.")
            arm = json.loads(metadata["measurement"])
            if len(arm["rows"]) != len(args.cohort) or set(cached.keys()) != {
                f"{i}.{key}" for i in range(len(args.cohort)) for key in gates
            }:
                raise ValueError("The saved GPU reference is incomplete.")
            for i, row in enumerate(arm["rows"]):
                for key in gates:
                    row[key] = cached.get_tensor(f"{i}.{key}")
        print("Reusing the job's paired floating-point reference", flush=True)
        return arm, True, fingerprint(path)

    arm = generate()
    tensors, rows = {}, []
    for i, row in enumerate(arm["rows"]):
        tensors.update({f"{i}.{key}": row[key].cpu().contiguous() for key in gates})
        rows.append({key: value for key, value in row.items() if key not in gates})
    measurement = json.dumps({**arm, "rows": rows}, allow_nan=False)
    payload = save(tensors, metadata={"identity": identity, "measurement": measurement})
    if len(payload) > limit:
        raise ValueError("The measured reference exceeds the planned GPU staging space.")
    temporary = path.with_name(path.name + ".new")
    temporary.unlink(missing_ok=True)
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return arm, False, fingerprint(path)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=PRESETS)
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path, nargs="+")
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--text", type=Path, action="append", dest="text_encoders")
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda"), default="auto")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dependency-overlay", type=Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--baseline-cache", type=Path)
    parser.add_argument("--conditioning-cache", type=Path)
    parser.add_argument("--locked-source-sha256")
    parser.add_argument("--sampling", type=Path)
    parser.add_argument("--candidate-vram-bytes", type=int)
    args = parser.parse_args()
    args.text = args.text_encoders[-1] if args.text_encoders else None
    if any(n < 256 or n > 2048 or n % 32 for n in (args.width, args.height)):
        parser.error("Use width and height from 256 to 2048 in multiples of 32.")
    if not valid_assets(args):
        parser.error("The split native model requires its matching text encoder and VAE.")
    if args.locked_source_sha256 and (os.environ.get("MFC_WORKER_GATE") != "1" or args.baseline_cache is None or
                                     not re.fullmatch("[a-f0-9]{64}", args.locked_source_sha256)):
        parser.error("A pinned source digest requires a parent-owned GPU Fit job.")
    if args.conditioning_cache is not None and (not args.locked_source_sha256 or args.family != "qwen_image"
            or args.conditioning_cache != args.baseline_cache.with_name(CACHE_NAME)):
        parser.error("The Qwen conditioning must use the parent-owned GPU Fit staging directory.")
    if args.candidate_vram_bytes is not None and args.candidate_vram_bytes <= 0:
        parser.error("Use a positive candidate GPU budget.")
    return args


def sampling_settings(args, preset):
    args.cohort = CASES if args.sampling is None else WORKFLOW_CASES
    args.aura_shift, args.negative = None, ""
    if args.sampling is None:
        return preset, None
    if args.sampling.is_symlink() or not args.sampling.is_file() or args.sampling.stat().st_size > 65536:
        raise ValueError("The image sampling profile must be a bounded JSON file.")
    raw = args.sampling.read_bytes()
    settings = json.loads(raw)
    names = {"steps": "steps", "guidance": "cfg", "sampler": "sampler", "scheduler": "scheduler"}
    preset = replace(preset, **{field: settings[key] for key, field in names.items() if settings.get(key) is not None})
    args.aura_shift = settings.get("auraFlowShift")
    args.negative = settings.get("negativePrompt") or ""
    if (type(preset.steps) is not int or not 2 <= preset.steps <= 100 or not math.isfinite(preset.cfg)
            or not 0 <= preset.cfg <= 30 or not isinstance(args.negative, str) or len(args.negative) > 8192
            or (args.aura_shift is not None and (not math.isfinite(args.aura_shift) or not 0 <= args.aura_shift <= 100
                or args.aura_shift and args.family not in ("qwen_image", "z_image")))):
        raise ValueError("Invalid image sampling options.")
    from comfy.samplers import KSampler
    if preset.sampler not in KSampler.SAMPLERS or preset.scheduler not in (*KSampler.SCHEDULERS, "flux2"):
        raise ValueError("The selected ComfyUI runtime does not provide that sampler or scheduler.")
    import hashlib
    return preset, hashlib.sha256(raw).hexdigest()


def main():
    if os.environ.get("MFC_WORKER_GATE") == "1" and sys.stdin.readline().strip() != "verify":
        raise SystemExit("The parent did not establish the evaluation boundary.")
    args = arguments()
    model_management, sample, sd, torch, comfy_version = comfy_runtime(args)
    preset, sampling_sha = sampling_settings(args, PRESETS[args.family])
    api = getattr(torch, args.device.type) if args.device.type in ("cuda", "xpu") else None
    if api is None or not hasattr(api, "mem_get_info"):
        raise ValueError("Fit my GPU needs a ComfyUI GPU runtime that reports device memory.")
    device = "hip" if args.device.type == "cuda" and torch.version.hip else args.device.type
    adapter = api.get_device_properties(args.device)
    _, capacity = api.mem_get_info(args.device)
    if args.family == "qwen_image":
        model_management.EXTRA_RESERVED_VRAM = max(model_management.EXTRA_RESERVED_VRAM, capacity // 8)
    common = {"schema": "model-format-converter/runtime-evidence/v1", "family": args.family,
              "runtime": "ComfyUI native", "comfyui": comfy_version, "torch": str(torch.__version__),
              "device": device, "adapter": {"name": adapter.name, "memory_bytes": capacity,
                                           "index": args.device.index},
              "source_sha256": args.locked_source_sha256 or fingerprint(args.source),
              "references": {p.name: fingerprint(p) for p in (*text_encoder_paths(args), args.vae) if p},
              "width": args.width, "height": args.height, "steps": preset.steps, "guidance": preset.cfg,
              "sampler": preset.sampler, "scheduler": preset.scheduler,
              "workload": "native text-to-image, batch 1, one cold and two warm requests per recipe"}
    if args.family == "qwen_image":
        common["workload"] += ", staged text, denoising, and VAE decode"
    if sampling_sha is not None:
        common.update(sampling_sha256=sampling_sha, aura_flow_shift=args.aura_shift,
                      workload=f"native text-to-image, batch 1, {len(args.cohort) - 1} full holdouts")
    common["dependencies"] = {}
    for package in ("comfy-kitchen", "comfy-aimdo"):
        try:
            common["dependencies"][package] = version(package)
        except PackageNotFoundError:
            pass
    reports, failures = [], []
    with torch.inference_mode():
        prepared = None
        if args.family == "qwen_image":
            prompts = qwen_prompts(args)
            identity = json.dumps({"inputs": common, "prompts": prompts, "clip": preset.clip,
                                   "worker": fingerprint(Path(__file__)),
                                   "cache_code": fingerprint(Path(__file__).with_name("qwen_conditioning.py")),
                                   "loader": fingerprint(args.comfy / "comfy/sd.py")}, sort_keys=True)
            prepared = load_or_prepare(args.conditioning_cache, args.baseline_cache, identity, prompts,
                lambda: measure_qwen_text(args, preset, model_management, sd, torch, api, capacity, prompts),
                torch, capacity)
            common["conditioning_sha256"] = prepared["sha256"]
            if prepared["reused"]:
                print("Reusing the job's encoded Qwen conditioning", flush=True)
        run = (args, preset, model_management, sample, sd, torch, api, capacity, prepared)
        baseline, reused, baseline_digest = baseline_arm(args, common, run)
        reserve_reference = model_management.EXTRA_RESERVED_VRAM
        if args.candidate_vram_bytes is not None and args.candidate_vram_bytes < capacity:
            model_management.EXTRA_RESERVED_VRAM = max(reserve_reference, capacity - args.candidate_vram_bytes + (256 << 20))
        for path in args.converted:
            try:
                candidate = run_arm(*run[:2], path, *run[2:])
                result = evidence([baseline, candidate], qualification_gates(args.family), args.cohort)
                result.update(common)
                result["artifact_sha256"] = fingerprint(path)
                result["gpu_fit"] = {"protocol": PROTOCOL, "source": baseline["timings"],
                                     "export": candidate["timings"], "baseline_reused": reused,
                                     "baseline_sha256": baseline_digest}
                if args.candidate_vram_bytes is not None:
                    result["gpu_fit"]["candidate_vram_bytes"] = args.candidate_vram_bytes
                if prepared is not None:
                    result["gpu_fit"]["conditioning"] = {"reused": prepared["reused"],
                        "encoded_prompts": 0 if prepared["reused"] else len(prepared["encoded"]),
                        "measured_text_seconds": 0.0 if prepared["reused"] else prepared["load"]["seconds"] +
                            sum(item["seconds"] for item in prepared["prompts"].values())}
                reports.append(result)
                del candidate
            except (RuntimeError, ValueError) as error:
                if len(args.converted) == 1:
                    raise
                failures.append({"candidate": str(path), "reason": str(error)[:1000]})
    result = reports[0] if len(args.converted) == 1 else {
        "schema": "model-format-converter/gpu-fit-suite/v1", "reports": reports, "failures": failures,
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
