"""Matched conditioning, sampling and decoding through local ComfyUI."""

import argparse
import gc
import importlib
import json
import logging
import math
import mmap
import os
import struct
import sys
import time
import types
import warnings
from pathlib import Path

os.environ.pop("SSLKEYLOGFILE", None)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_evaluation import difference, fingerprint, split_evidence

CASES = (
    ("calibration", 603821, "A red enamel kettle on a blue wooden counter, clear window light"),
    ("calibration", 580113, "A fox sitting amid yellow birch trees, illustrated storybook"),
    ("holdout", 445910, "Three glass marbles on ivory fabric, close-up product photograph"),
    ("holdout", 925619, "An old lighthouse on a dark rocky island during a snowstorm"),
)
WIDTH, HEIGHT = 384, 320
SETTINGS = {"qwen": (8, 4.0, "simple"), "flux": (4, 1.0, "simple")}
GATES = {"first_denoised": 0.12, "final_latent": 0.30, "image": 0.30}


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=SETTINGS)
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--text", required=True, type=Path, nargs="+")
    parser.add_argument("--vae", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--embeddings-only", action="store_true")
    isolated = parser.add_mutually_exclusive_group()
    isolated.add_argument("--capture-qwen-reference", type=Path)
    isolated.add_argument("--read-qwen-reference", type=Path)
    parser.add_argument("--qwen-minimum-residency", action="store_true")
    args = parser.parse_args()
    args.isolated_qwen = args.capture_qwen_reference is not None or args.read_qwen_reference is not None
    if args.isolated_qwen and (args.family != "qwen" or args.embeddings_only):
        parser.error("Isolated arms are available for the Qwen paired comparison.")
    return args


def runtime(args):
    if args.site_packages is not None:
        sys.path.insert(0, str(args.site_packages.resolve(strict=True)))
    sys.path.insert(0, str(args.comfy.resolve(strict=True)))
    sys.argv = [sys.argv[0], "--disable-auto-launch", "--disable-metadata"]
    if args.device == "cpu":
        sys.argv.append("--cpu")
    elif getattr(args, "isolated_qwen", False):
        residency = "--novram" if args.qwen_minimum_residency else "--lowvram"
        sys.argv.extend([residency, "--disable-dynamic-vram"])
        streams = getattr(args, "qwen_async_offload_streams", None)
        if streams is None or getattr(args, "qwen_unpinned_offload", False):
            sys.argv.append("--disable-pinned-memory")
        if streams is None:
            sys.argv.append("--disable-async-offload")
        else:
            sys.argv.extend(["--async-offload", str(streams)])
    else:
        sys.argv.append("--novram" if args.family == "qwen" else "--lowvram")
    from comfy import options

    options.enable_args_parsing()
    from comfy import model_management, sample, sd, utils

    return model_management, sample, sd, utils


def conditioning(args, sd):
    clip_type = sd.CLIPType.QWEN_IMAGE if args.family == "qwen" else sd.CLIPType.FLUX
    clip = sd.load_clip([str(p) for p in args.text], clip_type=clip_type)
    if clip is None:
        raise ValueError("ComfyUI did not recognize the configured text encoder weights.")
    positive = [clip.encode_from_tokens_scheduled(clip.tokenize(prompt)) for _, _, prompt in CASES]
    return positive, clip.encode_from_tokens_scheduled(clip.tokenize(""))


def native_model(args, sd, path, torch):
    if path.suffix.lower() != ".gguf":
        if os.name == "nt" and os.environ.get("MFC_WORKER_GATE") == "1":
            # PyTorch's file-backed storage can fault under a Windows job on large models.
            # Map safetensors read-only and give the native loader the original tensor views.
            state, metadata = mapped_weights(path, torch)
            return sd.load_diffusion_model_state_dict(state, metadata=metadata, model_options={"dtype": torch.bfloat16})
        return sd.load_diffusion_model(str(path), model_options={"dtype": torch.bfloat16})
    if args.gguf is None:
        raise ValueError("Specify the compatible local ComfyUI-GGUF loader directory.")
    package = types.ModuleType("mfc_reference_gguf")
    package.__path__ = [str(args.gguf.resolve(strict=True))]
    sys.modules[package.__name__] = package
    load = importlib.import_module(package.__name__ + ".loader").gguf_sd_loader
    ops = importlib.import_module(package.__name__ + ".ops").GGMLOps()
    apply_patches = importlib.import_module(package.__name__ + ".nodes").GGUFModelPatcher
    state, details = load(str(path))
    patcher = sd.load_diffusion_model_state_dict(state, metadata=details.get("metadata", {}),
                                                model_options={"custom_operations": ops, "dtype": torch.bfloat16})
    if patcher is None:
        raise ValueError("ComfyUI did not recognize the source architecture in the GGUF.")
    patcher = apply_patches.clone(patcher)
    patcher.patch_on_device = False
    return patcher


def mapped_weights(path, torch):
    dtypes = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
              "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
              "U16": torch.uint16, "U32": torch.uint32, "U64": torch.uint64, "BOOL": torch.bool,
              "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}
    if hasattr(torch, "float8_e8m0fnu"):
        dtypes["F8_E8M0"] = torch.float8_e8m0fnu
    with path.open("rb") as stream:
        mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    size = struct.unpack_from("<Q", mapping)[0]
    if not 2 <= size <= min(100_000_000, len(mapping) - 8):
        raise ValueError("Invalid safetensors header size.")

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate safetensors field.")
        return result

    table = json.loads(mapping[8:8 + size], object_pairs_hook=unique)
    metadata = table.pop("__metadata__", {})
    rows = [(name, value, *value["data_offsets"]) for name, value in table.items()]
    if not rows or len(rows) > 262_144:
        raise ValueError("The checkpoint contains an unsupported number of tensors.")
    state, cursor = {}, 0
    base = 8 + size
    for name, entry, low, high in sorted(rows, key=lambda row: (row[2], row[3])):
        shape = entry["shape"]
        dtype = dtypes[entry["dtype"]]
        if len(shape) > 16 or any(not isinstance(d, int) or d < 0 for d in shape) or \
                low != cursor or not low <= high <= len(mapping) - base or high - low != math.prod(shape) * dtype.itemsize:
            raise ValueError("A safetensors descriptor does not match the mapped bytes.")
        count = math.prod(shape)
        if count:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="The given buffer is not writable")
                state[name] = torch.frombuffer(mapping, dtype=dtype, count=count, offset=base + low).reshape(shape)
        else:
            state[name] = torch.empty(shape, dtype=dtype)
        cursor = high
    if base + cursor != len(mapping):
        raise ValueError("The checkpoint contains bytes outside its tensor data.")
    return state, metadata


def sample_model(args, model, sample, torch, encoded, negative):
    if model is None:
        raise ValueError("ComfyUI did not recognize the diffusion model.")
    steps, guidance, scheduler = SETTINGS[args.family]
    trajectories = []
    for i, (split, seed, _) in enumerate(CASES):
        latent = torch.zeros([1, 16, HEIGHT // 8, WIDTH // 8], dtype=torch.float32)
        latent = sample.fix_empty_latent_channels(model, latent, 8)
        noise = sample.prepare_noise(latent, seed)
        trace = []

        def on_step(step, denoised, _x, _total, *, trace=trace):
            if step == 0:
                trace.append(denoised.detach().cpu().float())

        print(f"{split} seed {seed}, {steps} Euler steps", flush=True)
        result = sample.sample(model, noise, steps, guidance, "euler", scheduler, encoded[i], negative, latent,
                               callback=on_step, disable_pbar=True, seed=seed).detach().cpu().float()
        if len(trace) != 1:
            raise ValueError("The sampler did not return the matched first denoiser prediction.")
        trajectories.append({"first_denoised": trace[0], "final_latent": result})
    return trajectories


def assess(a, b):
    cases = [{"split": split, "seed": seed, "prompt": prompt,
              **{key: difference(x[key], y[key]) for key in GATES}}
             for (split, seed, prompt), x, y in zip(CASES, a, b, strict=True)]

    def metrics(row):
        return [(row[key]["relative_rmse"], gate) for key, gate in GATES.items()]

    evidence = split_evidence([row for row in cases if row["split"] == "calibration"],
                             [row for row in cases if row["split"] == "holdout"], metrics)
    return {"qualified": all(split["qualified"] for split in evidence.values()), "selection": evidence,
            "gates": {key + "_relative_rmse": value for key, value in GATES.items()}, "cases": cases}


def compare(args, model_management, sample, sd, utils, torch, encoded, negative):
    rounds = []
    for path in (args.source, args.converted):
        print(f"Loading {path.name}", flush=True)
        model = native_model(args, sd, path, torch)
        rounds.append(sample_model(args, model, sample, torch, encoded, negative))
        release(model_management)
        del model
        gc.collect()
    state, metadata = utils.load_torch_file(str(args.vae), safe_load=True, return_metadata=True)
    vae = sd.VAE(sd=state, metadata=metadata)
    vae.throw_exception_if_invalid()
    for group in rounds:
        for row in group:
            row["image"] = vae.decode(row["final_latent"]).detach().cpu().float()
    return assess(*rounds)


def evaluate_qwen_arm(args, management, sample, sd, torch, encoded, negative):
    device = management.get_torch_device()
    api = torch.cuda if device.type == "cuda" else None
    reserve = 0
    if api:
        _, capacity = api.mem_get_info(device)
        reserve = int(max(0.75, min(3.0, (capacity / (1 << 30)) * 0.125)) * (1 << 30))
        management.EXTRA_RESERVED_VRAM = reserve
        api.reset_peak_memory_stats(device)
    path = args.source if args.capture_qwen_reference else args.converted
    print(f"Loading {path.name} in an isolated arm with {reserve / (1 << 30):.2f} GiB GPU headroom", flush=True)
    start = time.monotonic()
    model = native_model(args, sd, path, torch)
    rows = sample_model(args, model, sample, torch, encoded, negative)
    loaded, weights = model.loaded_size(), model.model_size()
    del model
    release(management)
    state, metadata = mapped_weights(args.vae, torch)
    vae = sd.VAE(sd=state, metadata=metadata)
    vae.throw_exception_if_invalid()
    for row in rows:
        row["image"] = vae.decode(row["final_latent"]).detach().cpu().float()
    metrics = {"seconds": time.monotonic() - start, "reserve_gpu_bytes": reserve,
               "residency": "minimum" if args.qwen_minimum_residency else "limited",
               "model_weight_bytes": weights, "resident_weight_bytes": loaded}
    if api:
        metrics.update(peak_allocated_bytes=api.max_memory_allocated(device),
                       peak_reserved_bytes=api.max_memory_reserved(device))
    print(f"Isolated arm finished in {metrics['seconds']:.2f}s", flush=True)
    return rows, metrics


def isolated_qwen(args, management, sample, sd, torch, encoded, negative, identity):
    from safetensors import safe_open
    from safetensors.torch import save

    identity = json.dumps({"runtime": identity, "cases": CASES, "gates": GATES}, sort_keys=True)
    limit = 72 * WIDTH * HEIGHT + (1 << 20)
    if args.capture_qwen_reference:
        rows, metrics = evaluate_qwen_arm(args, management, sample, sd, torch, encoded, negative)
        tensors = {f"{i}.{key}": row[key].cpu().contiguous() for i, row in enumerate(rows) for key in GATES}
        payload = save(tensors, metadata={"identity": identity, "measurement": json.dumps(metrics, allow_nan=False)})
        if len(payload) > limit:
            raise ValueError("The Qwen reference exceeded its planned evidence size.")
        with args.capture_qwen_reference.open("xb") as stream:
            stream.write(payload)
        return None

    path = args.read_qwen_reference
    if path.stat().st_size > limit:
        raise ValueError("The Qwen reference exceeded its planned evidence size.")
    with safe_open(path, framework="pt", device="cpu") as data:
        metadata = data.metadata()
        if metadata is None or metadata.get("identity") != identity or set(data.keys()) != {
            f"{i}.{key}" for i in range(len(CASES)) for key in GATES
        }:
            raise ValueError("The isolated Qwen reference does not match this evaluation.")
        baseline = [{key: data.get_tensor(f"{i}.{key}") for key in GATES} for i in range(len(CASES))]
        baseline_measurement = json.loads(metadata["measurement"])
    rows, measurement = evaluate_qwen_arm(args, management, sample, sd, torch, encoded, negative)
    return assess(baseline, rows) | {"isolated_arms": {"source": baseline_measurement, "export": measurement}}


def release(model_management):
    model_management.unload_all_models()
    gc.collect()
    model_management.soft_empty_cache()


def main():
    if os.environ.get("MFC_WORKER_GATE") == "1" and sys.stdin.readline().strip() != "verify":
        raise SystemExit("The parent did not establish the evaluation boundary.")
    args = arguments()
    started = time.monotonic()
    if args.isolated_qwen:
        logging.basicConfig(level=logging.INFO)
    model_management, sample, sd, utils = runtime(args)
    import torch

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    with torch.inference_mode():
        encoded, negative = conditioning(args, sd)
        release(model_management)
        if args.embeddings_only:
            from safetensors.torch import save_file

            embeddings = {}
            for i, groups in enumerate(encoded):
                if len(groups) != 1:
                    raise ValueError("The evaluator requires a single unscheduled text encoding.")
                sequence, values = groups[0]
                embeddings[f"sequence.{i}"] = sequence.cpu().contiguous()
                embeddings[f"pooled.{i}"] = values["pooled_output"].cpu().contiguous()
            if args.out.exists():
                raise FileExistsError(args.out)
            save_file(embeddings, args.out, {p.name: fingerprint(p) for p in args.text})
            return
        steps, guidance, scheduler = SETTINGS[args.family]
        from comfyui_version import __version__ as comfy_version

        common = {
            "schema": "model-format-converter/runtime-evidence/v1", "family": args.family,
            "comfyui": comfy_version, "torch": str(torch.__version__), "device": args.device,
            "source_sha256": fingerprint(args.source),
            "references": {p.name: fingerprint(p) for p in [*args.text, args.vae]},
            "width": WIDTH, "height": HEIGHT, "sampler": "euler", "scheduler": scheduler,
            "steps": steps, "guidance": guidance,
        }
        if args.isolated_qwen:
            device = model_management.get_torch_device()
            if device.type == "cuda":
                adapter = torch.cuda.get_device_properties(device)
                common["adapter"] = {"name": adapter.name, "memory_bytes": adapter.total_memory, "index": device.index}
            result = isolated_qwen(args, model_management, sample, sd, torch, encoded, negative, common)
            if result is None:
                return
        else:
            result = compare(args, model_management, sample, sd, utils, torch, encoded, negative)
    result.update(common, runtime="ComfyUI native" if args.converted.suffix != ".gguf" else "ComfyUI with ComfyUI-GGUF",
                  artifact_sha256=fingerprint(args.converted), wall_seconds=time.monotonic() - started)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"Paired generation {'passed' if result['qualified'] else 'exceeded the gate'}", flush=True)


if __name__ == "__main__":
    main()
