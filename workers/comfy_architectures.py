"""Read ComfyUI's native denoiser registry and identify safetensors layouts."""

import argparse
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
from unittest.mock import patch

os.environ.pop("SSLKEYLOGFILE", None)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
MAX_HEADER = 100_000_000
MAX_TENSORS = 262_144
MAX_PACKING_WEIGHTS = 24_576
FORMATS = {
    "float8_e4m3fn": (8, 1, "float8_e4m3fn"), "float8_e5m2": (8, 1, "float8_e5m2"),
    "int8_tensorwise": (8, 1, "int8"), "convrot_w4a4": (4, 64, "int8"),
    "asym_w4a8_int8": (4, 16, "int8"), "w3a8_int8": (3, 64, "int8"),
    "w5a8_int8": (5, 64, "int8"), "w6a8_int8": (6, 32, "int8"),
    "mxfp8": (8, 32, "float8_e4m3fn"), "nvfp4": (4, 16, "uint8"),
}
PACKING_AUXILIARIES = ("comfy_quant", "weight_scale", "weight_scale_2", "weight_s_rel",
                       "weight_s_channel", "weight_codebook")
SD20_PREDICTION_BIAS = "output_blocks.11.1.transformer_blocks.0.norm1.bias"


def ordinary(path):
    details = path.lstat()
    return stat.S_ISREG(details.st_mode) and not (
        getattr(details, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def read_header(stream, length):
    raw_length = stream.read(8)
    if len(raw_length) != 8:
        raise ValueError("Incomplete safetensors header.")
    size = struct.unpack("<Q", raw_length)[0]
    if not 2 <= size <= min(MAX_HEADER, length - 8):
        raise ValueError("Invalid safetensors header bound.")
    return json.loads(stream.read(size))


def header(path):
    if not ordinary(path):
        raise ValueError("The model must be an ordinary local file.")
    with path.open("rb") as stream:
        return read_header(stream, os.fstat(stream.fileno()).st_size)


def weights(path, torch):
    allowed = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
               "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
               "U16": torch.uint16, "U32": torch.uint32, "U64": torch.uint64, "BOOL": torch.bool}
    for token, dtype in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2"), ("F8_E8M0", "float8_e8m0fnu")):
        if hasattr(torch, dtype):
            allowed[token] = getattr(torch, dtype)
    members = None
    if path.name.endswith(".safetensors.index.json"):
        if not ordinary(path) or path.stat().st_size > MAX_HEADER:
            raise ValueError("The shard index exceeds its size bound.")
        members = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        if not members or len(members) > MAX_TENSORS:
            raise ValueError("The shard index exceeds its tensor bound.")
        names = sorted(set(members.values()))
        if len(names) > 1024 or any(Path(n).name != n or any(c in n for c in "\\/:") or
                                  not n.endswith(".safetensors") for n in names):
            raise ValueError("Shard paths must identify adjacent safetensors files.")
        paths = [path.parent / name for name in names]
    elif path.suffix.lower() == ".safetensors":
        paths = [path]
    else:
        raise ValueError("The native shape probe accepts safetensors weights and shard indices.")

    tensors = {}
    metadata = None
    for shard in paths:
        entries = header(shard)
        found = entries.pop("__metadata__", {})
        metadata = found if metadata is None else {k: value for k, value in metadata.items() if found.get(k) == value}
        for name, record in entries.items():
            shape = record["shape"]
            if name in tensors or len(tensors) >= MAX_TENSORS or len(shape) > 16 or any(
                not isinstance(d, int) or not 0 <= d <= 2**40 for d in shape
            ) or members is not None and members.get(name) != shard.name:
                raise ValueError("The model has an invalid shape or shard map.")
            tensors[name] = torch.empty(shape, dtype=allowed.get(record["dtype"], torch.uint8), device="meta")
    if members is not None and set(tensors) != set(members):
        raise ValueError("The model is missing indexed tensors.")
    return tensors, metadata


def packing_model(config, state, prefix, torch, device):
    if config.unet_config.get("audio_model") != "ace1.5":
        return config.get_model(state, prefix, device=device)

    from comfy.ldm.ace.ace_step15 import FSQ

    initialize = FSQ.__init__

    def initialize_codebook(layer, levels, dim=None, device=None, dtype=None, operations=None):
        # ComfyUI derives a scalar from this fixed, nonpersistent codebook during construction.
        # Its dimension must match the codebook so this exception cannot create CPU projections.
        if (dim not in (None, len(levels)) or not 1 <= len(levels) <= 8 or
                any(type(level) is not int or not 2 <= level <= 16 for level in levels) or
                math.prod(levels) > 65_536):
            raise ValueError("ACE-Step codebook exceeds the header-only probe bound.")
        return initialize(layer, levels, dim, torch.device("cpu"), dtype, operations)

    with patch.object(FSQ, "__init__", initialize_codebook):
        return config.get_model(state, prefix, device=device)


def packing_weights(config, state, prefix, torch):
    from comfy import ops

    device = torch.device("meta")
    config.custom_operations = ops.manual_cast
    dtype = torch.bfloat16 if torch.bfloat16 in config.supported_inference_dtypes else torch.float32
    config.set_inference_dtype(dtype, dtype, device=device)
    native = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    with torch.device(device):
        model = packing_model(config, state, prefix, torch, device)
        denoiser = getattr(model, "diffusion_model", None)
        if denoiser is None:
            return []
        processed = config.process_unet_state_dict(native.copy())
        source_names = {id(value): key for key, value in native.items()}
        routes = {}
        for name, layer in denoiser.named_modules():
            if not name or type(layer) not in (ops.manual_cast.Linear, ops.disable_weight_init.Linear):
                continue
            target = name + ".weight"
            value = processed.get(target)
            source = source_names.get(id(value))
            if source and source.endswith(".weight") and tuple(value.shape) == (layer.out_features, layer.in_features):
                routes[source] = target
        if len(routes) > MAX_PACKING_WEIGHTS:
            raise ValueError("The native linear layout exceeds the packing manifest bound.")

        # A rename can pass the weight alone. Check the auxiliary tensors through
        # the same transform before treating the destination module as packable.
        markers = {}
        for key in routes:
            for suffix in PACKING_AUXILIARIES:
                marker_name = key.removesuffix("weight") + suffix
                if marker_name not in native:
                    markers[marker_name] = torch.empty((1,), device=device, dtype=torch.uint8)
        with_markers = config.process_unet_state_dict(native | markers)
        result = []
        for key, destination in routes.items():
            original = key.removesuffix("weight")
            target = destination.removesuffix("weight")
            if all(original + suffix in markers and with_markers.get(target + suffix) is markers[original + suffix]
                   for suffix in PACKING_AUXILIARIES):
                result.append(prefix + key)
        return result


class TrackedState(dict):
    def __init__(self, state):
        super().__init__(state)
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)


def packing_formats(detection, expected, state, prefix, metadata, candidates, torch, quant_algorithms):
    traced = TrackedState(state)
    detection.model_config_from_unet(traced, prefix, metadata=metadata)

    def same_layout(overrides):
        try:
            matched = detection.model_config_from_unet(state | overrides, prefix, metadata=metadata)
            return matched is not None and (type(matched), matched.unet_config) == expected
        except (NotImplementedError, RuntimeError, ValueError, TypeError, AttributeError, KeyError):
            return False

    formats = {}
    formats_to_check = {name: spec for name, spec in FORMATS.items() if name in quant_algorithms}
    if expected[1].get("image_model") == "flux":
        formats_to_check["bitsandbytes_nf4"] = (4, 64, "uint8")
        formats_to_check["bitsandbytes_fp4"] = (4, 64, "uint8")
    for name, (bits, alignment, dtype) in formats_to_check.items():
        if name == "bitsandbytes_fp4" and "bitsandbytes_nf4" in formats:
            formats[name] = formats["bitsandbytes_nf4"]
            continue
        block_float = name in ("mxfp8", "nvfp4")
        changes = {}
        for key in candidates:
            rows, columns = state[key].shape
            if rows == 0 or not 32 <= columns <= 1_048_576 or not block_float and columns % alignment:
                continue
            if name.startswith("bitsandbytes_"):
                shape = (rows * columns // 2, 1)
            elif block_float:
                shape = ((rows + alignment - 1) // alignment * alignment,
                         ((columns + alignment - 1) // alignment * alignment) * bits // 8)
            else:
                shape = (rows, columns * bits // 8)
            changes[key] = torch.empty(shape, dtype=getattr(torch, dtype), device="meta")
        if changes and same_layout(changes):
            formats[name] = []
        elif changes:
            protected = {key for key in traced.read if key in changes and
                         (changes[key].shape != state[key].shape or changes[key].dtype != state[key].dtype)}
            reduced = {key: value for key, value in changes.items() if key not in protected}
            if reduced and same_layout(reduced):
                formats[name] = sorted(protected)
    return formats


def canonical_diffusers(detection, config, state, metadata):
    from comfy import utils

    try:
        names = utils.unet_to_diffusers(config.unet_config)
        mapped = {name: names[name] for name in state}
        if len(set(mapped.values())) != len(state):
            return None
        canonical = {mapped[name]: tensor for name, tensor in state.items()}
        detected = detection.model_config_from_unet(canonical, "", metadata=metadata)
        if detected is not None and type(detected) is type(config):
            return canonical, mapped, detected
    except (NotImplementedError, RuntimeError, ValueError, TypeError, AttributeError, KeyError):
        pass
    return None


def sd20_prediction_bias(path, state, prefix, canonical_names, torch):
    # The stock SD2 loader uses this bias's standard deviation to choose EPS or V-prediction.
    # Read the single bounded value tensor so the meta-device layout probe makes the same choice.
    name = prefix + SD20_PREDICTION_BIAS
    placeholder = state.get(name)
    if placeholder is None:
        return
    if placeholder.ndim != 1 or not 0 < placeholder.numel() <= 16_384 or not placeholder.is_floating_point():
        raise ValueError("Invalid Stable Diffusion 2 prediction-bias tensor.")
    original = next((key for key, target in canonical_names.items() if target == name), name)
    member = path
    if path.name.endswith(".safetensors.index.json"):
        if not ordinary(path) or path.stat().st_size > MAX_HEADER:
            raise ValueError("The shard index exceeds its size bound.")
        filename = json.loads(path.read_text(encoding="utf-8"))["weight_map"][original]
        if Path(filename).name != filename or any(c in filename for c in "\\/:"):
            raise ValueError("The prediction-bias shard must be an adjacent file.")
        member = path.parent / filename
    if not ordinary(member):
        raise ValueError("The prediction-bias shard must be an ordinary local file.")
    formats = {torch.float32: "F32", torch.float64: "F64", torch.float16: "F16", torch.bfloat16: "BF16"}
    with member.open("rb") as stream:
        length = os.fstat(stream.fileno()).st_size
        entry = read_header(stream, length)[original]
        data_start = stream.tell()
        if tuple(entry["shape"]) != tuple(placeholder.shape) or entry["dtype"] != formats[placeholder.dtype]:
            raise ValueError("The Stable Diffusion 2 prediction-bias header changed.")
        start, end = entry["data_offsets"]
        size = placeholder.numel() * placeholder.element_size()
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= length - data_start or end - start != size:
            raise ValueError("Invalid Stable Diffusion 2 prediction-bias offsets.")
        stream.seek(data_start + start)
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("The Stable Diffusion 2 prediction-bias payload is incomplete.")
    # An owned buffer avoids PyTorch mapped-storage faults inside the Windows worker job.
    state[name] = torch.frombuffer(bytearray(raw), dtype=placeholder.dtype)


def main():
    if os.environ.get("MFC_WORKER_GATE") == "1" and sys.stdin.readline().strip() != "inspect":
        raise SystemExit("The parent did not establish the architecture probe boundary.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--dependency-overlay", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--packing-layout", action="store_true")
    parser.add_argument("--load", choices=("checkpoint", "diffusion"))
    parser.add_argument("--load-text", type=Path)
    parser.add_argument("--load-vae", type=Path)
    args = parser.parse_args()
    if args.load and (args.source is None or args.packing_layout):
        parser.error("A load check requires one safetensors file.")
    if (args.load_text or args.load_vae) and args.load != "diffusion":
        parser.error("Companion files apply only to the diffusion loader.")
    if args.site_packages:
        sys.path.insert(0, str(args.site_packages.resolve(strict=True)))
    if args.dependency_overlay:
        sys.path.insert(0, str(args.dependency_overlay.resolve(strict=True)))
    sys.path.insert(0, str(args.comfy.resolve(strict=True)))
    sys.argv = [sys.argv[0], "--cpu", "--disable-auto-launch", "--disable-metadata"]
    from comfy import options

    options.enable_args_parsing()
    if args.load:
        from comfyui_version import __version__
        print(json.dumps(load_model(args, __version__), separators=(",", ":")), flush=True)
        return
    import comfy.model_detection as detection
    from comfy.quant_ops import QUANT_ALGOS
    from comfy.supported_models import SD20, models
    from comfyui_version import __version__
    import torch

    if args.source is None:
        registry = [{"name": model.__name__, "supportedDtypes": [str(t).removeprefix("torch.") for t in model.supported_inference_dtypes]}
                    for model in models]
        result = {"comfyVersion": __version__, "models": registry, "nativeFormats": sorted(QUANT_ALGOS)}
    else:
        state, metadata = weights(args.source, torch)
        prefix = detection.unet_prefix_from_state_dict(state)
        detected = None
        native = False
        canonical_names = {}
        status = "NoNativeDenoiserMatch"
        try:
            detected = detection.model_config_from_unet(state, prefix, metadata=metadata) if any(
                name.startswith(prefix) for name in state
            ) else None
            if detected is None and prefix:
                prefix = ""
                detected = detection.model_config_from_unet(state, "", metadata=metadata)
            native = detected is not None
            if detected is None:
                detected = detection.model_config_from_diffusers_unet(state)
        except (NotImplementedError, RuntimeError):
            status = "RequiresWeightValues"
        if detected is not None:
            status = "NativeDenoiserLayout" if native else "DiffusersLayout"
            if not native and args.packing_layout:
                renamed = canonical_diffusers(detection, detected, state, metadata)
                if renamed is not None:
                    state, canonical_names, detected = renamed
                    prefix = ""
                    native = True
                    status = "CanonicalDiffusersLayout"
        result = {"comfyVersion": __version__, "status": status, "model": type(detected).__name__ if detected else None,
                  "tensors": len(state)}
        if detected is not None:
            result["supportedDtypes"] = [str(dtype).removeprefix("torch.") for dtype in detected.supported_inference_dtypes]
            family = {"WAN22_T2V": "wan22_5b", "ZImage": "z_image", "HunyuanVideo15": "hunyuan_video15"}
            result["architecture"] = (family.get(type(detected).__name__) or detected.unet_config.get("image_model") or
                                      detected.unet_config.get("audio_model") or type(detected).__name__)
        if args.packing_layout and native:
            try:
                if isinstance(detected, SD20):
                    sd20_prediction_bias(args.source, state, prefix, canonical_names, torch)
                expected = type(detected), dict(detected.unet_config)
                result["packingWeights"] = packing_weights(detected, state, prefix, torch)
                result["packingFormats"] = packing_formats(detection, expected, state, prefix, metadata,
                    result["packingWeights"], torch, QUANT_ALGOS)
                if canonical_names:
                    original_names = {target: source for source, target in canonical_names.items()}
                    result["packingWeights"] = [original_names[name] for name in result["packingWeights"]]
                    result["packingFormats"] = {fmt: [original_names[name] for name in protected]
                                                for fmt, protected in result["packingFormats"].items()}
                    result["canonicalNames"] = canonical_names
                result["packingLayout"] = "NativeLinears" if result["packingWeights"] else "NoUnmappedNativeLinears"
            except (NotImplementedError, RuntimeError, ValueError, TypeError, AttributeError, KeyError) as error:
                result["packingLayout"] = "NeedsArchitectureRecipe"
                result["packingReason"] = str(error)[:240]
    print(json.dumps(result, separators=(",", ":")), flush=True)


def load_model(args, version):
    from comfy import sd, utils
    import torch

    for path in (args.source, args.load_text, args.load_vae):
        if path is not None and (path.suffix.lower() != ".safetensors" or not ordinary(path)):
            raise ValueError("Expected an ordinary local safetensors file.")
    with torch.inference_mode():
        if args.load == "checkpoint":
            model, text, vae, *_ = sd.load_checkpoint_guess_config(str(args.source))
        else:
            model = sd.load_diffusion_model(str(args.source))
            text = vae = None
            if args.load_text:
                text = sd.load_clip([str(args.load_text)], clip_type=sd.CLIPType.QWEN_IMAGE)
            if args.load_vae:
                state, metadata = utils.load_torch_file(str(args.load_vae), return_metadata=True)
                vae = sd.VAE(sd=state, metadata=metadata)
        if model is None:
            raise ValueError("ComfyUI did not return a model.")
        if vae is not None:
            vae.throw_exception_if_invalid()
        return {"model": type(model.model.model_config).__name__, "comfyVersion": version,
                "textEncoderLoaded": text is not None, "vaeLoaded": vae is not None}


if __name__ == "__main__":
    main()
