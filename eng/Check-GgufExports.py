"""Open GGUF exports with City96's loader and exercise its CPU dequantizer."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
import sys
import types
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comfy", type=Path)
    parser.add_argument("loader", type=Path)
    parser.add_argument("artifacts", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--architecture", default="flux")
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--dependency-overlay", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.pop("SSLKEYLOGFILE", None)
    if args.site_packages:
        sys.path.insert(0, str(args.site_packages.resolve(strict=True)))
    if args.dependency_overlay:
        sys.path.insert(0, str(args.dependency_overlay.resolve(strict=True)))
    sys.path.insert(0, str(args.comfy.resolve(strict=True)))
    sys.argv = [sys.argv[0], "--cpu", "--disable-auto-launch", "--disable-metadata"]
    from comfy import options

    options.enable_args_parsing()
    package = types.ModuleType("mfc_reference_gguf")
    package.__path__ = [str(args.loader.resolve(strict=True))]
    sys.modules[package.__name__] = package
    loader = importlib.import_module(package.__name__ + ".loader")
    decode = importlib.import_module(package.__name__ + ".dequant").dequantize_tensor

    import gguf
    import torch

    torch.set_num_threads(5)
    evidence = []
    with torch.inference_mode():
        for artifact in args.artifacts:
            state, info = loader.gguf_sd_loader(str(artifact))
            candidates = [key for key, tensor in state.items() if key.endswith(".weight") and len(tensor.shape) == 2
                          and getattr(tensor, "tensor_type", None) not in (None, gguf.GGMLQuantizationType.F32,
                              gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16)]
            if info["arch_str"] != args.architecture or not candidates:
                raise RuntimeError(f"{artifact} did not contain a packed {args.architecture} denoiser.")
            first_of_type = {}
            for key in candidates:
                first_of_type.setdefault(state[key].tensor_type.name, key)
            probes = []
            for key in dict.fromkeys([*first_of_type.values(), *candidates[:3]]):
                weight = decode(state[key], dtype=torch.float32)
                values = torch.linspace(-0.1, 0.1, 2 * weight.shape[1]).reshape(2, weight.shape[1])
                result = torch.nn.functional.linear(values, weight)
                if not torch.isfinite(result).all():
                    raise RuntimeError(f"{artifact} produced invalid values at {key}.")
                probes.append({"name": key, "encoding": state[key].tensor_type.name, "shape": list(result.shape),
                               "rms": result.square().mean().sqrt().item()})
            with artifact.open("rb") as source:
                sha256 = hashlib.file_digest(source, "sha256").hexdigest()
            evidence.append({"artifact": str(artifact), "sha256": sha256, "architecture": info["arch_str"],
                             "tensor_count": len(state), "quantized_layers": len(candidates),
                             "encodings": dict(Counter(state[key].tensor_type.name for key in candidates)), "samples": probes})
            del state
    result = {"schema": "model-format-converter/gguf-consumer-evidence/v1", "torch": torch.__version__,
              "device": "cpu", "paired_generation": False, "artifacts": evidence}
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, sort_keys=True, indent=2, allow_nan=False)
    print(json.dumps({"passed": len(evidence)}))


if __name__ == "__main__":
    main()
