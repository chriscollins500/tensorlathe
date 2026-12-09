"""Use a separate stock ComfyUI process to check a real native export."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comfy", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--dependency-overlay", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--max-weight-error", type=float, default=0.35)
    parser.add_argument("--cpu-threads", type=int, default=4)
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
    from comfy import sd
    from comfyui_version import __version__ as comfy_version
    from comfy_kitchen.tensor import QuantizedTensor
    from safetensors import safe_open
    import torch

    torch.set_num_threads(args.cpu_threads)
    if args.checkpoint:
        patcher = sd.load_checkpoint_guess_config(str(args.artifact), output_vae=False, output_clip=False)[0]
    else:
        patcher = sd.load_diffusion_model(str(args.artifact))
    if patcher is None:
        raise RuntimeError("Stock ComfyUI rejected the exported checkpoint.")
    model = patcher.model.diffusion_model
    result = []
    reference = safe_open(args.source, framework="pt", device="cpu") if args.source else nullcontext(None)
    with torch.inference_mode(), reference as source:
        source_keys = set(source.keys()) if source is not None else set()
        for name, layer in model.named_modules():
            weight = getattr(layer, "weight", None)
            if not isinstance(weight, QuantizedTensor):
                continue
            cols = getattr(layer, "in_features", None)
            if not isinstance(cols, int) or cols <= 0:
                continue
            key = name + ".weight"
            source_names = [prefix + key for prefix in ("", "model.diffusion_model.", "diffusion_model.",
                                                        "model.model.", "net.", "model.") if prefix + key in source_keys]
            if source is not None and len(source_names) != 1:
                continue
            rng = torch.Generator(device="cpu").manual_seed(94172)
            x = torch.randn((2, cols), generator=rng, dtype=torch.float32) * 0.125
            y = layer(x)
            if y.ndim != 2 or not torch.isfinite(y).all():
                raise RuntimeError(f"Stock layer {name} returned invalid output.")
            row = {"layer": name, "format": layer.quant_format, "shape": list(y.shape), "max_abs": y.abs().max().item()}
            if source is not None:
                actual = weight.dequantize().float()
                original = source.get_tensor(source_names[0]).float()
                if original.shape != actual.shape or not torch.isfinite(actual).all():
                    raise RuntimeError(f"Decoded shape or weights differ at {name}.")
                reconstruction = ((original - actual).norm() / original.norm().clamp_min(1e-20)).item()
                bias = layer.bias.float() if layer.bias is not None else None
                expected = torch.nn.functional.linear(x, original, bias)
                output_error = ((expected - y.float()).norm() / expected.norm().clamp_min(1e-20)).item()
                if not reconstruction <= args.max_weight_error:
                    raise RuntimeError(f"Decoded weights at {name} exceeded the bound: {reconstruction:.6f}")
                row.update({"source_key": source_names[0], "weight_relative_rmse": reconstruction,
                            "linear_relative_rmse": output_error})
            result.append(row)
            if len(result) == 3:
                break
    if not result:
        raise RuntimeError("No packed Linear was exercised by the check.")
    if torch.cuda.is_initialized():
        raise RuntimeError("The CPU probe initialized CUDA.")
    with args.artifact.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    proof = {
        "schema": "model-format-converter/comfy-layer-evidence/v1",
        "artifact_sha256": digest,
        "model": type(model).__name__,
        "comfyui": comfy_version,
        "torch": torch.__version__,
        "device": "cpu",
        "stock_model_loaded": True,
        "paired_generation": False,
        "executed_layers": result,
    }
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(proof, out, sort_keys=True, indent=2)
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
