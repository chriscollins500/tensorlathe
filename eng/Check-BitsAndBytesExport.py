"""Exercise the published FLUX bitsandbytes loader in a separate CPU process."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comfy", type=Path)
    parser.add_argument("loader", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--bitsandbytes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=float, default=0.25)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.pop("SSLKEYLOGFILE", None)
    sys.path[0:0] = [str(p.resolve(strict=True)) for p in (args.comfy, args.bitsandbytes, args.site_packages)]
    sys.argv = [sys.argv[0], "--cpu", "--disable-auto-launch", "--disable-metadata"]
    from comfy import options

    options.enable_args_parsing()
    import bitsandbytes as bnb
    from comfy import sd
    from comfyui_version import __version__ as comfy_version
    from safetensors import safe_open
    import torch

    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location("mfc_reference_nf4_loader", args.loader.resolve(strict=True))
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    patcher = sd.load_diffusion_model(str(args.artifact), model_options={"custom_operations": loader.OPS})
    if patcher is None:
        raise RuntimeError("The FLUX bitsandbytes loader rejected the exported model.")

    rows = []
    with torch.inference_mode(), safe_open(args.source, framework="pt", device="cpu") as source:
        keys = set(source.keys())
        for name, layer in patcher.model.diffusion_model.named_modules():
            weight = getattr(layer, "weight", None)
            if not getattr(weight, "bnb_quantized", False):
                continue
            key = name + ".weight"
            source_keys = [prefix + key for prefix in ("", "model.diffusion_model.", "diffusion_model.") if prefix + key in keys]
            if len(source_keys) != 1:
                continue
            source_weight = source.get_tensor(source_keys[0]).float()
            decoded = bnb.functional.dequantize_4bit(weight.data, quant_state=layer.quant_state).float()
            if decoded.shape != source_weight.shape or not torch.isfinite(decoded).all():
                raise RuntimeError(f"The decoded shape or values did not match {name}.")
            relative = ((source_weight - decoded).norm() / source_weight.norm().clamp_min(1e-20)).item()
            if not relative <= args.limit:
                raise RuntimeError(f"The weight reconstruction at {name} exceeded the bound: {relative:.6f}")
            rng = torch.Generator(device="cpu").manual_seed(94172)
            x = torch.randn((2, source_weight.shape[1]), generator=rng, dtype=layer.quant_state.dtype) * 0.125
            result = layer(x)
            bias = layer.bias.float() if layer.bias is not None else None
            target = torch.nn.functional.linear(x.float(), source_weight, bias)
            if result.shape != target.shape or not torch.isfinite(result).all():
                raise RuntimeError(f"The FLUX bitsandbytes loader returned an invalid output for {name}.")
            out_error = ((target - result.float()).norm() / target.norm().clamp_min(1e-20)).item()
            rows.append({"name": name, "format": layer.quant_state.quant_type,
                         "weight_relative_rmse": relative, "linear_relative_rmse": out_error})
            if len(rows) == 3:
                break
    if not rows or torch.cuda.is_initialized():
        raise RuntimeError("Expected packed FLUX layers to run entirely on CPU.")
    with args.artifact.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    proof = {"schema": "model-format-converter/bitsandbytes-consumer-evidence/v1", "comfyui": comfy_version,
             "bitsandbytes": bnb.__version__, "torch": torch.__version__, "device": "cpu",
             "artifact_sha256": sha, "executed_layers": rows}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
