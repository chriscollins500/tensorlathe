"""Validate a FLUX.1-schnell artifact with the actual Nunchaku CUDA runtime."""

import argparse
import gc
import hashlib
import json
import os
import struct
import sys
from importlib.metadata import version
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.pop("SSLKEYLOGFILE", None)


def header(path):
    with path.open("rb") as file:
        size = struct.unpack("<Q", file.read(8))[0]
        if size >= 8 * 1024 * 1024:
            raise ValueError("Unexpected Nunchaku header size.")
        result = json.loads(file.read(size))
    result.pop("__metadata__")
    return {key: (entry["shape"], entry["dtype"]) for key, entry in result.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--reference-header", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    actual, reference = header(args.artifact), header(args.reference_header)
    different = sorted(key for key in actual.keys() & reference.keys() if actual[key] != reference[key])
    missing = sorted(reference.keys() - actual.keys())
    additional = sorted(actual.keys() - reference.keys())
    if missing or different or additional:
        print(json.dumps({"missing": missing[:18], "different": [(k, actual[k], reference[k]) for k in different[:18]],
                          "additional": additional[:18], "counts": [len(missing), len(different), len(additional)]}))

    import torch
    from nunchaku import NunchakuFluxTransformer2dModel

    model = NunchakuFluxTransformer2dModel.from_pretrained(args.artifact, device="cuda", precision="int4").eval()
    dtype = torch.bfloat16
    grid = torch.cartesian_prod(torch.arange(1), torch.arange(4), torch.arange(4)).to("cuda", dtype)
    text_ids = torch.zeros(8, 3, device="cuda", dtype=dtype)
    samples = []
    inputs_and_results = []
    with torch.inference_mode():
        for seed, step in ((7348, 0.75), (15418, 0.2), (82653, 0.5)):
            rng = torch.Generator(device="cuda").manual_seed(seed)
            inputs = {
                "hidden_states": torch.randn(1, 16, 64, generator=rng, device="cuda", dtype=dtype),
                "encoder_hidden_states": torch.randn(1, 8, 4096, generator=rng, device="cuda", dtype=dtype),
                "pooled_projections": torch.randn(1, 768, generator=rng, device="cuda", dtype=dtype),
            }
            result = model(**inputs, timestep=torch.tensor([step], device="cuda", dtype=dtype),
                           img_ids=grid, txt_ids=text_ids, return_dict=False)[0].float()
            if result.shape != (1, 16, 64) or not torch.isfinite(result).all():
                raise RuntimeError("Nunchaku returned an invalid denoiser result.")
            samples.append({"seed": seed, "timestep": step, "shape": list(result.shape),
                            "rms": result.square().mean().sqrt().item()})
            inputs_and_results.append((inputs, step, result))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if args.source:
        from accelerate import init_empty_weights
        from diffusers import FluxTransformer2DModel

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
        from svdquant_flux import CONFIG, FluxWeights

        with args.source.open("rb") as file:
            weights = FluxWeights(file)
            reference_state = weights.outer()
            for single, count in ((False, 19), (True, 38)):
                for index in range(count):
                    reference_state.update(weights.block(index, single))
        with init_empty_weights():
            reference = FluxTransformer2DModel(**{k: v for k, v in CONFIG.items() if not k.startswith("_")})
        reference.load_state_dict(reference_state, strict=True, assign=True)
        del reference_state
        reference.eval()
        reference.enable_group_offload(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                                       offload_type="block_level", num_blocks_per_group=1)
        with torch.inference_mode():
            for sample, (inputs, step, measured) in zip(samples, inputs_and_results, strict=True):
                result = reference(**inputs, timestep=torch.tensor([step], device="cuda", dtype=dtype),
                                   img_ids=grid, txt_ids=text_ids, return_dict=False)[0].float()
                if not torch.isfinite(result).all():
                    raise RuntimeError("The source returned a non-finite denoiser result.")
                error = (result - measured).square().mean().sqrt().item()
                sample["source_relative_rmse"] = error / max(result.square().mean().sqrt().item(), 1e-12)
    with args.artifact.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    proof = {"schema": "model-format-converter/nunchaku-evidence/v1", "artifact_sha256": digest,
             "torch": torch.__version__, "nunchaku": version("nunchaku"), "gpu": torch.cuda.get_device_name(),
             "samples": samples, "layout": {"missing": missing, "additional": additional, "different": different},
             "end_to_end_image": False, "paired_fidelity": args.source is not None}
    if args.source:
        with args.source.open("rb") as file:
            proof["source_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        proof["synthetic_denoiser_gate"] = 0.20
        proof["synthetic_denoiser_qualified"] = all(x["source_relative_rmse"] <= 0.20 for x in samples)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(proof, file, sort_keys=True, indent=2, allow_nan=False)
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
