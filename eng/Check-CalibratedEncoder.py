"""Verify the calibrated INT4 pilot tensors inside their complete stock text encoder."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from paired_native import comfy_runtime
from reference_evaluation import difference, fingerprint


def encodings(clip, prompts):
    return [clip.encode_from_tokens_scheduled(clip.tokenize(prompt))[0][0].detach().cpu().float()
            for prompt in prompts]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.device, args.dependency_overlay = "cpu", None
    _, _, sd, torch, comfy = comfy_runtime(args)
    from comfy_kitchen.tensor import QuantizedTensor
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    torch.set_num_threads(5)
    pilot = json.loads((args.pilot / "calibration.json").read_text(encoding="utf-8"))
    source_hash = fingerprint(args.source)
    if pilot["source_sha256"] != source_hash:
        raise ValueError("The pilot does not match the requested encoder.")
    module_name = pilot["module"]
    _, separator, relative = module_name.partition(".transformer.")
    if not separator:
        raise ValueError("The pilot projection does not use the Qwen encoder name mapping.")
    with safe_open(args.source, framework="pt", device="cpu") as original:
        names = original.keys()
        tensors = {name: original.get_tensor(name) for name in names}
        metadata = original.metadata()
    if list(tensors[relative + ".weight"].shape) != pilot["weight_shape"]:
        raise ValueError("The encoder projection has changed shape.")
    args.out.mkdir()
    reports = []
    with torch.inference_mode():
        original = sd.load_clip([str(args.source)], clip_type=sd.CLIPType.STABLE_DIFFUSION)
        baseline = encodings(original, pilot["holdout_prompts"])
        del original
        for method, name, expected in (("awq_style_nvfp4", "nvfp4-calibrated", "nvfp4"),
                                       ("gptq_style_w4a8", "w4a8-gptq", "asym_w4a8_int8")):
            projection = args.pilot / (name + ".safetensors")
            if fingerprint(projection) != pilot[method]["calibrated"]["artifact_sha256"]:
                raise ValueError("The calibrated tensor file failed its recorded digest.")
            update = load_file(projection, device="cpu")
            replaced = dict(tensors)
            replaced.update({relative + "." + key: value for key, value in update.items()})
            output = args.out / (name + "-encoder.safetensors")
            save_file(replaced, output, metadata=metadata)
            clip = sd.load_clip([str(output)], clip_type=sd.CLIPType.STABLE_DIFFUSION)
            selected = clip.cond_stage_model.get_submodule(module_name)
            if not isinstance(selected.weight, QuantizedTensor) or selected.quant_format != expected:
                raise ValueError(f"The stock encoder did not load the {expected} projection as packed.")
            held = encodings(clip, pilot["holdout_prompts"])
            error = [difference(before, after) for before, after in zip(baseline, held, strict=True)]
            reports.append({"method": method, "format": expected, "bytes": output.stat().st_size,
                            "artifact_sha256": fingerprint(output), "holdout_embeddings": error})
            del clip, selected, replaced, update
    result = {"schema": "model-format-converter/encoder-calibration-pilot/v1", "comfyui": comfy,
              "device": "CPU", "source_sha256": source_hash, "source_bytes": args.source.stat().st_size,
              "packed_projection_count": 1, "holdout_prompts": pilot["holdout_prompts"], "artifacts": reports}
    with (args.out / "encoder-check.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
