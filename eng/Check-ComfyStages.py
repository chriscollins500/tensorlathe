"""Run ComfyUI comparisons for split SDXL/SD3 exports and two-stage Stable Cascade."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from paired_denoisers import native_model
from paired_native import (
    CASES,
    GATES,
    PRESETS,
    comfy_runtime,
    mapped_weights,
    prepare_sampler,
    release,
)
from reference_evaluation import difference, fingerprint


def bundled_assets(args, sd, torch):
    state, metadata = mapped_weights(args.components, torch)
    loaded = sd.load_state_dict_guess_config(state, output_model=False, metadata=metadata)
    if not loaded or loaded[1] is None or loaded[2] is None:
        raise ValueError("The checkpoint did not supply its reference conditioning and VAE.")
    return loaded[1:3]


def cascade_assets(args, sd, torch):
    state, metadata = mapped_weights(args.vae, torch)
    return sd.load_clip([str(args.text)], clip_type=sd.CLIPType.STABLE_CASCADE), sd.VAE(sd=state, metadata=metadata)


def source_cases(clip):
    return [clip.encode_from_tokens_scheduled(clip.tokenize(prompt)) for _, _, prompt in CASES], \
        clip.encode_from_tokens_scheduled(clip.tokenize(""))


def first_only(trace):
    def callback(step, denoised, _current, _total):
        if step == 0:
            trace.append(denoised.detach().cpu().float().clone())

    return callback


def split_samples(args, path, modules, conditioning):
    _, sample, sd, torch, _ = modules
    if args.gguf is None:
        state, metadata = mapped_weights(path, torch)
        model = sd.load_diffusion_model_state_dict(state, metadata=metadata)
    else:
        model = native_model(args, sd, path, torch)
    generate = prepare_sampler(args, PRESETS[args.family], sample, model, torch, 768, 768)
    positive, negative = conditioning
    rows = []
    for (_, seed, _), pos in zip(CASES, positive, strict=True):
        trace = []
        latent = generate(seed, pos, negative, first_only(trace))
        rows.append({"first_denoised": trace[0], "final_latent": latent})
    return rows


def cascade_samples(path_c, path_b, modules, conditioning):
    management, sample, sd, _torch, _ = modules
    from comfy_extras.nodes_stable_cascade import (
        StableCascade_EmptyLatentImage,
        StableCascade_StageB_Conditioning,
    )

    def load_stage(path, expected):
        model = sd.load_diffusion_model(str(path))
        if model is None or type(model.model.model_config).__name__ != expected:
            raise ValueError(f"ComfyUI did not recognize {path.name} as {expected}.")
        return model

    def sample_stage(model, seed, steps, cfg, positive, negative, latent, callback=None):
        noise = sample.prepare_noise(latent, seed)
        return sample.sample(model, noise, steps, cfg, "euler_ancestral", "simple", positive,
                             negative, latent, callback=callback, disable_pbar=True, seed=seed).detach().cpu().float()

    latent_c, latent_b = StableCascade_EmptyLatentImage.execute(768, 768, 42)
    positive, negative = conditioning
    stage_c = load_stage(path_c, "Stable_Cascade_C")
    priors = []
    for (_, seed, _), pos in zip(CASES, positive, strict=True):
        trace = []
        c = sample_stage(stage_c, seed, 20, 4.0, pos, negative, latent_c["samples"], first_only(trace))
        priors.append((trace[0], c))
    del stage_c
    release(management)
    stage_b = load_stage(path_b, "Stable_Cascade_B")
    rows = []
    for (_, seed, _), pos, (first, prior) in zip(CASES, positive, priors, strict=True):
        [conditioned] = StableCascade_StageB_Conditioning.execute(pos, {"samples": prior})
        latent = sample_stage(stage_b, seed + 1, 12, 1.1, conditioned, negative, latent_b["samples"])
        rows.append({"first_denoised": first, "final_latent": latent})
    del stage_b
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=("sdxl", "sd3", "cascade"))
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--dependency-overlay", type=Path)
    parser.add_argument("--components", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--source-b", type=Path)
    parser.add_argument("--converted-b", type=Path)
    parser.add_argument("--text", type=Path)
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.family != "cascade" and args.components is None:
        parser.error("Supply the original bundle for its conditioning and decoder.")
    if args.family == "cascade" and any(p is None for p in (args.source_b, args.converted_b, args.text, args.vae)):
        parser.error("Stable Cascade requires stage B, its text encoder and stage A decoder.")
    args.device = "cuda"
    modules = comfy_runtime(args)
    management, _, sd, torch, comfy = modules
    with torch.inference_mode():
        load_assets = cascade_assets if args.family == "cascade" else bundled_assets
        clip, vae = load_assets(args, sd, torch)
        vae.throw_exception_if_invalid()
        conditioning = source_cases(clip)
        del clip
        release(management)
        arms = []
        for label, path, stage_b in (("source", args.source, args.source_b), ("export", args.converted, args.converted_b)):
            print(f"Measuring the {label} {args.family} workflow", flush=True)
            rows = cascade_samples(path, stage_b, modules, conditioning) if args.family == "cascade" else \
                split_samples(args, path, modules, conditioning)
            release(management)
            for row in rows:
                row["image"] = vae.decode(row["final_latent"]).detach().cpu().float()
            release(management)
            arms.append(rows)
    cases = [{"split": split, "seed": seed, "prompt": prompt,
              **{metric: difference(reference[metric], exported[metric]) for metric in GATES}}
             for (split, seed, prompt), reference, exported in zip(CASES, *arms, strict=True)]
    passes = all(case[metric]["relative_rmse"] <= gate for case in cases for metric, gate in GATES.items())
    paths = (args.source_b, args.converted_b, args.components, args.text, args.vae)
    result = {"schema": "model-format-converter/workflow-evidence/v1", "family": args.family, "comfyui": comfy,
              "runtime": "ComfyUI-GGUF" if args.gguf else "stock ComfyUI",
              "torch": str(torch.__version__), "adapter": torch.cuda.get_device_name(args.device),
              "source_sha256": fingerprint(args.source), "artifact_sha256": fingerprint(args.converted),
              "components": {path.name: fingerprint(path) for path in paths if path is not None},
              "width": 768, "height": 768, "steps": {"c": 20, "b": 12} if args.family == "cascade" else PRESETS[args.family].steps,
              "gates": GATES, "cases": cases, "qualified": passes}
    if args.family == "cascade":
        result["stages"] = {"b": {"source_sha256": fingerprint(args.source_b),
                                  "artifact_sha256": fingerprint(args.converted_b)}}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
