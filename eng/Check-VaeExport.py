"""Check a real VAE export through stock ComfyUI encode and decode."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from paired_native import comfy_runtime, mapped_weights, release
from reference_evaluation import difference, fingerprint


def fixtures(torch):
    ramp = torch.linspace(0.02, 0.98, 128)
    red, green = torch.meshgrid(ramp, ramp.flip(0), indexing="ij")
    blue = (red + green) / 2
    squares = ((torch.arange(128)[:, None] // 8 + torch.arange(128)[None, :] // 8) % 2).float()
    smooth = torch.stack((red, green, blue), dim=-1).unsqueeze(0)
    textures = torch.stack((red * squares, green * (1 - squares), blue), dim=-1).unsqueeze(0)
    return (smooth, textures)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("converted", type=Path)
    parser.add_argument("--comfy", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.device, args.dependency_overlay = "cpu", None
    management, _, sd, torch, comfy = comfy_runtime(args)
    torch.set_num_threads(6)
    rows = []
    shared_latents = []
    with torch.inference_mode():
        for path in (args.source, args.converted):
            state, metadata = mapped_weights(path, torch)
            vae = sd.VAE(sd=state, metadata=metadata)
            vae.throw_exception_if_invalid()
            result = []
            for index, image in enumerate(fixtures(torch)):
                torch.manual_seed(1426 + index)
                encoded = vae.encode(image).detach().cpu().float()
                if path == args.source:
                    shared_latents.append(encoded)
                decoded = vae.decode(shared_latents[index]).detach().cpu().float()
                roundtrip = vae.decode(encoded).detach().cpu().float()
                result.append({"encoded": encoded, "decoded": decoded, "roundtrip": roundtrip})
            rows.append(result)
            del vae, state
            release(management)
    gates = {"encoded": 0.02, "decoded": 0.02, "roundtrip": 0.025}
    compared = [{"fixture": name, **{metric: difference(one[metric], two[metric]) for metric in gates}}
                for name, one, two in zip(("gradients", "textures"), *rows, strict=True)]
    result = {"schema": "model-format-converter/vae-evidence/v1", "comfyui": comfy, "device": "CPU",
              "source_sha256": fingerprint(args.source), "artifact_sha256": fingerprint(args.converted),
              "gates": gates, "cases": compared, "qualified": all(
                  row[metric]["relative_rmse"] <= gate for row in compared for metric, gate in gates.items())}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
