"""FLUX.1-schnell paired Euler trajectories and activation sampling."""

import argparse
import gc
import json
import os
import sys
import time
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

os.environ.pop("SSLKEYLOGFILE", None)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_denoisers import CASES, HEIGHT, WIDTH, assess
from reference_evaluation import fingerprint
from svdquant_flux import CONFIG, FluxWeights

SIGMAS = (1.0, 0.75, 0.5, 0.25, 0.0)
ACTIVATION_PROTOCOL = "model-format-converter/flux-activations/v1"
ROWS_PER_STEP = 12
TARGETS = ("attn.to_q", "attn.add_k_proj", "ff.net.0.proj", "ff_context.net.0.proj")


def reference_model(source, device):
    import torch
    from accelerate import init_empty_weights
    from diffusers import FluxTransformer2DModel

    with source.open("rb") as stream:
        weights = FluxWeights(stream)
        state = weights.outer()
        for single, count in ((False, 19), (True, 38)):
            for index in range(count):
                state.update(weights.block(index, single))
    with init_empty_weights():
        model = FluxTransformer2DModel(**{key: val for key, val in CONFIG.items() if not key.startswith("_")})
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    model.enable_group_offload(onload_device=device, offload_device=torch.device("cpu"),
                               offload_type="block_level", num_blocks_per_group=3)
    return model


def capture(model, state):
    import torch

    hooks = []
    counter = {}

    def add(name, module):
        def record(_module, args):
            rows = args[0].detach().reshape(-1, args[0].shape[-1])
            occurrence = counter.get(name, 0)
            counter[name] = occurrence + 1
            # Even coverage with an offset that changes from step to step.
            start = occurrence * 17 % max(rows.shape[0] // ROWS_PER_STEP, 1)
            picks = (torch.arange(ROWS_PER_STEP, device=rows.device) * rows.shape[0] // ROWS_PER_STEP + start)
            sampled = rows.index_select(0, picks.clamp_max(rows.shape[0] - 1)).to(torch.bfloat16)
            # Queue small transfers so each projection does not synchronize the CUDA stream.
            saved = torch.empty_like(sampled, device="cpu", pin_memory=True)
            saved.copy_(sampled, non_blocking=True)
            state.setdefault(name, []).append(saved)

        hooks.append(module.register_forward_pre_hook(record))

    for name, module in model.named_modules():
        if ((name.startswith("transformer_blocks.") and any(name.endswith("." + target) for target in TARGETS))
                or (name.startswith("single_transformer_blocks.") and name.endswith(".attn.to_q"))):
            add(name, module)
    if len(hooks) != 19 * len(TARGETS) + 38:
        raise ValueError("The reference module layout did not match the supported calibration sites.")
    return hooks


def generate(model, embeddings, device, calibration_only=False):
    import torch

    rows, cols = HEIGHT // 16, WIDTH // 16
    rotary_image = torch.cartesian_prod(torch.arange(1), torch.arange(rows), torch.arange(cols)).to(device, torch.bfloat16)
    results = []
    for i, (split, seed, _) in enumerate(CASES):
        if calibration_only and split != "calibration":
            break
        print(f"{split} seed {seed}, {len(SIGMAS) - 1} Euler steps", flush=True)
        full = torch.randn((1, 16, rows * 2, cols * 2), generator=torch.Generator().manual_seed(seed))
        latent = full.reshape(1, 16, rows, 2, cols, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, rows * cols, 64).to(device)
        sequence = embeddings[f"sequence.{i}"].to(device, torch.bfloat16)
        pooled = embeddings[f"pooled.{i}"].to(device, torch.bfloat16)
        text_ids = torch.zeros(sequence.shape[1], 3, device=device, dtype=torch.bfloat16)
        first = None
        for sigma, next_sigma in pairwise(SIGMAS):
            velocity = model(hidden_states=latent.to(torch.bfloat16), encoder_hidden_states=sequence,
                             pooled_projections=pooled, timestep=torch.tensor([sigma], device=device, dtype=torch.bfloat16),
                             img_ids=rotary_image, txt_ids=text_ids, return_dict=False)[0].float()
            if first is None:
                first = (latent - sigma * velocity).cpu()
            latent = latent + (next_sigma - sigma) * velocity
        unpacked = latent.reshape(1, rows, cols, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, 16, rows * 2, cols * 2)
        results.append({"first_denoised": first, "final_latent": unpacked.cpu()})
    return results


def decoder(path, device):
    from diffusers import AutoencoderKL
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
    from safetensors.torch import load_file

    model = AutoencoderKL(block_out_channels=(128, 256, 512, 512), layers_per_block=2,
                          down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                          latent_channels=16, use_quant_conv=False, use_post_quant_conv=False,
                          shift_factor=0.1159, scaling_factor=0.3611)
    state = load_file(path)
    if "encoder.down_blocks.0.resnets.0.conv1.weight" not in state:
        state = convert_ldm_vae_checkpoint(state, model.config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main():
    permission = sys.stdin.readline().strip() if os.environ.get("MFC_WORKER_GATE") == "1" else None
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    expected = "calibrate" if args.collect else "verify"
    if os.environ.get("MFC_WORKER_GATE") == "1" and permission != expected:
        raise SystemExit("The parent did not establish the worker boundary.")
    if not args.collect and (args.candidate is None or args.vae is None):
        parser.error("Paired evaluation requires the candidate and matching FLUX VAE.")

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    if not torch.cuda.is_available():
        raise ValueError("Nunchaku INT4 evaluation needs an NVIDIA CUDA device.")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda", max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0]))
    torch.cuda.set_device(device)
    started = time.monotonic()
    if args.embeddings.stat().st_size > 64 * 1024**2:
        raise ValueError("The conditioning file exceeds its byte budget.")
    embeddings = load_file(args.embeddings)
    with safe_open(args.embeddings, framework="pt", device="cpu") as handle:
        sources = handle.metadata()
    source_hash = fingerprint(args.source)
    with torch.inference_mode():
        print("Loading original BF16 FLUX.1-schnell", flush=True)
        reference = reference_model(args.source, device)
        if args.collect:
            activation_rows = {}
            hooks = capture(reference, activation_rows)
            try:
                generate(reference, embeddings, device, calibration_only=True)
                torch.cuda.synchronize(device)
            finally:
                for hook in hooks:
                    hook.remove()
            if len(activation_rows) != len(hooks):
                raise ValueError("The sampling run did not visit all expected projection inputs.")
            packed = {name: torch.cat(parts) for name, parts in activation_rows.items()}
            if any(len(rows) != 2 * (len(SIGMAS) - 1) * ROWS_PER_STEP for rows in packed.values()):
                raise ValueError("An activation group did not capture the expected trajectory coverage.")
            if args.out.exists():
                raise FileExistsError(args.out)
            save_file(packed, args.out, {"schema": ACTIVATION_PROTOCOL, "source_sha256": source_hash,
                                        "embeddings_sha256": fingerprint(args.embeddings),
                                        "calibration_seeds": ",".join(str(seed) for split, seed, _ in CASES if split == "calibration")})
            return
        original = generate(reference, embeddings, device)
        del reference
        gc.collect()
        torch.cuda.empty_cache()

        print("Loading the packed Nunchaku INT4 candidate", flush=True)
        from nunchaku import NunchakuFluxTransformer2dModel

        candidate = NunchakuFluxTransformer2dModel.from_pretrained(args.candidate, device=device, precision="int4").eval()
        converted = generate(candidate, embeddings, device)
        del candidate
        gc.collect()
        torch.cuda.empty_cache()
        vae = decoder(args.vae, device)
        for row in (*original, *converted):
            latent = row["final_latent"].to(device) / vae.config.scaling_factor + vae.config.shift_factor
            row["image"] = (vae.decode(latent).sample * 0.5 + 0.5).clamp(0, 1).cpu()
    result = assess(original, converted)
    result.update({
        "schema": "model-format-converter/runtime-evidence/v1", "family": "flux",
        "runtime": "Diffusers BF16 reference and Nunchaku INT4",
        "torch": str(torch.__version__), "diffusers": version("diffusers"), "nunchaku": version("nunchaku"),
        "device": torch.cuda.get_device_name(device), "source_sha256": source_hash,
        "artifact_sha256": fingerprint(args.candidate), "references": {**(sources or {}), args.vae.name: fingerprint(args.vae)},
        "width": WIDTH, "height": HEIGHT, "sampler": "euler", "sigmas": SIGMAS, "guidance": 1.0,
        "wall_seconds": time.monotonic() - started,
    })
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"Paired generation {'passed' if result['qualified'] else 'exceeded the gate'}", flush=True)


if __name__ == "__main__":
    main()
