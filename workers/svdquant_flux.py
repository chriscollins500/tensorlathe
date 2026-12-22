"""FLUX.1-schnell low-rank INT4 export using DeepCompressor's Nunchaku packer."""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.pop("SSLKEYLOGFILE", None)

CONFIG = {
    "_class_name": "FluxTransformer2DModel",
    "attention_head_dim": 128,
    "guidance_embeds": False,
    "in_channels": 64,
    "joint_attention_dim": 4096,
    "num_attention_heads": 24,
    "num_layers": 19,
    "num_single_layers": 38,
    "patch_size": 1,
    "pooled_projection_dim": 768,
}
QUANTIZATION = {
    "method": "svdquant",
    "weight": {"dtype": "int4", "scale_dtype": None, "group_size": 64},
    "activation": {"dtype": "int4", "scale_dtype": None, "group_size": 64},
}
RANK = 32
SHIFT = 0.171875
GROUP = 64
WEIGHT_RECIPE = "Weight-only SVD and INT4 residual, group 64, rank 32"
CALIBRATED_RECIPE = "Activation-calibrated INT4, group 64, rank 32"


def factor(weight, rank):
    import torch

    u, singular, v = torch.svd_lowrank(weight, q=rank + 8, niter=1)
    roots = singular[:rank].sqrt()
    down = (v[:, :rank] * roots).T.contiguous().to(torch.bfloat16)
    up = (u[:, :rank] * roots).contiguous().to(torch.bfloat16)
    return down, up


def quantize(weight, down=None, up=None, refine=False, limits=(-8, 7)):
    import torch

    residual = weight if down is None else weight - up.float() @ down.float()
    rows, cols = residual.shape
    blocks = residual.view(rows, cols // GROUP, GROUP)
    minimum, maximum = limits
    scale = torch.maximum(blocks.amax(-1) / maximum, blocks.amin(-1) / minimum).clamp_min(1e-12)
    if refine:
        for _ in range(2):
            codes = (blocks / scale.unsqueeze(-1)).round().clamp(minimum, maximum)
            numerator = (blocks * codes).sum(-1)
            denominator = codes.square().sum(-1).clamp_min(1)
            scale = torch.where(numerator > 0, numerator / denominator, scale)
    scale = scale.to(torch.bfloat16).float()
    codes = (blocks / scale.unsqueeze(-1)).round().clamp(minimum, maximum)
    q = (codes * scale.unsqueeze(-1)).reshape(rows, cols).to(torch.bfloat16)
    return q, scale.view(rows, 1, cols // GROUP, 1).to(torch.bfloat16)


def sampled_error(weight, residual, down=None, up=None, audit=False):
    # Use fixed strided rows of the original for an inexpensive deterministic comparison.
    step = max(1, weight.shape[0] // 48)
    rows = slice(step // 2 if audit else 0, None, step)
    target = weight[rows]
    measured = residual[rows].float()
    if down is not None:
        measured = measured + up[rows].float() @ down.float()
    return (target - measured).square().mean().item() / max(target.square().mean().item(), 1e-30)


def prepare_linear(weight, deep):
    down, up = factor(weight, RANK)
    baseline, baseline_scale = quantize(weight, down, up)
    baseline_error = sampled_error(weight, baseline, down, up, audit=True)
    selected = baseline, baseline_scale, down, up, baseline_error, "SVD plus absmax"
    if deep:
        refined_down, refined_up = factor(weight - baseline.float(), RANK)
        alternative, alt_scale = quantize(weight, refined_down, refined_up, refine=True)
        alt_error = sampled_error(weight, alternative, refined_down, refined_up, audit=True)
        if (sampled_error(weight, alternative, refined_down, refined_up) < sampled_error(weight, baseline, down, up)
                and alt_error < baseline_error):
            selected = alternative, alt_scale, refined_down, refined_up, alt_error, "Residual error feedback plus scale fitting"
    return selected, baseline_error


def activation_error(weight, fitted, activations, equalizer=None):
    packed, _, down, up, _, _ = fitted
    conditioned = activations if equalizer is None else activations / equalizer
    blocks = conditioned.reshape(-1, conditioned.shape[-1] // GROUP, GROUP)
    scales = (blocks.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-12)
    decoded = ((blocks / scales).round().clamp(-8, 7) * scales).reshape_as(activations)
    target = activations @ weight.T
    actual = decoded @ packed.float().T + (conditioned @ down.float().T) @ up.float().T
    residual = (target - actual).square().sum(dim=-1)
    energy = target.square().sum(dim=-1).clamp_min(1e-24)
    values = residual / energy
    return values[1::2].mean().item(), values[::2].mean().item()


def fit_activations(weight, baseline, activations, smooth):
    import torch

    activations = activations.to(weight.device, dtype=torch.float32)
    # Use odd rows for fitting. Even rows see the remaining token positions from the same trajectories.
    rms = activations[1::2].square().mean(dim=0).sqrt().clamp_min(1e-6)
    priority = (rms / rms.median().clamp_min(1e-6)).pow(0.5).clamp(0.5, 2)
    down, up = factor(weight * priority, RANK)
    down = (down.float() / priority).to(torch.bfloat16)
    packed, scale = quantize(weight, down, up, refine=True)
    options = [((packed, scale, down, up, 0, "Activation-weighted low-rank fit"), None)]
    if smooth:
        ranges = weight.abs().amax(dim=0).clamp_min(1e-6)
        factors = (rms / ranges).pow(0.35).reshape(-1, GROUP)
        factors = (factors / factors.mean(dim=-1, keepdim=True)).flatten().clamp(0.5, 2).to(torch.bfloat16)
        scaled = weight * factors
        down, up = factor(scaled, RANK)
        packed, scale = quantize(scaled, down, up, refine=True)
        options.append(((packed, scale, down, up, 0, "Activation and weight range equalization"), factors))

    before, audit_before = activation_error(weight, baseline, activations)
    scored = [(activation_error(weight, option, activations, equalizer), option, equalizer)
              for option, equalizer in options]
    (calibration, audit), alternate, equalizer = min(scored, key=lambda row: row[0][0])
    if calibration < before and audit < audit_before:
        return (*alternate[:4], audit, alternate[5]), equalizer, audit_before
    return (*baseline[:4], audit_before, baseline[5] + " (activation audit retained reference)"), None, audit_before


def group_smoothing(activations, residual, initial, iterations=6):
    """Damped fixed-point updates for the activation and residual maxima of each INT4 group."""
    import torch
    from torch.nn.functional import one_hot

    x2 = activations.reshape(-1, initial.numel() // GROUP, GROUP).square()
    w2 = residual.reshape(-1, initial.numel() // GROUP, GROUP).square()
    mu, nu = x2.sum(0), w2.sum(0)
    log_scale = initial.float().log().reshape_as(mu)
    selected, best = initial, math.inf
    for iteration in range(iterations + 1):
        scale2 = (2 * log_scale).exp()
        scaled_x, scaled_w = x2 / scale2, w2 * scale2
        x_max, x_winner = scaled_x.max(-1)
        w_max, w_winner = scaled_w.max(-1)
        a, b = x_max.sum(0)[:, None], w_max.sum(0)[:, None]
        sx = (mu / scale2).sum(-1, keepdim=True)
        sw = (nu * scale2).sum(-1, keepdim=True)
        # Both magnitude grids use seven positive levels. Their common squared factor cancels.
        objective = (a * sw + b * sx).sum().item()
        if objective < best:
            selected, best = log_scale.exp().flatten(), objective
        if iteration == iterations:
            break
        c = (x2 * one_hot(x_winner, GROUP)).sum(0)
        d = (w2 * one_hot(w_winner, GROUP)).sum(0)
        numerator, denominator = mu * b + c * sw, nu * a + d * sx
        valid = (numerator > 0) & (denominator > 0)
        proposed = 0.25 * (numerator.clamp_min(1e-20).log() - denominator.clamp_min(1e-20).log())
        log_scale = torch.lerp(log_scale, torch.where(valid, proposed, log_scale), 0.5)
        log_scale = (log_scale - log_scale.mean(-1, keepdim=True)).clamp(-math.log(2), math.log(2))
    return selected.to(torch.bfloat16)


def fit_fixed_point(weight, baseline, observed, equalizer):
    import torch

    observed = observed.to(weight.device, dtype=torch.float32)
    # The capture has a complete trajectory for each of two prompts.
    training, holdout = observed.chunk(2)
    initial = equalizer if equalizer is not None else torch.ones_like(weight[0], dtype=torch.bfloat16)
    positions = torch.arange(min(96, weight.shape[0]), device=weight.device) * weight.shape[0] // min(96, weight.shape[0])
    residual = weight[positions] - (baseline[3][positions].float() @ baseline[2].float()) / initial
    smooth = group_smoothing(training, residual, initial)
    old_holdout = sum(activation_error(weight, baseline, holdout, equalizer)) / 2
    if torch.equal(smooth, initial):
        return baseline, equalizer, old_holdout, old_holdout, False
    scaled = weight * smooth
    devices = [weight.device.index] if weight.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        down, up = factor(scaled, RANK)
    packed, scale = quantize(scaled, down, up, refine=True)
    proposal = (packed, scale, down, up, 0, "Damped fixed-point INT4 equalization")
    before = sum(activation_error(weight, baseline, training, equalizer)) / 2
    after = sum(activation_error(weight, proposal, training, smooth)) / 2
    held = sum(activation_error(weight, proposal, holdout, smooth)) / 2
    if math.isfinite(after) and math.isfinite(held) and after < before * 0.999 and held < old_holdout * 0.995:
        return (*proposal[:4], held, proposal[5]), smooth, old_holdout, held, True
    return baseline, equalizer, old_holdout, held, False


class FluxWeights:
    """Read original BF16 tensors directly without mapping the entire checkpoint into PyTorch."""

    def __init__(self, stream):
        self.stream = stream
        length = struct.unpack("<Q", stream.read(8))[0]
        if length > 1024 * 1024:
            raise ValueError("The FLUX source header exceeds its layout bound.")
        self.table = json.loads(stream.read(length))
        self.start = stream.tell()
        self.payload = os.fstat(stream.fileno()).st_size - self.start
        self.table.pop("__metadata__", None)
        if len(self.table) != 776 or self.table.get("img_in.weight", {}).get("shape") != [3072, 64] or any(
            key.startswith("guidance_in.") for key in self.table
        ):
            raise ValueError("The source must use the original BF16 FLUX.1-schnell layout.")

    def read(self, key):
        import torch

        entry = self.table.get(key)
        if not entry or entry["dtype"] != "BF16":
            raise ValueError(f"Missing original BF16 FLUX tensor {key}.")
        start, end = entry["data_offsets"]
        shape = entry["shape"]
        size = end - start
        if not 0 <= start < end <= self.payload or size > 512 * 1024**2 or math.prod(shape) * 2 != size:
            raise ValueError(f"Invalid FLUX tensor bounds for {key}.")
        raw = bytearray(size)
        self.stream.seek(self.start + start)
        if self.stream.readinto(raw) != size:
            raise ValueError(f"Truncated FLUX tensor {key}.")
        return torch.frombuffer(raw, dtype=torch.bfloat16).view(shape)

    def block(self, index, single):
        source = f"{'single_blocks' if single else 'double_blocks'}.{index}."
        target = f"{'single_transformer_blocks' if single else 'transformer_blocks'}.{index}."
        state = {}

        def pair(old, new):
            for suffix in (".weight", ".bias"):
                state[target + new + suffix] = self.read(source + old + suffix)

        def split(old, names, widths):
            for suffix in (".weight", ".bias"):
                values = self.read(source + old + suffix).split(widths, dim=0)
                for name, value in zip(names, values, strict=True):
                    state[target + name + suffix] = value

        attention = ("attn.to_q", "attn.to_k", "attn.to_v")
        if single:
            pair("modulation.lin", "norm.linear")
            split("linear1", (*attention, "proj_mlp"), (3072, 3072, 3072, 12288))
            state[target + "attn.norm_q.weight"] = self.read(source + "norm.query_norm.scale")
            state[target + "attn.norm_k.weight"] = self.read(source + "norm.key_norm.scale")
            pair("linear2", "proj_out")
        else:
            pair("img_mod.lin", "norm1.linear")
            pair("txt_mod.lin", "norm1_context.linear")
            split("img_attn.qkv", attention, (3072, 3072, 3072))
            split("txt_attn.qkv", ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"), (3072, 3072, 3072))
            for side, query, key in (("img", "norm_q", "norm_k"), ("txt", "norm_added_q", "norm_added_k")):
                state[target + f"attn.{query}.weight"] = self.read(source + f"{side}_attn.norm.query_norm.scale")
                state[target + f"attn.{key}.weight"] = self.read(source + f"{side}_attn.norm.key_norm.scale")
            for old, new in (("img_mlp", "ff"), ("txt_mlp", "ff_context")):
                pair(old + ".0", new + ".net.0.proj")
                pair(old + ".2", new + ".net.2")
            pair("img_attn.proj", "attn.to_out.0")
            pair("txt_attn.proj", "attn.to_add_out")
        return state

    def outer(self):
        import torch

        result = {}
        paths = (("time_in.in_layer", "time_text_embed.timestep_embedder.linear_1"),
                 ("time_in.out_layer", "time_text_embed.timestep_embedder.linear_2"),
                 ("vector_in.in_layer", "time_text_embed.text_embedder.linear_1"),
                 ("vector_in.out_layer", "time_text_embed.text_embedder.linear_2"),
                 ("txt_in", "context_embedder"), ("img_in", "x_embedder"), ("final_layer.linear", "proj_out"))
        for old, new in paths:
            for suffix in (".weight", ".bias"):
                result[new + suffix] = self.read(old + suffix)
        for suffix in (".weight", ".bias"):
            shift, scale = self.read("final_layer.adaLN_modulation.1" + suffix).chunk(2, dim=0)
            result["norm_out.linear" + suffix] = torch.cat((scale, shift), dim=0)
        return result


def groups(state, block, single):
    if single:
        weight = state.pop(f"{block}.proj_out.weight")
        bias = state.pop(f"{block}.proj_out.bias")
        a, b = weight.split([3072, 12288], dim=1)
        state[f"{block}.proj_out.linears.0.weight"] = a
        state[f"{block}.proj_out.linears.1.linear.weight"] = b
        state[f"{block}.proj_out.linears.1.linear.bias"] = bias
        return (
            (("norm.linear",), None, False),
            (("attn.to_q", "attn.to_k", "attn.to_v"), "attn.to_q", False),
            (("proj_out.linears.0",), "proj_out.linears.0", False),
            (("proj_mlp",), "proj_mlp", False),
            (("proj_out.linears.1.linear",), "proj_out.linears.1.linear", True),
        )
    return (
        (("norm1.linear",), None, False),
        (("norm1_context.linear",), None, False),
        (("attn.to_q", "attn.to_k", "attn.to_v"), "attn.to_q", False),
        (("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"), "attn.add_k_proj", False),
        (("attn.to_out.0",), "attn.to_out.0", False),
        (("attn.to_add_out",), "attn.to_add_out", False),
        (("ff.net.0.proj",), "ff.net.0.proj", False),
        (("ff.net.2.linear",), "ff.net.2.linear", True),
        (("ff_context.net.0.proj",), "ff_context.net.0.proj", False),
        (("ff_context.net.2.linear",), "ff_context.net.2.linear", True),
    )


def build_block(state, block, single, deep, activations, fixed_point=False):
    import torch
    from deepcompressor.backend.nunchaku.convert import (
        convert_to_nunchaku_flux_single_transformer_block_state_dict,
        convert_to_nunchaku_flux_transformer_block_state_dict,
    )

    scales, branches, measurements = {}, {}, []
    smoothing = {"proj.fuse_when_possible": False}
    for locals_, branch, shifted in groups(state, block, single):
        if shifted and f"{block}.{locals_[0]}.weight" not in state:
            previous = f"{block}.{locals_[0][:-7]}"
            for suffix in (".weight", ".bias"):
                key = previous + suffix
                if key in state:
                    state[f"{block}.{locals_[0]}" + suffix] = state.pop(key)
        keys = [f"{block}.{n}.weight" for n in locals_]
        rows = [state[key].shape[0] for key in keys]
        joined = torch.cat([state[key] for key in keys], dim=0).to("cuda", torch.float32)
        if branch is None:
            # AdaNorm uses the packer's unsigned offset of seven.
            packed, scale = quantize(joined, limits=(-7, 8))
            before = after = sampled_error(joined, packed)
            recipe = "AdaNorm weight-only group scale"
        else:
            fitted, before = prepare_linear(joined, deep)
            activation_name = "attn.to_q" if single and branch == "proj_mlp" else branch
            observed = activations.get(f"{block}.{activation_name}")
            if observed is not None:
                fitted, equalizer, before = fit_activations(joined, fitted, observed, smooth=not single)
                if fixed_point and not single and not shifted:
                    fitted, equalizer, previous, _, accepted = fit_fixed_point(joined, fitted, observed, equalizer)
                    if accepted:
                        before = previous
                if equalizer is not None:
                    smoothing[f"{block}.{activation_name}"] = equalizer
            packed, scale, down, up, after, recipe = fitted
            branches[f"{block}.{branch}"] = {"a.weight": down, "b.weight": up}
        if shifted:
            stem = keys[0][:-7]
            previous_bias = state.get(stem + ".bias")
            init_bias = (torch.zeros(joined.shape[0], device="cuda") if previous_bias is None
                         else previous_bias.to("cuda", torch.float32))
            state[stem + ".bias"] = (init_bias - SHIFT * joined.sum(1)).to(torch.bfloat16)
            state[stem[:-7] + ".shift"] = torch.tensor(SHIFT, device="cuda", dtype=torch.bfloat16)
        for key, value, group_scale in zip(keys, packed.split(rows), scale.split(rows), strict=True):
            state[key] = value
            scales[key + ".scale.0"] = group_scale
            bias_key = key[:-7] + ".bias"
            if bias_key in state:
                state[bias_key] = state[bias_key].to("cuda", torch.bfloat16)
        measurements.append({
            "tensor": keys[0], "encoding": "Nunchaku INT4 rank 32",
            "samples": min(96, joined.shape[0]) * joined.shape[1],
            "baselineRelativeRmse": math.sqrt(before),
            "relativeRmse": math.sqrt(after), "recipe": recipe,
        })
    pack = (convert_to_nunchaku_flux_single_transformer_block_state_dict if single
            else convert_to_nunchaku_flux_transformer_block_state_dict)
    converted = pack(state, scales, smoothing, branches, block, float_point=False)
    return {f"{block}.{k}": v.contiguous().cpu() for k, v in converted.items()}, measurements


def descriptors(tensors, calibrated=False):
    import torch

    dtypes = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int8: "I8", torch.int32: "I32"}
    table = {"__metadata__": {
        "config": json.dumps(CONFIG), "model_class": "NunchakuFluxTransformer2dModel",
        "quantization_config": json.dumps(QUANTIZATION),
        "conversion_recipe": CALIBRATED_RECIPE.ljust(len(WEIGHT_RECIPE)) if calibrated else WEIGHT_RECIPE,
    }}
    cursor = 0
    for key, tensor in tensors.items():
        size = tensor.numel() * tensor.element_size()
        table[key] = {"dtype": dtypes[tensor.dtype], "shape": list(tensor.shape), "data_offsets": [cursor, cursor + size]}
        cursor += size
    return table


def write_header(file, table):
    header = json.dumps(table, separators=(",", ":")).encode("utf-8")
    header += b" " * ((-len(header)) % 8)
    file.write(struct.pack("<Q", len(header)))
    file.write(header)


def write_payload(file, tensors):
    import torch

    for tensor in tensors.values():
        file.write(memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()))


def fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_block(path, tensors, evidence):
    temporary = path.with_suffix(".safetensors.new")
    temporary.unlink(missing_ok=True)
    with temporary.open("xb") as out:
        write_header(out, descriptors(tensors))
        write_payload(out, tensors)
        out.flush()
        os.fsync(out.fileno())
    record = path.with_suffix(".json")
    pending = record.with_suffix(".json.new")
    pending.unlink(missing_ok=True)
    with pending.open("x", encoding="utf-8") as out:
        json.dump({"sha256": fingerprint(temporary), "evidence": evidence}, out, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)
    os.replace(pending, record)


def read_block(path):
    record = path.with_suffix(".json")
    if not path.is_file() or not record.is_file():
        return None
    if record.stat().st_size > 128 * 1024:
        raise ValueError("A saved FLUX block checkpoint has invalid metadata.")
    proof = json.loads(record.read_text(encoding="utf-8"))
    if fingerprint(path) != proof["sha256"]:
        raise ValueError(f"A saved FLUX block failed verification: {path.name}")
    return proof["evidence"]


def merge_blocks(path, blocks, remaining, calibrated):
    table = descriptors({}, calibrated)
    cursor, offsets = 0, []
    for block in blocks:
        with block.open("rb") as source:
            length = struct.unpack("<Q", source.read(8))[0]
            if length > 1024 * 1024:
                raise ValueError("A saved FLUX block has an oversized header.")
            block_table = json.loads(source.read(length))
            del block_table["__metadata__"]
            offsets.append(source.tell())
        payload = block.stat().st_size - offsets[-1]
        for key, entry in block_table.items():
            start, end = entry["data_offsets"]
            if key in table or not 0 <= start <= end <= payload:
                raise ValueError("A saved FLUX block has invalid tensor boundaries.")
            table[key] = {**entry, "data_offsets": [start + cursor, end + cursor]}
        cursor += payload
    for key, entry in descriptors(remaining).items():
        if key == "__metadata__":
            continue
        if key in table:
            raise ValueError("An unquantized FLUX tensor collides with a packed tensor.")
        table[key] = {**entry, "data_offsets": [offset + cursor for offset in entry["data_offsets"]]}
    with path.open("xb") as f:
        write_header(f, table)
        for block, offset in zip(blocks, offsets, strict=True):
            with block.open("rb") as source:
                source.seek(offset)
                shutil.copyfileobj(source, f, length=4 * 1024 * 1024)
        write_payload(f, remaining)
        f.flush()
        os.fsync(f.fileno())


def calibration_rows(path, source):
    if path is None:
        return {}
    import torch
    from safetensors import safe_open

    if path.stat().st_size > 80 * 1024**2:
        raise ValueError("The activation calibration file exceeds its byte budget.")
    keys = {f"transformer_blocks.{i}.{name}" for i in range(19) for name in (
        "attn.to_q", "attn.add_k_proj", "ff.net.0.proj", "ff_context.net.0.proj")}
    keys.update(f"single_transformer_blocks.{i}.attn.to_q" for i in range(38))
    with safe_open(path, framework="pt", device="cpu") as stream:
        metadata = stream.metadata() or {}
        if metadata.get("schema") != "model-format-converter/flux-activations/v1" or \
                metadata.get("source_sha256") != fingerprint(source) or set(stream.keys()) != keys:
            raise ValueError("The calibration activations do not belong to the exact original FLUX source.")
        values = {key: stream.get_tensor(key) for key in keys}
    if any(value.shape != (96, 3072) or value.dtype != torch.bfloat16 or not torch.isfinite(value).all()
           for value in values.values()):
        raise ValueError("The calibration activations have the wrong shape or contain nonfinite values.")
    return values


def convert(source, destination, backend, checkpoints, deep, probe, cpu_threads, calibration, fixed_point=False):
    sys.path.insert(0, str(backend))
    import torch

    if not torch.cuda.is_available():
        raise ValueError("The SVD worker needs an NVIDIA CUDA device.")
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    device = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])
    torch.cuda.set_device(device)
    activations = calibration_rows(calibration, source)
    blocks = [f"transformer_blocks.{i}" for i in range(19)] + [f"single_transformer_blocks.{i}" for i in range(38)]
    measurements, saved = [], []
    last = 1 if probe else len(blocks)
    with torch.inference_mode(), source.open("rb") as stream:
        weights = FluxWeights(stream)
        for i, name in enumerate(blocks[:last]):
            block_path = checkpoints / f"block-{i:02d}.safetensors"
            scores = None if probe else read_block(block_path)
            if scores is None:
                single = i >= 19
                subset = weights.block(i - 19 if single else i, single)
                torch.manual_seed(82034 + i)
                converted, scores = build_block(subset, name, single, deep, activations, fixed_point)
                if probe:
                    return {"probe": True, "keys": len(converted), "first_tensor": next(iter(converted)),
                            "evidence": scores}
                save_block(block_path, converted, scores)
                del subset, converted
            saved.append(block_path)
            measurements.extend(scores)
            print(json.dumps({"phase": "Packing SVD blocks", "done": i + 1, "total": last, "tensor": name}), flush=True)
        merge_blocks(destination, saved, weights.outer(), bool(activations))
    return {"evidence": measurements, "rank": RANK, "group": GROUP, "activation_calibrated": bool(activations),
            "device": torch.cuda.get_device_name(device)}


def main():
    if os.environ.get("MFC_WORKER_GATE") == "1" and sys.stdin.readline().strip() != "pack":
        raise SystemExit("The parent did not establish the SVD worker boundary.")
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("backend", type=Path)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--cpu-threads", type=int)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--fixed-point", action="store_true")
    args = p.parse_args()
    if args.fixed_point and args.calibration is None:
        p.error("Fixed-point smoothing requires matching FLUX activations.")
    evidence = convert(args.source, args.destination, args.backend, args.checkpoints, not args.quick, args.probe,
                       args.cpu_threads, args.calibration, args.fixed_point)
    print(json.dumps(evidence, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
