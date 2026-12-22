"""Evaluate fixed-schedule Qwen-Image-2512 modulation without loading its repeated weights."""

import copy
import math
import time
from contextvars import ContextVar

BLOCKS = 60
WIDTH = 3072
STEPS = 50
PROJECTIONS = ("img_mod", "txt_mod")


class QwenModulationCache:
    def __init__(self, torch, device, timesteps):
        self.device = device
        self.dtype = torch.bfloat16
        self.indices = {step: index for index, step in enumerate(timesteps)}
        self.active = ContextVar("qwen_modulation_batch", default=None)
        self.table = None
        self.handles = ()
        self.calls = [0, 0]
        self.setup_seconds = 0.
        self.cache_bytes = 0
        self.removed_bytes = 0
        self.original_model_bytes = 0
        self.remaining_model_bytes = 0

    def start(self, module, args, kwargs):
        if self.active.get() is not None or self.table is None or len(args) != 2:
            raise RuntimeError("Qwen modulation caching requires one stock denoiser call at a time.")
        latents, timesteps = args
        batch = latents.shape[0]
        transformer = kwargs.get("transformer_options", {})
        if (batch not in (1, 2) or latents.dtype != self.dtype or latents.device != self.device
                or tuple(timesteps.shape) != (batch,) or kwargs.get("ref_latents") is not None
                or kwargs.get("additional_t_cond") is not None or kwargs.get("control") is not None
                or any(transformer.get(key) for key in ("patches", "patches_replace", "wrappers"))):
            raise RuntimeError("Qwen modulation caching supports stock BF16 text-to-image only.")
        steps = timesteps.detach().cpu().tolist()
        if any(step != steps[0] for step in steps) or steps[0] not in self.indices:
            raise RuntimeError("The denoiser timestep is outside the validated Qwen modulation schedule.")
        self.active.set((batch, self.indices[steps[0]]))
        self.calls[batch - 1] += 1

    def finish(self, module, args, output):
        self.active.set(None)

    def release(self):
        """Release GPU tables after the last denoising step. The modified model cannot sample again."""
        self.table = None
        for handle in self.handles:
            handle.remove()
        self.handles = ()

    def evidence(self):
        return {
            "mode": "fixed-stock-bf16-modulation",
            "cached_steps": len(self.indices),
            "cached_projections": BLOCKS * len(PROJECTIONS),
            "gpu_cache_bytes": self.cache_bytes,
            "removed_parameter_bytes": self.removed_bytes,
            "model_weight_bytes_before": self.original_model_bytes,
            "model_weight_bytes_after": self.remaining_model_bytes,
            "setup_seconds": self.setup_seconds,
            "denoiser_calls_batch_1": self.calls[0],
            "denoiser_calls_batch_2": self.calls[1],
        }


def _check_model(model, sigmas, torch):
    from comfy.samplers import simple_scheduler

    diffusion = model.model.diffusion_model
    device = model.load_device
    sampling = model.get_model_object("model_sampling")
    if (type(diffusion).__name__ != "QwenImageTransformer2DModel" or device.type != "cuda"
            or len(diffusion.transformer_blocks) != BLOCKS or model.is_dynamic() or model.loaded_size()
            or model.model.get_dtype_inference() != torch.bfloat16
            or model.patches or model.weight_wrapper_patches or model.hook_patches or model.injections
            or diffusion.time_text_embed.use_additional_t_cond):
        raise ValueError("Modulation caching requires a fresh, unpatched native BF16 Qwen-Image-2512 model.")
    if (tuple(sigmas.shape) != (STEPS + 1,) or sigmas.dtype != torch.float32
            or not torch.isfinite(sigmas).all() or sigmas[-1] != 0
            or not (sigmas[:-1] > sigmas[1:]).all()
            or not math.isclose(float(sampling.shift), 3.1, abs_tol=1e-9)
            or sampling.multiplier != 1):
        raise ValueError("Modulation caching requires the 50-step stock AuraFlow schedule.")
    if not torch.equal(simple_scheduler(sampling, STEPS).cpu(), sigmas.cpu()):
        raise ValueError("Modulation caching requires the stock simple timestep sequence.")

    linear_layers = []
    for block in diffusion.transformer_blocks:
        for name in PROJECTIONS:
            original = getattr(block, name)
            if (not isinstance(original, torch.nn.Sequential) or len(original) != 2
                    or type(original[0]) is not torch.nn.SiLU or original[0].inplace):
                raise ValueError("The stock Qwen modulation layout changed.")
            linear = original[1]
            weight, bias = linear.weight, linear.bias
            if (bias is None or weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16
                    or weight.device.type != "cpu" or bias.device.type != "cpu"
                    or tuple(weight.shape) != (WIDTH * 6, WIDTH) or tuple(bias.shape) != (WIDTH * 6,)
                    or getattr(linear, "layout_type", None)
                    or getattr(linear, "weight_function", ()) or getattr(linear, "bias_function", ())):
                raise ValueError("All 120 Qwen modulation weights must be original unmodified BF16 projections.")
            linear_layers.append((block, name, weight, bias))
    return diffusion, sampling, device, linear_layers


def _modulation_activations(torch, diffusion, timesteps, device):
    from torch.nn.functional import silu

    embedder = copy.deepcopy(diffusion.time_text_embed).to(device=device)
    hidden = torch.empty(1, dtype=torch.bfloat16, device=device)
    return [
        torch.stack([silu(embedder(step.reshape(1).expand(batch).contiguous(), hidden)) for step in timesteps])
        for batch in (1, 2)
    ]


def _project_table(torch, activations, weight, bias):
    from torch.nn.functional import linear

    projected = [torch.stack([linear(rows, weight, bias) for rows in batch]) for batch in activations]
    if not torch.equal(projected[1][:, 0], projected[1][:, 1]):
        raise ValueError("The paired Qwen modulation projection is not identical across repeated timesteps.")
    rows = torch.stack([output[:, 0] for output in projected])
    if not torch.isfinite(rows).all():
        raise ValueError("The native Qwen modulation output was nonfinite.")
    return rows


def install_modulation_cache(model, sigmas, torch):
    """Build an exact BF16 cache on CUDA before the model's first stock sampling call."""
    started = time.perf_counter()
    diffusion, sampling, device, layers = _check_model(model, sigmas, torch)
    original_bytes = model.model_size()
    removed_bytes = sum(weight.nbytes + bias.nbytes for _, _, weight, bias in layers)
    with torch.inference_mode():
        timesteps = sampling.timestep(sigmas[:-1].to(device)).float()
        steps = timesteps.cpu().tolist()
        if len(set(steps)) != STEPS:
            raise ValueError("The native Qwen timestep lookup is ambiguous.")
        cache = QwenModulationCache(torch, device, steps)
        activations = _modulation_activations(torch, diffusion, timesteps, device)
        cache.table = torch.empty((2, STEPS, len(layers), WIDTH * 6), dtype=torch.bfloat16, device=device)
        for index, (_, _, weight, bias) in enumerate(layers):
            cache.table[:, :, index, :].copy_(_project_table(torch, activations, weight.to(device), bias.to(device)))
        torch.cuda.synchronize(device)

    class CachedProjection(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, embedding):
            active = cache.active.get()
            if (active is None or cache.table is None or embedding.device != cache.device
                    or embedding.dtype != cache.dtype or tuple(embedding.shape) != (active[0], WIDTH)):
                raise RuntimeError("The native Qwen modulation call does not match its cached timestep.")
            batch, step = active
            return cache.table[batch - 1, step, self.index].unsqueeze(0).expand(batch, -1).contiguous()

    for index, (block, name, _, _) in enumerate(layers):
        setattr(block, name, CachedProjection(index))
    model.size = 0
    remaining_bytes = model.model_size()
    if original_bytes - remaining_bytes != removed_bytes:
        raise RuntimeError("The Qwen patcher did not remove the original modulation tensors from residency.")

    cache.handles = (
        diffusion.register_forward_pre_hook(cache.start, with_kwargs=True),
        diffusion.register_forward_hook(cache.finish, always_call=True),
    )
    cache.original_model_bytes = original_bytes
    cache.remaining_model_bytes = remaining_bytes
    cache.removed_bytes = removed_bytes
    cache.cache_bytes = cache.table.nbytes
    cache.setup_seconds = time.perf_counter() - started
    return cache
