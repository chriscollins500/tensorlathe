"""Prepare plain Qwen text conditioning for ComfyUI's native CFG batching."""

from contextlib import contextmanager

QWEN_CONTEXT_WIDTH = 3584
MAX_TEXT_TOKENS = 1024
ATTENTION_ALIGNMENT = 8


def _read_branch(conditioning, torch):
    if not isinstance(conditioning, (list, tuple)) or len(conditioning) != 1:
        raise ValueError("Qwen CFG batching expects one text conditioning row per branch.")
    row = conditioning[0]
    if not isinstance(row, (list, tuple)) or len(row) != 2:
        raise ValueError("Expected a Qwen text tensor and its metadata.")
    text, metadata = row
    if (not torch.is_tensor(text) or text.ndim != 3 or text.shape[0] != 1
            or text.shape[2] != QWEN_CONTEXT_WIDTH or not 1 <= text.shape[1] <= MAX_TEXT_TOKENS
            or text.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Qwen CFG batching expects one bounded 3584-feature text sequence.")
    if (not isinstance(metadata, dict) or metadata.keys() - {"pooled_output", "attention_mask"}
            or metadata.get("pooled_output") is not None):
        raise ValueError("Qwen CFG batching accepts plain text-to-image conditioning only.")
    mask = metadata.get("attention_mask")
    if mask is not None and (
        not torch.is_tensor(mask) or mask.shape != text.shape[:2] or mask.device != text.device
        or mask.dtype not in (torch.int32, torch.int64)
        or not ((mask == 0) | (mask == 1)).all().item() or not (mask == 1).any().item()
    ):
        raise ValueError("Expected a native signed Qwen text mask with visible tokens.")
    return text, metadata, mask


def pad_qwen_cfg_pair(positive, negative):
    """Return equivalent text rows with matching lengths and padding masked off."""
    import torch
    from torch.nn.functional import pad

    first, second = _read_branch(positive, torch), _read_branch(negative, torch)
    if first[0].device != second[0].device or first[0].dtype != second[0].dtype:
        raise ValueError("Qwen CFG branches must use the same device and text dtype.")
    if first[0].shape == second[0].shape and first[2] is None and second[2] is None:
        return (positive, negative)

    # Qwen's image sequence at the stock resolution is aligned. Preserve alignment
    # of the joint additive attention mask for CUDA's memory-efficient backend.
    longest = max(first[0].shape[1], second[0].shape[1])
    length = (longest + ATTENTION_ALIGNMENT - 1) // ATTENTION_ALIGNMENT * ATTENTION_ALIGNMENT
    result = []
    for text, metadata, mask in (first, second):
        extra = length - text.shape[1]
        if mask is None:
            mask = torch.ones(text.shape[:2], dtype=torch.int32, device=text.device)
        else:
            mask = mask.to(dtype=torch.int32)
        row = [pad(text, (0, 0, 0, extra)), {**metadata, "attention_mask": pad(mask, (0, extra))}]
        result.append([row])
    return tuple(result)


@contextmanager
def observe_qwen_cfg(model):
    """Count real branch combinations at the native Qwen denoiser entry point."""
    diffusion = model.model.diffusion_model
    summary = {"calls": 0, "combined_calls": 0, "separate_calls": 0, "other_calls": 0,
               "masked_calls": 0, "maximum_batch": 0}

    def before_forward(_module, args, kwargs):
        x = kwargs["x"] if "x" in kwargs else args[0]
        options = kwargs.get("transformer_options", {})
        mask = kwargs.get("attention_mask")
        branches = tuple(options.get("cond_or_uncond", ()))
        batch = x.shape[0]
        summary["calls"] += 1
        summary["masked_calls"] += mask is not None
        summary["maximum_batch"] = max(summary["maximum_batch"], batch)
        if batch == 2 and branches in ((0, 1), (1, 0)):
            summary["combined_calls"] += 1
        elif batch == 1 and branches in ((0,), (1,)):
            summary["separate_calls"] += 1
        else:
            summary["other_calls"] += 1

    handle = diffusion.register_forward_pre_hook(before_forward, with_kwargs=True)
    try:
        yield summary
    finally:
        handle.remove()
