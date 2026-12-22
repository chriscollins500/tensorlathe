"""Opt-in acceleration for a prepared Qwen stock text-to-image evaluation."""

from contextlib import nullcontext


def prepare_modulation(args, model, sigmas, torch):
    if args.qwen_cache_modulation:
        from qwen_modulation_cache import install_modulation_cache

        return install_modulation_cache(model, sigmas, torch)
    return None


def prepare_cfg(args, model, positive, negative):
    if args.qwen_batch_cfg:
        from qwen_cfg_batching import observe_qwen_cfg, pad_qwen_cfg_pair

        positive, negative = pad_qwen_cfg_pair(positive, negative)
        return positive, negative, observe_qwen_cfg(model)
    return positive, negative, nullcontext(None)
