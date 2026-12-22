"""Experimental Qwen3-VL decoder with explicit tensor key/value caches.

One graph accepts an empty cache for prefill, then accepts its cache outputs
with the next input tokens. The vision encoder and multimodal position
calculation stay outside this graph, as they do for the uncached export.
"""

import torch


class _FlatCache:
    def __init__(self, tensors):
        self.tensors = list(tensors)

    def update(self, key, value, layer_index, **_):
        index = layer_index * 2
        key = torch.cat((self.tensors[index], key), dim=2)
        value = torch.cat((self.tensors[index + 1], value), dim=2)
        self.tensors[index:index + 2] = key, value
        return key, value


class IncrementalQwenDecoder(torch.nn.Module):
    """Run only new source positions, retaining grouped key/value heads."""

    def __init__(self, model):
        super().__init__()
        self.text = model.model.language_model
        self.head = model.lm_head
        self.visual_layers = len(model.config.vision_config.deepstack_visual_indexes)
        self.layer_count = len(self.text.layers)
        if self.text.rotary_emb.rope_type != "default":
            raise ValueError("The cache prototype requires Qwen3-VL's default multimodal rotary embedding.")
        if self.text.config._attn_implementation != "eager":
            raise ValueError("The cache prototype requires eager attention.")

    def empty_cache(self, batch_size):
        config = self.text.config
        shape = (batch_size, config.num_key_value_heads, 0, config.head_dim)
        return tuple(self.text.embed_tokens.weight.new_empty(shape) for _ in range(self.layer_count * 2))

    def forward(self, input_ids, attention_mask, position_ids, media_indices, vision, deepstack, *past):
        # Key positions are sequence offsets. Rotary positions can differ across
        # the three axes for media tokens, so they must come from the caller.
        embeddings = self.text.embed_tokens(input_ids)
        media_present = media_indices[..., None] != 0
        hidden = torch.where(media_present, vision[media_indices], embeddings)
        past_length = past[0].shape[2]
        key_positions = torch.arange(attention_mask.shape[1], device=hidden.device)
        query_positions = past_length + torch.arange(input_ids.shape[1], device=hidden.device)
        allowed = (key_positions <= query_positions[:, None]) & attention_mask[:, None, :].bool()
        mask = torch.zeros_like(allowed, dtype=hidden.dtype).masked_fill(~allowed, torch.finfo(hidden.dtype).min)
        cache = _FlatCache(past)
        rotary = self.text.rotary_emb(hidden, position_ids)
        for index, layer in enumerate(self.text.layers):
            hidden = layer(hidden, position_embeddings=rotary, attention_mask=mask[:, None, :, :], cache=cache)
            if index < self.visual_layers:
                hidden = hidden + torch.where(media_present, deepstack[index][media_indices], 0.0)
        last = self.text.norm(hidden[:, -1, :])
        if last.dtype == torch.float16:
            bias = self.head.bias
            logits = torch.nn.functional.linear(
                last.float(), self.head.weight.float(), None if bias is None else bias.float()
            )
        else:
            logits = self.head(last)
        return logits, *cache.tensors


def export_cached_decoder(decoder, example, path):
    """Keep half weights on disk and resolve close token rankings before rounding logits."""
    cache_names = [f"{kind}_{index}" for index in range(decoder.layer_count) for kind in ("key", "value")]
    inputs = ["input_ids", "attention_mask", "position_ids", "media_indices", "vision", "deepstack"]
    inputs += ["past_" + name for name in cache_names]
    outputs = ["logits", *("present_" + name for name in cache_names)]
    # Media rows are a shared table and index zero is reserved for text tokens.
    axes = {
        "input_ids": {0: "batch", 1: "tokens"},
        "attention_mask": {0: "batch", 1: "total_tokens"},
        "position_ids": {1: "batch", 2: "tokens"},
        "media_indices": {0: "batch", 1: "tokens"},
        "vision": {0: "media_rows"},
        "deepstack": {1: "media_rows"},
        "logits": {0: "batch"},
    }
    for name in cache_names:
        axes["past_" + name] = {0: "batch", 2: "past_tokens"}
        axes["present_" + name] = {0: "batch", 2: "total_tokens"}
    torch.onnx.export(decoder, example, path, opset_version=20, dynamo=False, input_names=inputs,
                      output_names=outputs, dynamic_axes=axes, external_data=True,
                      do_constant_folding=decoder.head.weight.dtype != torch.float16)
