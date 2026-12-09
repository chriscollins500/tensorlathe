"""Sample the inputs seen by the installed ConvRot linears during denoising."""


def storage_names(config, state, prefix, torch):
    """Follow stock key processing and require identity for the weight and its scales and marker."""
    raw = {name[len(prefix):]: (name, value) for name, value in state.items() if name.startswith(prefix)}
    if not raw:
        raw = {name: (name, value) for name, value in state.items()}
    tags = {key: torch.empty(value.shape, dtype=value.dtype, device="meta") for key, (_, value) in raw.items()}
    packed = {key for key in tags if key.endswith(".weight")
              and key.removesuffix(".weight") + ".comfy_quant" in tags
              and key.removesuffix(".weight") + ".weight_scale" in tags}
    names = {id(tags[key]): key for key in packed}
    processed = config.process_unet_state_dict(tags.copy())
    output = {}
    for runtime, value in processed.items():
        source = names.get(id(value))
        if source is None or not runtime.endswith(".weight"):
            continue
        stem, target = source.removesuffix(".weight"), runtime.removesuffix(".weight")
        if all(processed.get(target + suffix) is tags[stem + suffix]
               for suffix in (".comfy_quant", ".weight_scale")):
            output[runtime] = raw[source][0]
    if not output or len(set(output.values())) != len(output):
        raise ValueError("The loader did not provide a one-to-one ConvRot weight and scale mapping.")
    return output


class ActivationCapture:
    TOKENS = 8
    CALLS = 2
    MAX_BYTES = 768 << 20

    def __init__(self, torch, model, total_steps, cases, names, guidance=False):
        self.torch = torch
        self.stages = (max(0, total_steps // 8), total_steps // 2, 3 * total_steps // 4)
        self.sampled = {}
        self.calls = {}
        self.bytes = 0
        self.case = 0
        self.step = 0
        self.handles = []
        self.guidance = guidance
        self.branches = ()
        if guidance:
            self.handles.append(model.register_forward_pre_hook(self.record_branches, with_kwargs=True))
        row_bytes = 0
        for name, module in model.named_modules():
            weight = getattr(module, "weight", None)
            stored = names.get(name + ".weight")
            if (stored is not None and getattr(module, "quant_format", None) == "int8_tensorwise"
                    and not getattr(module, "_full_precision_mm", False)
                    and weight is not None and weight.ndim == 2
                    and getattr(getattr(weight, "_params", None), "convrot", False)):
                row_bytes += weight.shape[-1] * 4
                self.handles.append(module.register_forward_pre_hook(self.hook(stored, weight.shape[-1])))
        if not row_bytes:
            self.close()
            raise ValueError("The checkpoint exposes no active ConvRot linears for calibration.")
        self.tokens = min(self.TOKENS, self.MAX_BYTES // (row_bytes * len(self.stages) * self.CALLS * cases))
        if not self.tokens:
            self.close()
            raise ValueError("The activation budget cannot cover one token per captured linear and stage.")

    def begin(self, case):
        self.case, self.step = case, 0
        self.calls.clear()
        self.branches = ()

    def advance(self, completed):
        self.step = completed + 1

    def record_branches(self, _module, _args, kwargs):
        branches = kwargs.get("transformer_options", {}).get("cond_or_uncond", ())
        self.branches = tuple(branches) if len(branches) <= 2 and all(branch in (0, 1) for branch in branches) else ()

    def hook(self, name, width):
        def record(_module, inputs):
            if self.step not in self.stages or not inputs:
                return
            value = inputs[0]
            if not isinstance(value, self.torch.Tensor) or value.shape[-1] != width:
                return
            stamp = (name, self.step)
            call = self.calls.get(stamp, 0)
            if call >= self.CALLS:
                return
            groups = ((self.branches[0], value),) if len(self.branches) == 1 else ((-1, value),)
            if len(self.branches) == 2 and value.ndim >= 2 and value.shape[0] == len(self.branches):
                groups = tuple(zip(self.branches[:self.CALLS - call], value[:self.CALLS - call], strict=True))
            self.calls[stamp] = call + len(groups)
            for branch, group in groups:
                rows = group.detach().reshape(-1, width)
                n = min(self.tokens, rows.shape[0])
                if not n:
                    continue
                # Sample corresponding token fractions when the guidance branch is known.
                phase = (3 * self.case + self.stages.index(self.step) + (call if branch == -1 else 0)) % 5 + 1
                ids = [(i * 6 + phase) * len(rows) // (6 * n) for i in range(n)]
                captured = rows.index_select(0, self.torch.tensor(ids, device=rows.device)).cpu()
                self.bytes += captured.numel() * captured.element_size()
                if self.bytes > self.MAX_BYTES:
                    raise ValueError("The ConvRot activation capture exceeded 768 MiB.")
                self.sampled.setdefault(name, []).append((self.case, self.step, branch, captured))
        return record

    def close(self):
        for handle in self.handles:
            handle.remove()

    def result(self):
        return {name: {case: self.torch.cat([x for current, _, _, x in pieces if current == case])
                       for case in sorted({current for current, _, _, _ in pieces})}
                for name, pieces in self.sampled.items()}

    def phase_rows(self):
        return {name: {case: self.torch.tensor([(step, branch) for current, step, branch, rows in pieces
                                                if current == case for _ in range(len(rows))], dtype=self.torch.int16)
                       for case in sorted({current for current, _, _, _ in pieces})}
                for name, pieces in self.sampled.items()}
