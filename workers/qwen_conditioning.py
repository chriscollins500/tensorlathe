"""Persist the Qwen Fit my GPU text conditioning as bounded safetensors."""

import hashlib
import json
import math
import os


CACHE_NAME = "gpu-fit-conditioning.safetensors"
LIMIT = 16 << 20
SCHEMA = "mfc-qwen-conditioning/v1"
PEAKS = ("peak_allocated_bytes", "peak_reserved_bytes", "sampled_device_used_bytes", "device_peak_bytes")
COUNTERS = (*PEAKS, "device_used_before_bytes")


def combine_measurements(*measurements):
    return {key: max(phase[key] for phase in measurements) for key in PEAKS} | {
        "seconds": sum(phase["seconds"] for phase in measurements),
        "device_used_before_bytes": measurements[0]["device_used_before_bytes"],
    }


def encode_payload(prepared, identity, prompts, torch):
    from safetensors.torch import save

    tensors, manifest = {}, []
    for prompt_id, prompt in enumerate(prompts):
        rows = []
        for row_id, (embedding, fields) in enumerate(prepared["encoded"][prompt]):
            prefix = f"{prompt_id}.{row_id}"
            tensors[prefix] = embedding.detach().to("cpu", copy=True).contiguous()
            scalars, names = {}, []
            for name, value in fields.items():
                if isinstance(value, torch.Tensor):
                    tensors[f"{prefix}.{name}"] = value.detach().to("cpu", copy=True).contiguous()
                    names.append(name)
                elif value is None or type(value) in (bool, int, float, str):
                    scalars[name] = value
                else:
                    raise ValueError(f"The Qwen encoder returned unsupported conditioning metadata for {name}.")
            rows.append({"scalars": scalars, "tensors": names})
        manifest.append(rows)
    metadata = {"schema": SCHEMA, "identity": identity,
                "manifest": json.dumps(manifest, allow_nan=False),
                "timings": json.dumps({key: prepared[key] for key in ("load", "prompts")}, allow_nan=False)}
    payload = save(tensors, metadata=metadata)
    if len(payload) > LIMIT:
        raise ValueError("The Qwen conditioning exceeds its 16 MiB staging budget.")
    return payload


def read_payload(path, identity, prompts, torch, capacity):
    from safetensors import safe_open

    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("The saved Qwen conditioning is not a bounded tensor file.")
    with safe_open(path, framework="pt", device="cpu") as cached:
        meta = cached.metadata() or {}
        if meta.get("schema") != SCHEMA or meta.get("identity") != identity:
            raise ValueError("The saved Qwen conditioning belongs to different inputs or a different runtime.")
        manifest, timings = json.loads(meta["manifest"]), json.loads(meta["timings"])
        if len(manifest) != len(prompts) or set(timings["prompts"]) != set(prompts):
            raise ValueError("The saved Qwen conditioning is missing prompt data.")
        for record in (timings["load"], *timings["prompts"].values()):
            if (set(record) != {*COUNTERS, "seconds"} or not math.isfinite(record["seconds"])
                    or record["seconds"] < 0 or any(type(record[k]) is not int or not 0 <= record[k] <= capacity
                                                   for k in COUNTERS)):
                raise ValueError("The saved Qwen conditioning contains invalid measurements.")
        encoded, used = {}, set()

        def tensor(key):
            if key in used:
                raise ValueError("The saved Qwen conditioning repeats a tensor key.")
            value = cached.get_tensor(key)
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError("The saved Qwen conditioning contains a nonfinite tensor.")
            used.add(key)
            return value.clone()

        for prompt_id, (prompt, description) in enumerate(zip(prompts, manifest, strict=True)):
            if not 1 <= len(description) <= 8:
                raise ValueError("The saved Qwen conditioning has an invalid row count.")
            rows = []
            for row_id, row in enumerate(description):
                prefix = f"{prompt_id}.{row_id}"
                embedding = tensor(prefix)
                if embedding.ndim != 3 or not embedding.is_floating_point():
                    raise ValueError("The saved Qwen conditioning contains an invalid embedding.")
                fields = row["scalars"]
                if any(value is not None and type(value) not in (bool, int, float, str) for value in fields.values()):
                    raise ValueError("The saved Qwen conditioning contains invalid metadata.")
                for name in row["tensors"]:
                    if name in fields:
                        raise ValueError("The saved Qwen conditioning repeats a field.")
                    fields[name] = tensor(f"{prefix}.{name}")
                rows.append([embedding, fields])
            encoded[prompt] = rows
        if used != set(cached.keys()):
            raise ValueError("The saved Qwen conditioning contains unexpected tensors.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return timings | {"encoded": encoded, "sha256": digest, "reused": True}


def load_or_prepare(path, baseline, identity, prompts, prepare, torch, capacity):
    if path is None:
        return prepare() | {"sha256": None, "reused": False}
    if path.exists():
        return read_payload(path, identity, prompts, torch, capacity)
    if baseline.exists():
        raise ValueError("The paired baseline is missing its Qwen conditioning cache.")
    prepared = prepare()
    payload = encode_payload(prepared, identity, prompts, torch)
    temporary = path.with_name(path.name + ".new")
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return prepared | {"sha256": hashlib.sha256(payload).hexdigest(), "reused": False}
