"""Restricted tensor-only PyTorch ZIP to safetensors import worker."""

import json
import os
import struct
import sys
import zipfile
from pathlib import Path, PurePosixPath

MAX_ENTRIES = 150_000
MAX_PICKLE = 16 * 1024 * 1024
MAX_PLANE = 64 * 1024**3
MAX_HEADER = 100_000_000


class DiscardedTrainingMetadata:
    """Accept only the state of a legacy trainer object, without constructing that object."""

    __slots__ = ()

    def __new__(cls, *_args, **_kwargs):
        return object.__new__(cls)

    def __init__(self, *_args, **_kwargs):
        pass

    def __setstate__(self, _state):
        pass


def discard_training_scalar(*_args, **_kwargs):
    return DiscardedTrainingMetadata()


TRAINING_GLOBALS = {
    "numpy.dtype": DiscardedTrainingMetadata,
    "numpy.core.multiarray.scalar": discard_training_scalar,
    "numpy._core.multiarray.scalar": discard_training_scalar,
    "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint": DiscardedTrainingMetadata,
}


def check_zip(path):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ENTRIES:
            raise ValueError("The archive exceeds the entry limit.")
        roots = set()
        pickle_count = 0
        total = 0
        names = set()
        for item in entries:
            name = PurePosixPath(item.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or len(name.parts) < 2
                or item.filename in names
                or chr(92) in item.filename
                or item.compress_type != zipfile.ZIP_STORED
            ):
                raise ValueError("The archive is not an ordinary uncompressed PyTorch tensor ZIP.")
            names.add(item.filename)
            roots.add(name.parts[0])
            total += item.file_size
            if name.name == "data.pkl":
                pickle_count += 1
                if item.file_size > MAX_PICKLE:
                    raise ValueError("The tensor index is too large.")
            if name.name == "constants.pkl":
                raise ValueError("Scripted archives cannot be imported.")
        if len(roots) != 1 or pickle_count != 1 or total > MAX_PLANE:
            raise ValueError("The archive has an unsupported tensor index or payload size.")


def export(source, destination):
    check_zip(source)
    import torch

    torch.set_num_threads(1)
    torch.serialization.clear_safe_globals()
    globals_in_archive = set(torch.serialization.get_unsafe_globals_in_checkpoint(source))
    if unexpected := globals_in_archive - TRAINING_GLOBALS.keys():
        raise ValueError("The archive refers to unsupported Python objects: " + ", ".join(sorted(unexpected)[:3]))
    inert_globals = [(TRAINING_GLOBALS[name], name) for name in sorted(globals_in_archive)]
    with torch.serialization.safe_globals(inert_globals):
        state = torch.load(source, weights_only=True, map_location="cpu", mmap=not inert_globals)
    if type(state) is not dict and type(state).__name__ != "OrderedDict":
        raise ValueError("The checkpoint does not contain a tensor state dictionary.")
    if "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict) or not 0 < len(state) <= MAX_ENTRIES:
        raise ValueError("The checkpoint has no supported tensor state dictionary.")
    dtypes = {
        torch.float64: "F64", torch.float32: "F32", torch.float16: "F16",
        torch.bfloat16: "BF16", torch.int64: "I64", torch.int32: "I32",
        torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL",
    }
    descriptors = {}
    offset = 0
    for name, tensor in state.items():
        if (
            type(name) is not str
            or not 0 < len(name) <= 2048
            or name == "__metadata__"
            or type(tensor) not in (torch.Tensor, torch.nn.Parameter)
            or tensor.layout != torch.strided
            or tensor.dtype not in dtypes
            or tensor.ndim > 16
        ):
            raise ValueError("The state dictionary includes an unsupported tensor or object.")
        length = tensor.numel() * tensor.element_size()
        descriptors[name] = {"dtype": dtypes[tensor.dtype], "shape": list(tensor.shape), "data_offsets": [offset, offset + length]}
        offset += length
        if offset > MAX_PLANE:
            raise ValueError("The represented tensor storage exceeds the import limit.")
    header = json.dumps(descriptors, separators=(",", ":")).encode("utf-8")
    header += b" " * ((-len(header)) % 8)
    if len(header) > MAX_HEADER:
        raise ValueError("The safetensors header would be too large.")
    with destination.open("xb") as out:
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        for tensor in state.values():
            raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            out.write(memoryview(raw))
        out.flush()
        os.fsync(out.fileno())
    return len(state)


def main():
    if sys.stdin.readline().strip() != "import":
        raise SystemExit("The parent did not establish the import boundary.")
    if len(sys.argv) != 3:
        raise SystemExit("Expected one source and one staging file.")
    count = export(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps({"tensors": count}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print((str(exc).splitlines() or ["Invalid checkpoint"])[0][:500], file=sys.stderr)
        raise SystemExit(2) from exc
