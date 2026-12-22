"""Restore the logical residual width in the pinned EXL3 gated MLP."""

import hashlib
import sys
from pathlib import Path


def prepare(packages):
    path = packages / "exllamav3/modules/mlp.py"
    if path.is_symlink() or path.stat().st_nlink != 1:
        raise RuntimeError("Linked EXL3 module")
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    expected = "aa909a4802815337c14595b6503a7fe7181b509b04a8ca8a135a100a9cec48d6"
    if digest == expected:
        return
    if digest != "c11d7d2328e993246f4348db5ce9955a14f4fccc782f1fd76c0d706d9e2a603c":
        raise RuntimeError("Unrecognized EXL3 gated MLP")
    fields = b"                    full_in_features = intermediate_size,\r\n                    full_out_features = hidden_size,"
    fixed = source.replace(fields, fields + b"\r\n                    trim_padded_out = True,")
    condition = b"if self.num_slices == 1 and self.interm_div == 1.0 and self.downs[0].inner.bc is not None:"
    fixed = fixed.replace(condition, b"if self.hidden_size % 128 == 0 and " + condition[3:])
    if hashlib.sha256(fixed).hexdigest() != expected:
        raise RuntimeError("Unexpected EXL3 padding change")
    temporary = path.with_suffix(".py.partial")
    with temporary.open("xb") as stream:
        stream.write(fixed)
    temporary.replace(path)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
