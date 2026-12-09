"""Check the original header, both artifact digests, and every refined payload byte."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys


def header(stream, cap):
    length, = struct.unpack("<Q", stream.read(8))
    if not 2 <= length <= cap:
        raise ValueError("Unexpected binary header length.")
    data = stream.read(length)
    if len(data) != length:
        raise ValueError("Truncated binary header.")
    return data, json.loads(data)


def audit(args, np):
    baseline, refined = (path / "model.safetensors" for path in (args.baseline, args.refined))
    base_report, new_report = (json.loads((path / "report.json").read_text(encoding="utf-8-sig"))
                               for path in (args.baseline, args.refined))
    proof = new_report["codeRefinement"]
    if baseline.stat().st_size != refined.stat().st_size or args.patch.stat().st_size > 65 * (1 << 20) + 8:
        raise ValueError("Artifact length or patch bound changed.")
    if not (proof["baselineSha256"] == base_report["artifactSha256"]
            and proof["patchSha256"] == hashlib.sha256(args.patch.read_bytes()).hexdigest()):
        raise ValueError("The audited inputs differ from the refinement receipt.")

    with baseline.open("rb") as original, refined.open("rb") as adjusted, args.patch.open("rb") as patch:
        raw, tensors = header(original, 100_000_000)
        payload = original.tell()
        if header(adjusted, 100_000_000)[0] != raw:
            raise ValueError("The safetensors header changed.")
        _, manifest = header(patch, 1 << 20)
        if manifest["schema"] != "mfc-convrot-refinement/v1" or manifest["baselineSha256"] != proof["baselineSha256"]:
            raise ValueError("The patch declares a different baseline.")
        ranges = []
        names = set()
        for table in manifest["tensors"]:
            name, count = table["name"], table["count"]
            tensor = tensors[name]
            lo, hi = tensor["data_offsets"]
            if (name in names or not name.endswith(".weight") or tensor["dtype"] != "I8"
                    or not 1 <= count <= hi - lo):
                raise ValueError(f"Invalid edit range for {name}.")
            names.add(name)
            edit = np.frombuffer(patch.read(count * 8), dtype="<u8")
            positions = (edit >> 8).astype(np.int64)
            if len(edit) != count or positions[-1] >= hi - lo or (np.diff(positions) <= 0).any():
                raise ValueError(f"Invalid code positions for {name}.")
            ranges.append((positions + payload + lo, edit.astype(np.uint8)))
        if patch.read(1):
            raise ValueError("Unexpected data after the edits.")
        ranges.sort(key=lambda item: item[0][0])

        original.seek(0)
        adjusted.seek(0)
        base_hash, output_hash = hashlib.sha256(), hashlib.sha256()
        position, matrix, offset, changed = 0, 0, 0, 0
        while data := original.read(8 << 20):
            actual = adjusted.read(len(data))
            base_hash.update(data)
            output_hash.update(actual)
            end = position + len(data)
            expected = bytearray(data)
            out_codes = np.frombuffer(expected, dtype=np.int8)
            while matrix < len(ranges):
                indices, codes = ranges[matrix]
                stop = int(np.searchsorted(indices, end))
                if stop == offset:
                    break
                local = indices[offset:stop] - position
                requested = codes[offset:stop].view(np.int8)
                if (local < 0).any() or (np.abs(out_codes[local].astype(np.int16) - requested) != 1).any():
                    raise ValueError("The exported changes include an invalid signed code step.")
                out_codes[local] = requested
                changed += stop - offset
                if stop < len(indices):
                    offset = stop
                    break
                matrix, offset = matrix + 1, 0
            if actual != expected:
                raise ValueError(f"Undeclared byte change in the block beginning at {position}.")
            position = end
        if (adjusted.read(1) or matrix != len(ranges) or changed != proof["changedCodes"]
                or len(ranges) != proof["changedTensors"]
                or base_hash.hexdigest() != base_report["artifactSha256"]
                or output_hash.hexdigest() != new_report["artifactSha256"]):
            raise ValueError("The output does not match the declared edits or hashes.")
    return {"original_layout_preserved": True, "artifact_bytes": position, "changed_codes": changed,
            "changed_tensors": len(ranges), "identical_bytes": position - changed,
            "baseline_sha256": base_hash.hexdigest(), "artifact_sha256": output_hash.hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.site_packages))
    import numpy as np

    result = audit(args, np)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(f"Verified {result['changed_codes']:,} adjacent changes and identical bytes everywhere else.")


if __name__ == "__main__":
    main()
