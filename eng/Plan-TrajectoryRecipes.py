"""Build bounded layer interventions and select a recipe using calibration outputs."""

import argparse
import json
import re
import struct
from contextlib import ExitStack
from pathlib import Path

CONDITIONING = re.compile(r"modulation|(?:img|txt)_mod\.|(?:time|text)_(?:embedding|projection)|t_embedder|"
                          r"^(?:head|cap_embedder|txt_in|byt5_in|time_in|final_layer)\.")
ATTENTION = re.compile(r"(?:^|[._])(?:attention|attn)(?:[._])")
ATTENTION_INPUT = re.compile(r"\.(?:to_[qk]|add_[qk]_proj|[qk]|qkv)\.weight$|_attn_qkv\.weight$")
LEADING_SCOPE = re.compile(r"^(?:model\.diffusion_model\.|diffusion_model\.)")
ENCODING = "int8_tensorwise"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def header(path):
    with path.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        if not 2 <= length <= min(100_000_000, path.stat().st_size - 8):
            raise ValueError("Unexpected safetensors header length.")
        values = json.loads(stream.read(length))
    values.pop("__metadata__", None)
    return values


def size(entry):
    start, stop = entry["data_offsets"]
    return stop - start


def propose(args):
    baseline = read_json(args.baseline)
    source = header(Path(baseline["source"]))
    packed = header(args.baseline.parent / baseline["artifactFile"])
    keys = {row["tensor"]: row["relativeRmse"] for row in baseline["weightEvidence"] if row["encoding"] == ENCODING}
    if not keys:
        # Earlier reports label the operation by storage dtype.
        keys = {row["tensor"]: row["relativeRmse"] for row in baseline["weightEvidence"]}
    cost = {}
    for name in keys:
        prefix = name.removesuffix(".weight")
        if name not in source or name not in packed or prefix + ".comfy_quant" not in packed:
            raise ValueError(f"Expected matching packed and original tensors for {name}.")
        cost[name] = size(source[name]) - sum(size(packed[key]) for key in
                                             (name, prefix + ".weight_scale", prefix + ".comfy_quant"))
        if cost[name] <= 0:
            raise ValueError(f"Expected source precision to occupy more bytes for {name}.")
    conditioning = [name for name in keys
                    if CONDITIONING.search(LEADING_SCOPE.sub("", name)) and not ATTENTION.search(name)]
    attention = [name for name in keys if ATTENTION.search(name) and ATTENTION_INPUT.search(name)]
    ranked = sorted(keys, key=lambda name: (name not in conditioning, name not in attention, -keys[name], name))
    budget = baseline["outputBytes"] * 9 // 100
    pins = []
    for name in ranked:
        if len(pins) == 128:
            break
        if cost[name] <= budget:
            budget -= cost[name]
            pins.append(name)
    variants = (
        ("conditioning", [], conditioning),
        ("attention-input", [], attention),
        ("mixed-protected", pins, []),
    )
    for label, preserve, matmul in variants:
        if not preserve and not matmul:
            continue
        save_json(args.out / f"{args.family}-{label}.json",
                  {"family": args.family, "baseline_sha256": baseline["artifactSha256"],
                   "source_sha256": baseline["sources"][0]["sha256"], "method": label,
                   "additional_weight_bytes": sum(cost[name] for name in preserve),
                   "preserve": sorted(preserve), "full_precision_matmul": sorted(matmul)})


def choose(args):
    baseline = read_json(args.baseline)
    calibration = baseline["scores"]["calibration"]
    baseline_error = calibration["mean_normalized_error"]
    baseline_cases = {case["seed"]: case for case in baseline["cases"] if case["split"] == "calibration"}
    rows = []
    for path in args.candidates:
        current = read_json(path)
        if (current["source"]["artifact_sha256"] != baseline["source"]["artifact_sha256"] or
                current["identity"] != baseline["identity"] or set(current["scores"]) != {"calibration"}):
            raise ValueError(f"Mismatched calibration evidence in {path}.")
        score = current["scores"]["calibration"]
        elapsed = sum(case["denoise_seconds"] for case in current["cases"])
        baseline_elapsed = sum(case["denoise_seconds"] for case in baseline_cases.values())
        protected = ("final_latent", "image")
        improves_outputs = all(score["worst_relative_rmse"][key] <= calibration["worst_relative_rmse"][key]
                               for key in protected)
        metric_regression = any(score["worst_relative_rmse"][key] > max(0.01, 1.10 * value)
                                for key, value in calibration["worst_relative_rmse"].items())
        qualifies = score["mean_normalized_error"] <= baseline_error * 0.95 and improves_outputs and not metric_regression
        rows.append({"trial": path.name, "score": score["mean_normalized_error"], "recommended": qualifies,
                     "denoise_ratio": elapsed / baseline_elapsed, "improves_outputs": improves_outputs,
                     "metric_regression": metric_regression,
                     "artifact": current["candidate"]["artifact_sha256"],
                     "recipe": current.get("intervention")})
    ordered = sorted(rows, key=lambda row: (not row["recommended"], row["score"], row["trial"]))
    save_json(args.out, {"family": args.family, "baseline_score": baseline_error,
                         "recommended": next((row["trial"] for row in ordered if row["recommended"]), None),
                         "best_challenger": ordered[0]["trial"], "trials": ordered})


def weight_names(path):
    if path.stat().st_size > 512 << 10:
        raise ValueError("The checkpoint weight list exceeds 512 KiB.")
    weights = path.read_text(encoding="utf-8-sig").splitlines()
    if not weights or len(set(weights)) != len(weights) or any(not name.endswith(".weight") for name in weights):
        raise ValueError("Expected distinct, exact checkpoint weight names.")
    return set(weights)


def check_payload(args):
    baseline = args.baseline
    export, = args.candidates
    selected = None if args.marker_names is None else {
        name.removesuffix(".weight") + ".comfy_quant" for name in weight_names(args.marker_names)
    }
    if (args.original is None) != (args.preserve_names is None):
        raise ValueError("Supply both the floating-point checkpoint and its preserved weight list.")
    preserved = set() if args.original is None else weight_names(args.preserve_names)
    source = {} if args.original is None else header(args.original)
    removed = {name.removesuffix(".weight") + suffix for name in preserved for suffix in (".comfy_quant", ".weight_scale")}
    original, candidate = header(baseline), header(export)
    if (not preserved <= original.keys() or not preserved <= source.keys() or not removed <= original.keys()
            or original.keys() - removed != candidate.keys()):
        raise ValueError("The weight-only artifact changed the tensor inventory.")
    marked = 0
    identical_bytes = 0
    preserved_bytes = 0
    with ExitStack() as files:
        ref = files.enter_context(baseline.open("rb"))
        trial = files.enter_context(export.open("rb"))
        dense = files.enter_context(args.original.open("rb")) if preserved else None
        ref_start = 8 + struct.unpack("<Q", ref.read(8))[0]
        trial_start = 8 + struct.unpack("<Q", trial.read(8))[0]
        dense_start = 8 + struct.unpack("<Q", dense.read(8))[0] if dense else 0
        for name, other in candidate.items():
            same = dense if name in preserved else ref
            entry = source[name] if name in preserved else original[name]
            same.seek((dense_start if name in preserved else ref_start) + entry["data_offsets"][0])
            trial.seek(trial_start + other["data_offsets"][0])
            if name.endswith(".comfy_quant"):
                if size(entry) > 4096 or size(other) > 4096:
                    raise ValueError(f"Unexpected marker size for {name}.")
                old = json.loads(ref.read(size(entry)))
                new = json.loads(trial.read(size(other)))
                expected = selected is None or name in selected
                if expected and (old.get("full_precision_matrix_mult") or
                                 new.pop("full_precision_matrix_mult", None) is not True):
                    raise ValueError(f"Expected a new activation precision marker for {name}.")
                if new != old:
                    raise ValueError(f"Unexpected marker change for {name}.")
                marked += expected
                continue
            if entry["shape"] != other["shape"] or entry["dtype"] != other["dtype"] or size(entry) != size(other):
                raise ValueError(f"Unexpected weight layout change for {name}.")
            for start in range(0, size(entry), 8 << 20):
                count = min(8 << 20, size(entry) - start)
                a, b = same.read(count), trial.read(count)
                if len(a) != count or a != b:
                    raise ValueError(f"The stored tensor payload changed for {name}.")
                if name in preserved:
                    preserved_bytes += count
                else:
                    identical_bytes += count
    if not marked or not identical_bytes or selected is not None and marked != len(selected):
        raise ValueError("The export did not contain the expected compressed weights and math markers.")
    save_json(args.out, {"family": args.family, "marked_linears": marked,
                         "identical_nonmarker_bytes": identical_bytes,
                         "preserved_source_tensors": len(preserved), "preserved_source_bytes": preserved_bytes,
                         "file_overhead_bytes": export.stat().st_size - baseline.stat().st_size})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("propose", "choose", "check-payload"))
    parser.add_argument("family")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidates", nargs="+", type=Path)
    parser.add_argument("--marker-names", type=Path, help="Audit only the activation flags for these exact weights.")
    parser.add_argument("--original", type=Path, help="Original checkpoint for auditing preserved weights.")
    parser.add_argument("--preserve-names", type=Path, help="Audit these exact weights against the original checkpoint.")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "propose":
        propose(args)
    elif args.action == "choose":
        choose(args)
    else:
        check_payload(args)


if __name__ == "__main__":
    main()
