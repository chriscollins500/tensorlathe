"""Exercise the packaged CLI's Fit my GPU transaction with deterministic worker evidence."""

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eng"))
import study_process

sys.path.pop(0)

WORKER = r'''
import hashlib
import json
import os
from pathlib import Path
import sys
import time

assert sys.stdin.readline().strip() == "verify" and len(sys.argv) > 3
args = sys.argv[1:]
source, artifact = Path(args[1]), Path(args[2])
recipe = artifact.parent.name
timings = {"int8-quick": (False, 8, 4), "int8-tuned": (True, 12, 10),
           "fp8-tuned": (True, 13, 8), "fp16": (True, 11, 14), "bf16": (True, 14, 9)}
qualified, peak, warm = timings[recipe]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
get = lambda flag: args[args.index(flag) + 1]
cache = Path(get("--baseline-cache"))
assert get("--locked-source-sha256") == sha(source)
reused = cache.exists()
if not reused:
    cache.write_text("paired baseline", encoding="utf-8")
assert cache.read_text(encoding="utf-8") == "paired baseline"
conditioning = cache.with_name("gpu-fit-conditioning.safetensors")
if os.environ.get("MFC_REPLAY_CONDITIONING") == "1" and not conditioning.exists():
    conditioning.write_bytes(b"verified fixture conditioning")
with cache.parent.parent.joinpath(cache.parent.name + "-trace.tsv").open("a", encoding="utf-8") as trace:
    ready = [p.name for p in artifact.parent.parent.iterdir() if p.is_dir()]
    trace.write(f"{recipe}\t{reused}\t{len(ready)}\n")
if recipe == os.environ.get("MFC_REPLAY_PAUSE_RECIPE"):
    cache.with_name("paused").touch()
    time.sleep(60)
report = {
    "schema": "model-format-converter/runtime-evidence/v1", "family": args[0],
    "source_sha256": sha(source), "artifact_sha256": sha(artifact), "qualified": qualified,
    "adapter": {"name": "Replay adapter", "memory_bytes": 24 << 30}, "device": "replay",
    "comfyui": "fixture", "torch": "fixture", "dependencies": {}, "references": {},
    "width": int(get("--width")), "height": int(get("--height")), "steps": 8,
    "guidance": 1, "sampler": "euler", "scheduler": "simple", "gates": {}, "workload": "test fixture",
    "selection": {"calibration": {"score": 0.25}, "holdout": {"score": 0.1 if recipe == "fp16" else 0.3}},
    "gpu_fit": {"protocol": "native-gpu-fit/v1", "baseline_reused": reused, "baseline_sha256": sha(cache), "export": {
        "peak_device_bytes": peak << 30, "cold": {"seconds": warm + 5},
        "median_warm_seconds": warm, "denoiser_offloaded_bytes": 0}},
}
if "--candidate-vram-bytes" in args:
    report["gpu_fit"]["candidate_vram_bytes"] = int(get("--candidate-vram-bytes"))
    if os.environ.get("MFC_REPLAY_WRONG_BUDGET") == "1":
        report["gpu_fit"]["candidate_vram_bytes"] += 1
if os.environ.get("MFC_REPLAY_CONDITIONING") == "1":
    report["conditioning_sha256"] = sha(conditioning)
    report["gpu_fit"]["conditioning"] = {"reused": reused}
if "--sampling" in args:
    profile = Path(get("--sampling"))
    applied = json.loads(profile.read_text(encoding="utf-8"))
    assert applied["steps"] == 50 and applied["guidance"] == 4 and applied["negativePrompt"] == "fixed negative"
    report.update(steps=applied["steps"], guidance=applied["guidance"], sampling_sha256=sha(profile),
                  cases=[{"split":"calibration"}, *[{"split":"holdout"} for _ in range(3)]])
    if os.environ.get("MFC_REPLAY_WRONG_SAMPLING") == "1":
        report["sampling_sha256"] = "b" * 64
with Path(get("--out")).open("x", encoding="utf-8") as stream:
    json.dump(report, stream)
'''


def write_weights(path, exact=False):
    names = ("txtfusion.projector.weight", "first.weight", "blocks.0.attn.wq.weight", "blocks.0.attn.wk.weight")
    rows, columns = 8, 128
    if exact:
        row = [127.0, -127.0] * (columns // 2)
    else:
        # Set the rotated weights to a known clipping tradeoff, then apply the
        # self-inverse regular Hadamard used by this 64-column ConvRot layout.
        group = [127.0, *[31.84] * 63]
        for stride in (1, 4, 16):
            for start in range(0, len(group), 4 * stride):
                for index in range(start, start + stride):
                    indices = [index + n * stride for n in range(4)]
                    values = [group[position] for position in indices]
                    half = sum(values) * 0.5
                    for position, value in zip(indices, reversed(values), strict=False):
                        group[position] = half - value
        row = group * (columns // len(group))
    payload = struct.pack(f"<{rows * columns}f", *(row * rows))
    header = json.dumps({name: {"dtype": "F32", "shape": [rows, columns],
                               "data_offsets": [i * len(payload), (i + 1) * len(payload)]}
                         for i, name in enumerate(names)}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload * len(names))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--previous-cli", type=Path)
    args = parser.parse_args()
    root = args.scratch.resolve()
    root.mkdir()
    workers = root / "fixture-workers"
    comfy = root / "fixture-comfy"
    workers.mkdir()
    (comfy / "comfy").mkdir(parents=True)
    (comfy / "comfy" / "sd.py").write_text("# Replay profile marker\n", encoding="utf-8")
    for worker in ("gpu_fit.py", "paired_native.py"):
        (workers / worker).write_text(WORKER, encoding="utf-8")
    source = root / "source.safetensors"
    write_weights(source)
    profile = root / "profile.json"
    profile.write_text(json.dumps({"comfyRoot": str(comfy), "comfyPython": sys.executable,
                                   "native": {"krea2": {"text": [str(source)], "vae": str(source)}}}), encoding="utf-8")
    env = os.environ | {"MFC_EVALUATION_PROFILE": str(profile), "MFC_WORKER_DIRECTORY": str(workers)}
    cli = args.cli.resolve(strict=True)

    def command(action, folder, budget, keep=False, source_path=source):
        settings = ["--vram-gib", str(budget), "--workload", "768x1024", "--device", "cpu"]
        return [str(cli), action, str(source_path), str(folder), *settings, *(["--keep-candidates"] if keep else [])]

    def invoke(action, folder, budget, success=True, keep=False):
        result = study_process.run(command(action, folder, budget, keep),
                                env=env, capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
        (root / f"{folder.name}-{action}.log").write_text(result.stderr, encoding="utf-8")
        if success:
            if not (result.returncode == 0):
                raise AssertionError(result.stderr)
            return json.loads(result.stdout)
        if not (result.returncode != 0 and "No measured recipe fit" in result.stderr):
            raise AssertionError(result.stderr)

    winner = root / "chosen"
    plan = invoke("plan", winner, 12)
    if not (len(plan["gpuFit"]["recipes"]) == 5 and not winner.exists()):
        raise AssertionError
    if not (plan["stagingBytes"] < invoke("plan", winner, 12, keep=True)["stagingBytes"]):
        raise AssertionError
    result = invoke("run", winner, 12)
    if not (result["runtimeVerified"] and result["gpuFit"]["selectedRecipe"] == "int8-tuned"):
        raise AssertionError(result)
    if not (result["runtimeEvidence"]["gpu_fit"]["candidate_vram_bytes"] == 12 << 30):
        raise AssertionError
    if not (result["gpuFit"]["lowestVramRecipe"] == result["gpuFit"]["highestFidelityRecipe"] == "fp16"):
        raise AssertionError
    if not (result["artifactSha256"] == hashlib.sha256((winner / result["artifactFile"]).read_bytes()).hexdigest()):
        raise AssertionError
    if winner.with_name("." + winner.name + ".partial").exists():
        raise AssertionError
    trace = (root / ".chosen.partial-trace.tsv").read_text(encoding="utf-8").splitlines()
    if not (len(trace) == 5 and sum(row.split("\t")[1] == "False" for row in trace) == 1):
        raise AssertionError
    if not (max(int(row.split("\t")[2]) for row in trace) == 2):
        raise AssertionError
    if not ([trial["reusedReference"] for trial in result["gpuFit"]["trials"]] == [False, True, True, True, True]):
        raise AssertionError
    print("PASS actual CLI shares one reference, stages at most two candidates, and verifies the chosen export")

    rejected = root / "rejected"
    invoke("run", rejected, 8, False, keep=True)
    stage = rejected.with_name("." + rejected.name + ".partial")
    results = stage / "gpu-fit-results.json"
    before = results.read_bytes()
    measured = json.loads(before)
    if not (measured["selectedRecipe"] is None and len(measured["trials"]) == 5 and not rejected.exists()):
        raise AssertionError
    weights = stage / "int8-tuned" / "model.safetensors"
    committed = weights.stat().st_mtime_ns
    invoke("resume", rejected, 8, False, keep=True)
    if not (weights.stat().st_mtime_ns == committed and results.read_bytes() == before and not rejected.exists()):
        raise AssertionError
    print("PASS no-fit job publishes nothing and resumes from the same verified candidate weights")

    compact = root / "compact-rejected"
    invoke("run", compact, 8, False)
    stage = compact.with_name("." + compact.name + ".partial")
    results = stage / "gpu-fit-results.json"
    before = results.read_bytes()
    if list(stage.glob("*/model.safetensors")):
        raise AssertionError
    invoke("resume", compact, 8, False)
    trace = (root / ".compact-rejected.partial-trace.tsv").read_text(encoding="utf-8").splitlines()
    if not (len(trace) == 5 and results.read_bytes() == before and not compact.exists()):
        raise AssertionError
    print("PASS low-disk no-fit retains measurements and does not repeat work on resume")

    settings = ["--steps", "50", "--cfg", "4", "--negative-prompt", "fixed negative",
                "--fit-recipe", "int8-tuned", "--fit-recipe", "fp8-tuned"]
    workload = root / "configured-workload"
    result = study_process.run(command("run", workload, 12) + settings,
                            env=env, capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
    if not (result.returncode == 0):
        raise AssertionError(result.stderr)
    configured = json.loads(result.stdout)
    if not (configured["runtimeEvidence"]["steps"] == 50 and len(configured["gpuFit"]["trials"]) == 2):
        raise AssertionError
    bad_workload = root / "wrong-workload"
    result = study_process.run(command("run", bad_workload, 12) + settings,
                            env=env | {"MFC_REPLAY_WRONG_SAMPLING": "1"}, capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
    if not (result.returncode != 0 and "No measured recipe fit" in result.stderr and not bad_workload.exists()):
        raise AssertionError
    mismatch = json.loads((root / ".wrong-workload.partial/gpu-fit-results.json").read_text(encoding="utf-8"))
    if not (all("sampling profile" in row["detail"] for row in mismatch["trials"])):
        raise AssertionError
    print("PASS configured workload, full holdouts, selected recipes, and rejection of mismatched sampling evidence")

    bad_budget = root / "wrong-budget"
    result = study_process.run(command("run", bad_budget, 12), env=env | {"MFC_REPLAY_WRONG_BUDGET": "1"},
                            capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
    if not (result.returncode != 0 and "No measured recipe fit" in result.stderr and not bad_budget.exists()):
        raise AssertionError
    mismatch = json.loads((root / ".wrong-budget.partial/gpu-fit-results.json").read_text(encoding="utf-8"))
    if not (all("requested memory budget" in row["detail"] for row in mismatch["trials"])):
        raise AssertionError
    print("PASS default workloads apply their VRAM limit and reject measurements made with a different limit")

    exact_source = root / "exact.safetensors"
    write_weights(exact_source, exact=True)
    exact = root / "equivalent-runs"
    equivalent_settings = ["--fit-recipe", "int8-tuned", "--fit-recipe", "int8-quick"]
    result = study_process.run(command("run", exact, 12, source_path=exact_source) + equivalent_settings,
                            env=env, capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
    if not (result.returncode == 0):
        raise AssertionError(result.stderr)
    evidence = json.loads(result.stdout)["gpuFit"]
    measured, equivalent = evidence["trials"]
    if not (evidence["selectedRecipe"] == equivalent["equivalentMeasuredRecipe"] == measured["recipe"] == "int8-tuned"):
        raise AssertionError
    if not (equivalent["artifactSha256"] == measured["artifactSha256"]):
        raise AssertionError
    if not (equivalent["warmImageSeconds"] is None and equivalent["peakDeviceBytes"] is None):
        raise AssertionError
    trace = (root / ".equivalent-runs.partial-trace.tsv").read_text(encoding="utf-8").splitlines()
    if not (len(trace) == 1 and not (root / ".equivalent-runs.partial").exists()):
        raise AssertionError

    exact_rejected = root / "equivalent-no-fit"
    stage = root / ".equivalent-no-fit.partial"
    for action in ("run", "resume"):
        result = study_process.run(command(action, exact_rejected, 8, source_path=exact_source) + equivalent_settings,
                                env=env, capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
        if not (result.returncode != 0 and "No measured recipe fit" in result.stderr):
            raise AssertionError
        evidence = json.loads((stage / "gpu-fit-results.json").read_text(encoding="utf-8"))
        if not (evidence["selectedRecipe"] is None and evidence["trials"][1]["equivalentMeasuredRecipe"] == "int8-tuned"):
            raise AssertionError
        if list(stage.glob("*/model.safetensors")):
            raise AssertionError
    trace = (root / ".equivalent-no-fit.partial-trace.tsv").read_text(encoding="utf-8").splitlines()
    if not (len(trace) == 1 and not exact_rejected.exists()):
        raise AssertionError
    progress = stage / "gpu-fit-progress.json"
    original = progress.read_bytes()
    changed = json.loads(original)
    changed["trials"][1]["equivalentMeasuredRecipe"] = "bf16"
    progress.write_text(json.dumps(changed), encoding="utf-8")
    result = study_process.run(command("resume", exact_rejected, 8, source_path=exact_source) + equivalent_settings,
                            env=env, capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
    if not (result.returncode != 0 and "saved GPU measurements do not match" in result.stderr):
        raise AssertionError
    if not (not exact_rejected.exists() and len((root / ".equivalent-no-fit.partial-trace.tsv").read_text(
        encoding="utf-8").splitlines()) == 1):
        raise AssertionError
    progress.write_bytes(original)
    print("PASS exact same-format candidates share one measured runtime and survive low-disk resume")

    if args.previous_cli is not None:
        legacy = root / "previous-version"
        stage = legacy.with_name("." + legacy.name + ".partial")
        previous = str(args.previous_cli.resolve(strict=True))
        run = command("run", legacy, 8, keep=True)
        result = study_process.run([previous, *run[1:]], env=env, capture_output=True, text=True, timeout=90, check=False)
        if not (result.returncode != 0 and "No measured recipe fit" in result.stderr):
            raise AssertionError(result.stderr)

        def stage_contents():
            return {path.relative_to(stage): hashlib.sha256(path.read_bytes()).digest()
                    for path in stage.rglob("*") if path.is_file()}

        before = stage_contents()
        resume = command("resume", legacy, 8, keep=True)
        result = study_process.run(resume, env=env, capture_output=True, text=True, timeout=90, check=False)
        if not (result.returncode != 0 and "Resume with the original build" in result.stderr):
            raise AssertionError(result.stderr)
        if not (before == stage_contents() and not legacy.exists()):
            raise AssertionError
        result = study_process.run([previous, *resume[1:]], env=env, capture_output=True, text=True, timeout=90, check=False)
        if not (result.returncode != 0 and "No measured recipe fit" in result.stderr):
            raise AssertionError(result.stderr)
        if not (before == stage_contents() and not legacy.exists()):
            raise AssertionError
        print("PASS the new CLI leaves previous-version staged artifacts intact and the original build resumes them")

    canceled = root / "interrupted"
    stage = canceled.with_name("." + canceled.name + ".partial")
    env["MFC_REPLAY_CONDITIONING"] = "1"
    with study_process.start(command("run", canceled, 12), env=env | {"MFC_REPLAY_PAUSE_RECIPE": "fp8-tuned"},
                          stdout=study_process.DEVNULL, stderr=study_process.DEVNULL) as process:
        started = time.monotonic()
        try:
            while not (stage / "paused").exists():
                if not (time.monotonic() - started < 20 and process.poll() is None):
                    raise AssertionError
                time.sleep(.05)
            (stage / "paused").unlink()
            if not ((stage / "int8-tuned" / "model.safetensors").is_file()):
                raise AssertionError
            if (stage / "int8-quick").exists():
                raise AssertionError
        finally:
            process.kill()
            process.wait(timeout=10)
    conditioning = stage / "gpu-fit-conditioning.safetensors"
    original = conditioning.read_bytes()
    conditioning.write_bytes(original + b" changed")
    damaged = study_process.run(command("resume", canceled, 12), env=env, capture_output=True, text=True, timeout=90, check=False)
    if not (damaged.returncode != 0 and "conditioning differs from the measured trials" in damaged.stderr):
        raise AssertionError(damaged.stderr)
    if canceled.exists():
        raise AssertionError
    conditioning.write_bytes(original)
    result = invoke("resume", canceled, 12)
    trace = (root / ".interrupted.partial-trace.tsv").read_text(encoding="utf-8").splitlines()
    if not ([row.split("\t")[0] for row in trace] == ["int8-quick", "int8-tuned", "fp8-tuned",
                                                      "fp8-tuned", "fp16", "bf16"]):
        raise AssertionError
    if not (result["gpuFit"]["selectedRecipe"] == "int8-tuned" and not stage.exists()):
        raise AssertionError
    if not ([trial["reusedConditioning"] for trial in result["gpuFit"]["trials"]] == [False, True, True, True, True]):
        raise AssertionError
    print("PASS process interruption resumes the in-flight candidate and preserves completed measurements")
    print("PASS damaged Qwen conditioning blocks publication and restoring it resumes the same comparison")


if __name__ == "__main__":
    main()
