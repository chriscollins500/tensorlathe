"""Exercise the extracted release with local, revision-pinned model fixtures."""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eng"))
import study_process

sys.path.pop(0)

SMOL_SHA = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
QWEN_SHA = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
TINY_SHA = "49c20f32c6c597480fcaec5df2f86c645eabea765cbea1e67886dbae45e5c992"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_weights(source, destination):
    destination.mkdir()
    for path in source.iterdir():
        if path.name not in {"model.safetensors", "download.json"}:
            shutil.copyfile(path, destination / path.name)
    weights = source / "model.safetensors"
    with weights.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(length))
        tensor_names = sorted(name for name in header if name != "__metadata__")
        mapping = {}
        for part in range(2):
            name = f"model-{part + 1:05d}-of-00002.safetensors"
            tensors = {}
            offset = 0
            for key in tensor_names[part::2]:
                start, end = header[key]["data_offsets"]
                tensors[key] = header[key] | {"data_offsets": [offset, offset + end - start]}
                offset += end - start
                mapping[key] = name
            data = json.dumps(tensors | {"__metadata__": header.get("__metadata__", {})}).encode()
            data += b" " * (-len(data) % 8)
            with (destination / name).open("xb") as output:
                output.write(struct.pack("<Q", len(data)) + data)
                for key in tensors:
                    start, end = header[key]["data_offsets"]
                    stream.seek(8 + length + start)
                    output.write(stream.read(end - start))
    (destination / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")


def run(args):
    env = os.environ.copy()
    for key in ("MFC_LANGUAGE_DIRECTORY", "MFC_LANGUAGE_PYTHON", "MFC_WORKER_DIRECTORY", "MFC_PYTHON"):
        env.pop(key, None)
    cli = args.release / "cli" / "ModelFormatConverter.Cli.exe"
    check(cli.is_file(), "Supply the extracted Windows ZIP.")
    for folder, sha in ((args.smol, SMOL_SHA), (args.qwen, QWEN_SHA), (args.tiny, TINY_SHA)):
        check(digest(folder / "model.safetensors") == sha, f"Unexpected model fixture at {folder}.")
    args.output.mkdir()
    evidence = {"release": str(args.release), "cases": {}}

    def invoke(*command, error=None):
        completed = study_process.run([str(cli), *map(str, command)], env=env, capture_output=True,
                                   encoding="utf-8", errors="replace", timeout=600, check=False)
        if error:
            check(completed.returncode == 2 and error.lower() in completed.stderr.lower(),
                  f"Expected refusal {error!r}. Observed {completed.returncode}: {completed.stderr[-3000:]}")
            return completed.stderr
        check(completed.returncode == 0, f"{command}: {completed.stderr[-3000:]}")
        return json.loads(completed.stdout)

    def convert(source, name, target, *options):
        destination = args.output / name
        receipt = invoke("run", source, destination, "--to", target, "--device", "cpu",
                         "--cpu-threads", 4, *options)
        loaded = invoke("verify", destination)
        check(loaded["artifactSha256"] == receipt["artifactSha256"] and loaded["kind"] == "LanguageModel",
              f"{name}: the verified artifact or its role changed.")
        return receipt

    def resume_with_damaged_reference():
        name = "recovered-q8"
        destination = args.output / name
        staging = args.output / f".{name}.partial"
        journal = staging / "language-job.json"
        reference = staging / "reference.gguf"
        options = [str(args.smol), str(destination), "--to", "q8_0", "--device", "cpu", "--cpu-threads", "4"]
        interrupted = False
        with study_process.start([str(cli), "run", *options], env=env,
                              stdout=study_process.DEVNULL, stderr=study_process.DEVNULL) as worker:
            expires = time.monotonic() + 120
            while worker.poll() is None and time.monotonic() < expires:
                try:
                    saved = json.loads(journal.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    saved = {}
                if saved.get("baselineSha256") and reference.is_file():
                    worker.kill()
                    interrupted = True
                    break
                time.sleep(0.05)
            if worker.poll() is None:
                worker.kill()
            worker.wait(timeout=10)
        check(interrupted and not destination.exists(), "The controlled interruption missed the retained reference.")
        previously_verified = saved["baselineSha256"]
        with reference.open("r+b") as payload:
            payload.seek(-1, 2)
            value = payload.read(1)
            payload.seek(-1, 2)
            payload.write(bytes([value[0] ^ 1]))
        check(digest(reference) != previously_verified, "The failure injection did not alter the reference.")
        receipt = invoke("resume", *options)
        check(receipt["runtimeVerified"] and not staging.exists() and digest(args.smol / "model.safetensors") == SMOL_SHA,
              "Resume failed to rebuild the damaged reference and protect the original.")
        invoke("verify", destination)
        return receipt

    check(invoke("inspect", args.smol)["kind"] == "LanguageModel", "The desktop picker must receive a language role.")
    split = args.output / "smol-shards"
    split_weights(args.smol, split)
    check(invoke("inspect", split)["shards"] == 2, "The safetensors index must identify both shards.")
    split_report = convert(split, "sharded-q4", "q4_k_m", "--depth", "fidelity")
    comparison = split_report["runtimeEvidence"]
    trials = comparison["trials"]
    check({trial["recipe"] for trial in trials} == {"standard", "calibrated"}, "Both recipes must be measured.")
    source = comparison["sourcePerplexity"]
    eligible = [trial for trial in trials if trial["tensorBytes"] <= trials[0]["tensorBytes"]]
    best = min(eligible, key=lambda trial: abs(math.log(trial["perplexity"] / source)))
    check(best["recipe"] == comparison["selected"], "The selected recipe is not the closest at equal or lower tensor size.")
    evidence["cases"]["sharded-q4"] = split_report

    tasks = [
        (args.smol, "smol-reference", "gguf-bf16"),
        (args.smol, "smol-int8", "int8"),
        (args.smol, "smol-nf4", "nf4"),
        (args.smol, "smol-fp4", "bnb-fp4"),
        (args.smol, "smol-gptq", "gptq-int4"),
        (args.smol, "smol-awq", "awq-int4"),
        (args.smol, "smol-autoround", "autoround-int4"),
        (args.smol, "smol-budget", "auto", "--max-bytes", 110_000_000),
        (args.qwen, "qwen-fp8", "fp8"),
        (args.tiny, "llama-fp16", "fp16"),
        (args.tiny, "llama-bf16", "bf16"),
        (args.tiny, "llama-gguf-fp16", "gguf-fp16"),
    ]
    with ThreadPoolExecutor(3) as pool:
        pending = [(task[1], pool.submit(convert, *task)) for task in tasks]
        for name, result in pending:
            try:
                evidence["cases"][name] = result.result()
            except (AssertionError, study_process.TimeoutExpired) as error:
                evidence["cases"][name] = {"failure": str(error)}
            print(name, "FAIL" if "failure" in evidence["cases"][name] else "PASS", flush=True)
            args.evidence.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    if all("failure" not in value for value in evidence["cases"].values()):
        smaller = args.output / "qwen-fp8"
        evidence["cases"]["qwen-fp8-no-authorization"] = invoke(
            "run", smaller, args.output / "unauthorized-qwen", "--to", "q4_k_m", error="authorize downward")
        evidence["cases"]["qwen-fp8-to-q4"] = convert(smaller, "qwen-fp8-to-q4", "q4_k_m", "--requantize")
        tiny_export = args.output / "llama-fp16"
        for name, dtype in (("llama-fp16", "torch.float16"), ("llama-bf16", "torch.bfloat16")):
            runtime = invoke("verify-runtime", args.output / name, "--device", "cpu")
            check(runtime["runtimeEvidence"]["smoke"]["compute_dtype"] == dtype, f"{name} reloaded at a different dtype.")
            evidence["cases"][name] = runtime
        tokenizer = tiny_export / "tokenizer.json"
        original = tokenizer.read_bytes()
        try:
            tokenizer.write_bytes(original + b" ")
            evidence["cases"]["damaged-sidecar"] = invoke("verify", tiny_export, error="tokenizer.json differs")
        finally:
            tokenizer.write_bytes(original)
        invoke("verify", tiny_export)
        check("AWQ GEMM" in evidence["cases"]["smol-awq"]["runtimeEvidence"]["smoke"]["decoder"],
              "The AWQ artifact did not run through the reference decoder.")
        for name in ("smol-gptq", "smol-autoround"):
            check("AutoRound Torch" in evidence["cases"][name]["runtimeEvidence"]["smoke"]["decoder"],
                  f"{name} did not run through the packed CPU loader.")
        for name in ("smol-gptq", "smol-awq", "smol-autoround"):
            report = evidence["cases"][name]
            check(report["runtimeEvidence"]["packing"]["precision_bytes_saved"] > 0 and
                  report["outputBytes"] < evidence["cases"]["smol-int8"]["outputBytes"],
                  f"{name} retained avoidable floating-point bytes on the trained test model.")
        check(evidence["cases"]["smol-budget"]["outputBytes"] <= 110_000_000, "The automatic export exceeded the byte budget.")
        check(not (args.output / "unauthorized-qwen").exists(), "A denied job published output.")
        evidence["cases"]["recovered-q8"] = resume_with_damaged_reference()
    if args.matrix and "artifactSha256" in evidence["cases"]["smol-reference"]:
        gguf = args.output / "smol-reference" / "model.gguf"
        targets = (
            "q8_0", "q6_k", "q5_0", "q5_1", "q5_k", "q5_k_s", "q5_k_m", "q4_0", "q4_1", "q4_k", "q4_k_s", "q4_k_m",
            "q3_k", "q3_k_s", "q3_k_m", "q3_k_l", "q2_k", "q2_k_s", "q2_0", "q1_0", "tq1_0", "tq2_0",
            "iq4_nl", "iq4_xs", "iq3_xxs", "iq3_xs", "iq3_s", "iq3_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m", "iq1_s", "iq1_m",
        )
        with ThreadPoolExecutor(4) as pool:
            results = [(target, pool.submit(convert, gguf, f"gguf-{target}", target)) for target in targets]
            evidence["ggufPresets"] = {}
            for target, result in results:
                try:
                    entry = result.result()
                    check(entry["runtimeVerified"], "The runtime did not check the output.")
                    evidence["ggufPresets"][target] = {
                        key: entry[key] for key in ("artifactSha256", "outputBytes", "wallSeconds", "runtimeEvidence")
                    }
                except (AssertionError, study_process.TimeoutExpired) as error:
                    evidence["ggufPresets"][target] = {"failure": str(error)}
                print(target, "FAIL" if "failure" in evidence["ggufPresets"][target] else "PASS", flush=True)
                args.evidence.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    args.evidence.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    check(all(not isinstance(value, dict) or "failure" not in value for value in evidence["cases"].values()),
          "One or more packed-release language checks failed. See the evidence JSON.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("release", "smol", "qwen", "tiny", "output", "evidence"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--matrix", action="store_true", help="Try the fixed GGUF presets on the same trained model.")
    run(parser.parse_args())
