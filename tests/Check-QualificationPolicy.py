"""Exercise the added image fidelity gate and frozen-suite validation."""

import argparse
import gc
import json
import runpy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from weakref import WeakSet


def check_qwen_lifetimes(worker, torch):
    active = WeakSet()
    order = []
    encoded_prompts = []

    class Asset:
        def __init__(self, name):
            if active:
                raise AssertionError(f"Qwen tried to load {name} while another component was resident.")
            active.add(self)
            order.append(name)

        def tokenize(self, prompt):
            return prompt

        def encode_from_tokens_scheduled(self, tokens):
            encoded_prompts.append(tokens)
            return [[torch.full((1, 2, 3), float(len(tokens))), {"pooled_output": None,
                     "attention_mask": torch.ones((1, 2), dtype=torch.bool)}]]

        def model_size(self):
            return 100

        def loaded_size(self):
            return 80

        def is_dynamic(self):
            return False

        def throw_exception_if_invalid(self):
            return None

        def decode(self, latent):
            return latent

    def sampler(_args, preset, _sample, model, _torch, _width, _height):
        def generate(seed, _positive, _negative, callback):
            value = torch.ones((1, 2, 2)) * (seed + model.loaded_size())
            for step in range(preset.steps):
                callback(step, value, value, preset.steps)
            return value

        return generate

    def release(_):
        gc.collect()

    args = SimpleNamespace(family="qwen_image", width=768, height=768, device="fixture", text="text", vae="vae",
                           sampling=None, cohort=worker.CASES, negative="")
    api = SimpleNamespace(synchronize=lambda _: None, reset_peak_memory_stats=lambda _: None,
                          mem_get_info=lambda _: (70, 100), max_memory_reserved=lambda _: 25,
                          max_memory_allocated=lambda _: 20)
    sd = SimpleNamespace(load_clip=lambda *args, **kwargs: Asset("text"), CLIPType=SimpleNamespace(QWEN_IMAGE=1),
                         VAE=lambda **kwargs: Asset("vae"))
    with patch.multiple(worker, release=release, load_model=lambda *args: (Asset("denoiser"), None, None),
                        mapped_weights=lambda *_: ({}, {}), prepare_sampler=sampler):
        result = worker.run_arm(args, worker.PRESETS[args.family], Path("weights"), None, None, sd, torch, api, 100)
    if order != ["text", "denoiser", "vae"] or active or len(result["rows"]) != 2:
        raise AssertionError("The staged Qwen worker retained a component or returned the wrong request count.")
    if len(encoded_prompts) != 3 or set(encoded_prompts) != set(worker.qwen_prompts(args)):
        raise AssertionError("The staged Qwen worker encoded a duplicate prompt.")
    for request in result["timings"]["warm"]:
        if (set(request["stages"]) != {"text", "denoise", "decode"}
                or request["seconds"] != sum(value["seconds"] for value in request["stages"].values())
                or request["device_peak_bytes"] != 30 or request["denoiser_offloaded_bytes"] != 20):
            raise AssertionError("The staged Qwen timing or peak accounting differs from its components.")
    args.sampling, args.cohort, args.negative = Path("fixture.json"), worker.WORKFLOW_CASES, "fixed negative"
    order.clear()
    encoded_prompts.clear()
    with patch.multiple(worker, release=release, load_model=lambda *args: (Asset("denoiser"), None, None),
                        mapped_weights=lambda *_: ({}, {}), prepare_sampler=sampler):
        result = worker.run_arm(args, worker.PRESETS[args.family], Path("weights"), None, None, sd, torch, api, 100)
    if not (order == ["text", "denoiser", "vae"] and len(encoded_prompts) == 5 and "fixed negative" in encoded_prompts):
        raise AssertionError
    if not (len(result["rows"]) == 4 and len(result["timings"]["warm"]) == 3):
        raise AssertionError
    report = worker.evidence([result, result], worker.qualification_gates(args.family), args.cohort)
    if not (report["qualified"] and [row["split"] for row in report["cases"]].count("holdout") == 3):
        raise AssertionError


def check_qwen_resume_cache(torch):
    from qwen_conditioning import CACHE_NAME, COUNTERS, load_or_prepare

    timers = {key: 8 for key in COUNTERS} | {"seconds": 0.125}
    prompts = ("a carved wooden chair", "")
    embedding = torch.arange(12, dtype=torch.bfloat16).reshape(1, 4, 3)
    mask = torch.tensor([[True, True, True, False]])
    loads = []

    def prepare():
        loads.append(True)
        return {"encoded": {prompt: [[embedding, {"attention_mask": mask, "pooled_output": None}]]
                            for prompt in prompts},
                "load": timers, "prompts": dict.fromkeys(prompts, timers)}

    with tempfile.TemporaryDirectory(prefix="mfc-qwen-cache-") as folder:
        path = Path(folder) / CACHE_NAME
        baseline = path.with_name("gpu-fit-baseline.safetensors")
        temporary = path.with_name(path.name + ".new")
        temporary.write_bytes(b"interrupted write")
        created = load_or_prepare(path, baseline, "fixed inputs", prompts, prepare, torch, 100)
        resumed = load_or_prepare(path, baseline, "fixed inputs", prompts, prepare, torch, 100)
        if not (len(loads) == 1 and not temporary.exists() and not created["reused"] and resumed["reused"]):
            raise AssertionError
        if not (resumed["sha256"] == created["sha256"] and resumed["prompts"] == created["prompts"]):
            raise AssertionError
        restored, fields = resumed["encoded"][prompts[0]][0]
        if not (torch.equal(embedding, restored) and torch.equal(mask, fields["attention_mask"])):
            raise AssertionError
        if not (fields["pooled_output"] is None):
            raise AssertionError
        try:
            load_or_prepare(path, baseline, "different inputs", prompts, prepare, torch, 100)
        except ValueError as error:
            if not ("different inputs" in str(error)):
                raise AssertionError from None
        else:
            raise AssertionError("The Qwen worker accepted conditioning from a different job.")
        baseline.touch()
        path.unlink()
        try:
            load_or_prepare(path, baseline, "fixed inputs", prompts, prepare, torch, 100)
        except ValueError as error:
            if not ("missing its Qwen conditioning" in str(error) and len(loads) == 1):
                raise AssertionError from None
        else:
            raise AssertionError("The Qwen worker replaced conditioning for an existing paired baseline.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site-packages", required=True, type=Path)
    parser.add_argument("--worker-directory", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(args.worker_directory or root / "workers"), str(args.site_packages)]
    import gpu_fit
    import torch
    from gpu_fit import qualification_gates
    from paired_native import CASES, GATES, evidence

    values = {key: torch.ones((1, 2, 2)) for key in qualification_gates("z_image")}
    zeros = {"seconds": 1.0}
    reference = {"load": zeros, "rows": [values | {"denoise": zeros, "decode": zeros} for _ in CASES]}
    failed = {"load": zeros, "rows": [row | {"middle_denoised": row["middle_denoised"] * 1.25} for row in reference["rows"]]}
    for family in ("z_image", "qwen_image"):
        gates = qualification_gates(family)
        if gates["middle_denoised"] != 0.20 or evidence([reference, failed], gates)["qualified"]:
            raise AssertionError(f"The {family} GPU comparison accepted excessive midpoint error.")
        if not evidence([reference, reference], gates)["qualified"]:
            raise AssertionError(f"The {family} GPU comparison rejected an exact match.")
    if qualification_gates("krea2") != GATES or not evidence([reference, failed], GATES)["qualified"]:
        raise AssertionError("The established Krea threshold set changed.")

    trajectory = runpy.run_path(str(root / "eng/Measure-Trajectory.py"))
    workload, cases, digest = trajectory["read_suite"](
        root / "artifacts/verification/v0.11/workloads/z-image-1024.json", "z_image", trajectory["WORKLOADS"]["z_image"])
    if workload.width != 1024 or len(cases) != 13 or len(digest) != 64:
        raise AssertionError("The frozen image suite did not load as declared.")
    with tempfile.TemporaryDirectory(prefix="mfc-suite-") as temp:
        path = Path(temp) / "bad-suite.json"
        duplicate = {"schema": "mfc-trajectory-suite/v1", "family": "z_image",
                     "cases": [{"split": label, "seed": 42, "prompt": "A valid prompt."}
                               for label in ("calibration", "holdout")]}
        path.write_text(json.dumps(duplicate), encoding="utf-8")
        try:
            trajectory["read_suite"](path, "z_image", workload)
        except ValueError as error:
            if "seeds must be distinct" not in str(error):
                raise
        else:
            raise AssertionError("The benchmark suite accepted a duplicate seed.")
    print("PASS Z-Image and Qwen midpoint rejection, existing Krea gates, and matched suite validation")
    check_qwen_lifetimes(gpu_fit, torch)
    print("PASS Qwen releases each component before loading the next and retains per-stage metrics")
    check_qwen_resume_cache(torch)
    print("PASS Qwen resumes exact cached conditioning, recovers an incomplete write, and rejects different inputs")


if __name__ == "__main__":
    main()
