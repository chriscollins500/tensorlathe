"""Check evaluator sampling dispatch against the installed ComfyUI node classes."""

import argparse
import importlib.util
import json
import sys
from copy import copy
from pathlib import Path
from types import SimpleNamespace


class ModelFixture:
    def __init__(self):
        self.model = SimpleNamespace(model_config=SimpleNamespace(sampling_settings={}))
        self.sampling = None

    def clone(self):
        return copy(self)

    def get_model_object(self, name):
        if not (name == "model_sampling"):
            raise AssertionError
        return self.sampling

    def add_object_patch(self, name, sampling):
        if not (name == "model_sampling"):
            raise AssertionError
        self.sampling = sampling


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    workers = Path(__file__).resolve().parents[1] / "workers"
    sys.path.insert(0, str(workers))
    from paired_native import comfy_runtime

    profile = json.loads(args.profile.read_text(encoding="utf-8-sig"))
    runtime = SimpleNamespace(comfy=Path(profile["comfyRoot"]), site_packages=Path(profile["comfySitePackages"]),
                              dependency_overlay=None, device="cpu")
    _, _, _, torch, _ = comfy_runtime(runtime)
    location = args.worker or workers / "paired_extended.py"
    spec = importlib.util.spec_from_file_location("sampler_under_test", location)
    worker = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = worker
    spec.loader.exec_module(worker)

    for family, multiplier in (("z_image", 1.0), ("wan22_5b", 1000.0), ("hunyuan_video15", 1000.0)):
        base = ModelFixture()
        workload = worker.WORKLOADS[family]
        result = worker.configure_sampling(base, workload).sampling
        observed = float(result.timestep(torch.tensor(0.5)))
        if observed != multiplier * 0.5 or base.sampling is not None or result.shift != workload.shift:
            raise AssertionError(f"{family} expected timestep {multiplier * 0.5:g}; got {observed:g}.")
    print("PASS stock AuraFlow timestep for Z-Image and stock SD3 timesteps for Wan and HunyuanVideo")


if __name__ == "__main__":
    main()
