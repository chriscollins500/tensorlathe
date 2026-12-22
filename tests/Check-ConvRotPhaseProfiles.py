"""Check captured phase and branch identity and the phase-aware fitting objective."""

import argparse
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site-packages", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "workers"), str(args.site_packages)]
    import torch
    from convrot_activations import ActivationCapture
    from safetensors import safe_open
    from safetensors.torch import save_file

    class Layer(torch.nn.Linear):
        quant_format = "int8_tensorwise"

    class Denoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = Layer(32, 32, bias=False)
            self.layer.weight._params = SimpleNamespace(convrot=True)

        def forward(self, x, transformer_options=None):
            return self.layer(x)

    model = Denoiser()
    recorder = ActivationCapture(torch, model, 8, 1, {"layer.weight": "test.weight"}, guidance=True)
    recorder.begin(0)
    for step in (1, 4, 6):
        recorder.advance(step - 1)
        batches = torch.stack([torch.full((12, 32), 11.), torch.full((12, 32), 22.)])
        model(batches, transformer_options={"cond_or_uncond": [1, 0]})
    recorder.close()
    rows = recorder.result()["test.weight"][0]
    labels = recorder.phase_rows()["test.weight"][0]
    if not (set(labels[:, 0].tolist()) == {1, 4, 6} and set(labels[:, 1].tolist()) == {0, 1}):
        raise AssertionError
    if not (torch.all(rows[labels[:, 1] == 1] == 11.) and torch.all(rows[labels[:, 1] == 0] == 22.)):
        raise AssertionError

    phase = runpy.run_path(str(root / "eng/Refine-ConvRot.py"))["timed_importance"]
    sample = torch.ones((6, 32))
    desired = torch.ones((16, 32)) / 32
    codes = torch.zeros_like(desired, dtype=torch.int8)
    scales = torch.ones((16, 1))
    labels = torch.tensor([[1, 0], [1, 1], [4, 0], [4, 1], [6, 0], [6, 1]])
    phase_errors = torch.tensor([[0.04], [0.04], [0.12], [0.12], [0.36], [0.36]])
    kernel = SimpleNamespace(int8_linear=lambda x, *_a, **_k: x @ desired.T + phase_errors)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "phase-fit.safetensors"
        save_file({"dense": desired, "codes": codes}, str(path))
        with safe_open(path, framework="pt", device="cpu") as fixture:
            weights, profile = phase(torch, kernel, sample, fixture.get_slice("dense"), fixture.get_slice("codes"),
                                     scales, 16, labels, [1, 4, 6], torch.ones((6, 1)))
    if not (abs(sum(row["relative_weight"] for row in profile) / 3 - 1) < 1e-6):
        raise AssertionError
    if not (weights[0].item() < weights[2].item() < weights[4].item()):
        raise AssertionError
    try:
        phase(torch, kernel, sample, desired, codes, scales, 16, labels[:5], [1, 4, 6], torch.ones((6, 1)))
    except ValueError as error:
        if not ("phase labels" in str(error)):
            raise AssertionError from None
    else:
        raise AssertionError("A mismatched activation phase profile was accepted.")

    rank = runpy.run_path(str(root / "eng/Rank-ConvRotActivations.py"))["score_layer"]
    full = torch.ones((6, 3))
    observed = full + torch.tensor([[1.], [-1.]] * 3)
    matched = rank(torch, observed, full, labels, [1, 4, 6], 4.0)
    labels[:, 1] = -1
    unknown = rank(torch, observed, full, labels, [1, 4, 6], 4.0)
    if not (matched["guidance_residual_rmse"] == 7 and matched["matched_phases"] == 3):
        raise AssertionError
    if not (unknown["guidance_residual_rmse"] is None and unknown["score"] == 1):
        raise AssertionError
    print("PASS phase-tagged CFG captures, risk-weighted fitting, and independent branch-score check")


if __name__ == "__main__":
    main()
