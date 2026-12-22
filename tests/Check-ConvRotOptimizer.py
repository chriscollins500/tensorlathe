"""Compare the real code sweep with an independently enumerated reference."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import torch

root = Path(__file__).resolve().parents[1]
optimizer = runpy.run_path(str(root / "eng/Refine-ConvRot.py"))
fit_codes, ridge_factor = optimizer["fit_codes"], optimizer["RIDGE"]
g = torch.Generator().manual_seed(86210)
for _ in range(24):
    design = torch.randn((6, 7), generator=g)
    ridge = ridge_factor * design.square().sum(0).mean().item()
    q = torch.tensor([126, -127, 64, 1, -3, 8, 127], dtype=torch.int8)
    desired = q.float() + torch.randn((7,), generator=g)
    response = q.float() @ design.T + torch.randn((6,), generator=g)

    def loss(codes, *, response=response, design=design, ridge=ridge, desired=desired):
        values = codes.float()
        return (response - values @ design.T).square().sum().item() + ridge * (values - desired).square().sum().item()

    best = q
    for col, value in enumerate(q.tolist()):
        for delta in (-1, 1):
            if -127 <= value + delta <= 127:
                candidate = q.clone()
                candidate[col] += delta
                if loss(candidate) < loss(best):
                    best = candidate

    residual = (response - q.float() @ design.T)[None, :]
    one, = fit_codes(torch, q[None, :], desired[None, :], residual.clone(), design, moves=1)
    if not torch.equal(one, best):
        raise AssertionError("The native code optimizer did not choose the best adjacent update.")
    many, = fit_codes(torch, q[None, :], desired[None, :], residual.clone(), design)
    if loss(many) > loss(q) + 1e-5 or (many.int() - q.int()).abs().max().item() > 1:
        raise AssertionError("The sweep increased its objective or revisited a code.")

print("PASS 24 seeded reference comparisons, signed boundaries, and bounded coordinate descent")
