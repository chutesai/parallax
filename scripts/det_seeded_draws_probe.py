#!/usr/bin/env python3
"""Which seeded draws of the tensor library and of NumPy are the same bytes on every host.

usage: det_seeded_draws_probe.py <out.json>

Two parties that each draw "agreed" values from a seed only agree where these are equal across processor
types and library versions. The result is compared across hosts by hand (results/determinism/seeded_draws).
"""
import hashlib
import json
import platform
import random
import sys

import numpy as np
import torch


def h(t) -> str:
    a = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def g(seed=1234):
    return torch.Generator().manual_seed(seed)


doc = {"machine": platform.machine(), "torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0], "draws": {}}
d = doc["draws"]
for n in (15, 16, 17, 1024, 100_000):
    d[f"torch.randn({n})"] = h(torch.randn(n, generator=g()))
    d[f"torch.empty({n}).normal_()"] = h(torch.empty(n).normal_(generator=g()))
    d[f"torch.rand({n})"] = h(torch.rand(n, generator=g()))
    d[f"torch.empty({n}).uniform_(-1, 1)"] = h(torch.empty(n).uniform_(-1.0, 1.0, generator=g()))
    d[f"torch.randint(0, 2, ({n},))"] = h(torch.randint(0, 2, (n,), generator=g()))
    d[f"torch.randint(0, 1000003, ({n},))"] = h(torch.randint(0, 1000003, (n,), generator=g()))
    d[f"torch.randperm({n})"] = h(torch.randperm(n, generator=g()))
    d[f"torch.empty({n}).bernoulli_(0.3)"] = h(torch.empty(n).bernoulli_(0.3, generator=g()))
    d[f"torch.randn({n}, dtype=float64)"] = h(torch.randn(n, generator=g(), dtype=torch.float64))
    rng = np.random.default_rng(1234)
    d[f"numpy default_rng.integers(0, 1000003, {n})"] = h(rng.integers(0, 1000003, n))
    d[f"numpy default_rng.normal({n})"] = h(np.random.default_rng(1234).normal(size=n))
    d[f"numpy default_rng.random({n})"] = h(np.random.default_rng(1234).random(n))
    d[f"numpy default_rng.permutation({n})"] = h(np.random.default_rng(1234).permutation(n))
    d[f"numpy RandomState.randn({n})"] = h(np.random.RandomState(1234).randn(n))
    r = random.Random(1234)
    d[f"python random.gauss x {n}"] = hashlib.sha256(repr([r.gauss(0.0, 1.0) for _ in range(min(n, 2000))]).encode()).hexdigest()[:16]
    r = random.Random(1234)
    d[f"python random.random x {n}"] = hashlib.sha256(repr([r.random() for _ in range(min(n, 2000))]).encode()).hexdigest()[:16]
torch.manual_seed(42)
lin = torch.nn.Linear(64, 64)
d["torch.manual_seed(42); nn.Linear(64, 64) (kaiming uniform)"] = h(lin.weight)
torch.manual_seed(42)
w = torch.empty(64, 64)
torch.nn.init.normal_(w, std=0.02)
d["torch.manual_seed(42); nn.init.normal_(64 x 64)"] = h(w)
torch.manual_seed(42)
torch.nn.init.trunc_normal_(w, std=0.02)
d["torch.manual_seed(42); nn.init.trunc_normal_(64 x 64)"] = h(w)
torch.manual_seed(42)
torch.nn.init.orthogonal_(w)
d["torch.manual_seed(42); nn.init.orthogonal_(64 x 64)"] = h(w)
q, _r = torch.linalg.qr(torch.rand(32, 32, generator=g()))
d["torch.linalg.qr of a seeded uniform 32 x 32"] = h(q)
json.dump(doc, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print("written", sys.argv[1])
