"""Unit tests for the sampling-time guide in examples/fedpyhealth/guided_generate.py.

The guide's per-token bonus is computed by a closed form (a table lookup). These tests
check it against brute force: score the bag with the code added, minus without.
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sklearn = pytest.importorskip("sklearn")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "fedpyhealth"))
gg = pytest.importorskip("guided_generate")


def _random_guide(kind, pairs, K=12, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=K); w[:2] = 0
    W = None
    if pairs:
        W = rng.normal(size=(K, K)); W = (W + W.T) / 2; np.fill_diagonal(W, 0); W[:2] = 0; W[:, :2] = 0
    len_mask = np.ones(K); len_mask[:2] = 0      # length counts codes only
    return gg.Guide(w, W, rng.normal(), kind, "cpu", w_len=rng.normal(), len_mask=len_mask)


@pytest.mark.parametrize("kind", ["class", "ratio"])
@pytest.mark.parametrize("pairs", [False, True])
def test_bonus_matches_brute_force(kind, pairs):
    K = 12
    g = _random_guide(kind, pairs, K)
    rng = np.random.default_rng(1)
    present = torch.zeros(5, K, dtype=torch.float64)
    present[:, 2:] = torch.as_tensor(rng.random((5, K - 2)) < 0.3, dtype=torch.float64)
    bonus = g.bonus(present)
    s0 = g.score(present)
    for b in range(5):
        for v in range(2, K):
            if present[b, v]:
                assert bonus[b, v] == 0
                continue
            p1 = present[b:b + 1].clone(); p1[0, v] = 1
            s1 = g.score(p1)[0]
            if kind == "ratio":
                want = s1 - s0[b]
            else:
                want = torch.nn.functional.logsigmoid(s1) - torch.nn.functional.logsigmoid(s0[b])
            assert torch.isclose(bonus[b, v], want, atol=1e-10)


def test_fit_guide_recovers_signal():
    """A code that defines the label gets the largest weight; dropped codes get none."""
    K = 10
    rng = np.random.default_rng(0)
    rows, y = [], []
    for _ in range(400):
        lab = int(rng.random() < 0.5)
        ids = {int(c) for c in rng.choice(np.arange(2, K), size=2, replace=False)}
        if lab:
            ids.add(5)
        ids.add(7)          # always present, and dropped from the features below
        rows.append(sorted(ids)); y.append(lab)
    mask = np.zeros(K, bool); mask[2:] = True
    g, st = gg.fit_guide(rows, y, K, mask, "class", "cpu", drop={7})
    w = g.w.numpy()
    assert int(np.argmax(w)) == 5
    assert w[7] == 0 and w[0] == 0 and w[1] == 0
    assert st["train_auc"] > 0.9
