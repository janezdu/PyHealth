"""Fishr's per-sample head-gradient variance against brute force, plus V-REx.

The fast path factors each patient's output-layer gradient through autograd's
``d loss_i / d out``; these tests rebuild the same variance one patient at a
time with ordinary ``backward`` and require agreement, for MDLM's softmax head
and HALO's masked autoregressive head (the case with row slicing and a mask).
"""

import unittest

import torch
import torch.nn.functional as F

from pyhealth.models.generators import invariance as inv
from pyhealth.models.generators.halo import HALOConfig, HALOModel
from pyhealth.models.generators.mdlm import MDLMConfig, MDLMNet


def brute_variance(losses_fn, params, B):
    grads = []
    for i in range(B):
        g = torch.autograd.grad(losses_fn()[i], params)
        grads.append(torch.cat([x.flatten() for x in g]))
    G = torch.stack(grads)
    return G.var(0, unbiased=False)


class TestFishrVariance(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_mdlm_head(self):
        cfg = MDLMConfig(code_vocab_size=11, seq_len=6, n_embd=8, n_layer=1,
                         n_head=2)
        net = MDLMNet(cfg).double()
        B = 5
        x = torch.randint(2, cfg.code_vocab_size, (B, cfg.seq_len))
        y = torch.randint(2, cfg.pad_id + 1, (B, cfg.seq_len))

        def losses():
            logits = net(x)
            nll = -F.log_softmax(logits, -1).gather(-1, y[..., None])[..., 0]
            return nll.sum(1) * torch.linspace(1, 2, B, dtype=nll.dtype)

        with inv.capture_io(net.head) as calls:
            per = losses()
        v = inv.head_grad_variance(per, calls, chunk=2)
        ref = brute_variance(losses, [net.head.weight, net.head.bias], B)
        torch.testing.assert_close(v, ref, rtol=1e-6, atol=1e-10)
        # differentiable: a penalty on v reaches the trunk
        v.sum().backward()
        self.assertIsNotNone(net.h[0].attn.c_attn.weight.grad)

    def test_halo_masked_head(self):
        V = 7
        cfg = HALOConfig(total_vocab_size=V + 3, code_vocab_size=V,
                         n_positions=8, n_ctx=6, n_embd=8, n_layer=1, n_head=2)
        net = HALOModel(cfg).double()
        B = 4
        ehr = (torch.rand(B, cfg.n_ctx, cfg.total_vocab_size) < .3).double()
        mask = torch.ones(B, cfg.n_ctx - 1, 1, dtype=torch.double)
        mask[0, 3:] = 0

        def losses():
            return net(ehr, ehr_labels=ehr, ehr_masks=mask, reduce=False)[0]

        a2 = net.ehr_head.auto2
        rows = slice(cfg.n_embd - 1, cfg.n_embd - 1 + cfg.total_vocab_size)
        wm = a2.mask[rows, :].double()
        with inv.capture_io(a2) as calls:
            per = losses()
        v = inv.head_grad_variance(per, calls, rows=rows, weight_mask=wm,
                                   chunk=3)
        # brute force over the same parameters: code-logit rows of the masked
        # weight (masked entries dropped) and of the bias
        grads = []
        for i in range(B):
            gw, gb = torch.autograd.grad(losses()[i], [a2.weight, a2.bias])
            gw = gw[rows][wm.bool()]
            grads.append(torch.cat([gw.flatten(), gb[rows].flatten()]))
        ref = torch.stack(grads).var(0, unbiased=False)
        torch.testing.assert_close(v, ref, rtol=1e-6, atol=1e-10)

    def test_penalties(self):
        r = torch.tensor(2.0, requires_grad=True)
        self.assertEqual(float(inv.vrex_penalty(r, None)), 0.0)
        p = inv.vrex_penalty(r, 1.5)
        p.backward()
        self.assertAlmostEqual(float(p), 0.25)
        self.assertAlmostEqual(float(r.grad), 1.0)
        v = torch.tensor([1.0, 2.0])
        self.assertEqual(float(inv.fishr_penalty(v, None)), 0.0)
        self.assertAlmostEqual(
            float(inv.fishr_penalty(v, torch.tensor([0.0, 0.0]))), 5.0)


if __name__ == "__main__":
    unittest.main()
