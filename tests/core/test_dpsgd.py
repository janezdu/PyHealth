"""Patient-level DP training for HALO and MDLM (generators/dpsgd.py)."""
import math
import unittest

import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models.generators import dpsgd
from pyhealth.models.generators.adapters import apply_adapter
from pyhealth.models.generators.halo import HALO
from pyhealth.models.generators.mdlm import MDLM


def _data(n=24):
    return create_sample_dataset(
        samples=[{"patient_id": f"p{i}",
                  "visits": [[f"c{i % 7}", f"c{(i + 3) % 7}"], [f"c{i % 5}"]]}
                 for i in range(n)],
        input_schema={"visits": "nested_multihot"}, output_schema={})


def _model(kind, ds, **kw):
    torch.manual_seed(0)
    a = dict(embed_dim=16, n_heads=2, n_layers=1, batch_size=8, epochs=1, **kw)
    return (MDLM(ds, seq_len=8, **a) if kind == "mdlm"
            else HALO(ds, n_ctx=8, **a)).to("cpu")


def _setup(m, kind, ds):
    net = m.halo_model
    rows = dpsgd._encode(m, ds, kind)
    train = {k: p.detach() for k, p in net.named_parameters()
             if p.requires_grad}
    buf = {**dict(net.named_buffers()),
           **{k: p.detach() for k, p in net.named_parameters()
              if not p.requires_grad}}
    return net, rows, train, buf


class TestDPSGD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = _data()

    def test_noise_meets_target_and_shrinks_with_n(self):
        s = {n: dpsgd.noise_for(8.0, 1e-5, n, 256, 100) for n in (142, 8509)}
        for n, (sig, q, spe) in s.items():
            e = dpsgd.epsilon(sig, q, spe * 100, 1e-5)
            self.assertLessEqual(e, 8.0)
            self.assertGreater(e, 7.9)
        self.assertGreater(s[142][0], s[8509][0])

    def test_full_batch_matches_closed_form(self):
        # q = 1 is the plain Gaussian: eps = T a / (2 s^2) + log(1/d) / (a-1).
        want = min(100 * a / (2 * 7.0 ** 2) + math.log(1e5) / (a - 1)
                   for a in range(2, 256))
        self.assertAlmostEqual(dpsgd.epsilon(7.0, 1.0, 100, 1e-5), want, 2)

    def test_halo_loss_matches_the_models_own(self):
        m = _model("halo", self.ds)
        net, rows, train, buf = _setup(m, "halo", self.ds)
        _, loss, _ = dpsgd.patient_grads(m, net, "halo", train, buf, rows, 1, 0.)
        e, k = rows[0].float(), rows[1].float()
        own = net(e, ehr_labels=e, ehr_masks=k, reduce=False)[0].detach()
        self.assertTrue(torch.allclose(loss, own, atol=1e-5))

    def test_mdlm_loss_matches_the_models_own(self):
        m = _model("mdlm", self.ds)
        net, rows, train, buf = _setup(m, "mdlm", self.ds)
        tok = rows[0]
        t, u = torch.rand(len(tok)), torch.rand(*tok.shape)
        own = m._nelbo(tok, torch.where(u < t[:, None], m.config.mask_id, tok),
                       u < t[:, None], t)
        got = torch.stack([dpsgd._mdlm_loss(
            m, net, {**buf, **train}, (tok[i],), (t[i], u[i], None))[0]
            for i in range(len(tok))])
        self.assertTrue(torch.allclose(got, own.detach(), atol=1e-4))

    def test_irm_statistic_matches_autograd(self):
        for kind in ("mdlm", "halo"):
            m = _model(kind, self.ds)
            net, rows, train, buf = _setup(m, kind, self.ds)
            w = torch.ones(1, requires_grad=True)
            if kind == "mdlm":
                tok = rows[0][:1]
                t, u = torch.tensor([.6]), torch.rand(*tok.shape)
                masked = u < .6
                own = m._nelbo(tok, torch.where(masked, m.config.mask_id, tok),
                               masked, t, irm_scale=w).sum()
                got = dpsgd._mdlm_loss(m, net, {**buf, **train}, (tok[0],),
                                       (t[0], u[0], None))[1]
            else:
                e, k = rows[0][:1].float(), rows[1][:1].float()
                own = net(e, ehr_labels=e, ehr_masks=k, irm_scale=w)[0]
                p = {"net." + a: b for a, b in {**buf, **train}.items()}
                got = dpsgd._halo_loss(m, net, p, (rows[0][0], rows[1][0]),
                                       (None, None, None))[1]
            want = torch.autograd.grad(own, w)[0]
            self.assertAlmostEqual(float(got), float(want), places=4)

    def _run_sum(self, kind, drop=None, rho=0.0, lora=False):
        """Noise-free clipped sum from one full-batch step."""
        m = _model(kind, self.ds, latent_dim=4)
        if lora:
            apply_adapter(m.halo_model, "lora_head", 2)
        net, rows, train, buf = _setup(m, kind, self.ds)
        torch.manual_seed(1)
        g, *_ = dpsgd.patient_grads(m, net, kind, train, buf, rows, 2, rho)
        flat = torch.cat([v.flatten(1) for v in g.values()], 1)
        return flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def test_no_patient_moves_the_sum_by_more_than_one(self):
        for kind in ("mdlm", "halo"):
            for lora in (False, True):
                g = self._run_sum(kind, rho=50.0, lora=lora)
                self.assertTrue(torch.isfinite(g).all())
                self.assertLessEqual(float(g.norm(dim=1).max()), 1 + 1e-4)
                # 0 only when MDLM masked none of a patient's tokens.
                n = g.norm(dim=1)
                self.assertTrue(((n < 1e-6) | (n > 1 - 1e-4)).all())
                self.assertGreater(float((n > 0.5).float().mean()), 0.8)

    def test_training_learns_without_noise_and_respects_budget(self):
        for kind in ("mdlm", "halo"):
            m = _model(kind, self.ds)
            m._epochs = 60
            m._lr = 3e-3
            m.dp = {"eps": 1e7, "delta": 1e-5, "epochs": 60}
            hist = []
            m.train_model(self.ds, device="cpu",
                          on_epoch_end=lambda e, l: hist.append(l))
            self.assertLess(sum(hist[-5:]), 0.8 * sum(hist[:5]), kind)
            with self.assertRaises(RuntimeError):
                m.train_model(self.ds, device="cpu")

    def test_noise_has_the_stated_size(self):
        m = _model("mdlm", self.ds)
        m.dp = {"eps": 8.0, "delta": 1e-5, "epochs": 1}
        seen = []
        real = torch.optim.Adam.step

        def spy(opt, *a, **k):
            seen.append(torch.cat([p.grad.flatten()
                                   for g in opt.param_groups
                                   for p in g["params"]]))
            return real(opt, *a, **k)
        torch.optim.Adam.step = spy
        try:
            m.train_model(self.ds, device="cpu")
        finally:
            torch.optim.Adam.step = real
        sigma, q, spe = dpsgd.noise_for(8.0, 1e-5, 24, 8, 1)
        self.assertEqual(len(seen), spe)
        self.assertAlmostEqual(float(seen[0].std()) * q * 24 / sigma, 1, 1)

    def test_unsupported_options_are_refused(self):
        m = _model("halo", self.ds)
        m.dp = {"eps": 8.0, "delta": 1e-5, "epochs": 1}
        with self.assertRaises(NotImplementedError):
            m.train_model(self.ds, device="cpu",
                          sample_weight_fn=lambda b: None)


if __name__ == "__main__":
    unittest.main()
