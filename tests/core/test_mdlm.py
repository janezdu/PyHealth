import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MDLM


class TestMDLM(unittest.TestCase):
    """Masked-diffusion generator: tokenisation, loss, generation format."""

    def setUp(self):
        samples = [
            {"patient_id": "p0", "visits": [["A", "B"], ["C"], ["D"]]},
            {"patient_id": "p1", "visits": [["A"], ["B", "D"]]},
            {"patient_id": "p2", "visits": [["C", "A"]]},
            {"patient_id": "p3", "visits": [["D"], ["A", "C"]]},
        ]
        self.dataset = create_sample_dataset(
            samples=samples, input_schema={"visits": "nested_multihot"},
            output_schema={}, dataset_name="test_mdlm")
        self.model = MDLM(self.dataset, embed_dim=16, n_heads=2, n_layers=1,
                          seq_len=8, sampling_steps=4, batch_size=2, epochs=1)

    def _batch(self):
        loader = get_dataloader(self.dataset, batch_size=4, shuffle=False)
        return next(iter(loader))

    def test_tokenize_layout(self):
        """Codes per visit, one [SEP] between visits, [PAD] after."""
        cfg = self.model.config
        tokens, lengths = self.model._tokenize(self._batch()["visits"])
        self.assertEqual(lengths.tolist(), [6, 4, 2, 4])
        row = tokens[0].tolist()
        self.assertEqual(row[2], cfg.sep_id)
        self.assertEqual(row[4], cfg.sep_id)
        self.assertEqual(row[6:], [cfg.pad_id, cfg.pad_id])

    def test_decode_round_trip(self):
        """Decoding the tokenised batch recovers each patient's visits."""
        idx_to_code = {v: k for k, v in
                       self.model.visits_processor.code_vocab.items()}
        tokens, _ = self.model._tokenize(self._batch()["visits"])
        stats = {k: 0 for k in ("empty_patients", "dup_codes",
                                "tokens_after_pad", "codes", "visits")}
        out = self.model._decode(tokens[0].tolist(), idx_to_code, 0, stats)
        self.assertEqual([sorted(v) for v in out["visits"]],
                         [["A", "B"], ["C"], ["D"]])

    def test_loss_finite_and_backprops(self):
        out = self.model(**self._batch())
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()

    def test_eval_loss_deterministic(self):
        a = self.model.eval_loss(self.dataset, device="cpu")
        b = self.model.eval_loss(self.dataset, device="cpu")
        self.assertEqual(a, b)

    def test_generate_format(self):
        syn = self.model.generate(num_samples=3, device="cpu")
        self.assertEqual(len(syn), 3)
        for p in syn:
            self.assertIn("visits", p)
            for visit in p["visits"]:
                self.assertTrue(visit)
                self.assertEqual(len(visit), len(set(visit)))


if __name__ == "__main__":
    unittest.main()
