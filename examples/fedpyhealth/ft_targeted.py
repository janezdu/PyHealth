"""Per-hospital fine-tuning of an MDLM generator with targeted masking.

Runs ``train.py --regime local`` (each hospital trains alone on its own data,
early-stopped on its own val fold) with two additions:

* ``--start``: every hospital's model starts from trained weights instead of
  from scratch. Either ``local:<save_dir>`` (hospital h starts from that run's
  ``local_<h>.pt``) or a save dir / ``.pt`` holding one global state
  (``fedavg_state.pt`` or ``centralized_state.pt``).
* targeted masking: for hospital h, tokens whose code matches one of h's
  regexes in ``--targets`` are masked with probability at least
  ``--target-prob`` (the usual MDLM rate t otherwise) and their masked-token
  loss is multiplied by ``--target-weight``. This trains the denoiser's
  "is this code here, given the rest" prediction for h's own specialty codes --
  the same question the downstream task bench asks. ``--target-prob 0
  --target-weight 1`` is plain fine-tuning (the control).

The targeting is applied in validation too, so early stopping selects for the
objective being trained. It changes the training objective only; sampling is
unchanged.

Usage (everything after ``--`` goes to train.py; use --regime local):
    python ft_targeted.py --start local:_outputs/s8_mdlm_local_save \\
        --targets specialties_spec8.json --target-prob 0.5 --target-weight 2 \\
        -- --profile full --model mdlm --regime local --cohort-cache <cache> \\
           --run-name s8_tft_local --n-rounds 40 --local-epochs 2 ...
"""
import argparse
import json
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def parse():
    """Split argv into this wrapper's options and train.py's."""
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: ft_targeted.py [options] -- <train.py args>")
    k = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True,
                   help="local:<save_dir> or a save dir / .pt with one global state")
    p.add_argument("--targets", required=True,
                   help="JSON {hospital_id: [ICD regex, ...]}")
    p.add_argument("--target-prob", type=float, default=0.5)
    p.add_argument("--target-weight", type=float, default=2.0)
    args = p.parse_args(argv[:k])
    train_args = argv[k + 1:]
    if "--regime" not in train_args or train_args[train_args.index("--regime") + 1] != "local":
        raise SystemExit("pass --regime local to train.py: this wrapper fine-tunes per hospital")
    if "--resume" in train_args or "--init-from" in train_args:
        raise SystemExit("--resume / --init-from would fight --start; leave them out")
    return args, train_args


def load_state(path):
    payload = torch.load(path, map_location="cpu")
    return payload["global_state"] if isinstance(payload, dict) and "global_state" in payload else payload


def start_state_for(start, hid):
    if start.startswith("local:"):
        return load_state(os.path.join(start[len("local:"):], f"local_{hid}.pt"))
    if os.path.isdir(start):
        found = [f for f in ("fedavg_state.pt", "centralized_state.pt")
                 if os.path.exists(os.path.join(start, f))]
        if len(found) != 1:
            raise FileNotFoundError(f"{start}: expected one of fedavg_state.pt / centralized_state.pt")
        return load_state(os.path.join(start, found[0]))
    return load_state(start)


def install(args):
    """Patch MDLM so each per-hospital training starts from --start and targets
    that hospital's codes. Returns the hook train.py's namespace calls."""
    from pyhealth.models.generators import mdlm as M
    targets = {h: [re.compile(r) for r in rx]
               for h, rx in json.load(open(args.targets)).items() if not h.startswith("_")}
    state = {"hid": None}

    orig_train, orig_corrupt, orig_nelbo = M.MDLM.train_model, M.MDLM._corrupt, M.MDLM._nelbo

    def train_model(self, *a, **kw):
        hid = state["hid"]
        if hid is None:
            raise RuntimeError("hospital id unknown: was make_site_stopper called?")
        self.load_state_dict(start_state_for(args.start, hid))
        vocab = self.visits_processor.code_vocab
        rx = targets.get(hid, [])
        ids = sorted(i for c, i in vocab.items() if any(r.match(str(c)) for r in rx))
        on = bool(ids) and (args.target_prob > 0 or args.target_weight != 1)
        self._tft_ids = torch.tensor(ids, dtype=torch.long) if on else None
        print(f"[ft_targeted] hospital {hid}: start={args.start}  "
              f"target codes={len(ids)}  prob={args.target_prob}  weight={args.target_weight}"
              f"{'' if on else '  (no targeting)'}", flush=True)
        return orig_train(self, *a, **kw)

    def _corrupt(self, tokens, generator=None):
        xt, masked, t = orig_corrupt(self, tokens, generator)
        ids = getattr(self, "_tft_ids", None)
        if ids is None:
            self._tft_tgt = None
            return xt, masked, t
        tgt = torch.isin(tokens, ids.to(tokens.device))
        extra = torch.rand(tokens.shape, device=tokens.device, generator=generator) < args.target_prob
        masked = masked | (tgt & extra)
        xt = torch.where(masked, torch.full_like(tokens, self.config.mask_id), tokens)
        self._tft_tgt = tgt
        return xt, masked, t

    def _nelbo(self, tokens, xt, masked, t, z=None, irm_scale=None):
        tgt = getattr(self, "_tft_tgt", None)
        if tgt is None or args.target_weight == 1:
            return orig_nelbo(self, tokens, xt, masked, t, z=z, irm_scale=irm_scale)
        import torch.nn.functional as F
        logits = self.halo_model(xt, z=z, scale=irm_scale)
        nll = -F.log_softmax(logits.float(), dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        w = 1.0 + (args.target_weight - 1.0) * tgt.float()
        return (nll * masked * w).sum(1) / t / tokens.shape[1]

    M.MDLM.train_model, M.MDLM._corrupt, M.MDLM._nelbo = train_model, _corrupt, _nelbo

    def hook(g):
        """Wrap train.py's make_site_stopper, called once per hospital just
        before that hospital's train_model, to learn which hospital it is."""
        orig = g["make_site_stopper"]

        def make_site_stopper(hid, *a, **kw):
            state["hid"] = str(hid)
            return orig(hid, *a, **kw)
        g["make_site_stopper"] = make_site_stopper
    return hook


def main():
    args, train_args = parse()
    hook = install(args)
    path = os.path.join(HERE, "train.py")
    src = open(path).read()
    marker = '\nif __name__ == "__main__":\n'
    if src.count(marker) != 1:
        raise RuntimeError("train.py layout changed: cannot find its __main__ block")
    src = src.replace(marker, '\n__tft_hook__(globals())\n' + marker)
    sys.argv = [path] + train_args
    g = {"__name__": "__main__", "__file__": path, "__tft_hook__": hook}
    exec(compile(src, path, "exec"), g)


if __name__ == "__main__":
    main()
