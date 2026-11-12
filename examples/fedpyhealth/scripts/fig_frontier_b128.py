"""Specialist/generalist frontier at batch 128, three independent runs per arm.

Same quantities as the published frontier figure (``plot_rw_frontier.py``):

* ``y`` personalized fidelity -- each site's synthetic set against its OWN test
  fold (``test1_prevalence.py --real-scope hospital``).
* ``x`` generalized fidelity -- every site's synthetic set against the pooled
  cohort test fold (``--real-scope pooled``).

Each run is reduced to the MEAN over the 8 hospitals of
``PrevVal_{All,Rare}_Prevalence_R2`` (as ``_score_reps_fed4.sh`` and
``plot_rw_frontier.py`` do). Each arm is then drawn at the mean of its runs with
+/-1 SD error bars on both axes, and every individual run is shown faintly.

The runs are "independent training runs", not seeds: ``train.py`` fixes
``SEED = 0`` and run-to-run spread comes from GPU nondeterminism.

The dashed frontier passes through the local-only and centralized arm means.
``centralized`` is trained with ``--rare-upweight``, matching the published
figure's ``centralized_rw`` anchor.

Example:
    .venv/bin/python examples/fedpyhealth/scripts/fig_frontier_b128.py
"""

import argparse
import json
import os
from statistics import fmean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: (arm, legend label, colour, marker, filled) -- styled as the published figure.
ARMS = [
    ("local", "local-only", "#43494F", "o", True),
    ("centralized", "centralized", "#43494F", "o", False),
    ("fedavg", "FedAvg", "#8A9299", "o", True),
    ("ft_full", "FedAvg + full fine-tune", "#8A9299", "s", True),
    ("ft_lora", "FedAvg + LoRA fine-tune", "#8A9299", "s", False),
    ("fedlibra", "FedLIBRA (ours)", "#2CA02C", "*", True),
]


def run_means(path, scope):
    """``{run_name: mean over hospitals of PrevVal_<scope>_Prevalence_R2}``."""
    with open(path) as fh:
        runs = json.load(fh)["runs"]
    key = f"PrevVal_{scope}_Prevalence_R2"
    return {name: fmean(v[key][0] for v in hosp.values())
            for name, hosp in runs.items()}


def arm_points(spec, gen, arm):
    """Matched (x=generalized, y=personalized) per run of one arm."""
    names = sorted(n for n in spec if n.rsplit("_r", 1)[0] == arm and n in gen)
    return [(gen[n], spec[n]) for n in names]


def summarize(pts):
    """Mean and SD (0 for a single run) of each coordinate."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    sd = (lambda v: stdev(v) if len(v) > 1 else 0.0)
    return fmean(xs), fmean(ys), sd(xs), sd(ys)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    t = "_outputs/results/tests"
    p.add_argument("--spec", default=f"{t}/test1_b128_spec_b200.json")
    p.add_argument("--gen", default=f"{t}/test1_b128_gen_b200.json")
    p.add_argument("--out", default="_outputs/results/frontier_b128.png")
    p.add_argument("--title", default="Batch 128, mean of 3 independent "
                   "training runs (error bars: ±1 SD across runs)")
    args = p.parse_args(argv)

    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    table = {}
    panels = []
    for ax, scope, title in zip(axes, ("All", "Rare"), ("All Codes", "Rare Codes")):
        spec, gen = run_means(args.spec, scope), run_means(args.gen, scope)
        summ = {}
        for arm, label, colour, marker, filled in ARMS:
            pts = arm_points(spec, gen, arm)
            if not pts:
                print(f"[{scope}] {arm}: no runs scored -- skipped")
                continue
            mx, my, sx, sy = summarize(pts)
            summ[arm] = (mx, my)
            table.setdefault(arm, {})[scope] = {
                "n_runs": len(pts), "gen_mean": mx, "gen_sd": sx,
                "spec_mean": my, "spec_sd": sy,
                "runs": [{"gen": x, "spec": y} for x, y in pts]}
            size = 300 if marker == "*" else 130
            ax.scatter([x for x, _ in pts], [y for _, y in pts], s=size * 0.35,
                       marker=marker, color=colour if filled else "none",
                       edgecolors=colour, alpha=0.35, linewidths=1, zorder=3)
            ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt="none", ecolor=colour,
                        elinewidth=1.2, capsize=3, zorder=4)
            ax.scatter(mx, my, s=size, marker=marker,
                       color=colour if filled else "white", edgecolors=colour
                       if not filled else "white", linewidths=2.2 if not filled
                       else 1.2, zorder=5, label=f"{label} (n={len(pts)})")
        panels.append((ax, summ, title))
        all_xy = [c for a in table.values() if scope in a
                  for r in a[scope]["runs"] for c in (r["gen"], r["spec"])]
        if all_xy:
            ax._lims = (min(all_xy), max(all_xy))

    # One shared square scale so the y = x diagonal is a true 45 degrees.
    lo = min(getattr(a, "_lims", (0, 1))[0] for a, _, _ in panels)
    hi = max(getattr(a, "_lims", (0, 1))[1] for a, _, _ in panels)
    pad = 0.08 * (hi - lo or 1)
    lo, hi = lo - pad, max(hi + pad, 1.05)
    for ax, summ, title in panels:
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.plot([lo, hi], [lo, hi], ls=":", color="#BBBBBB", lw=1, zorder=1)
        if "local" in summ and "centralized" in summ:
            (x1, y1), (x2, y2) = summ["local"], summ["centralized"]
            if x2 != x1:
                m = (y2 - y1) / (x2 - x1)
                ax.plot([lo, hi], [y1 + m * (lo - x1), y1 + m * (hi - x1)],
                        ls="--", color="#6B6F73", lw=1.6, zorder=2)
                xs = [lo, hi]
                ax.fill_between(xs, [lo, lo],
                                [y1 + m * (x - x1) for x in xs],
                                color="#E9EBF2", zorder=0)
        ax.text(0.97, 0.97, "Beyond the Frontier", transform=ax.transAxes,
                ha="right", va="top", color="#7A7F86")
        ax.text(0.97, 0.03, "Within the Trade-off", transform=ax.transAxes,
                ha="right", va="bottom", color="#7A7F86")
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(r"$\bf{Generalized}$ Fidelity ($R^2$ vs. Identity)")
        ax.grid(color="#E6E6E6", lw=0.8, zorder=0)
    axes[0].set_ylabel(r"$\bf{Personalized}$ Fidelity ($R^2$ vs. Identity)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(args.title, fontsize=11, y=0.98)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    summary = os.path.splitext(args.out)[0] + ".json"
    with open(summary, "w") as fh:
        json.dump({"spec": args.spec, "gen": args.gen, "arms": table}, fh,
                  indent=1)
    print(f"wrote {args.out} and {summary}")
    print(f"{'arm':12s} {'scope':5s} {'n':>2s} {'gen':>16s} {'spec':>16s}")
    for arm, by in table.items():
        for scope, s in by.items():
            print(f"{arm:12s} {scope:5s} {s['n_runs']:2d} "
                  f"{s['gen_mean']:+.3f} ±{s['gen_sd']:.3f}   "
                  f"{s['spec_mean']:+.3f} ±{s['spec_sd']:.3f}")


if __name__ == "__main__":
    main()
