"""Go1 obstacle task (v2 scenarios, footprint collision): residual on the clone (2M, 5 seeds) vs vanilla SAC (2M, 3 seeds).

    .venv/bin/python scripts/plot/plot_quadruped_obstv2_rl.py [--out docs/journey/figures/quadruped_obstv2_rl.png] [--xmax 1000]

Top: goals reached on the 40 tune scenarios per checkpoint (deterministic policy), from
data/logs/quadruped_obstv2_<run>_seed*_<steps>k.log. Bottom: training-episode return
(stochastic policy, freshly sampled layouts), binned, from the matching Monitor CSVs; the
residual's 20k DAWN warmup transitions run in a separate env and aren't in them.
Baselines are typed in (v2 tune); re-measure:
  potential field 35:  scripts/check_quadruped_obstacles.py --policies avoid
  clone alone 31:      train_quadruped_rl.py --arm clone-residual --clone data/quadruped_clone/obst_v2/clone_r1_ego.pt --eval base ...
  paper form 29:       scripts/run_quadruped_deepc.py --kind paper --obs-margin 0.22 --scenarios data/quadruped_scenarios_obst_v2.npz ...
"""
from __future__ import annotations

import argparse
import glob
import re

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def curve(path):
    """{step: goals reached} from a train_quadruped_rl.py log (step 0 = the base)."""
    out = {}
    for ln in open(path):
        m = re.match(r"(step 0|ckpt_(\d+)_steps\.zip).*?reached (\d+)/", ln)
        if m:
            out[0 if m[1] == "step 0" else int(m[2])] = int(m[3])
    return out


def binned(path, width):
    """Monitor CSV -> (bin centres, mean training-episode cost = -return per `width`-step bin)."""
    d = np.genfromtxt(path, delimiter=",", skip_header=2)
    end = np.cumsum(d[:, 1])  # env step at which each episode ended
    edges = np.arange(0, end[-1] + width, width)
    idx = np.digitize(end, edges) - 1
    return edges[:-1] + width / 2, np.array([-d[idx == i, 0].mean() for i in range(len(edges) - 1)])

RUNS = [  # (stem, label, colour)
    ("quadruped_obstv2_cloneres_r0.3_dawn_seed*_2000k", "Residual on DeePC clone (+-0.3, DAWN)", "#2a78d6"),
    ("quadruped_obstv2_vanilla_s0.2_seed*_2000k", "Vanilla SAC", "#1baf7a"),
]
BASES = [("potential field", 35), ("DeePC clone alone", 31), ("paper-form controller", 29)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="docs/journey/figures/quadruped_obstv2_rl.png")
    p.add_argument("--bin", type=int, default=20_000, help="steps per return-averaging bin")
    p.add_argument("--xmax", type=int, default=2000, help="cut the x-axis at this many k steps")
    a = p.parse_args()
    fig, (top, bot) = plt.subplots(2, 1, figsize=(9, 7.6), sharex=True)

    for stem, label, c in RUNS:
        curves = [curve(f) for f in sorted(glob.glob(f"data/logs/{stem}.log"))]
        xs = sorted(k for k in set.intersection(*(set(cv) for cv in curves)) if k <= a.xmax * 1000)
        for cv in curves:
            top.plot(np.array(xs) / 1e3, [100 * cv[k] / 40 for k in xs], color=c, lw=1, alpha=0.35)
        top.plot(np.array(xs) / 1e3, [100 * np.mean([cv[k] for cv in curves]) / 40 for k in xs],
                 color=c, lw=2.4, marker="o", ms=4, label=f"{label} (mean of {len(curves)} seeds)")

        runs = [binned(f, a.bin) for f in sorted(glob.glob(f"data/{stem}.monitor.csv"))]
        n = min(len(x) for x, _ in runs) - 1  # drop the last, partly filled bin
        n = min(n, int(np.searchsorted(runs[0][0], a.xmax * 1000)))
        for x, y in runs:
            bot.plot(x[:n] / 1e3, -y[:n], color=c, lw=1, alpha=0.35)  # binned() returns cost = -return
        bot.plot(runs[0][0][:n] / 1e3, -np.mean([y[:n] for _, y in runs], axis=0), color=c, lw=2.4,
                 label=label)

    for name, k in BASES:
        top.axhline(100 * k / 40, color=MUTED, lw=0.9, ls=(0, (4, 3)))
        top.text(a.xmax * 1.005, 100 * k / 40, f" {name} {100 * k / 40:.0f}%", fontsize=8, color=MUTED, va="center")
    top.set_ylim(0, 100)
    top.set_ylabel("reach rate, 40 tune scenarios (%)", fontsize=9, color=MUTED)
    top.legend(fontsize=8, frameon=False, loc="upper left")
    bot.set_ylabel(f"training episode return, mean per {a.bin // 1000}k steps", fontsize=9, color=MUTED)
    bot.set_xlabel("training steps (k)", fontsize=9, color=MUTED)
    for ax in (top, bot):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xlim(0, a.xmax)
    top.set_title("Obstacle task v2 (footprint collision): residual vs vanilla SAC (thin lines: seeds)",
                  fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
