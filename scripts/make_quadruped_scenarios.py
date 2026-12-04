"""Generate a frozen QuadrupedGoal-v0 scenario file.

    .venv/bin/python scripts/make_quadruped_scenarios.py                       # v1: env defaults
    .venv/bin/python scripts/make_quadruped_scenarios.py --half-width 2.0 --min-dist 2.0 \\
        --max-steps 1000 --out data/quadruped_scenarios_far_v1.npz           # far goals
    ... same flags ... --n-obstacles 3 --out data/quadruped_scenarios_obst_v2.npz   # + obstacles
    (obst_v1: same flags, pillars spaced for the old 0.25 m circle; 3 eval starts collide
    under the footprint rule, so v2 replaced it 2026-11-23)

Refuses to overwrite an existing file: every score ever reported is tied to one.
"""
import argparse
import os
import sys

import numpy as np

from quadruped import scenarios as S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=S.SCENARIOS_PATH)
    ap.add_argument("--half-width", type=float, default=1.5, help="workspace is [-w, w]^2 (m)")
    ap.add_argument("--min-dist", type=float, default=0.5, help="min start-goal distance (m)")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--n-obstacles", type=int, default=0, help="max virtual pillars per scenario")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; scenario files are frozen, pick a new --out")
    w = a.half_width
    d = S.generate(workspace_bounds=((-w, w), (-w, w)), min_start_goal_dist=a.min_dist,
                   max_steps=a.max_steps, n_obstacles=a.n_obstacles)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    S.save(a.out, d)
    dist = np.linalg.norm(d["state"][:, :2] - d["goal"], axis=1)
    print(f"n={len(d['seed'])} checksum={S.checksum(d)} start-goal dist min {dist.min():.2f} "
          f"median {np.median(dist):.2f} max {dist.max():.2f} m -> {a.out}")


if __name__ == "__main__":
    main()
