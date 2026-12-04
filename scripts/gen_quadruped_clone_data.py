"""Collect clone data on QuadrupedGoal-v0: DeePC-driven round 0, then DAgger rounds.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/gen_quadruped_clone_data.py \
        --round 0 --episodes 100 --scs-eps 1e-3 --out data/quadruped_clone/r0.npz
    OMP_NUM_THREADS=1 .venv/bin/python scripts/gen_quadruped_clone_data.py \
        --round 1 --episodes 100 --scs-eps 1e-3 --clone data/quadruped_clone/clone_r0.pt \
        --out data/quadruped_clone/r1.npz

Resumable: each finished episode lands in `<out>.parts/`, re-running skips it, and a
different config exits. Seeds are 800_000 + round*10_000 + episode, disjoint from the
frozen scenarios (seeds 0-117).

`--scs-eps 1e-3` is the collection labeller: on the 40 tuning scenarios it reaches the
same 28 as the default tolerance (mean steps on them 242.5 vs 240.9, 0 falls, 0 QP
failures) at 1.3 s/solve vs 16.9 s (2026-11-05; re-measure: `run_quadruped_deepc.py
--split tune --scs-eps 1e-3 --out <csv>`). Single solves differ: median 1.7% of the
action range, p95 8%, against the default tolerance on 240 states of 4 episodes.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

from quadruped.clone_data import featurize, rollout
from quadruped.deepc_setup import DEFAULT_LIBRARIES, build_canonical_quadruped_deepc
from quadruped.env import QuadrupedGoalEnv

_W: dict = {}
ARRAYS = ("u_ini", "y_ini", "y_cur", "goal", "target", "library_idx")  # + "obstacles" when present


def _init(cfg: dict) -> None:
    from quadruped import scenarios as sc
    env_kw = sc.env_kwargs(sc.load(cfg["env_from"])) if cfg.get("env_from") else {}
    _W["ctrl"], _W["info"] = build_canonical_quadruped_deepc(
        cfg.get("libraries", DEFAULT_LIBRARIES), scs_eps=cfg["scs_eps"], kind=cfg.get("kind", "deepc"),
        n_obstacles=env_kw.get("n_obstacles", 0), obs_margin=cfg.get("obs_margin", 0.05))
    _W["env"], _W["policy"] = QuadrupedGoalEnv(**env_kw), None
    if cfg["clone"]:
        from rl.clone import load_clone  # torch stays out of quadruped/
        p, anchors = load_clone(cfg["clone"], device="cpu"), _W["info"]["anchors"]
        ego = bool(p.stats.get("ego", False))
        _W["policy"] = lambda u, y, cur, g, *o: p.predict(featurize(
            u, y, cur, g, anchors, ego, obstacles=o[0][None] if o else None))


def _work(task: tuple[int, str]) -> tuple[int, int, bool, bool, bool]:
    seed, path = task
    r = rollout(_W["ctrl"], _W["info"], _W["env"], seed, _W["policy"])
    tmp = f"{path}.tmp.npz"
    np.savez(tmp, **r)
    os.replace(tmp, path)  # a killed worker never leaves a half-written episode
    return seed, len(r["target"]), r["reached"], r["fell"] or r["collided"], r["qp_fail"]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--round", type=int, default=0)
    a.add_argument("--episodes", type=int, default=100)
    a.add_argument("--clone", default=None, help="checkpoint that drives; omit for round 0")
    a.add_argument("--out", required=True)
    a.add_argument("--scs-eps", type=float, default=None, help="SCS eps_abs/eps_rel")
    a.add_argument("--libraries", default=DEFAULT_LIBRARIES)
    a.add_argument("--kind", choices=["deepc", "paper"], default="deepc", help="labeller")
    a.add_argument("--env-from", default=None, metavar="SCENARIOS",
                   help="build the env with this scenario file's task (far goals, obstacles)")
    a.add_argument("--obs-margin", type=float, default=0.05)
    a.add_argument("--workers", type=int, default=10)
    args = a.parse_args()
    if (args.round == 0) != (args.clone is None):
        a.error("--clone is required for round > 0 and not allowed for round 0")

    cfg = dict(round=args.round, clone=args.clone, scs_eps=args.scs_eps, libraries=args.libraries,
               kind=args.kind, env_from=args.env_from, obs_margin=args.obs_margin)
    parts = f"{args.out}.parts"
    os.makedirs(parts, exist_ok=True)
    cfg_path = os.path.join(parts, "cfg.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            if json.load(f) != cfg:
                sys.exit(f"{parts} was produced by a different config; use a new --out")
    else:
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)

    seeds = [800_000 + args.round * 10_000 + ep for ep in range(args.episodes)]
    path = lambda s: os.path.join(parts, f"{s}.npz")  # noqa: E731
    todo = [(s, path(s)) for s in seeds if not os.path.exists(path(s))]
    print(f"{len(seeds) - len(todo)}/{len(seeds)} episodes already done", flush=True)
    if todo:
        with mp.Pool(args.workers, _init, (cfg,)) as pool:
            for k, (s, n, reached, fell, qp) in enumerate(pool.imap_unordered(_work, todo), 1):
                print(f"[{k}/{len(todo)}] seed {s}: {n} rows reached={reached} fell_or_collided={fell} "
                      f"qp_fail={qp}", flush=True)

    eps = [dict(np.load(path(s))) for s in seeds]
    lens = [len(e["target"]) for e in eps]
    ds = {k: np.concatenate([e[k] for e in eps]) for k in ARRAYS + (("obstacles",) if "obstacles" in eps[0] else ())}
    ds["episode"] = np.repeat(seeds, lens)
    ds["step"] = np.concatenate([np.arange(n) for n in lens])
    for k in ("reached", "fell", "qp_fail", "collided"):
        ds[k] = np.repeat([bool(e.get(k, False)) for e in eps], lens)
    tmp = f"{args.out}.tmp.npz"
    np.savez(tmp, **ds, cfg=json.dumps(cfg))
    os.replace(tmp, args.out)
    n = len(eps)
    print(f"wrote {args.out}: {sum(lens)} rows from {n} episodes; "
          f"reached {sum(bool(e['reached']) for e in eps)}/{n}, "
          f"fell {sum(bool(e['fell']) for e in eps)}, "
          f"collided {sum(bool(e.get('collided', False)) for e in eps)}, "
          f"qp_fail {sum(bool(e['qp_fail']) for e in eps)}")


if __name__ == "__main__":
    main()
