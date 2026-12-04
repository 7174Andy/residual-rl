"""Train the Go1 clone on aggregated rounds from scripts/gen_quadruped_clone_data.py.

    .venv/bin/python scripts/train/train_quadruped_clone.py \
        --data data/quadruped_clone/r0.npz --out data/quadruped_clone/clone_r0.pt

`--squash` trains the warm-start arm's clone (rl/clone.py), `--ego` on the robot-centred
window; the flag is stored in the checkpoint so the DAgger driver reads the same window.
"""
from __future__ import annotations

import argparse

import numpy as np

from quadruped.clone_data import featurize
from quadruped.deepc_setup import _ACTION_BOUNDS
from rl.clone import save_clone, train_clone


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--squash", action="store_true")
    p.add_argument("--ego", action="store_true")
    p.add_argument("--squash-bounds", choices=["env", "wide"], default="env",
                   help="range the squash target is scaled over; wide = train_quadruped_rl.WIDE")
    p.add_argument("--anchors", default="data/quadruped_libraries_force_v0.npz")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    zs = [np.load(d) for d in args.data]
    get = lambda k: np.concatenate([z[k] for z in zs])  # noqa: E731
    anchors = np.load(args.anchors)["anchors"]
    X = featurize(get("u_ini"), get("y_ini"), get("y_cur"), get("goal"), anchors, ego=args.ego,
                  obstacles=get("obstacles") if "obstacles" in zs[0] else None)
    Y = get("target")
    if args.squash:
        b = _ACTION_BOUNDS if args.squash_bounds == "env" else np.array([[-1.5, 1.5], [-1.5, 1.5], [-0.8, 0.8]])
        lo, hi = b[:, 0], b[:, 1]
        Y = 2.0 * (Y - lo) / (hi - lo) - 1.0
    model, stats, hist = train_clone(X, Y, n_lib=len(anchors), epochs=args.epochs, device="cpu",
                                     seed=args.seed, squash=args.squash)
    stats["ego"], stats["squash_bounds"] = args.ego, args.squash_bounds
    save_clone(args.out, model, stats)
    print(f"trained on {len(X)} rows (dim {X.shape[1]}), best val MSE {min(hist['val_mse']):.5f} "
          f"over {len(hist['val_mse'])} epochs -> {args.out}")


if __name__ == "__main__":
    main()
