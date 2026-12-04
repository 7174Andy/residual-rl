"""Headroom check for goal reaching with obstacles: straight P-control vs a potential field.

    .venv/bin/python scripts/check_quadruped_obstacles.py [--split tune --policies straight avoid]
    .venv/bin/python scripts/check_quadruped_obstacles.py --record 0 3   # side-by-side MP4s

Force walker, no pushes, frozen obstacle scenarios (scripts/make_quadruped_scenarios.py
--n-obstacles). A miss is a collision (a pillar overlapping the body footprint,
quadruped/model.py::FOOTPRINT), a fall, or a timeout.
"""
from __future__ import annotations

import argparse

import numpy as np

from quadruped import scenarios as sc
from quadruped.checks import avoid, pcontrol
from quadruped.env import QuadrupedGoalEnv

ENV_BOUNDS = np.array([[-0.25, 0.6], [-0.2, 0.2], [-0.8, 0.8]])


_PAPER = {}


def paper_act(env, margin=0.22):  # 0.22: its circle covers the body footprint (v2 baseline)
    """The paper-form predictive controller (quadruped/deepc_setup.py::PaperDPC) with
    obstacle half-planes; built once, reset when the env is at step 0."""
    from quadruped.deepc_setup import bearing_y_ref, build_canonical_quadruped_deepc, set_obstacles
    if "ctrl" not in _PAPER:
        _PAPER["ctrl"], _ = build_canonical_quadruped_deepc(
            "data/quadruped_libraries_force_v0.npz", kind="paper", n_obstacles=env.n_obstacles, obs_margin=margin)
    c = _PAPER["ctrl"]
    if env.step_idx == 0:
        c.reset(env.y)
    set_obstacles(c, env)
    return c.act(env.y, bearing_y_ref(env.y, env.goal))


def episode(env, S, i, policy, kw, frames=None):
    obs, _ = sc.reset_to(env, S, i)
    lo, hi = ENV_BOUNDS[:, 0], ENV_BOUNDS[:, 1]
    while True:
        a = (pcontrol(obs, lo, hi) if policy == "straight" else paper_act(env) if policy == "paper"
             else avoid(env, lo, hi, **kw))
        obs, _, term, tr, info = env.step(a)
        if frames is not None:
            frames.append(env.render())
        if term or tr:
            return info


def label(img, top, bottom):
    """PIL tile labels: method name on top, outcome (coloured by its first letter) below."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=22)
    d.rectangle([0, 0, im.width, 34], fill=(255, 255, 255))
    d.text((10, 5), top, fill=(10, 10, 10), font=f)
    if bottom:
        col = {"R": (20, 130, 60), "F": (200, 40, 40), "C": (200, 40, 40)}.get(bottom[0], (160, 110, 0))
        d.rectangle([0, im.height - 38, im.width, im.height], fill=(255, 255, 255))
        d.text((10, im.height - 33), bottom, fill=col, font=f)
    return np.asarray(im)


def record(S, i, policies, kw, out):
    from core.video_encoding import encode_video
    env = QuadrupedGoalEnv(render_mode="rgb_array", **sc.env_kwargs(S))
    tiles = []
    for pol in policies:
        f = []
        info = episode(env, S, i, pol, kw, f)
        o = "REACHED" if info["reached"] else "COLLIDED" if info["collided"] else "FELL" if info["fell"] else "TIMEOUT"
        tiles.append((f, f"{o} at step {info['step_idx']}", pol))
    env.close()
    n = max(len(f) for f, _, _ in tiles)
    video = [np.hstack([label(f[min(t, len(f) - 1)], p, o if t >= len(f) - 1 else "") for f, o, p in tiles])
             for t in range(n)]
    encode_video(video, f"{out}_scenario{i}.mp4", fps=50)
    print(f"scenario {i}: " + ", ".join(f"{p} {o}" for _, o, p in tiles) + f" -> {out}_scenario{i}.mp4")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", default="data/quadruped_scenarios_obst_v2.npz")
    ap.add_argument("--split", choices=["tune", "eval"], default="tune")
    ap.add_argument("--policies", nargs="+", default=["straight", "avoid"], choices=["straight", "avoid", "paper"])
    ap.add_argument("--d0", type=float, default=0.6)
    ap.add_argument("--k-rep", type=float, default=0.3)
    ap.add_argument("--k-tan", type=float, default=0.5)
    ap.add_argument("--record", type=int, nargs="*", default=[], metavar="ID", help="write videos, no scoring")
    ap.add_argument("--out", default="data/videos/quadruped_obst")
    a = ap.parse_args()
    S = sc.load(a.scenarios)
    ids = sc.TUNE_IDS if a.split == "tune" else sc.EVAL_IDS
    env = QuadrupedGoalEnv(**sc.env_kwargs(S))
    sc.validate_against_env(env, S)
    kw = dict(d0=a.d0, k_rep=a.k_rep, k_tan=a.k_tan)
    if a.record:
        for i in a.record:
            record(S, i, a.policies, kw, a.out)
        raise SystemExit
    for pol in a.policies:
        infos = [episode(env, S, i, pol, kw) for i in ids]
        r = sum(x["reached"] for x in infos)
        c = sum(x["collided"] for x in infos)
        f = sum(x["fell"] and not x["reached"] for x in infos)
        print(f"{pol:8s} {kw if pol == 'avoid' else ''}  reached {r}/{len(ids)}  collided {c}  "
              f"fell {f}  timeouts {len(ids) - r - c - f}", flush=True)
