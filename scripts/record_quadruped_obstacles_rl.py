"""Side-by-side obstacle videos: paper-form controller | DeePC clone | residual RL on the clone.

    .venv/bin/python scripts/record_quadruped_obstacles_rl.py --ids 2 20 13
    .venv/bin/python scripts/record_quadruped_obstacles_rl.py --ids 45 --vanilla-zip data/<zip>  # vanilla SAC replaces paper-form

Same frozen scenario (data/quadruped_scenarios_obst_v2.npz), force walker, no pushes.
Residual = v2 seed-2 DAWN run (+-0.3 range, 1M; median seed on eval), final policy; `--rl-zip` for another. Pillars are the obstacles,
the red ball is the goal (0.15 m tolerance). Real time (50 fps).
"""
from __future__ import annotations

import argparse
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "train"))
import train_quadruped_rl as T  # noqa: E402
from check_quadruped_obstacles import label, paper_act  # noqa: E402
from core.video_encoding import encode_video  # noqa: E402
from quadruped import scenarios as sc  # noqa: E402
from quadruped.env import QuadrupedGoalEnv  # noqa: E402
from rl.sb3 import load_policy  # noqa: E402

SCEN = "data/quadruped_scenarios_obst_v2.npz"
CLONE = "data/quadruped_clone/obst_v2/clone_r1_ego.pt"
RL_ZIP = "data/quadruped_obstv2_cloneres_r0.3_dawn_seed2_1000k.zip"


def outcome(info, env):
    o = "REACHED" if info["reached"] else "COLLIDED" if info["collided"] else "FELL" if info["fell"] else "TIMEOUT"
    return f"{o} at step {env.step_idx}"


def run_paper(S, i):
    env = QuadrupedGoalEnv(render_mode="rgb_array", **sc.env_kwargs(S))
    sc.reset_to(env, S, i)
    frames = [env.render()]
    while True:
        *_, term, trunc, info = env.step(paper_act(env))
        frames.append(env.render())
        if term or trunc:
            return frames, outcome(info, env)


def run_rl(S, i, model, arm="clone-residual"):
    a = types.SimpleNamespace(arm=arm, clone=CLONE, smooth=0.2,
                              reward="linear", render_mode="rgb_array", scenarios=SCEN,
                              res_scale=0.3 if arm == "clone-residual" else None)  # vanilla: trained at WIDE
    env = T.make_env(a)
    obs, _ = sc.reset_to(env, S, i)
    frames = [env.unwrapped.render()]
    while True:
        obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
        frames.append(env.unwrapped.render())
        if term or trunc:
            return frames, outcome(info, env.unwrapped)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--out", default="data/videos/quadruped_obst_rl")
    p.add_argument("--rl-zip", default=RL_ZIP)
    p.add_argument("--vanilla-zip", default=None, help="vanilla SAC panel in place of the paper-form one")
    a = p.parse_args()
    S = sc.load(SCEN)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for i in a.ids:
        first = (("Vanilla SAC", *run_rl(S, i, load_policy(a.vanilla_zip, "sac", "cpu"), "vanilla"))
                 if a.vanilla_zip else ("Paper-form controller", *run_paper(S, i)))
        runs = [first,
                ("DeePC clone alone", *run_rl(S, i, T._Zero())),
                ("Residual RL on clone (DAWN)", *run_rl(S, i, load_policy(a.rl_zip, "sac", "cpu")))]
        n = max(len(f) for _, f, _ in runs)
        video = [np.hstack([label(f[min(t, len(f) - 1)], name, o if t >= len(f) - 1 else "")
                            for name, f, o in runs]) for t in range(n)]
        encode_video(video, f"{a.out}_scenario{i}.mp4", fps=50)
        print(f"scenario {i}: " + ", ".join(f"{name} {o}" for name, _, o in runs) + f" -> {a.out}_scenario{i}.mp4", flush=True)


if __name__ == "__main__":
    main()
