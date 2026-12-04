"""SAC at the Go1 velocity command, on goal reaching (with obstacles via --scenarios).

    .venv/bin/python scripts/train/train_quadruped_rl.py --arm residual
    .venv/bin/python scripts/train/train_quadruped_rl.py --arm vanilla
    .venv/bin/python scripts/train/train_quadruped_rl.py --arm residual --eval data/<zip> [--split eval]

Task: QuadrupedGoalEnv with command limits widened to +-1.5 m/s on vx, vy, and body velocity + tilt in the observation.
`residual`: command = P-control (inside the original env bounds) + policy output,
actor zero-initialised so the step-0 policy IS P-control. `vanilla`: the policy
output alone, no base. The DeePC-clone arms (`--clone`, a clone trained on the
force walker by scripts/train/train_quadruped_clone.py --ego):
  `clone-residual`: command = clone (inside env bounds) + policy output, zero-init
      actor; obs = rich obs + clone command / WIDE.
  `warm`: obs = the clone's 150-D window features + body vel + tilt, actor weights
      from a `--squash --squash-bounds wide` clone (step-0 policy = the clone).
  `cold`: warm's env with SB3's random init -- the control for warm.
After training every checkpoint is scored on the frozen scenarios (deterministic
policy). `--eval base` scores the zero-residual base.
"""
from __future__ import annotations

import argparse
import glob
import os

import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from quadruped import scenarios as sc
from quadruped.checks import pcontrol
from quadruped.clone_data import featurize
from quadruped.env import QuadrupedGoalEnv
from rl.clone import load_clone
from rl.sb3 import (build_model, ckpt_cb, init_actor_from_clone, load_policy, seed_replay_buffer,
                    zero_init_actor)

ENV_BOUNDS = np.array([[-0.25, 0.6], [-0.2, 0.2], [-0.8, 0.8]])
WIDE = np.array([[-1.5, 1.5], [-1.5, 1.5], [-0.8, 0.8]])


ARMS = ["residual", "vanilla", "clone-residual", "warm", "cold"]
T_INI, N_RICH = 20, 5  # the clone's window; rich obs = base 6 + body vel 3 + roll, pitch


class CommandEnv(gym.Wrapper):
    """Action in [-1, 1]^3 -> velocity command, with the arm's base underneath.

    The clone's window is slid as in `quadruped/clone_data.py::rollout`: primed with
    T_INI copies of (0, y0), then (applied command, pre-step y) after every step.
    """

    def __init__(self, env, arm: str, smooth: float = 1.0, clone: str | None = None,
                 res_scale: float | None = None):
        super().__init__(env)
        # smooth: low-pass on the policy output, a <- a + smooth * (action - a); 1 = off.
        # Unfiltered +-1.5 m/s commands changing every step fall 19/20.
        self.arm, self.smooth, self._obs, self._a = arm, smooth, None, np.zeros(3)
        # Policy output a in [-1, 1]^3 -> command a * scale. Default WIDE (+-1.5 m/s); res_scale
        # narrows it (all three components) so exploration stays near the base's commands.
        self.scale = WIDE[:, 1] if res_scale is None else np.full(3, float(res_scale))
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.pred = load_clone(clone, "cpu") if clone else None
        self._base = np.zeros(3)
        self.K = env.unwrapped.n_obstacles
        n_clone = 7 * T_INI + 10 + 3 * self.K  # featurize(): window, pose, goal, one-hot, obstacles
        n = {"clone-residual": env.observation_space.shape[0] + 3,
             "warm": n_clone + N_RICH, "cold": n_clone + N_RICH}.get(arm)
        if n:
            self.anchors = np.load("data/quadruped_libraries_force_v0.npz")["anchors"]
            # ponytail: unbounded box; SB3 never reads the bounds for MlpPolicy.
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)

    def _features(self):
        e = self.env.unwrapped
        o = None
        if self.K:
            o = np.full((1, self.K, 3), np.nan)
            o[0, :len(e.obstacles)] = e.obstacles
        return featurize(self._u, self._y, e.y, e.goal, self.anchors, ego=True, obstacles=o)

    def _observe(self, obs):
        self._obs = obs
        if self.arm == "clone-residual":
            lo, hi = ENV_BOUNDS[:, 0], ENV_BOUNDS[:, 1]
            self._base = np.clip(self.pred.predict(self._features()), lo, hi)
            return np.concatenate([obs, self._base / WIDE[:, 1]]).astype(np.float32)
        if self.arm in ("warm", "cold"):
            return np.concatenate([self._features(), obs[-N_RICH:]]).astype(np.float32)
        return obs

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._a = np.zeros(3)
        self._u, self._y = np.zeros((T_INI, 3)), np.tile(self.env.unwrapped.y, (T_INI, 1))
        return self._observe(obs), info

    def step(self, action):
        self._a = self._a + self.smooth * (np.asarray(action, dtype=np.float64) - self._a)
        u = self._a * self.scale
        if self.arm == "residual":
            u = u + pcontrol(self._obs, ENV_BOUNDS[:, 0], ENV_BOUNDS[:, 1])
        elif self.arm == "clone-residual":
            u = u + self._base
        y_pre = self.env.unwrapped.y.copy()
        obs, r, term, trunc, info = self.env.step(u)
        # ponytail: the window records the command clipped to env bounds, the only range
        # the clone saw; the true wide command is out of its data.
        self._u = np.roll(self._u, -1, 0)
        self._u[-1] = np.clip(self.env.unwrapped.last_action, ENV_BOUNDS[:, 0], ENV_BOUNDS[:, 1])
        self._y = np.roll(self._y, -1, 0)
        self._y[-1] = y_pre
        return self._observe(obs), r, term, trunc, info


class _Zero:
    """`--eval base`: a zero action, i.e. the residual arms' base alone."""

    def predict(self, obs, deterministic=True):
        return np.zeros(3, np.float32), None


def make_env(args):
    env = QuadrupedGoalEnv(action_bounds=WIDE, rich_obs=True, reward=args.reward,
                           render_mode=getattr(args, "render_mode", None),
                           **sc.env_kwargs(sc.load(getattr(args, "scenarios", sc.SCENARIOS_PATH))))
    return CommandEnv(env, args.arm, smooth=args.smooth, clone=args.clone,
                      res_scale=getattr(args, "res_scale", None))


def evaluate(model, args) -> str:
    S, env = sc.load(getattr(args, "scenarios", sc.SCENARIOS_PATH)), make_env(args)
    ids = sc.TUNE_IDS if args.split == "tune" else sc.EVAL_IDS
    reached = falls = collided = 0
    rows = []
    for i in ids:
        obs, _ = sc.reset_to(env, S, i)
        while True:
            obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
            if term or trunc:
                break
        reached, falls = reached + info["reached"], falls + (info["fell"] and not info["reached"])
        collided += info.get("collided", False)
        rows.append((i, "reached" if info["reached"] else "collided" if info.get("collided") else
                     "fell" if info["fell"] else "timeout", info["step_idx"]))
    env.close()
    if getattr(args, "outcomes", None):  # per-scenario outcomes, for paired comparisons
        with open(args.outcomes, "w") as f:
            f.write("id,outcome,steps\n" + "".join(f"{i},{o},{n}\n" for i, o, n in rows))
    return (f"reached {reached}/{len(ids)}  falls {falls}  collided {collided}  "
            f"timeouts {len(ids) - reached - falls - collided}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--clone", default=None,
                   help="clone-residual: the clone; warm: the wide squash clone; cold: the same "
                        "squash clone (for the window's anchors only, never its weights)")
    p.add_argument("--init-log-std", type=float, default=np.log(0.1), help="warm arm's std at t=0")
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--reward", choices=["linear", "deepc"], default="linear")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--smooth", type=float, default=1.0, help="low-pass on the policy output (1 = off)")
    p.add_argument("--checkpoint-freq", type=int, default=25_000)
    p.add_argument("--warmup-steps", type=int, default=0, metavar="M",
                   help="DAWN warmup (as train_panda_rl.py): M transitions of the step-0 policy "
                        "(base / clone) acting alone, kept in the replay buffer; Panda used 20000")
    p.add_argument("--warmup-sigma", type=float, default=0.0)
    p.add_argument("--critic-layernorm", action="store_true", help="DAWN critic normalization")
    p.add_argument("--res-scale", type=float, default=None,
                   help="policy output range per component (m/s, rad/s); default +-1.5/+-1.5/+-0.8")
    p.add_argument("--split", choices=["tune", "eval"], default="tune")
    p.add_argument("--out", default=None, help="default data/quadruped_<arm>_<steps//1000>k.zip")
    p.add_argument("--eval", default=None, metavar="ZIP", help="score this zip, no training")
    p.add_argument("--scenarios", default=sc.SCENARIOS_PATH,
                   help="task = this frozen set's env (e.g. data/quadruped_scenarios_obst_v2.npz)")
    p.add_argument("--outcomes", default=None, metavar="CSV", help="--eval: write per-scenario outcomes")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.arm in ("clone-residual", "warm", "cold") and not args.clone:
        p.error(f"--arm {args.arm} needs --clone")
    if args.eval:
        m = _Zero() if args.eval == "base" else load_policy(args.eval, "sac", args.device)
        print(args.eval, evaluate(m, args))
        return
    out = args.out or f"data/quadruped_{args.arm}_{args.steps // 1000}k.zip"
    stem = os.path.splitext(os.path.basename(out))[0]
    venv = DummyVecEnv([lambda: Monitor(make_env(args), filename=f"data/{stem}")])
    model = build_model("sac", venv, args.lr, args.device, args.seed, 0, 0.1,
                        critic_layernorm=args.critic_layernorm)
    if args.arm in ("residual", "clone-residual"):
        zero_init_actor(model)
    elif args.arm == "warm":
        init_actor_from_clone(model, args.clone, init_log_std=args.init_log_std, extra_inputs=N_RICH)
    if args.arm != "cold" and args.arm != "vanilla":
        print("step 0 (base):", evaluate(model, args), flush=True)
    if args.warmup_steps:
        if args.arm in ("cold", "vanilla"):
            p.error("--warmup-steps needs a prior: residual, clone-residual or warm")
        warm_env = make_env(args)
        n = seed_replay_buffer(model, warm_env, lambda o: model.predict(o, deterministic=True)[0],
                               args.warmup_steps, args.warmup_sigma, args.seed)
        warm_env.close()
        print(f"warmup: {n} transitions of the prior acting alone in the replay buffer", flush=True)
    model.learn(total_timesteps=args.steps, callback=ckpt_cb(f"data/{stem}_ckpt", args.checkpoint_freq))
    model.save(out)
    venv.close()
    for z in sorted(glob.glob(f"data/{stem}_ckpt/ckpt_*_steps.zip"), key=lambda f: int(f.split("_")[-2])):
        print(os.path.basename(z), evaluate(load_policy(z, "sac", args.device), args), flush=True)
    print("final", evaluate(model, args))


if __name__ == "__main__":
    main()
