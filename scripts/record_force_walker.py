"""Explainer video of the force walker: control input, internal foot forces, torque output.

    .venv/bin/python scripts/record_force_walker.py [--out data/videos/force_walker_explainer.mp4]

Left: the Go1 in MuJoCo. Blue arrow = commanded body velocity (the walker's input),
green = measured velocity, orange = each stance foot's ground reaction force f (the
walker's internal step), red = an external push. Right, live: command vs measured
velocity, vertical foot forces per leg (the trot shows as alternating diagonal pairs),
and the joint torques the walker outputs (tau = -J^T f on stance legs, joint PD on swing).
Real time, 50 fps (one frame per 20 ms command step).
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from core.video_encoding import encode_video  # noqa: E402
from quadruped.force_walker import ForceWalker  # noqa: E402
from quadruped.gait import LEGS  # noqa: E402
from quadruped.model import Go1Sim  # noqa: E402

# (start s, end s, command (vx, vy, yaw_rate), caption)
PHASES = [(0.0, 1.0, (0.0, 0.0, 0.0), "standing: command 0"),
          (1.0, 3.5, (0.5, 0.0, 0.0), "forward: vx = 0.5 m/s"),
          (3.5, 5.5, (0.3, 0.0, 0.8), "turning: vx = 0.3, yaw rate = 0.8 rad/s"),
          (5.5, 7.0, (0.0, 0.2, 0.0), "sideways: vy = 0.2 m/s"),
          (7.0, 9.0, (0.3, 0.0, 0.0), "forward 0.3 m/s, 150 N push at 7.5 s")]
PUSH = (7.5, 0.1, np.array([0.0, 150.0, 0.0]))  # start s, duration s, world force N
DT, F_SCALE, WINDOW = 0.02, 0.005, 3.0  # s per frame; m of arrow per N; s shown in the plots
BLUE, GREEN, ORANGE, RED = [0.16, 0.44, 0.84, 1], [0.1, 0.65, 0.35, 1], [0.92, 0.45, 0.1, 1], [0.85, 0.15, 0.15, 1]
LEG_COL = {"FR": "#2a78d6", "FL": "#eb6834", "RR": "#1baf7a", "RL": "#6250d6"}


def command(t):
    for a, b, c, cap in PHASES:
        if a <= t < b:
            return np.array(c, float), cap
    return np.array(PHASES[-1][2], float), PHASES[-1][3]


def arrow(scn, a, b, rgba, width=0.012):
    if scn.ngeom >= scn.maxgeom or np.linalg.norm(b - a) < 1e-3:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, a, b)
    scn.ngeom += 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/videos/force_walker_explainer.mp4")
    a = p.parse_args()

    sim = Go1Sim()
    sim.reset()
    walker = ForceWalker(sim)
    m, d = sim.model, sim.data
    ren = mujoco.Renderer(m, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.2, 135.0, -18.0

    n = round(PHASES[-1][1] / DT)
    T, CMD, VEL, FZ, TAU = [], [], [], [], []
    frames = []
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.8), dpi=100, sharex=True)
    for k in range(n):
        t = k * DT
        cmd, cap = command(t)
        push = PUSH[2] if PUSH[0] <= t < PUSH[0] + PUSH[1] else np.zeros(3)
        d.xfrc_applied[sim.trunk_id, :3] = push
        walker.step(cmd)
        v = sim.body_vel()
        T.append(t + DT); CMD.append(cmd); VEL.append(v)
        FZ.append(walker.f[:, 2].copy()); TAU.append(d.ctrl[sim.act_idx].copy())

        # --- 3-D view with arrows
        trunk = d.xpos[sim.trunk_id].copy()
        cam.lookat[:] = trunk
        ren.update_scene(d, camera=cam)
        scn = ren.scene
        yaw = sim.rpy()[2]
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        top = trunk + [0, 0, 0.12]
        arrow(scn, top, top + Rz @ np.array([cmd[0], cmd[1], 0.0]) * 0.8, BLUE, 0.016)
        arrow(scn, top, top + d.qvel[:3] * np.array([1, 1, 0]) * 0.8, GREEN, 0.012)
        for i in range(4):
            if walker.stance[i]:
                foot = d.site_xpos[sim.foot_site_ids[i]].copy()
                arrow(scn, foot, foot + walker.f[i] * F_SCALE, ORANGE, 0.010)
        if push.any():
            arrow(scn, trunk - push / np.linalg.norm(push) * 0.5, trunk, RED, 0.02)
        img = Image.fromarray(ren.render())
        draw, font = ImageDraw.Draw(img), ImageFont.load_default(size=16)
        for row, (txt, col) in enumerate((("command (input)", BLUE), ("measured velocity", GREEN),
                                          ("foot ground force f", ORANGE), ("push", RED))):
            draw.rectangle([10, 10 + 24 * row, 26, 26 + 24 * row], fill=tuple(int(255 * c) for c in col[:3]))
            draw.text((34, 9 + 24 * row), txt, fill=(240, 240, 240), font=font)
        img = np.asarray(img)

        # --- live plots
        for ax in axes:
            ax.cla()
        C, V, F, U = np.array(CMD), np.array(VEL), np.array(FZ), np.array(TAU)
        for j, (name, col) in enumerate((("vx", "#2a78d6"), ("vy", "#eb6834"), ("yaw rate", "#1baf7a"))):
            axes[0].plot(T, C[:, j], color=col, lw=2, ls="--")
            axes[0].plot(T, V[:, j], color=col, lw=1.2, label=name)
        axes[0].set_title("INPUT: command (dashed) vs measured velocity", fontsize=9, loc="left")
        axes[0].legend(fontsize=7, loc="upper left", ncol=3, frameon=False)
        axes[0].set_ylim(-0.6, 1.2)
        for i, leg in enumerate(LEGS):
            axes[1].plot(T, F[:, i], color=LEG_COL[leg], lw=1.2, label=leg)
        axes[1].set_title("INSIDE: vertical ground force per foot f_z (N), 0 = swing", fontsize=9, loc="left")
        axes[1].legend(fontsize=7, loc="upper left", ncol=4, frameon=False)
        axes[1].set_ylim(-5, 160)
        for i, leg in enumerate(LEGS):
            axes[2].plot(T, U[:, i, 2], color=LEG_COL[leg], lw=1.2, label=f"{leg} knee")
        axes[2].set_title("OUTPUT: knee joint torque (N m), one of 12 actuators", fontsize=9, loc="left")
        axes[2].legend(fontsize=7, loc="upper left", ncol=4, frameon=False)
        axes[2].set_xlim(max(0.0, t + DT - WINDOW), max(WINDOW, t + DT))
        axes[2].set_xlabel("time (s)", fontsize=8)
        for ax in axes:
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
            if PUSH[0] <= t:
                ax.axvspan(PUSH[0], PUSH[0] + PUSH[1], color="#e34948", alpha=0.25)
        fig.suptitle(f"t = {t:4.2f} s   {cap}", fontsize=10, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.canvas.draw()
        plot = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(np.hstack([img, plot[:480, :640]]))
        if sim.fell():
            print(f"fell at {t:.2f} s")
            break
    ren.close()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    encode_video(frames, a.out, fps=round(1 / DT))
    print(f"wrote {a.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
