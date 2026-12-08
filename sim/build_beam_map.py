"""Build the flight sim's beam map (sim/beam_map.npz) from the machine model the policy was trained on.

The machine model is twobunch-s2e-rl's new-frame surrogate environment (the config nf_screen_full.yaml, as the deploy
simulation runs it, rl/deploy_runner_sim.machine_env) put at named machine states (configs/rl/bmad_newframe_states.json:
the fitted E300 and E331 states and the design one). For each state, the model's screen reading (bunch spacing, drive
sigma_z, drive charge fraction, the deployed split's validity) on a grid over L1 and L2 (the surrogate's control box),
without the env's per-episode hidden offsets, calibration error or shot noise, each the mean of --repeats draws of the
flow's screen particles. The flight sim interpolates these tables; it needs no torch.

Runs in the slac-rl environment with twobunch-s2e-rl next to this repo (needs its trained surrogate and a GPU):

    PYTHONPATH=../twobunch-s2e-rl/.worktrees/es_baseline/src python sim/build_beam_map.py \\
        --s2e-rl ../twobunch-s2e-rl/.worktrees/es_baseline --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
STATES = ("E331", "E300", "golden")
KEYS = ("bunch_spacing", "drive_sigma_z", "drive_charge_fraction", "screen_valid_deployed", "screen_valid",
        "bunch_spacing_cloud", "drive_sigma_z_cloud")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2e-rl", default=str(REPO.parent / "twobunch-s2e-rl"))
    ap.add_argument("--config", default="configs/rl/newframe_2026-11-25/nf_screen_full.yaml")
    ap.add_argument("--states", nargs="*", default=list(STATES))
    ap.add_argument("--step", type=float, default=0.25, help="grid step, deg")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--repeats", type=int, default=4, help="draws of the flow's screen particles averaged")
    ap.add_argument("--out", default=str(REPO / "sim/beam_map.npz"))
    a = ap.parse_args()

    import torch
    import yaml

    s2e = Path(a.s2e_rl).resolve()
    os.chdir(s2e)                                   # the config's checkpoint and data paths are relative to it
    from twobunch_s2e_rl.rl.bmad_newframe import load_states
    from twobunch_s2e_rl.rl.deploy_runner_sim import machine_env

    cfg = yaml.safe_load(Path(a.config).read_text())
    states = load_states()
    probe = machine_env(cfg, 1, a.device, a.seed, (1.0, 1.5), 30.0)
    ci = probe._ci
    lo, hi = probe._lo[ci].cpu().numpy(), probe._hi[ci].cpu().numpy()
    l1 = np.arange(np.ceil(lo[0] / a.step) * a.step, hi[0] + 1e-9, a.step)
    l2 = np.arange(np.ceil(lo[1] / a.step) * a.step, hi[1] + 1e-9, a.step)
    grid = np.stack(np.meshgrid(l1, l2, indexing="ij"), -1).reshape(-1, 2)
    del probe
    torch.cuda.empty_cache()
    print(f"grid: L1 {l1[0]:.2f}..{l1[-1]:.2f}, L2 {l2[0]:.2f}..{l2[-1]:.2f}: {len(grid)} points", flush=True)

    env = machine_env(cfg, len(grid), a.device, a.seed, (1.0, 1.5), 30.0)
    env.reset()
    ks, controls = env._ks, set(ci.tolist())
    out = {"l1": l1, "l2": l2, "states": np.array(a.states), "keys": np.array(KEYS)}
    meta = {"config": a.config, "s2e_rl": str(s2e), "repeats": a.repeats, "seed": a.seed, "box": [lo.tolist(), hi.tolist()],
            "flow_ckpt": cfg["params"]["diff_env"]["flow_ckpt"], "states": {}}
    for name in a.states:
        st = states[name]
        ctx = env._base.clone() if hasattr(env, "_base") else env._context.clone()
        ctx = ctx.expand(len(grid), -1).clone() if ctx.dim() == 1 else ctx.clone()
        for k, v in {**st.get("knobs", {}), **st["injector"]}.items():
            j = ks.index(k)
            if j not in controls:
                ctx[:, j] = float(v)
        env._context = torch.minimum(torch.maximum(ctx, env._lo), env._hi)
        if hasattr(env, "_fo"):
            env._fo = torch.zeros_like(env._fo)
        if hasattr(env, "_scale"):
            env._scale = torch.ones_like(env._scale)
        true = torch.as_tensor(grid, dtype=torch.float32, device=env.device)
        acc = {k: [] for k in KEYS}
        with torch.no_grad():
            for r in range(a.repeats):
                torch.manual_seed(a.seed + r)
                t0 = time.time()
                obs = env._plant(true, noise=False)
                print(f"  {name} draw {r + 1}/{a.repeats}: {time.time() - t0:.1f} s", flush=True)
                for k in KEYS:
                    if k in obs:
                        acc[k].append(obs[k].detach().float().cpu().numpy())
        table = np.full((len(KEYS), len(l1), len(l2)), np.nan, np.float32)
        for i, k in enumerate(KEYS):
            if acc[k]:
                table[i] = np.mean(acc[k], 0).reshape(len(l1), len(l2))
        out[f"table_{name}"] = table
        meta["states"][name] = {k: st[k] for k in ("l1_range", "l2_range", "runs") if k in st}
        print(f"{name}: spacing {np.nanmin(table[0]) * 1e6:.0f}-{np.nanmax(table[0]) * 1e6:.0f} um, "
              f"valid (deployed) {np.nanmean(table[3] > 0.5):.2f} of the box", flush=True)
    out["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}: L1 {l1[0]:.2f}..{l1[-1]:.2f}, L2 {l2[0]:.2f}..{l2[-1]:.2f} ({len(grid)} points per state)")


if __name__ == "__main__":
    main()
