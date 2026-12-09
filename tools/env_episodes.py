"""Episodes of the LCLS training env (lcls-mbrl lcls_rl/env.py, LclsDeltaEnv) for a policy's directory: the reference
tests/test_controller.py checks controller.py's inputs against. Per episode: its goal, readings, actions, changes,
inputs, budget and step setting, as the FACET exporter wrote them (twobunch-s2e-rl deploy_export). The training side's
exporter should write these itself; until it does, this script does. Runs in the slac-rl environment with lcls-mbrl next
to this repo (or at LCLS_MBRL; the env needs torch and its data), on the CPU:

    python tools/env_episodes.py policies/lcls_smoke_linear_6knob

The env runs its linear plant (analysis/out/a8b_slopes.npz) with its own session logic: the budget partly used before arm
(net since arm, which the runner clips against), declined proposals (action and change 0), goal changes mid-episode and
held readings. The actions mix the policy's own (a numpy forward pass of its weights), random ones and full-scale runs,
which a budget cut to 0.3 of the env's draw clips in half the episodes. Per step it records the goal, so the test can
replay goal changes with set_goal(); episodes with a reading the runner would hold before a proposal are left out (the
runner doesn't advance on those, the env does).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("LCLS_MBRL", str(REPO.parent / "lcls-mbrl")))
from lcls_rl.env import LclsDeltaEnv  # noqa: E402


def forward(manifest, w, x):
    h = (x - w["obs_mean"]) / np.sqrt(w["obs_var"] + 1e-5)
    for layer in manifest["network"]:
        if layer["type"] == "linear":
            h = w[layer["weight"]] @ h + w[layer["bias"]]
        elif layer["type"] == "elu":
            h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        elif layer["type"] == "layernorm":
            h = (h - h.mean()) / np.sqrt(h.var() + layer["eps"]) * w[layer["weight"]] + w[layer["bias"]]
        elif layer["type"] == "tanh":
            h = np.tanh(h)
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    m = json.loads((a.policy / "policy.json").read_text())
    with np.load(a.policy / "weights.npz") as f:
        w = {k: f[k].astype(float) for k in f.files}
    T = m["episode_length"]
    # one step longer than recorded, so the env doesn't reset itself inside the record
    env = LclsDeltaEnv(a.episodes, device="cpu", seed=a.seed, plant="linear", controls=m["controls"],
                       goals=[g["key"] for g in m["goals"]], history=m["history"], episode_length=T + 1)
    obs = env.reset()
    env.budget[1::2] = env.budget[1::2] * 0.3
    env.net0 = torch.maximum(torch.minimum(env.net0, env.budget), -env.budget); env.cmd_change = env.net0.clone()
    rng = np.random.default_rng(a.seed)
    inputs, readings, actions, changes = [obs.numpy()], [np.exp(env.reading.numpy())], [], []
    goals, held = [np.exp(env.goal_ln.numpy())], []
    for t in range(T):
        held.append(env._invalid(env.reading).numpy().copy())
        act = np.stack([forward(m, w, x) for x in inputs[-1].astype(float)])
        if t // 5 % 3 == 1:
            act = rng.uniform(-1, 1, act.shape)
        elif t // 5 % 3 == 2:
            act = np.sign(rng.uniform(-1, 1, act.shape))
        before = env.cmd_change.numpy().copy()
        obs, _, _, _ = env.step(torch.tensor(act, dtype=torch.float32))
        actions.append(env.last_action.numpy().copy())         # as the env fed it back: 0 if it declined
        changes.append(env.cmd_change.numpy() - before)
        inputs.append(obs.numpy())
        readings.append(np.exp(env.reading.numpy()))
        goals.append(np.exp(env.goal_ln.numpy()))
    out, k = {}, 0
    for i in range(a.episodes):
        if any(h[i] for h in held):
            continue
        out.update({f"goals_{k}": np.array([g[i] for g in goals]), f"readings_{k}": np.array([r[i] for r in readings]),
                    f"actions_{k}": np.array([x[i] for x in actions]), f"changes_{k}": np.array([c[i] for c in changes]),
                    f"inputs_{k}": np.array([x[i] for x in inputs]), f"budget_{k}": env.budget[i].numpy(),
                    f"net0_{k}": env.net0[i].numpy(), f"step_scale_{k}": env.ss[i].numpy()})
        k += 1
    np.savez_compressed(a.policy / "episodes.npz", **out)
    print(f"{k} of {a.episodes} episodes of {T} steps (the others had a held reading): {a.policy / 'episodes.npz'}")


if __name__ == "__main__":
    main()
