"""The day's check before a run, from data taken in Zihan's notebook format: a folder of per-shot files
values_<time>_<k>_data.npy, each a dict of PVs with the raw OTRDMP frame. Every frame is processed as the runner does
(screen.shot: the crop, its cuts, the widths); each evaluation (one <time>) reads as the runner reads a step
(screen.reading: the log-mean of the kept shots). Then, from the evaluations:

- the response per full step (pvs.WRITE's step: 0.5 deg, 0.5 MeV, 5 MeV) of the time and energy FWHM, in goal units
  (0.05 in log10, about 12 %), by least squares on the knobs that moved. Meant for one-knob scans: on optimizer data,
  where knobs move together, the per-knob split is unreliable (2025-04-23's BO runs: L2 phase +2.2 / -2.1 per step
  here, +3.1 / -2.6 in the archive's ridge fit; L1S phase -0.1 here, -1.9 there);
- the sign of d(time FWHM)/d(L2 phase): positive on all 8 archived days; None ("not measured") unless the slope is at
  least SIGN_T standard errors from 0;
- the reading noise (shot spread / sqrt(shots)) and the share of evaluations whose time FWHM switches (shot max/min > 2);
- the step setting of the 12-08 rule: 0.5 (0.25 deg writes); 1.0 only if the L2 sign is measured, every moved phase
  changes the goal error by less than 3 units per full step and at most 20 % of evaluations switch.

Read-only: it reads files, never PVs. Checked on the archived 2025-04-23 raw files: the readings match the training
table's (lcls-mbrl ev2) to a median 1e-4 in ln over all 348 evaluations. Runs in the deploy environment:

    python tools/day_check.py DATA_DIR BACKGROUND.npy [--out day_check.json] [--plot day_check.png]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lcls_lps_deploy import pvs, screen  # noqa: E402

IMAGE = "OTRS:DMPH:695:Image:ArrayData"
UNIQUE_ID = "OTRS:DMPH:695:Image:UniqueId_RBV"
# the knobs as the archived shot table reads them: L1S and L1X readbacks, L2 setpoints
KNOBS = {"L1S_A": "ACCL:LI21:1:L1S_A", "L1S_P": "ACCL:LI21:1:L1S_P", "L1X_A": "ACCL:LI21:180:L1X_A",
         "L1X_P": "ACCL:LI21:180:L1X_P", "L2_A": "ACCL:LI22:1:ADES", "L2_P": "ACCL:LI22:1:PDES"}
GOALS = ("time_fwhm_px", "energy_fwhm_px")
GOAL_SCALE = 0.05           # log10 per goal unit (the policy's manifest)
MOVED = 1.0                 # a knob moved if its evaluations span a full step (L1X phase readbacks jitter ~0.2 deg)
RULE_GU, RULE_SWITCH = 3.0, 0.2
SIGN_T = 3.0                # the L2-phase sign counts only if its slope is this many standard errors from 0


def evaluations(folder: Path, background: np.ndarray, times=None) -> list:
    """One row per evaluation: its time, knobs (median over its shots), shots read and kept, and reading. `times`:
    only these evaluations (plan.scan passes its valid steps')."""
    files = {}
    for f in sorted(folder.rglob("values_*_data.npy")):
        m = re.match(r"values_(.+?)(?:_(\d+))?_data\.npy$", f.name)
        if m and (times is None or m.group(1) in times):
            files.setdefault(m.group(1), []).append(f)
    rows = []
    for t, fs in sorted(files.items()):
        shots = [np.load(f, allow_pickle=True).item() for f in fs]
        shots = [s for s in shots if isinstance(s, dict) and IMAGE in s]
        # the shot table's cuts: an RF readback glitch (rf_readback_zero: 0, or an amplitude below 1 MeV) and a frame
        # read twice (dup_image)
        shots = [s for s in shots if all(s.get(pv) is not None and np.ndim(s[pv]) == 0 and np.isfinite(s[pv])
                                         and (abs(s[pv]) >= 1 if k.endswith("_A") else s[pv] != 0)
                                         for k, pv in KNOBS.items())]
        ids = [s.get(UNIQUE_ID) for s in shots]
        shots = [s for i, s in enumerate(shots) if ids[i] is None or ids[i] not in ids[:i]]
        if not shots:
            continue
        per = [screen.shot(np.asarray(s[IMAGE], float).ravel(), background) for s in shots]      # flat, as the runner reads
        kept = [p["widths"] for p in per if p["rejected"] is None]
        row = {"time": t, "shots": len(per), "kept": len(kept),
               "knobs": {k: float(np.median([s[pv] for s in shots])) for k, pv in KNOBS.items()}}
        if kept:
            row["reading"] = screen.reading(kept)
            ln = np.log([w["time_fwhm_px"] for w in kept])
            row["switching"] = bool(np.exp(ln.max() - ln.min()) > 2)
            row["noise_ln"] = {g: float(np.std(np.log([w[g] for w in kept]), ddof=1) / np.sqrt(len(kept)))
                               if len(kept) > 1 else None for g in GOALS}
        rows.append(row)
    return rows


def response(rows: list) -> dict:
    """Per moved knob, the change of each goal per full step in goal units (least squares, with its standard error)."""
    good = [r for r in rows if "reading" in r]
    step = {k: pvs.WRITE[k]["step"] for k in KNOBS}
    K = np.array([[r["knobs"][k] / step[k] for k in KNOBS] for r in good])      # in full steps
    moved = [i for i, k in enumerate(KNOBS) if len(good) > 2 and np.ptp(K[:, i]) >= MOVED]
    out = {"moved": [list(KNOBS)[i] for i in moved], "per_step_gu": {}, "se_gu": {}}
    if not moved or len(good) <= len(moved) + 1:
        return out
    X = np.column_stack([np.ones(len(good)), K[:, moved] - K[:, moved].mean(0)])
    for g in GOALS:
        y = np.log10([r["reading"][g] for r in good]) / GOAL_SCALE
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        dof = max(len(y) - X.shape[1], 1)
        s2 = float(np.sum((y - X @ b) ** 2) / dof)
        se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
        out["per_step_gu"][g] = {list(KNOBS)[i]: float(b[j + 1]) for j, i in enumerate(moved)}
        out["se_gu"][g] = {list(KNOBS)[i]: float(se[j + 1]) for j, i in enumerate(moved)}
    return out


def summary(rows: list, resp: dict) -> dict:
    good = [r for r in rows if "reading" in r]
    switch = float(np.mean([r["switching"] for r in good])) if good else None
    noise = {g: float(np.median([r["noise_ln"][g] for r in good if r["noise_ln"][g] is not None]))
             for g in GOALS} if good else {}
    fitted = resp["per_step_gu"]                 # empty when there are too few evaluations for the knobs that moved
    phases = [k for k in resp["moved"] if k.endswith("_P") and fitted]
    gu = {k: sum(abs(fitted[g][k]) for g in GOALS) for k in phases}
    l2, se = fitted.get("time_fwhm_px", {}).get("L2_P"), resp["se_gu"].get("time_fwhm_px", {}).get("L2_P")
    measured = l2 is not None and se is not None and abs(l2) >= SIGN_T * se    # a sign, not noise
    if not phases:
        setting, why = 0.5, "no phase moved: keep 0.5"
    elif not measured:
        setting, why = 0.5, "the L2-phase slope is not measured (below 3 standard errors): keep 0.5"
    elif max(gu.values()) < RULE_GU and switch is not None and switch <= RULE_SWITCH:
        setting, why = 1.0, f"every moved phase < {RULE_GU} goal units per full step and {switch:.0%} switching"
    else:
        setting, why = 0.5, (f"largest phase response {max(gu.values()):.1f} goal units per full step, "
                             f"{switch:.0%} of evaluations switching")
    return {"evaluations": len(rows), "with_reading": len(good), "switching_share": switch, "reading_noise_ln": noise,
            "phase_response_gu_per_full_step": gu, "l2_phase_time_fwhm_sign_ok": bool(l2 > 0) if measured else None,
            "step_setting": setting, "why": why}


def plot(rows: list, resp: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    good = [r for r in rows if "reading" in r]
    ks = resp["moved"] or list(KNOBS)[:1]
    fig, axes = plt.subplots(1, len(ks), figsize=(4 * len(ks), 3.4), squeeze=False)
    for ax, k in zip(axes[0], ks):
        x = [r["knobs"][k] for r in good]
        for g, c in zip(GOALS, ("C0", "C3")):
            ax.semilogy(x, [r["reading"][g] for r in good], "o", color=c, ms=4, label=g)
        ax.set_xlabel(f"{k} ({pvs.WRITE[k]['unit']})"); ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("reading (px)"); axes[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder"); ap.add_argument("background")
    ap.add_argument("--out", default=""); ap.add_argument("--plot", default="")
    a = ap.parse_args()
    background = np.asarray(np.load(a.background, allow_pickle=True), float).reshape(screen.SHAPE)
    rows = evaluations(Path(a.folder), background)
    resp = response(rows)
    s = summary(rows, resp)
    for g in GOALS:
        if g in resp["per_step_gu"]:
            print(g, "per full step (goal units):",
                  {k: f"{v:+.2f} ± {resp['se_gu'][g][k]:.2f}" for k, v in resp["per_step_gu"][g].items()})
    print(json.dumps(s, indent=1))
    if a.out:
        json.dump({"summary": s, "response": resp, "evaluations": rows}, open(a.out, "w"), indent=1)
    if a.plot:
        plot(rows, resp, a.plot)


if __name__ == "__main__":
    main()
