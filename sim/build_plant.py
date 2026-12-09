"""Build the flight sim's placeholder plant (sim/plant.json) and its PVs' starting values (sim/pv_values.json).

The plant is a linear one per training day, as lcls-mbrl's training env's LinearPlant (lcls_rl/env.py):
    ln w = b0 + sum over the knobs of J (knob - k0) / step
- J: the day's shrunk slopes, d ln width per knob step (analysis/out/a8b_slopes.npz, Jshrunk: day x knob x width);
- k0 and b0: the day's median knobs and median ln widths over its evaluations (analysis/out/ev2.pkl);
- the steps: 0.5 MeV, 0.5 deg, 0.5 MeV, 0.5 deg, 5 MeV, 0.5 deg (the manifest's action steps).
The PV values are the medians of Zihan's 2026-03-23 BO run's snapshots (data/raw/20260323_LPS_NC_HXR) for every PV in
pvs.READ they recorded; the rest are stand-ins, marked. The XTCAV's DMP0 and notebook names read None that day and
are left out: the sim doesn't serve them.

Runs in lcls-mbrl's slac-rl environment (pandas, for ev2.pkl), with lcls-mbrl next to this repo or at LCLS_MBRL:

    python sim/build_plant.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from lcls_lps_deploy import pvs  # noqa: E402

LCLS = Path(os.environ.get("LCLS_MBRL", REPO.parent / "lcls-mbrl"))
KNOBS = ["l1s_amp_mev", "l1s_phase_deg", "l1x_amp_mev", "l1x_phase_deg", "l2_amp_mev", "l2_phase_deg"]
WIDTHS = ["time_fwhm_px", "energy_fwhm_px", "time_rms_px", "energy_rms_px"]
EV = ["lx_fwhm", "ly_fwhm", "lx_rms", "ly_rms"]
STEP = [0.5, 0.5, 0.5, 0.5, 5.0, 0.5]
STAND_IN = {"TCAV:DMPH:360:0:FB_FAST_AACTCUHBR": 50.0, "TCAV:DMPH:360:0:FB_FAST_PACTCUHBR": 80.0,
            "ACCL:LI21:180:L1X_ADES": 18.6, "ACCL:LI21:180:L1X_PDES": -165.0, "BPMS:IN20:731:X": 0.0,
            "BPMS:LI21:233:X": 0.0, "BPMS:LTUH:250:X": 0.0, "BCS:IN20:1:BEAMPERM": 1.0}
FROM = {"ACCL:LI21:1:L1S_ADES": "ACCL:LI21:1:L1S_ADES:SETDATA_0", "ACCL:LI21:1:L1S_PDES": "ACCL:LI21:1:L1S_PDES:SETDATA_0"}
LEFT_OUT = ["TCAV:DMP0:360:0:FB_FAST_AACTCUHBR", "TCAV:DMP0:360:0:FB_FAST_PACTCUHBR", "TCAV:DMPH:360:0:AACTCUHBR",
            "TCAV:DMPH:360:0:PACTCUHBR",
            "OTRS:DMPH:695:Image:TimeStampStr", "OTRS:DMPH:695:RESOLUTION.EGU", "PATT:SYS1:1:NSECHSTBR", "PATT:SYS1:1:SECHSTBR"]


def plant() -> dict:
    z = np.load(LCLS / "analysis/out/a8b_slopes.npz", allow_pickle=True)
    ev = pd.read_pickle(LCLS / "analysis/out/ev2.pkl")
    days = {}
    for i, day in enumerate(str(s) for s in z["shifts"]):
        d = ev[ev["shift"] == day]
        days[day] = {"J": np.round(z["Jshrunk"][i], 5).tolist(), "k0": [float(d[k].median()) for k in KNOBS],
                     "b0": [float(d[c].median()) for c in EV], "evaluations": int(len(d))}
    return {"about": "Per-day linear plants for the flight sim (sim/build_plant.py): ln w = b0 + J^T ((knob - k0) / "
                     "step), J[knob][width] in ln width per knob step.", "knobs": KNOBS, "widths": WIDTHS,
            "step": STEP, "days": days}


def pv_values() -> dict:
    run = LCLS / "data/raw/20260323_LPS_NC_HXR/Data/lps/xopt/2_mse_lat"
    shots = [np.load(p, allow_pickle=True).item() for p in sorted(run.glob("*_[1-5]_data.npy"))]
    out = {}
    for name in pvs.READ:
        if name == pvs.CAMERA or name in LEFT_OUT:
            continue
        key = FROM.get(name, name)
        recorded = [float(s[key]) for s in shots if s.get(key) is not None and np.ndim(s[key]) == 0]
        if recorded:
            out[name] = {"value": float(np.median(recorded)), "from": "2026-03-23" + (f" ({key})" if key != name else "")}
        else:
            out[name] = {"value": STAND_IN[name], "from": "stand-in"}
    return {"about": "Starting values of the PVs the package reads, for the flight sim (sim/build_plant.py): the medians "
                     "of Zihan's 2026-03-23 BO run's snapshots, and stand-ins where it recorded none (marked).",
            "left_out": LEFT_OUT, "pvs": out}


def main():
    (REPO / "sim/plant.json").write_text(json.dumps(plant(), indent=1) + "\n")
    (REPO / "sim/pv_values.json").write_text(json.dumps(pv_values(), indent=1) + "\n")
    print(f"{REPO / 'sim/plant.json'}, {REPO / 'sim/pv_values.json'}")


if __name__ == "__main__":
    main()
