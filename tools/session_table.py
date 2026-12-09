"""One table per session day from its records, for the analysis after the run. Run here, on the records copied
back (the day's _V2 folder and its _S5 step folder); not on the host.

    python tools/session_table.py data/lcls/2026-12-10_V2            # writes data/lcls/2026-12-10_V2/table.csv

One row per event of the day's episode logs, in time order:
- proposal: the reading (each width), the goal, the policy's action, the change asked and clipped per knob, the
  decision and what was applied, the net move, budget and step, the period since the last advance, the ledger writes
  that applied it, and from the step record of its reading: validity, the reading, the shots kept and the frames read,
  the median of every RF, XTCAV, bunch-length and beam PV over the capture, each slow PV read before it, and the time
  FWHM's mean over the kept shots of the first and second halves of the capture (whether the beam was still settling
  after a write);
- hold: the failed checks and whether they were beam-state ones, with the step record's fields;
- the episode's start, goal changes, restarts, alerts, and each run's start and stop with its reason.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np



def local(path: str, data: Path) -> Path:
    """A path recorded on the host (<records directory>/<day>/<file>: TWOBUNCH_DATA, or the repo's data/), under the
    copied-back data directory `data`, which holds the day folders."""
    return data.joinpath(*Path(path).parts[-2:])


def step_fields(path: Path) -> dict:
    """What the table keeps from a step record; empty if it wasn't copied back."""
    if not path.exists():
        return {}
    r = json.loads(path.read_text())
    out = {"valid": r["valid"], "shots": r["shots"], "kept": r["kept"], "frames": r["frames"]}
    out.update({f"read_{k}": v for k, v in (r["reading"] or {}).items()})
    for kind in ("rf", "tcav", "drift", "beam"):
        out.update({f"median {name}": s.get("median") for name, s in r.get(kind, {}).items()})
    out.update(r.get("slow", {}))
    out.update(halves(r.get("per_frame")))
    return out


def halves(per_frame: dict | None) -> dict:
    """The kept shots' mean time FWHM (px) in the first and in the second half of the capture (split at its middle in
    time); None where a half has none."""
    if not per_frame or not per_frame["timestamp"]:
        return {}
    t = np.asarray(per_frame["timestamp"])
    middle = (t[0] + t[-1]) / 2
    out = {}
    for half, inside in (("first", t < middle), ("second", t >= middle)):
        widths = [w["time_fwhm_px"] for w, rejected, i in zip(per_frame["widths"], per_frame["rejected"], inside)
                  if rejected is None and i]
        out[f"time_fwhm_{half}_px"] = float(np.mean(widths)) if widths else None
    return out


def per_knob(prefix: str, kinds: list, values) -> dict:
    return {f"{prefix}_{k}": v for k, v in zip(kinds, values or [None] * len(kinds))}


def mse_fwhm(values: dict, goal: dict) -> float | None:
    """Zihan's mse_fwhm (bo.objective's), the headline score (Ryan 12-08): the px distance of the two FWHMs from the
    goal's."""
    try:
        return float(np.hypot(values["time_fwhm_px"] - goal["time_fwhm_px"], values["energy_fwhm_px"] - goal["energy_fwhm_px"]))
    except (KeyError, TypeError):
        return None


def table(day: Path) -> list[dict]:
    data = day.parent
    ledger = [{**json.loads(line), "ledger": f.name} for f in sorted(day.glob("ledger_*.jsonl"))
              for line in f.read_text().splitlines()[1:]]
    rows = []
    for log in sorted(day.glob("episode_*.jsonl")):
        entries = [json.loads(line) for line in log.read_text().splitlines()]
        span = (entries[0]["time"], entries[-1]["time"])
        decided = {e["proposal"]: e for e in entries if "applied" in e}
        goal, record, kinds = entries[0]["goal"], entries[0]["goal_record"], entries[0]["kinds"]
        for e in entries:
            row = {"time": e["time"], "episode": log.name, "controller": entries[0].get("controller", "mbrl"),
                   "goal": goal}
            if "goal_record" in e:
                goal, record = e.get("goal_change", goal), e["goal_record"]
                row.update(event="goal" if "goal_change" not in e else "goal change", goal=goal)
            elif "made" in e:
                d = decided.get(e["proposal"], {})
                writes = [w for w in ledger if w.get("proposal") == e["proposal"] and w["state"] != "pending"
                          and span[0] <= w["time"] <= span[1]]
                row.update(event="proposal", proposal=e["proposal"], episode_step=e["episode_step"],
                           armed=e["armed"], decision=d.get("decision"), period_s=e.get("period_s"),
                           **{k: v for k, v in e["values"].items()},
                           **{f"goal_{k}": record.get(k) for k in e["values"]},
                           mse_fwhm=mse_fwhm(e["values"], record),
                           writes="; ".join(f"{w['kind']} {w['delta']:+.3f} {w['state']} ({w['ledger']} #{w['write']})"
                                            for w in writes), reading=e["reading"],
                           **per_knob("action", kinds, e["action"]), **per_knob("asked", kinds, e["asked"]),
                           **per_knob("change", kinds, e["change"]), **per_knob("applied", kinds, d.get("applied")),
                           **per_knob("net", kinds, e["net"]), **per_knob("budget", kinds, e.get("budget")),
                           **per_knob("step", kinds, e.get("step")), **step_fields(local(e["reading"], data)))
            elif "held" in e:
                row.update(event="hold", failed="; ".join(e["failed"]), beam_state=e["beam_state"],
                           beam_holds=e["beam_holds"], reading=e["held"], **step_fields(local(e["held"], data)))
            elif "run" in e:
                row.update(event=f"run {e['run']}", detail=e.get("reason") or json.dumps(e.get("schedule")))
            elif "alert" in e or "restarted" in e or "ended" in e:
                row.update(event=next(k for k in ("alert", "restarted", "ended") if k in e))
            else:
                continue                                    # a decision line: in its proposal's row
            rows.append(row)
    return sorted(rows, key=lambda r: r["time"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("day", type=Path, help="a copied-back <date>_V2 folder")
    ap.add_argument("--out", type=Path, default=None, help="default: <day>/table.csv")
    a = ap.parse_args()
    rows = table(a.day)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    out = a.out or a.day / "table.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows, {len(columns)} columns: {out}")


if __name__ == "__main__":
    main()
