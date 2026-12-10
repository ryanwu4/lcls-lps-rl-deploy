"""The monitor notebook's views (monitor.ipynb, Ryan 12-02). Read-only: everything comes from the records directory
(session.DATA), so a second kernel can draw it while the console's kernel runs a trial. It never arms and writes
nothing to the machine; it saves only its own figures and table, under <day>_V2/plots/.

  live()             every 30 s: the status line, the newest step's figure and the convergence of the last
                     WINDOW_HOURS; saves each finished trial's figures and the table
  status()           armed or not and by whom, our net move, the running trial and its progress, the last step
  trials(...)        the plan's trials, and the one running, with their proposals (plan and episode logs)
  table(...)         one row per trial: its score (mean goal cost), the fraction within WITHIN_COST, holds, clips, ...
  convergence(...)   each goal's error, the goal cost and the net moves against proposal number: one line per trial,
                     the latest block bold, each controller's median
  blocks(...)        each block's trials joined, with the paired differences to MBRL
  hold_series(t)     a hold or a watch against time, with the charge and ops' moves of an external knob
  health(...)        charge, bunch lengths, RF readbacks, step validity and period over the session
  latest_step()      the newest step's figure (viz.step)

A return trial is scored by the goal cost (simplex.cost, the training reward's goal part) of its proposals' readings:
its mean, and the fraction of them within WITHIN_COST.
"""
from __future__ import annotations

import csv
import datetime
import json
import time
from pathlib import Path

import numpy as np

from . import advise, machine, pvs, session, simplex

CONTROLLERS = ("pretrain", "expdata", "mbrl", "bo", "simplex", "none")     # "mbrl": a policy run by that name
COLOURS = {"pretrain": "C0", "expdata": "C1", "mbrl": "C0", "bo": "C3", "simplex": "C2", "none": "0.45"}
# A flight simulation's expected score range per controller, shaded in blocks(); none yet for LCLS
EXPECTED: dict = {}
WITHIN_COST = 1.0           # a reading within this goal cost (each goal 0.05 in log10, about 12 %, at its scale)
WINDOW_HOURS = 12           # the views' default window: a night shift stays in view across midnight (12-04)
PC_PER_ELECTRON = 1.602176634e-7

_steps: dict = {}           # step records read so far, by path (they don't change once written)


# --- reading the records ---------------------------------------------------------------------------------------

def _since(since) -> datetime.datetime:
    """`since` as a datetime: None is WINDOW_HOURS ago, "all" the beginning; a date or "YYYY-MM-DD HH:MM" string."""
    if since is None:
        return datetime.datetime.now() - datetime.timedelta(hours=WINDOW_HOURS)
    if since == "all":
        return datetime.datetime.min
    if isinstance(since, datetime.datetime):
        return since
    if isinstance(since, datetime.date):
        return datetime.datetime.combine(since, datetime.time())
    return datetime.datetime.fromisoformat(since)


def _folders(kind: str, since: datetime.datetime) -> list[Path]:
    """The day folders of `kind` (V2, S5) on or after `since`'s day, oldest first."""
    out = []
    for folder in sorted(session.DATA.glob(f"*_{kind}")):
        try:
            day = datetime.date.fromisoformat(folder.name.split("_")[0])
        except ValueError:
            continue
        if day >= since.date():
            out.append(folder)
    return out


def _jsonl(path: Path) -> list[dict]:
    """A JSON-lines file's entries; a line still being written (not yet valid JSON) is left out."""
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _local(path: str) -> Path:
    """A recorded path, or the same file under DATA (records copied back from the host keep <day>/<file>)."""
    p = Path(path)
    return p if p.exists() else session.DATA.joinpath(*p.parts[-2:])


def _step(path: str) -> dict | None:
    """A step record (cached), or None if it isn't there or is still being written."""
    p = _local(path)
    if p not in _steps:
        try:
            _steps[p] = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return None
    return _steps[p]


def _goals() -> list:
    """The policy's goals in this kernel: for records whose episode log doesn't name its own."""
    return advise.policy().manifest["goals"]


def _panels(goals: list, kinds: list) -> dict:
    """The convergence panels: each goal's error, the goal cost, each knob's net move."""
    return {**{g["key"]: f"{g['key']} error (%)" for g in goals}, "cost": "goal cost",
            **{k: f"net {k} move ({pvs.WRITE[k]['unit']})" for k in kinds}}


def _episode(path: Path) -> dict:
    """An episode log: its controller and goal, proposals (with their decisions), holds, alerts and run lines."""
    entries = _jsonl(path)
    first = entries[0] if entries else {}
    goal = first.get("goal_record", {})
    kinds, goals = first.get("kinds") or advise.kinds(), first.get("goals") or _goals()     # the episode's own
    proposals, holds, runs, alerts, decided = [], [], [], 0, {}
    for e in entries[1:]:
        if "goal_change" in e:
            goal = e["goal_record"]
        elif "made" in e:
            v = e["values"]
            proposals.append({
                "n": e["proposal"], "t": datetime.datetime.fromisoformat(e["time"]), "reading": e["reading"],
                **{f"{g['key']}_px": v[g["key"]] for g in goals},
                **{f"goal_{g['key']}_px": goal[g["key"]] for g in goals},
                **{g["key"]: 100 * abs(v[g["key"]] / goal[g["key"]] - 1) for g in goals},
                "cost": simplex.cost(v, goal, goals), **dict(zip(kinds, e["net"])), "change": e["change"],
                "asked": e["asked"], "clipped": any(abs(c - a) > 1e-9 for c, a in zip(e["change"], e["asked"])),
                "period_s": e.get("period_s"), "external": e.get("external") or {}, "armed": e.get("armed")})
        elif "decision" in e and "proposal" in e:
            decided[e["proposal"]] = e["decision"]
        elif "held" in e:
            holds.append({"t": datetime.datetime.fromisoformat(e["time"]), "beam_state": e.get("beam_state"),
                          "failed": e.get("failed", [])})
        elif "alert" in e:
            alerts += 1
        elif "run" in e:
            runs.append(e)
    for p in proposals:
        p["decision"] = decided.get(p["n"])
    return {"controller": first.get("controller"), "goal": first.get("goal"), "goal_record": first.get("goal_record"),
            "kinds": kinds, "goals": goals,
            "start": datetime.datetime.fromisoformat(first["time"]) if "time" in first else None,
            "proposals": proposals, "holds": holds, "alerts": alerts, "runs": runs}


def trials(since=None, kinds=None, controller=None, goal=None, by_hand=False) -> list[dict]:
    """The trials since `since` (None: the last WINDOW_HOURS; "all"; "YYYY-MM-DD HH:MM"), oldest first: each plan-log
    line with its episode, then the trial running now if there is one (running True, from the newest episode log with
    a run started and not stopped). With `by_hand`, also the episodes no plan log names that have proposals (cycle()
    or run() by hand). Filters: `kinds` ("return", "hold", "watch"), `controller`, `goal`."""
    start = _since(since)
    out, logged, per_block = [], set(), {}
    # every day's plan logs: a kernel keeps its first day's, so a trial after midnight is in the day before's (12-04)
    for folder in _folders("V2", _since("all")):
        for plan in sorted(folder.glob("plan_*.jsonl")):
            for line in _jsonl(plan):
                per_block[line.get("block")] = per_block.get(line.get("block"), 0) + 1
                if line["episode_log"] is None:     # a trial plan.block skipped (the L2-sign guard): no episode
                    continue
                t = datetime.datetime.fromisoformat(line["time"])
                log = _local(line["episode_log"])
                logged.add(log.name)
                if t < start or not log.exists():
                    continue
                out.append({"kind": line["trial"], "time": t, "block": line.get("block"), "detune": line.get("detune"),
                            "order": line.get("order"), "stop": line["stop"], "minutes": line.get("minutes"),
                            "episode_log": str(log),
                            "running": False, **_episode(log), "controller": line["controller"],
                            "goal": line["goal"]})
    unlogged = _unlogged(start, logged, by_hand)
    out.sort(key=lambda t: t["time"])
    last = out[-1] if out else None     # a running trial has no plan line yet: its block's if next in the order
    for t in unlogged:
        if t["running"] and last and last["block"] and t["time"] >= last["time"]:
            done = per_block[last["block"]]
            if done < len(last["order"]) and last["order"][done] == t["controller"]:
                t.update(block=last["block"], detune=last["detune"], order=last["order"])
    out += [t for t in unlogged if not t["running"]]
    out.sort(key=lambda t: t["time"])
    out += [t for t in unlogged if t["running"]]
    return [t for t in out if (kinds is None or t["kind"] in kinds) and (controller is None or t["controller"] ==
            controller) and (goal is None or t["goal"] == goal)]


def _unlogged(start: datetime.datetime, logged: set, by_hand: bool) -> list[dict]:
    """The episode logs since `start` in no plan log: the newest if its last run started and hasn't stopped (the trial
    running now); with `by_hand`, also every other one with proposals (a return trial if it had no run)."""
    logs = [log for folder in _folders("V2", start) for log in sorted(folder.glob("episode_*.jsonl"))]
    out = []
    for log in logs if by_hand else logs[-1:]:
        if log.name in logged:
            continue
        e = _episode(log)
        running = log == logs[-1] and bool(e["runs"]) and e["runs"][-1].get("run") == "started"
        if not running and not (by_hand and e["proposals"] and e["start"] >= start):
            continue
        run = next((r for r in reversed(e["runs"]) if r.get("run") == "started"), {})
        kind = "return" if run.get("schedule") or not run else ("hold" if run.get("armed") else "watch")
        out.append({"kind": kind, "time": e["start"], "block": None, "detune": None, "order": None,
                    "stop": e["runs"][-1].get("reason") if e["runs"] else None, "minutes": run.get("minutes"),
                    "planned": sum(n for _, n in run.get("schedule") or []) or None,
                    "episode_log": str(log), "running": running, **e})
    return out


# --- tables -------------------------------------------------------------------------------------------------------

def score(trial: dict) -> dict:
    """A trial's numbers: the mean goal cost over its proposals' readings, the fraction within WITHIN_COST, the first
    reading's cost, each goal's mean error (%), holds, alerts, clipped proposals, median step period."""
    p = trial["proposals"]
    cost = np.array([q["cost"] for q in p])
    periods = [q["period_s"] for q in p if q["period_s"]]
    return {"proposals": len(p), "start": float(cost[0]) if len(p) else None,
            "mean": float(cost.mean()) if len(p) else None,
            "within": float(np.mean(cost <= WITHIN_COST)) if len(p) else None,
            **{f"{g['key']}_pct": float(np.mean([q[g["key"]] for q in p])) if len(p) else None
               for g in trial.get("goals") or _goals()},
            "holds": len(trial["holds"]), "alerts": trial["alerts"], "clipped": sum(q["clipped"] for q in p),
            "period_s": float(np.median(periods)) if periods else None}


def table(trial_list: list[dict] | None = None, since=None, path: Path | None = None, show: bool = True) -> list[dict]:
    """One row per trial (the last WINDOW_HOURS' by default), printed (unless not `show`); written as CSV to `path`
    if given. Returns the rows."""
    rows = []
    for t in trial_list if trial_list is not None else trials(since):
        d = t.get("detune") or {}
        rows.append({"time": t["time"].strftime("%m-%d %H:%M") if t["time"] else "", "kind": t["kind"],
                     "controller": t["controller"], "goal": t["goal"], "block": t.get("block") or "",
                     "detune": " ".join(f"{k} {v:+.2f}" for k, v in d.items()), **score(t),
                     "stop": "running" if t["running"] else t["stop"]})
    if path is not None:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["time"])
            w.writeheader()
            w.writerows(rows)
    if not show:
        return rows
    print(f"{'time':11} {'kind':6} {'ctrl':7} {'goal':8} {'n':>3} {'start':>6} {'mean':>6} {'within':>6} "
          f"{'holds':>5} {'clip':>4} {'period':>6}  stop; detune")
    for r in rows:
        num = lambda v, f: "" if v is None else format(v, f)   # noqa: E731
        print(f"{r['time']:11} {r['kind']:6} {r['controller']:7} {str(r['goal'])[:8]:8} {r['proposals']:3d} "
              f"{num(r['start'], '6.2f')} {num(r['mean'], '6.2f')} {num(r['within'], '6.2f')} "
              f"{r['holds']:5d} {r['clipped']:4d} {num(r['period_s'], '6.1f')}  {r['stop']}; {r['detune']}")
    return rows


# --- figures ------------------------------------------------------------------------------------------------------

def _block_key(trial: dict) -> str | None:
    """A return trial's block: the plan's block id, or (for records from before block ids) its detune and order."""
    if trial.get("block"):
        return trial["block"]
    return json.dumps([trial.get("detune"), trial.get("order")], sort_keys=True) if trial.get("detune") else None


def _latest_block(trial_list: list[dict]) -> set:
    """The episode logs of the newest block's trials, and of the trial running now."""
    bold = {t["episode_log"] for t in trial_list if t["running"]}
    keys = [_block_key(t) for t in trial_list if _block_key(t)]
    if keys:
        bold |= {t["episode_log"] for t in trial_list if _block_key(t) == keys[-1]}
    elif trial_list:
        bold.add(trial_list[-1]["episode_log"])
    return bold


def convergence(trial_list: list[dict] | None = None, show=("goals", "cost", "moves"), since=None, controller=None,
                goal=None):
    """Each trial's goal errors, goal cost and net moves against proposal number: the return trials of the last
    WINDOW_HOURS by default (and the one running), faded, the latest block's bold, each controller's median (over 2 or
    more trials) dashed. `show`: any of "goals" (each goal's error), a goal's key, "cost", "moves" (each knob's net
    move) or a knob. Returns the figure."""
    import matplotlib.pyplot as plt

    if trial_list is None:
        trial_list = trials(since, kinds=("return",), controller=controller, goal=goal)
    goals, kinds = (trial_list[0]["goals"], trial_list[0]["kinds"]) if trial_list else (_goals(), advise.kinds())
    groups = {"goals": [g["key"] for g in goals], "moves": kinds}
    panels = [k for s in show for k in groups.get(s, (s,))]
    names = _panels(goals, kinds)
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.3 * len(panels) + 0.6), sharex=True, squeeze=False)
    _draw_panels(axes[:, 0], panels, names, trial_list, _latest_block(trial_list))
    axes[-1, 0].set_xlabel("proposal")
    _legend(axes[0, 0], trial_list, 8)
    window = f" since {_since(since):%m-%d %H:%M}" if since else f" in the last {WINDOW_HOURS} h"
    axes[0, 0].set_title(f"{len(trial_list)} trials{window}", fontsize=9)
    fig.tight_layout()
    return fig


def _draw_panels(axes, panels: list, names: dict, trial_list: list[dict], bold: set) -> None:
    """Each panel's key against proposal, one line a trial in its controller's colour: bold (with markers) the
    trials in `bold`, the others faded; each controller's median over 2 or more trials dashed."""
    for ax, key in zip(axes, panels):
        by = {}
        for t in trial_list:
            n = [p["n"] for p in t["proposals"]]
            y = [p.get(key, np.nan) for p in t["proposals"]]
            strong = t["episode_log"] in bold
            ax.plot(n, y, color=COLOURS.get(t["controller"], "k"), lw=2.2 if strong else 0.9,
                    alpha=1.0 if strong else 0.3, marker="o" if strong else None, ms=3)
            by.setdefault(t["controller"], []).append(dict(zip(n, y)))
        for c, curves in by.items():
            if len(curves) < 2:
                continue
            ns = sorted({k for cv in curves for k in cv})
            med = [np.median([cv[k] for cv in curves if k in cv]) for k in ns]
            ax.plot(ns, med, color=COLOURS.get(c, "k"), lw=2.0, ls="--")
        if key == "cost":
            ax.axhline(WITHIN_COST, color="0.6", lw=0.8, ls=":")
        if key in pvs.WRITE:
            ax.axhline(0, color="0.6", lw=0.8)
        ax.set_ylabel(names.get(key, key))


def _legend(ax, trial_list: list[dict], size: float, bold_label: str = "latest block", ncol: int | None = None) -> None:
    import matplotlib.pyplot as plt

    handles = [plt.Line2D([], [], color=COLOURS[c], lw=2, label=c) for c in CONTROLLERS
               if any(t["controller"] == c for t in trial_list)]
    handles += [plt.Line2D([], [], color="k", lw=2, ls="--", label="median"),
                plt.Line2D([], [], color="k", lw=2.2, marker="o", ms=3, label=bold_label)]
    ax.legend(handles=handles, fontsize=size, ncol=ncol or len(handles), loc="upper right")


def _blocks(trial_list: list[dict]) -> dict:
    """The finished return trials by block (a plan block's id; else the same detune and order), oldest first."""
    out = {}
    for t in trial_list:
        if t["kind"] == "return" and not t["running"] and _block_key(t):
            out.setdefault(_block_key(t), {})[t["controller"]] = t
    return out


def blocks(trial_list: list[dict] | None = None, since=None):
    """Each block's trials, scored (mean goal cost), joined by a line; each controller's expected range shaded where
    EXPECTED has one; in the title, the median paired difference to MBRL and how often MBRL did better. Returns the
    figure."""
    import matplotlib.pyplot as plt

    groups = _blocks(trial_list if trial_list is not None else trials(since, kinds=("return",)))
    present = [c for c in CONTROLLERS if any(c in g for g in groups.values())]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, c in enumerate(present):
        if c in EXPECTED:
            ax.fill_between([i - 0.3, i + 0.3], *EXPECTED[c], color=COLOURS[c], alpha=0.12, lw=0)
    for g in groups.values():
        xs = [i for i, c in enumerate(present) if c in g]
        ys = [score(g[present[i]])["mean"] for i in xs]
        ax.plot(xs, ys, color="0.6", lw=0.8)
        for x, y in zip(xs, ys):
            ax.plot(x, y, "o", color=COLOURS[present[x]], ms=6)
    notes = []
    ref = next((c for c in ("pretrain", "mbrl") if c in present), None)     # the others against the default policy
    for c in present:
        if c == ref or ref is None:
            continue
        diffs = [score(g[c])["mean"] - score(g[ref])["mean"] for g in groups.values() if c in g and ref in g]
        if diffs:
            notes.append(f"{c} - {ref}: median {np.median(diffs):+.2f}, {ref} better in "
                         f"{sum(d > 0 for d in diffs)} of {len(diffs)}")
    ax.set_xticks(range(len(present)), present)
    ax.set_ylabel("mean goal cost over the trial")
    ax.set_title(f"{len(groups)} blocks" + ("; shaded: the simulation's range" if EXPECTED else "") + "\n" +
                 "\n".join(notes), fontsize=9)
    fig.tight_layout()
    return fig


def hold_series(trial: dict):
    """A hold or a watch against minutes from its start: each goal's width with its goal (holds marked), our net
    moves, the charge, and ops' moves of a knob armed as external. Returns the figure."""
    import matplotlib.pyplot as plt

    p = trial["proposals"]
    t0 = trial["start"] or (p[0]["t"] if p else datetime.datetime.now())
    m = [(q["t"] - t0).total_seconds() / 60 for q in p]
    steps = [_step(q["reading"]) for q in p]
    charge = [PC_PER_ELECTRON * s["beam"][pvs.MONITOR["charge"]]["median"]
              if s and s.get("beam", {}).get(pvs.MONITOR["charge"], {}).get("median") is not None else np.nan
              for s in steps]
    external = {k: [q["external"].get(k, np.nan) for q in p] for k in {k for q in p for k in q["external"]}}
    goals = trial.get("goals") or _goals()
    panels = [g["key"] for g in goals] + ["moves", "charge"] + (["external"] if external else [])
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.0 * len(panels) + 0.6), sharex=True, squeeze=False)
    colour = COLOURS.get(trial["controller"], "k")
    for ax, key in zip(axes[:, 0], panels):
        if key == "moves":
            for k in trial.get("kinds", advise.kinds()):
                ax.plot(m, [q.get(k, np.nan) for q in p], lw=1.5, label=k)
            ax.legend(fontsize=8, ncol=3)
            ax.set_ylabel("our net move")
        elif key == "charge":
            ax.plot(m, charge, "o-", color="0.3", ms=3, lw=1)
            ax.set_ylabel("charge (pC)")
        elif key == "external":
            for k, v in external.items():
                ax.plot(m, v, lw=1.2, label=k)
            ax.legend(fontsize=8)
            ax.set_ylabel("ops' move since ours")
        else:
            ax.plot(m, [q[f"{key}_px"] for q in p], "o-", color=colour, ms=3, lw=1)
            ax.plot(m, [q[f"goal_{key}_px"] for q in p], color="k", lw=1, ls="--")
            ax.set_ylabel(key)
        for h in trial["holds"]:
            ax.axvline((h["t"] - t0).total_seconds() / 60, color="r" if h["beam_state"] else "0.7", lw=0.6, alpha=0.6)
    axes[-1, 0].set_xlabel("minutes from the start")
    axes[0, 0].set_title(f"{trial['kind']} {trial['controller']} on goal {trial['goal']}, {t0:%m-%d %H:%M}"
                         f"{' (running)' if trial['running'] else ''}; holds marked (red: beam state)", fontsize=9)
    fig.tight_layout()
    return fig


def _step_files(since: datetime.datetime) -> list[tuple[datetime.datetime, Path]]:
    out = []
    for folder in _folders("S5", since):
        day = datetime.date.fromisoformat(folder.name.split("_")[0])
        for f in sorted(folder.glob("step_*.json")):
            t = datetime.datetime.combine(day, datetime.datetime.strptime(f.stem.split("_")[1], "%H%M%S").time())
            if t >= since:
                out.append((t, f))
    return out


def health(since=None, hours: float | None = None):
    """Over the session (the last WINDOW_HOURS, `since`, or the last `hours`), from each step's record: the charge,
    BC1 and BC2 bunch length (percent from their medians), the RF readbacks (each minus its median), and each step's
    validity and period; the trials shaded by controller. Returns the figure."""
    import matplotlib.pyplot as plt

    start = datetime.datetime.now() - datetime.timedelta(hours=hours) if hours else _since(since)
    files = _step_files(start)
    t = [f[0] for f in files]
    rec = [_step(str(f[1])) for f in files]

    def med(section, name):
        return np.array([r.get(section, {}).get(name, {}).get("median") if r else None for r in rec], float)

    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(t, PC_PER_ELECTRON * med("beam", pvs.MONITOR["charge"]), ".-", color="0.3", ms=3, lw=0.8)
    axes[0].set_ylabel("charge (pC)")
    for key, style in (("BC1 bunch length", "C0"), ("BC2 bunch length", "C1")):
        v = med("drift", pvs.MONITOR[key])
        axes[1].plot(t, 100 * (v / np.nanmedian(v) - 1) if np.isfinite(v).any() else v, ".-", color=style, ms=3,
                     lw=0.8, label=key)
    axes[1].legend(fontsize=8)
    axes[1].set_ylabel("bunch length,\n% from median")
    for kind, name in pvs.MONITOR["RF readbacks"].items():
        v = med("rf", name)
        if np.isfinite(v).any():
            axes[2].plot(t, v - np.nanmedian(v), ".-", ms=3, lw=0.8, label=f"{kind} ({pvs.WRITE[kind]['unit']})")
    axes[2].legend(fontsize=7, ncol=3)
    axes[2].set_ylabel("RF readback\nminus its median")
    valid = [1 if r and r.get("valid") else 0 for r in rec]
    axes[3].plot(t, valid, "|", color="k", ms=8)
    axes[3].set_yticks([0, 1], ["invalid", "valid"])
    period = axes[3].twinx()
    period.plot(t[1:], [(b - a).total_seconds() for a, b in zip(t, t[1:])], ".", color="C2", ms=3)
    period.set_ylabel("step period (s)", color="C2")
    for tr in trials(start):
        end = tr["proposals"][-1]["t"] if tr["proposals"] else tr["time"]
        for ax in axes:
            ax.axvspan(tr["start"] or tr["time"], end, color=COLOURS.get(tr["controller"], "0.8"), alpha=0.08, lw=0)
    axes[0].set_title(f"{len(files)} steps since {start:%m-%d %H:%M}; trials shaded by controller", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _newest_step():
    """The newest step: its time, path, record, the kept crops' median and the capture's updates, from its record and
    .npz; None if there is none. A step still being saved (its record first, then the .npz of all its frames, a few
    seconds) is passed over for the one before it."""
    for t, path in reversed(_step_files(_since("all"))[-3:]):
        try:
            record = json.loads(path.read_text())
            with np.load(path.with_suffix(".npz")) as saved:
                medians = {"kept": saved["median_kept"]} if "median_kept" in saved else {}
                updates = [machine.Update(str(n), int(i), float(ts), float(v)) for n, i, ts, v in
                           zip(saved["update_name"], saved["update_pulse_id"], saved["update_timestamp"],
                               saved["update_value"])]
        except Exception:               # not all there yet: empty or partly written (EOFError, BadZipFile, ...)
            continue
        return t, path, record, medians, updates
    return None


def latest_step():
    """The newest step's figure (viz.step, as r.show() draws it); None if there is none."""
    from . import viz

    newest = _newest_step()
    if newest is None:
        return None
    t, path, record, medians, updates = newest
    fig = viz.step(record, medians, updates)
    fig.suptitle(f"{path.name}, {t:%H:%M:%S}: {'valid' if record.get('valid') else 'invalid'}", fontsize=9)
    return fig


def dashboard():
    """One screen for live() (Ryan 12-09). Left: the running trial (or the last one) bold, with its block's other
    trials faded (12-10: a running trial is its block's if it is the next in the block's order; a hold, a watch or a
    trial by hand: itself alone), against proposal: the goal cost and each goal's error, and each knob's net move.
    Right: the newest step's panels (viz.step_panels: the kept crops' median, the widths, the RF readbacks, the bunch
    lengths), titled with its reading. A step that can't be read yet is noted there and retried at the next refresh.
    Returns the figure."""
    import matplotlib.pyplot as plt
    from . import viz

    fig = plt.figure(figsize=(16, 8))
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.15, left=0.05, right=0.99, top=0.9, bottom=0.07)
    left = outer[0].subgridspec(1, 2, wspace=0.35)
    tl = trials(kinds=None, by_hand=True)
    current = tl[-1] if tl else None
    key = _block_key(current) if current else None
    shown = [t for t in tl if _block_key(t) == key] if key else [current] if current else []
    goals, kinds = (current["goals"], current["kinds"]) if current else (_goals(), advise.kinds())
    names = _panels(goals, kinds)
    first = ["cost", *[g["key"] for g in goals]]
    a = [fig.add_subplot(c) for c in left[0].subgridspec(len(first), 1, hspace=0.12)]
    b = [fig.add_subplot(c) for c in left[1].subgridspec(len(kinds), 1, hspace=0.12)]
    bold = {current["episode_log"]} if current else set()
    _draw_panels(a, first, names, shown, bold)
    _draw_panels(b, kinds, names, shown, bold)
    for column in (a, b):
        for ax in column[:-1]:
            ax.tick_params(labelbottom=False)
        column[-1].set_xlabel("proposal")
    if current:
        _legend(a[0], shown, 6.5, "running" if current["running"] else "last", ncol=3)
        a[0].set_title(f"{current['kind']} {current['controller']} on {current['goal']}"
                       + (f", with its block's {len(shown) - 1} other trials" if len(shown) > 1 else ""),
                       fontsize=9, loc="left")
    else:
        a[0].set_title("no trial yet", fontsize=9, loc="left")
    right = outer[1].subgridspec(3, 2, height_ratios=[1.3, 1, 1], hspace=0.55, wspace=0.25)
    axes = [fig.add_subplot(right[0, 0]), fig.add_subplot(right[0, 1]), fig.add_subplot(right[1, :]),
            fig.add_subplot(right[2, :])]
    try:
        newest = _newest_step()
    except Exception as err:            # noted, and the trial panels still drawn
        newest = None
        print(f"the newest step: {type(err).__name__}: {err} (retried at the next refresh)")
    if newest is None:
        axes[0].set_title("no step to show yet", fontsize=9)
    else:
        t, path, record, medians, updates = newest
        title = viz.step_panels(*axes, record, medians, updates, legend_size=6)
        for ax in axes[2:]:
            ax.title.set_fontsize(6.5)
        fig.suptitle(f"newest step {path.name}, {t:%H:%M:%S}: {title}".replace("\n", "; "), fontsize=9, x=0.74)
    return fig


# --- status and the live view -----------------------------------------------------------------------------------

def status() -> str:
    """One line: who has the write lock and since when, our net move against the budget (from its ledger), the trial
    running and how far it is, holds in a row, and how long ago the last step was saved."""
    parts = []
    lock = session.DATA / "armed.lock"
    try:
        held = json.loads(lock.read_text()) if lock.exists() else None
    except (OSError, json.JSONDecodeError):            # being written or removed just now
        held = None
    if held:
        parts.append(f"armed by {held['name']} since {held['time'][11:16]}")
        ledger = _local(held["ledger"])
        if ledger.exists():
            lines = _jsonl(ledger)
            write = lines[0].get("write", {}) if lines else {}
            net = {k: sum(e["delta"] for e in lines[1:] if e.get("kind") == k and e.get("state") == "done")
                   for k in write}
            parts.append("net " + ", ".join(f"{k} {net[k]:+.2f}/{write[k]['budget']:g}" for k in write))
    else:
        parts.append("not armed")
    running = trials(kinds=None)
    running = running[-1] if running and running[-1]["running"] else None
    if running:
        n = len(running["proposals"])
        trailing = 0
        for h in reversed(running["holds"]):
            if running["proposals"] and h["t"] < running["proposals"][-1]["t"]:
                break
            trailing += 1
        if running.get("planned"):
            progress = f"proposal {n} of {running['planned']}"
        else:
            elapsed = (datetime.datetime.now() - running["start"]).total_seconds() / 60 if running["start"] else 0
            progress = f"{elapsed:.0f} of {running['minutes'] or '?'} min, {n} proposals"
        parts.append(f"running: {running['kind']} {running['controller']} on {running['goal']}, {progress}, "
                     f"{trailing} holds in a row")
    else:
        parts.append("no trial running")
    files = _step_files(_since("all"))
    if files:
        ago = time.time() - files[-1][1].stat().st_mtime
        last = _step(str(files[-1][1]))
        state = "being saved" if last is None else "valid" if last.get("valid") else "invalid"
        parts.append(f"last step {ago:.0f} s ago ({state})")
    line = " | ".join(parts)
    print(line)
    return line


def save_finished(since=None) -> list[Path]:
    """Saves each finished trial's figures (its convergence; a hold's or watch's series), each finished block's
    comparison and the table (trials.csv) under <day>_V2/plots/, unless saved already. Returns the files written."""
    import matplotlib.pyplot as plt

    written = []
    trial_list = trials(since)
    for t in trial_list:
        if t["running"] or not t["proposals"]:
            continue
        folder = Path(t["episode_log"]).parent / "plots"
        folder.mkdir(exist_ok=True)
        stem = f"{t['time']:%H%M%S}_{t['kind']}_{t['controller']}"
        for name, draw in ((f"{stem}.png", lambda: convergence([t])),
                           *(((f"{stem}_series.png", lambda: hold_series(t)),) if t["kind"] != "return" else ())):
            if not (folder / name).exists():
                fig = draw()
                fig.savefig(folder / name, dpi=110)
                plt.close(fig)
                written.append(folder / name)
    for group in _blocks(trial_list).values():
        trial = next(iter(group.values()))
        if not trial.get("block") or not trial.get("order") or len(group) < len(trial["order"]):
            continue                    # a block still running, or one from before blocks had ids
        name = Path(trial["episode_log"]).parent / "plots" / f"block_{trial['block'].replace(':', '')}.png"
        if not name.exists():
            fig = blocks(list(group.values()))
            fig.savefig(name, dpi=110)
            plt.close(fig)
            written.append(name)
    if trial_list:
        folder = Path(trial_list[-1]["episode_log"]).parent / "plots"
        folder.mkdir(exist_ok=True)
        table(trial_list, path=folder / "trials.csv", show=False)
    return written


def live(every_s: float = 5, save: bool = True, iterations: int | None = None) -> None:
    """Redraws every `every_s` until the kernel is interrupted (or for `iterations`): the status line and one
    screen-sized figure (dashboard(): the running trial with its block, the newest step); with `save`, the finished
    trials' figures and the table (save_finished). The other views (convergence(), latest_step(), blocks(), ...) are
    their own calls."""
    import matplotlib.pyplot as plt
    from IPython.display import clear_output, display

    n = 0
    try:
        while iterations is None or n < iterations:
            n += 1
            clear_output(wait=True)
            for name, draw in (("status", status), ("the dashboard", dashboard),
                               *((("saving", save_finished),) if save else ())):
                try:                    # a file caught mid-write, say: note it and go on; the next refresh retries
                    out = draw()
                except Exception as err:
                    print(f"{name}: {type(err).__name__}: {err} (retried at the next refresh)")
                    continue
                if hasattr(out, "savefig"):
                    display(out)
                    plt.close(out)
            if iterations is None or n < iterations:
                time.sleep(every_s)
    except KeyboardInterrupt:
        print("monitor stopped")
