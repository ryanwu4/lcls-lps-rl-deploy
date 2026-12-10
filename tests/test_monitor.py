"""monitor.py, the monitor notebook's views: trials, scores and figures read back from the records the console's calls
write (advise's episode logs and plan's lines, made here unarmed with stand-in readings); the write lock's status; the
newest step's figure and the session's health from a real step on the soft IOC."""
import datetime
import itertools
import json
import time

import matplotlib
import numpy as np
import pytest

from conftest import BACKGROUND, needs_lcls
from test_advise import clean, fake, feed  # noqa: F401 (clean: autouse)
from lcls_lps_deploy import acquire, advise, bo, monitor, plan, pvs, session, simplex

matplotlib.use("Agg")
READINGS = {"mbrl": [48.0, 44.0, 41.0], "bo": [52.0, 50.0, 46.0], "none": [55.0, 55.0, 55.0]}


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(plan, "_log_path", None)
    monkeypatch.setattr(monitor, "_steps", {})
    monkeypatch.setattr(advise, "_arm_point", lambda: {w["pv"]: 0.0 for w in pvs.WRITE.values()})   # unarmed
    monkeypatch.setattr(bo, "candidates", lambda bounds, rows, settings: [dict(rows[-1]) for _ in range(3)])


def block(monkeypatch):
    """Goal A at 40 px, then a block of three return trials (MBRL, BO, no action; 3 proposals each at READINGS), run
    unarmed and logged by plan._trial as plan.block logs them; then a one-minute watch."""
    feed(monkeypatch, *[fake(40.0) for _ in range(3)], *[fake(s) for c in READINGS for s in READINGS[c]],
         *[fake(42.0) for _ in range(10)])
    for _ in range(3):
        advise.step(None)
    advise.record_goal("A")
    for c in READINGS:
        advise.use_goal("A", c)
        log = str(advise._episode["log"])
        stop = advise.run(None, schedule=[("A", 3)])
        plan._trial("return", "A", c, log, stop, detune={"L1S_P": 0.5, "L2_P": -0.75}, order=list(READINGS),
                    block="2026-12-10T14:00:00")
        advise.end_episode()
    clock = itertools.count(time.time(), 10.0)           # 10 s a call: a few steps in the watch's minute (from now:
                                                         # date.today() reads this clock too)
    monkeypatch.setattr(advise.time, "time", lambda: next(clock))
    plan.watch(None, "A", "mbrl", minutes=1)


def test_trials_scores_and_figures(monkeypatch, capsys):
    """The block's trials come back in order with their proposals; each is scored by its readings' goal cost (mean,
    fraction within WITHIN_COST); the figures draw; finished trials' figures, the block's comparison and the table are
    saved once."""
    block(monkeypatch)
    tr = monitor.trials()
    assert [(t["kind"], t["controller"]) for t in tr] == [("return", "mbrl"), ("return", "bo"), ("return", "none"),
                                                         ("watch", "mbrl")]
    goals = advise.policy().manifest["goals"]
    goal = advise._goals()["A"]
    assert [p["time_fwhm_px"] for p in tr[0]["proposals"]] == pytest.approx([20.0, 10.0, 2.5])     # % error
    costs = [[simplex.cost(fake(s).record["reading"], goal, goals) for s in READINGS[c]] for c in READINGS]
    scores = [monitor.score(t) for t in tr[:3]]
    assert [s["mean"] for s in scores] == pytest.approx([np.mean(c) for c in costs])
    assert [s["within"] for s in scores] == pytest.approx([np.mean(np.array(c) <= monitor.WITHIN_COST) for c in costs])
    assert len(monitor.table(tr)) == 4 and "watch" in capsys.readouterr().out
    assert len(monitor.convergence().axes) == 2 + 1 + 6 and len(monitor.convergence(show=["cost"]).axes) == 1
    assert len(monitor.convergence(controller="bo").axes[0].lines) >= 1
    diff = scores[1]["mean"] - scores[0]["mean"]
    assert f"bo - mbrl: median {diff:+.2f}, mbrl better in 1 of 1" in monitor.blocks().axes[0].get_title()
    assert monitor.hold_series(tr[3]).axes
    written = monitor.save_finished()
    assert sorted(p.name for p in written) == sorted(
        [f"{t['time']:%H%M%S}_{t['kind']}_{t['controller']}.png" for t in tr] +
        [f"{tr[3]['time']:%H%M%S}_watch_mbrl_series.png", "block_2026-12-10T140000.png"])
    assert monitor.save_finished() == [] and (written[0].parent / "trials.csv").exists()


def test_dashboard_is_the_running_trial_its_block_and_the_newest_step(monkeypatch):
    """dashboard() (Ryan 12-09: one screen): the last trial bold with its block's other trials faded (the watch: itself),
    its goal cost, goal errors and each knob's net move; the newest step's four panels, or a note when there is none.
    A running trial has no plan-log line yet: it is drawn with its block if it is the block's next trial (12-10: the
    block's other trials were gone while it ran), else alone (Ryan 12-10: only the block's, not every earlier trial)."""
    block(monkeypatch)
    n_goals, n_kinds = len(advise.policy().manifest["goals"]), len(advise.kinds())
    fig = monitor.dashboard()
    assert len(fig.axes) == 1 + n_goals + n_kinds + 4
    assert fig.axes[0].get_title(loc="left") == "watch mbrl on A"
    assert "no step to show yet" in [ax.get_title() for ax in fig.axes]
    feed(monkeypatch, *[fake(s) for s in (50.0, 48.0, 46.0, 45.0, 44.0)])
    advise.use_goal("A", "none")                           # the next block's first trial, logged
    log = str(advise._episode["log"])
    stop = advise.run(None, schedule=[("A", 3)])
    plan._trial("return", "A", "none", log, stop, detune={"L1S_P": 0.5, "L2_P": -0.75}, order=["none", "bo"],
                block="2026-12-10T15:00:00")
    advise.end_episode()
    advise.use_goal("A", "bo")                             # its second, running: one proposal so far
    advise._log({"run": "started", "schedule": [["A", 32]], "armed": True, "minutes": None, "retries": 20})
    advise.step(None)
    advise.propose()
    cost = monitor.dashboard().axes[0]
    assert cost.get_title(loc="left") == "return bo on A, with its block's 1 other trials"
    assert [line.get_linewidth() for line in cost.lines[:2]] == [0.9, 2.2]    # the running one bold
    assert len(cost.lines) == 2 + 1                        # the two trials and the WITHIN_COST line
    plan_log = next(session.DATA.glob("*_V2/plan_*.jsonl"))    # had the block's order been none, mbrl, bo: alone
    lines = [json.loads(line) for line in plan_log.read_text().splitlines()]
    plan_log.write_text("".join(json.dumps({**line, "order": ["none", "mbrl", "bo"]} if line.get("block") ==
                                           "2026-12-10T15:00:00" else line) + "\n" for line in lines))
    assert monitor.dashboard().axes[0].get_title(loc="left") == "return bo on A"


def test_dashboard_shows_a_trial_by_hand_alone(monkeypatch):
    """Trials by hand (cycle() or run() from the console, no plan-log line) stay on the dashboard after they stop
    (12-10: each was gone once its run stopped), each alone; trials() lists them only with by_hand."""
    feed(monkeypatch, *[fake(40.0) for _ in range(3)], *[fake(s) for s in READINGS["mbrl"]],
         *[fake(s) for s in READINGS["bo"]])
    for _ in range(3):
        advise.step(None)
    advise.record_goal("A")
    advise.use_goal("A", "pretrain")
    for _ in range(3):
        advise.cycle(None)                                # unarmed: nothing asked
    advise.end_episode()
    advise.use_goal("A", "expdata")
    advise.run(None, schedule=[("A", 3)])
    advise.end_episode()
    cost = monitor.dashboard().axes[0]
    assert cost.get_title(loc="left") == "return expdata on A"
    assert [line.get_linewidth() for line in cost.lines[:1]] == [2.2]
    assert monitor.trials() == []
    assert [(t["kind"], t["controller"], t["stop"]) for t in monitor.trials(by_hand=True)] == [
        ("return", "pretrain", None), ("return", "expdata", "the end of the schedule")]


def test_trials_read_their_own_goals(monkeypatch):
    """A trial's goals and knobs come from its episode log, not from the policy this kernel would load (the monitor runs
    in its own kernel, with the module's default policy)."""
    block(monkeypatch)
    first = json.loads(open(monitor.trials()[0]["episode_log"]).readline())
    assert first["goals"] == advise.policy().manifest["goals"] and first["kinds"] == advise.kinds()
    monkeypatch.setattr(monitor, "_goals", lambda: [{"key": "time_rms_px", "transform": "log10", "scale": 1.0}])
    t = monitor.trials()[0]
    assert t["goals"] == first["goals"] and "time_fwhm_px_pct" in monitor.score(t)


def test_trials_after_midnight(monkeypatch):
    """A kernel keeps its first day's plan log, so trials after midnight are logged in the day before's folder: they
    are found. By default only the last WINDOW_HOURS' trials are listed, and a logged trial older than that is not
    taken for a running one."""
    block(monkeypatch)
    plan_log = next(session.DATA.glob("*_V2/plan_*.jsonl"))
    yesterday = session.DATA / f"{datetime.date.today() - datetime.timedelta(days=1)}_V2"
    yesterday.mkdir()
    lines = [json.loads(line) for line in plan_log.read_text().splitlines()]
    lines[0]["time"] = (datetime.datetime.now() - datetime.timedelta(hours=monitor.WINDOW_HOURS + 1)).isoformat()
    (yesterday / plan_log.name).write_text("".join(json.dumps(line) + "\n" for line in lines))
    plan_log.unlink()
    assert [(t["kind"], t["controller"]) for t in monitor.trials()] == [("return", "bo"), ("return", "none"),
                                                                       ("watch", "mbrl")]
    assert len(monitor.trials(since="all")) == 4


def test_a_skipped_trial_is_left_out(monkeypatch):
    """plan.block logs a trial the L2-sign guard skipped with no episode log: the views go on without it."""
    block(monkeypatch)
    plan._trial("return", "A", "mbrl", None, "skipped: the L2-phase sign", order=list(READINGS), block="2026-12-10T15:00:00")
    assert [t["controller"] for t in monitor.trials(kinds=("return",))] == list(READINGS)
    monitor.dashboard()

def test_running_trial_and_status(monkeypatch, tmp_path):
    """The trial running now (a run started, not in a plan log) is the last of trials(), with its planned proposals;
    status() names it and the write lock's holder and net move."""
    feed(monkeypatch, *[fake(40.0) for _ in range(4)])
    for _ in range(3):
        advise.step(None)
    advise.record_goal("A")
    advise.use_goal("A", "bo")
    advise._log({"run": "started", "schedule": [["A", 32]], "armed": True, "minutes": None, "retries": 20})
    advise.step(None)
    advise.propose()
    running = monitor.trials()[-1]
    assert running["running"] and running["kind"] == "return" and running["planned"] == 32
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("\n".join(json.dumps(e) for e in [
        {"write": {"L1S_P": {"step": 0.5, "budget": 2.0}, "L2_A": {"step": 5.0, "budget": 20.0}}},
        {"write": 1, "kind": "L1S_P", "delta": 0.5, "state": "pending"},
        {"write": 1, "kind": "L1S_P", "delta": 0.5, "state": "done"},
        {"write": 2, "kind": "L2_A", "delta": -5.0, "state": "done"}]) + "\n")
    (tmp_path / "armed.lock").write_text(json.dumps({"name": "Crew", "time": "2026-12-10T14:02:00",
                                                    "ledger": str(ledger)}))
    line = monitor.status()
    assert "armed by Crew since 14:02" in line and "net L1S_P +0.50/2, L2_A -5.00/20" in line
    assert "running: return bo on A, proposal 1 of 32, 0 holds in a row" in line


def test_live_goes_on_past_a_failed_view(monkeypatch, capsys):
    """A step that can't be read in live() (a file caught mid-write, say) is noted and the dashboard still draws; the
    next refresh tries it again."""
    def caught_mid_write():
        raise EOFError("No data left in file")
    monkeypatch.setattr(monitor, "_newest_step", caught_mid_write)
    shown = []
    monkeypatch.setattr("IPython.display.display", lambda fig: shown.append(fig))
    monitor.live(every_s=0, iterations=2, save=False)
    out = capsys.readouterr().out
    assert out.count("the newest step: EOFError: No data left in file (retried at the next refresh)") == 2
    assert len(shown) == 2 and "no trial running" in out


@needs_lcls
def test_latest_step_and_health(replay, monkeypatch):
    """A real step on the soft IOC: the newest step's figure is viz.step's, from its record and .npz; health() draws
    the session's panels from the step records."""
    monkeypatch.setattr(acquire, "EVERY_S", 0.25)
    replay()
    session.step(session.load_background(BACKGROUND))
    fig = monitor.latest_step()
    assert fig is not None and "step_" in fig._suptitle.get_text()
    newest = sorted(session.DATA.glob("*_S5/step_*.json"))[-1]
    saving = newest.with_name("step_235959.json")            # a later step still being saved: its .npz still empty
    saving.write_text(newest.read_text())
    saving.with_suffix(".npz").write_bytes(b"")
    assert newest.name in monitor.latest_step()._suptitle.get_text()
    assert "being saved" not in monitor.status()
    assert len(monitor.health().axes) >= 4
