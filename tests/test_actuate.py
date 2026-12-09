"""The write path (actuate.py), on the soft IOC. They run only where the soft IOC's data are (conftest.py).

The soft IOC writes the RF setpoints with every frame it publishes (their recorded values), like a feedback writing
them, and keeps them once its replay has ended. Each test puts them back.
"""
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import epics
import pytest

from conftest import N_FRAMES, REPO, needs_lcls
from lcls_lps_deploy import actuate, machine, pvs, session

SETPOINTS = [w["pv"] for w in pvs.WRITE.values()]
PHASES = ["L1S_P", "L1X_P", "L2_P"]


@pytest.fixture
def fresh(replay, tmp_path, monkeypatch):
    """The soft IOC once its replay has ended, so the setpoints are still; records under tmp_path; a 1 s quiet check.
    Puts every setpoint back afterwards."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    monkeypatch.setattr(actuate, "QUIET_S", 1.0)
    replay()
    time.sleep(0.2 * N_FRAMES + 0.5)            # its frames at 5 Hz, the setpoints written with each
    start = {n: machine.get(n) for n in SETPOINTS}
    yield start
    actuate.disarm()
    for name, value in start.items():
        epics.caput(name, value, wait=True)


@pytest.fixture
def armed(fresh):
    first = actuate.arm("test")
    yield fresh, Path(actuate.state()["ledger"]), first


def lines(ledger):
    return [json.loads(line) for line in ledger.read_text().splitlines()]


def subprocess_python(code, data):
    """Run `code` in a fresh process on the same soft IOC, with records under `data`."""
    setup = (f"from pathlib import Path; from lcls_lps_deploy import actuate, session; "
             f"session.DATA = Path({str(data)!r}); actuate.QUIET_S = 1.0; ")
    return subprocess.run([sys.executable, "-c", setup + code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(REPO)})


@needs_lcls
def test_arm_refused_while_the_setpoints_move(replay, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "DATA", tmp_path)
    monkeypatch.setattr(actuate, "QUIET_S", 1.0)
    replay()                                    # publishing: the setpoints are written at 5 Hz
    with pytest.raises(RuntimeError, match="a feedback is on"):
        actuate.arm("test")
    assert not actuate.lock_path().exists() and actuate.state() == {"armed": False, "lock": None}


@needs_lcls
def test_moves(armed):
    start, ledger, first = armed
    assert first["start"] == start and first["armed"] == "test" and first["kinds"] == list(pvs.WRITE)
    assert first["write"] == {k: {"step": w["step"], "budget": w["budget"]} for k, w in pvs.WRITE.items()}
    assert json.loads(actuate.lock_path().read_text())["ledger"] == str(ledger)
    p = actuate.move("L1S_P", 0.25)
    a = actuate.move("L2_A", -5.0)
    now = {n: machine.get(n) for n in SETPOINTS}
    assert now[pvs.WRITE["L1S_P"]["pv"]] == pytest.approx(start[pvs.WRITE["L1S_P"]["pv"]] + 0.25, abs=1e-9)
    assert now[pvs.WRITE["L2_A"]["pv"]] == pytest.approx(start[pvs.WRITE["L2_A"]["pv"]] - 5.0, abs=1e-9)
    assert all(now[n] == start[n] for n in SETPOINTS if n not in (pvs.WRITE["L1S_P"]["pv"], pvs.WRITE["L2_A"]["pv"]))
    written = lines(ledger)[1:]
    assert [(e["write"], e["kind"], e["state"]) for e in written] == [
        (1, "L1S_P", "pending"), (1, "L1S_P", "done"), (2, "L2_A", "pending"), (2, "L2_A", "done")]
    assert p == written[1] and a == written[3] and p["undo"] is None
    assert p["before"] == {pvs.WRITE["L1S_P"]["pv"]: start[pvs.WRITE["L1S_P"]["pv"]]}
    assert actuate.state()["net"] == {**{k: 0.0 for k in pvs.WRITE}, "L1S_P": 0.25, "L2_A": -5.0}
    assert actuate.state()["pending"] == [] and time.time() - actuate.written_at < 5


@needs_lcls
def test_budget_is_arms_second_argument_as_at_facet(fresh):
    """arm(name, budget): FACET's order, the kinds last (by keyword)."""
    first = actuate.arm("test", {"L1S_P": 0.5})
    assert first["kinds"] == list(pvs.WRITE) and first["write"]["L1S_P"]["budget"] == 0.5


@needs_lcls
def test_a_phases_only_session(fresh):
    """Armed with the three phases (a phases-only policy's kinds): only their setpoints are read, checked quiet and
    ledgered; an amplitude move is refused; undo_all() reverses the phases."""
    start = fresh
    first = actuate.arm("test", kinds=PHASES)
    assert set(first["start"]) == {pvs.WRITE[k]["pv"] for k in PHASES} and first["kinds"] == PHASES
    with pytest.raises(ValueError, match="isn't armed"):
        actuate.move("L1S_A", 0.1)
    actuate.disarm()
    with pytest.raises(ValueError, match="armed kinds"):
        actuate.arm("test", kinds=PHASES, budget={"L2_A": 10.0})
    actuate.arm("test", kinds=PHASES)
    actuate.move("L1X_P", -0.5)
    assert actuate.state()["net"] == {"L1S_P": 0.0, "L1X_P": -0.5, "L2_P": 0.0}
    assert [e["state"] for e in actuate.undo_all()] == ["done"]
    assert {n: machine.get(n) for n in SETPOINTS} == start


@needs_lcls
def test_session_settings(fresh):
    """arm() takes the session's budget and step setting: the largest write is the 1x step times the setting, the net
    move stays within the budget, and both are in the ledger's first line. A setting outside pvs.STEP_SCALE (for an
    amplitude pvs.AMPLITUDE_STEP_SCALE), or an
    unknown kind, is refused. A session armed smaller can't undo a larger one's writes, and says how large to arm."""
    with pytest.raises(ValueError, match="outside"):
        actuate.arm("test", step_scale={"L2_P": 1.6})
    with pytest.raises(ValueError, match="outside"):
        actuate.arm("test", step_scale={"L2_P": 0.1})             # a phase: 0.3 at least; an amplitude: 0.1
    with pytest.raises(ValueError, match="kinds"):
        actuate.arm("test", budget={"l1s_phase_deg": 1.0})
    first = actuate.arm("test", budget={"L1S_P": 0.5}, step_scale={"L2_P": 1.5, "L1X_A": 0.3})
    assert first["write"]["L1S_P"] == {"step": 0.5, "budget": 0.5}
    assert first["write"]["L2_P"] == {"step": pytest.approx(0.75), "budget": pvs.WRITE["L2_P"]["budget"]}
    assert first["write"]["L1X_A"]["step"] == pytest.approx(0.15)
    assert first["step_scale"]["L2_P"] == 1.5 and actuate.state()["write"] == first["write"]
    actuate.move("L2_P", 0.75)
    with pytest.raises(ValueError, match="one step"):
        actuate.move("L1X_A", 0.16)
    actuate.move("L1S_P", 0.25)
    actuate.move("L1S_P", 0.25)
    with pytest.raises(ValueError, match="budget"):
        actuate.move("L1S_P", 0.01)
    ledger = Path(actuate.state()["ledger"])
    actuate._session = None                     # the session dies; a new one at the default limits takes over
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    actuate.lock_path().write_text(json.dumps({**json.loads(actuate.lock_path().read_text()), "pid": dead.pid}))
    actuate.arm("undo")
    with pytest.raises(ValueError, match="arm with at least its kinds and limits"):
        actuate.undo_all(ledger)                # the two L1S writes reversed, then L2's 0.75 is over 0.5
    actuate.disarm()
    actuate.arm("undo", step_scale={"L2_P": 1.5})
    assert len(actuate.undo_all(ledger)) == 1


@needs_lcls
def test_refusals(armed):
    start, ledger, _ = armed
    with pytest.raises(ValueError, match="one step"):
        actuate.move("L1S_P", 0.51)
    with pytest.raises(ValueError, match="one step"):
        actuate.move("L2_A", -5.1)
    for _ in range(2):
        actuate.move("L1S_A", -0.5)             # the budget: 1.0 MeV
    with pytest.raises(ValueError, match="budget"):
        actuate.move("L1S_A", -0.01)
    actuate.move("L1S_A", 0.5)                  # back towards the start is within it
    assert actuate.state()["net"]["L1S_A"] == -0.5
    actuate.disarm()
    with pytest.raises(RuntimeError, match="not armed"):
        actuate.move("L1S_A", 0.1)
    assert sum(e["state"] == "done" for e in lines(ledger)[1:]) == 3           # nothing written by the refusals


@needs_lcls
def test_moved_elsewhere(armed):
    """A setpoint changed since this session's last write (a feedback back on, or ops): the next move refuses and
    disarms, and undo_all() won't undo that write."""
    start, ledger, _ = armed
    name = pvs.WRITE["L2_P"]["pv"]
    actuate.move("L2_P", 0.25)
    epics.caput(name, start[name] + 0.4, wait=True)
    with pytest.raises(RuntimeError, match="something else moved"):
        actuate.move("L2_P", 0.25)
    assert actuate.state()["armed"] is False
    actuate.arm("test")
    with pytest.raises(RuntimeError, match="can't be undone"):
        actuate.undo_all(ledger)


@needs_lcls
def test_a_write_that_doesnt_take(armed, monkeypatch):
    """A setpoint that doesn't read back what was written (here: written 0.1 off): the write is "mismatch", the session
    disarms, and the ledger shows what it read."""
    start, ledger, _ = armed
    put = actuate.put_setpoint
    monkeypatch.setattr(actuate, "put_setpoint", lambda target: put({n: v + 0.1 for n, v in target.items()}))
    with pytest.raises(RuntimeError, match="disarmed"):
        actuate.move("L1X_P", 0.5)
    assert lines(ledger)[-1]["state"] == "mismatch" and actuate.state()["armed"] is False


@needs_lcls
def test_lock(armed, tmp_path):
    """While this process is armed, another can't arm; once it is gone, its lock can be taken over."""
    result = subprocess_python("actuate.arm('other')", tmp_path)
    assert result.returncode != 0 and "armed by test" in result.stderr


@needs_lcls
def test_undo_all_from_a_fresh_process(armed, tmp_path):
    """The session dies after three writes: a fresh process takes over its lock and undoes them, newest first; a second
    undo_all() finds nothing left to do."""
    start, ledger, _ = armed
    actuate.move("L1S_P", 0.5)
    actuate.move("L1S_P", 0.5)
    actuate.move("L2_A", -5.0)
    actuate._session = None                     # this process forgets it was armed, as if it had died
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    held = json.loads(actuate.lock_path().read_text())
    actuate.lock_path().write_text(json.dumps({**held, "pid": dead.pid}))
    result = subprocess_python(f"actuate.arm('undo'); print(len(actuate.undo_all({str(ledger)!r}))); "
                               f"print(len(actuate.undo_all({str(ledger)!r}))); actuate.disarm()", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "taking over the lock test left" in result.stdout and result.stdout.split()[-2:] == ["3", "0"]
    now = {n: machine.get(n) for n in SETPOINTS}
    assert all(abs(now[n] - start[n]) < 1e-9 for n in SETPOINTS)
    [undo_ledger] = [p for p in ledger.parent.glob("ledger_*.jsonl") if p != ledger]
    undone = [e for e in lines(undo_ledger)[1:] if e["state"] == "done"]
    assert [(e["kind"], e["delta"], e["undo"]["write"]) for e in undone] == [("L2_A", 5.0, 3), ("L1S_P", -0.5, 2),
                                                                            ("L1S_P", -0.5, 1)]
    sent = [datetime.datetime.fromisoformat(e["time"]) for e in lines(undo_ledger)[1:] if e["state"] == "pending"]
    assert all((b - a).total_seconds() >= actuate.UNDO_PAUSE_S for a, b in zip(sent, sent[1:]))      # paced


@needs_lcls
def test_staircase(armed):
    """The write session's staircase on L2 phase with a 0.5 deg budget: two steps up, the third refused, two back
    down."""
    start, ledger, _ = armed
    actuate.disarm()
    actuate.arm("test", budget={"L2_P": 0.5})
    summary = session.staircase("L2_P", 0.25, 2, hold_s=0.5)
    assert "budget" in summary["refused"]
    assert [m["delta"] for m in summary["moves"]] == [0.25, 0.25, -0.25, -0.25]
    name = pvs.WRITE["L2_P"]["pv"]
    for m in summary["moves"]:
        assert abs(m["hold_after"][name] - m["hold_before"][name] - m["delta"]) < 1e-9
    assert machine.get(name) == pytest.approx(start[name], abs=1e-9)
    [record] = session.DATA.glob("*_V2/staircase_L2_P_*.json")
    assert json.loads(record.read_text()) == json.loads(json.dumps(summary))
    assert record.with_suffix(".npz").exists()


@needs_lcls
def test_external_arms_while_moving(replay, tmp_path, monkeypatch):
    """arm(external=[...]): the external kinds' feedback check is skipped, so it arms while only they move."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    monkeypatch.setattr(actuate, "QUIET_S", 1.0)
    replay()                                    # publishing: every setpoint is written at 5 Hz
    first = actuate.arm("test", kinds=["L2_P"], external=["L2_P"])
    assert first["external"] == ["L2_P"] and actuate.state()["external"] == ["L2_P"]
    actuate.disarm()
    with pytest.raises(ValueError, match="armed kinds"):
        actuate.arm("test", kinds=["L2_P"], external=["L1S_P"])


@needs_lcls
def test_external_moves_logged_and_kept(fresh):
    """With L2 phase external, ops' change between our writes is logged as an external line (no write number) and the
    next move goes on from it; the budget counts only our moves; undo_all reverses only ours, so ops' change stays."""
    start = fresh
    name = pvs.WRITE["L2_P"]["pv"]
    actuate.arm("test", external=["L2_P"])
    actuate.move("L2_P", 0.25)
    epics.caput(name, machine.get(name) + 0.2, wait=True)          # ops detune L2 by 0.2 deg
    assert actuate.external_moves()["L2_P"] == pytest.approx(0.2, abs=1e-9)
    actuate.move("L2_P", 0.25)
    ledger = Path(actuate.state()["ledger"])
    external = [e for e in lines(ledger)[1:] if e["state"] == "external"]
    assert len(external) == 1 and external[0]["write"] is None and external[0]["kind"] == "L2_P"
    assert machine.get(name) == pytest.approx(start[name] + 0.7, abs=1e-9)
    assert actuate.state()["net"]["L2_P"] == pytest.approx(0.5) and actuate.external_moves()["L2_P"] == pytest.approx(0)
    assert [e["state"] for e in actuate.undo_all()] == ["done", "done"]
    assert machine.get(name) == pytest.approx(start[name] + 0.2, abs=1e-9)
    assert actuate.state()["net"]["L2_P"] == pytest.approx(0.0, abs=1e-9)
