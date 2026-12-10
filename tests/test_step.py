"""step() and the session's PV and camera checks on the soft IOC, which serves the 2026-03-23 shots with the PVs recorded
with each (conftest.py). They run only where those data are."""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from conftest import BACKGROUND, LABEL, NOT_SERVED, TCAV_STAND_IN, background, needs_lcls, served, snapshots
from test_actuate import armed, fresh  # noqa: F401 (fixtures)
from lcls_lps_deploy import acquire, actuate, advise, machine, pvs, screen, session

EVERY_S = 0.25          # the soft IOC publishes at 5 Hz


@pytest.fixture
def records(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "DATA", tmp_path)
    monkeypatch.setattr(actuate, "written_at", 0.0)
    return tmp_path


def zihans() -> session.Background:
    return session.load_background(BACKGROUND)


@needs_lcls
def test_step(replay, records):
    """A step reads the frames the IOC published until 5 pass the shot cuts, and its reading, checks and counts are
    read_step's of exactly those frames; each RF, XTCAV, bunch-length and beam PV's summary holds the values served with
    them; the PVs not served are listed as missing; the slow PVs are read once; the .npz keeps every raw frame."""
    published = [np.asarray(s[pvs.CAMERA], np.int16) for s in snapshots()]
    replay()
    r = session.step(zihans(), shots=5, every_s=EVERY_S)
    rec = r.record
    saved = np.load(r.path.replace(".json", ".npz"))
    index = [next(i for i, a in enumerate(published) if np.array_equal(f, a)) for f in saved["frames"]]
    expected = screen.read_step([published[i] for i in index], background(), 5)
    assert rec["reading"] == pytest.approx(expected.reading) and rec["kept"] == len(expected.kept) == 5
    assert rec["checks"] == {**expected.checks, "XTCAV on": True} and rec["valid"]
    assert rec["frames"] == len(index) and index == sorted(set(index))
    assert rec["rejected"] == {k: v for k, v in Counter(s["rejected"] for s in expected.shots).items() if k}
    assert rec["missing_pvs"] == [n for n in NOT_SERVED if n in acquire.MONITORED] == []     # the two old XTCAV names:
                                                                                            # shot labels only
    values = [served(s) for s in snapshots()]
    for name in ("ACCL:LI22:1:PDES", "ACCL:LI21:1:L1S_P", "BLEN:LI24:886:BIMAXCUHBR", "TORO:CLTH:108:TMIT"):
        section = "rf" if name.startswith("ACCL") else "drift" if name.startswith("BLEN") else "beam"
        assert min(v[name] for v in values) <= rec[section][name]["median"] <= max(v[name] for v in values)
    assert rec["tcav"][pvs.TCAV_AMPLITUDES[0]]["median"] == TCAV_STAND_IN[pvs.TCAV_AMPLITUDES[0]]
    assert rec["slow"]["FBCK:FB04:LG01:S5DES"] == values[0]["FBCK:FB04:LG01:S5DES"]
    assert rec["per_frame"]["rejected"] == [s["rejected"] for s in expected.shots]
    np.testing.assert_allclose(saved["median_kept"], expected.median)
    assert json.loads(open(r.path).read())["valid"]
    # every frame also in Zihan's notebook format, labelled with the PVs read right after it (pvs.SNAPSHOT)
    shots = sorted(Path(r.path).parent.joinpath("shots").glob("values_*_data.npy"),
                   key=lambda f: int(f.name.split("_")[-2]))
    files = [np.load(f, allow_pickle=True).item() for f in shots]
    assert len(files) == rec["frames"] and all(np.array_equal(d[pvs.CAMERA], f) for d, f in zip(files, saved["frames"]))
    assert all(set(d) == {*LABEL, pvs.CAMERA} for d in files)
    assert set(rec["per_frame"]["label"][0]) == set(LABEL)
    assert all(min(v[name] for v in values) <= d[name] <= max(v[name] for v in values) for d in files
               for name in ("ACCL:LI22:1:PDES", "ACCL:LI21:1:L1S_P"))


@needs_lcls
def test_scan(armed, monkeypatch):     # noqa: F811
    """plan.scan(): a step at the arm point and after each move (here +-0.3 deg in 0.15 deg: 7 steps), the setpoints
    back at the arm point after, and the day check on the scan's own shots: 7 evaluations, the scanned knob moved."""
    from conftest import FULL_LABEL
    from lcls_lps_deploy import plan
    start, _, _ = armed
    monkeypatch.setattr(pvs, "SNAPSHOT", FULL_LABEL)
    monkeypatch.setattr(acquire, "EVERY_S", EVERY_S)
    # one shot a step: once its replay has ended the IOC serves one frame, so a step of more shots is invalid and left
    # out of the day check (as a stopped camera's would be); a full step (0.5 deg) or more counts as moved
    path = plan.scan(zihans(), span=0.3, step=0.15, shots=1)
    out = json.loads(path.read_text())
    assert out["summary"]["evaluations"] == 7 and out["response"]["moved"] == ["L2_P"]
    assert all(abs(machine.get(n) - start[n]) < 1e-9 for n in start)


@needs_lcls
def test_day_check_reads_our_steps(replay, records, monkeypatch):
    """With the full label (every number pvs.SNAPSHOT names), a step's shot files read in tools/day_check.py as one
    evaluation with the step's own reading: our records and Zihan's go through the same tools."""
    import importlib.util
    from conftest import FULL_LABEL
    monkeypatch.setattr(pvs, "SNAPSHOT", FULL_LABEL)
    replay()
    r = session.step(zihans(), shots=3, every_s=EVERY_S)
    spec = importlib.util.spec_from_file_location("day_check", Path(__file__).parents[1] / "tools" / "day_check.py")
    day_check = importlib.util.module_from_spec(spec); spec.loader.exec_module(day_check)
    rows = day_check.evaluations(Path(r.path).parent / "shots", background())
    assert len(rows) == 1 and rows[0]["kept"] == r.record["kept"]
    assert rows[0]["reading"] == pytest.approx(r.record["reading"])


@needs_lcls
@pytest.mark.parametrize("mode, failed", [
    ("nobeam", ["5 shots kept", "beam: peak >= 400 in most frames"]),
    ("edge", ["5 shots kept", "beam off the screen edges in most frames"])])
def test_step_without_a_reading(replay, records, mode, failed):
    """Dark frames, or the beam moved onto the screen's edge: after 3 x 5 reads too few shots are kept (none dark; a
    rolled frame or two may keep its beam inside), and the checks say why."""
    replay(mode)
    rec = session.step(zihans(), shots=5, every_s=EVERY_S).record
    assert [k for k, ok in rec["checks"].items() if not ok] == failed and not rec["valid"]
    assert rec["frames"] == 15 and rec["kept"] <= (0 if mode == "nobeam" else 2)
    assert rec["reading"] is None if mode == "nobeam" else rec["rejected"]["edge"] >= 13


class MpsReads:
    """machine.get for the MPS names: each name's labels in turn (the last repeats), on a clock the sleeps advance."""

    def __init__(self, monkeypatch, **labels):
        self.t, self.labels = 0.0, {name: list(v) for name, v in labels.items()}
        monkeypatch.setattr(session.time, "sleep", lambda s: setattr(self, "t", self.t + s))
        monkeypatch.setattr(session.time, "time", lambda: self.t)
        monkeypatch.setattr(machine, "get", self.get)

    def get(self, name, as_string=False):
        assert as_string and name in pvs.MPS
        v = self.labels[name]
        if isinstance(v[0], Exception):
            raise v[0]
        return v.pop(0) if len(v) > 1 else v[0]


RATE, PERMIT = list(pvs.MPS)


def test_mps_clear_reads_at_once(monkeypatch):
    MpsReads(monkeypatch, **{RATE: ["120 Hz"], PERMIT: ["OK"]})
    assert session.wait_for_mps() == {"state": dict(pvs.MPS), "waited_s": 0.0, "settled_s": 0.0}


def test_mps_fault_waits_then_settles(monkeypatch, capsys):
    """Zihan's check: polled every 0.1 s until both read their labels, then SETTLE_S more (Ryan 12-09)."""
    m = MpsReads(monkeypatch, **{RATE: ["0 Hz"] * 30 + ["120 Hz"], PERMIT: ["FAULT"] * 10 + ["OK"]})
    got = session.wait_for_mps()
    assert got["state"] == dict(pvs.MPS) and got["waited_s"] == pytest.approx(3.0, abs=0.15)
    assert got["settled_s"] == session.SETTLE_S and m.t == pytest.approx(3.0 + session.SETTLE_S, abs=0.15)
    assert "settling" in capsys.readouterr().out


def test_mps_fault_that_doesnt_clear_is_a_hold(monkeypatch):
    MpsReads(monkeypatch, **{RATE: ["120 Hz"], PERMIT: ["FAULT"]})
    with pytest.raises(session.MpsFault, match="after 15 s"):
        session.wait_for_mps()
    assert session.MpsFault in advise.ACQUISITION_ERRORS            # run() holds and takes another step


def test_mps_state_that_doesnt_answer_skips_the_check(monkeypatch, capsys):
    MpsReads(monkeypatch, **{RATE: [TimeoutError("no answer from it")], PERMIT: ["OK"]})
    assert session.wait_for_mps()["state"] is None
    assert "without the MPS check" in capsys.readouterr().out


@needs_lcls
def test_a_step_waits_for_the_mps_state(replay, records, monkeypatch):
    """On the soft IOC: a step records the MPS state it read; with it faulted, the step raises MpsFault."""
    replay()
    rec = session.step(zihans(), shots=1, every_s=EVERY_S).record
    assert rec["mps"]["state"] == dict(pvs.MPS) and rec["mps"]["settled_s"] == 0.0
    monkeypatch.setattr(session, "MPS_WAIT_S", 0.5)
    replay("mpsfault")
    with pytest.raises(session.MpsFault):
        session.step(zihans(), shots=1, every_s=EVERY_S)
    replay()


@needs_lcls
def test_xtcav_off_fails_its_check(replay, records, monkeypatch):
    """An XTCAV amplitude readback that answers below TCAV_ON fails the step's XTCAV check."""
    monkeypatch.setattr(session, "TCAV_ON", 60.0)                # the IOC's stand-in reads 50
    replay()
    rec = session.step(zihans(), shots=5, every_s=EVERY_S).record
    assert [k for k, ok in rec["checks"].items() if not ok] == ["XTCAV on"]


def test_xtcav_check_reads_the_amplitude():
    """On if the XTCAV amplitude reads above TCAV_ON over the step; off below; with no reading, check_pvs() is the
    check (the console's check_pvs cell then leaves the name out)."""
    (live,) = pvs.TCAV_AMPLITUDES
    assert session.tcav_on({live: {"updates": 9, "median": 50.0}})
    assert not session.tcav_on({live: {"updates": 9, "median": 0.4}})
    assert session.tcav_on({live: {"updates": 0}}) and session.tcav_on({})


@needs_lcls
def test_step_settles_after_a_write(replay, records, monkeypatch):
    """A step that starts within SETTLE_S of this process's last write waits for the rest of it first."""
    monkeypatch.setattr(session, "SETTLE_S", 1.5)
    replay()                                    # returns once the IOC's last replay has ended
    monkeypatch.setattr(actuate, "written_at", time.time())
    began = time.time()
    rec = session.step(zihans(), shots=1, every_s=EVERY_S).record
    assert rec["settle_s"] == pytest.approx(1.5, abs=0.1) and time.time() - began >= 1.4


@needs_lcls
def test_backgrounds_and_geometry(replay, records):
    """take_background() is the mean of the frames read, pedestal() a constant at their median, Zihan's .npy loads as
    a background; geometry_test() reads the camera's size against the archive's and where the beam sits."""
    replay("nobeam")
    b = session.take_background(shots=5, every_s=EVERY_S)
    np.testing.assert_allclose(b.image, np.round(background()))      # the dark frames are the rounded background
    assert b.record["frames"] == 5 and b.record["camera"]["ArraySize0_RBV"] == 1024
    p = session.pedestal(shots=3, every_s=EVERY_S)
    assert np.ptp(p.image) == 0 and p.image[0, 0] == np.median(np.round(background()))
    loaded = session.load_background(b.path)
    np.testing.assert_array_equal(loaded.image, b.image)
    assert zihans().image.shape == (1024, 1024)
    replay()
    g = session.geometry_test(shots=2, background=zihans())
    assert g["differs"] == [] and g["sizes"] == [1024 * 1024] and all(c[0] is not None for c in g["centres"])
    assert list(records.glob("*_S2/geometry_test_*.png")) and len(list(records.glob("*_S3/*.npz"))) == 2


@needs_lcls
def test_pv_tests(replay, records):
    """tcav_test() names the XTCAV readbacks that don't answer and what the others read; phases_test() and drift_test()
    record every update of their PVs."""
    replay()
    tcav = session.tcav_test(seconds=2)
    assert tcav["missing"] == [n for n in NOT_SERVED if n in pvs.TCAV] == []
    assert tcav["pvs"][pvs.TCAV_AMPLITUDES[0]]["median"] == 50.0
    phases = session.phases_test(seconds=2)
    assert phases["missing"] == [] and all(s["updates"] >= 1 for s in phases["pvs"].values())
    drift = session.drift_test(seconds=1)
    assert set(drift["pvs"]) == {*pvs.BLEN, *pvs.BEAM}
    assert len(list(records.glob("*_S[468]/*.png"))) == 3


@needs_lcls
def test_peek_and_processing_test(replay, records):
    replay()
    summary = session.peek(zihans())
    assert summary["widths"] is not None and summary["tcav_amplitude"][pvs.TCAV_AMPLITUDES[0]] == 50.0
    result = session.processing_test([zihans()], shots=6, every_s=EVERY_S)
    assert result["frames"] == 6 and 0 < result["backgrounds"][0]["kept"] <= 1
    assert result["backgrounds"][0]["processing_s"]["median"] < 0.5
