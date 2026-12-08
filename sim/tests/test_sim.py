"""The LCLS flight sim: its frames read back through the package's own analysis as the plant's widths, and a session
and a short closed loop against its machine."""
import json
import time

import numpy as np
import pytest

from sim import camera, flight, model
from twobunch_deploy import screen


def synthetic_step(day, seed=0, xtcav=True):
    """A step's 5 frames of the sim's camera for the plant's widths at the day's start, without Channel Access."""
    beam, cam = model.Beam(day, drift="none", seed=seed), camera.Camera(seed=seed)
    widths = beam.reading()
    frames = [cam.frame(cam.beam(widths, camera.COUNTS, streaked=xtcav)) for _ in range(5)]
    return widths, screen.read_step(frames, np.full(screen.SHAPE, camera.DARK), 5)


@pytest.mark.parametrize("day", ["2026-03-23", "2025-04-23", "2025-05-15", "2024-06-20"])
def test_frames_read_the_plant(day):
    """At each day's start the package reads the plant's four widths back: within 10 % on 5 shots (the shots' jitter is
    the archive's single-shot noise, 3-9 %), 15 % where the plant's time profile is flatter than a Gaussian
    (2024-06-20: rms under FWHM / 2.355), which the camera's profiles can't draw."""
    widths, r = synthetic_step(day)
    assert all(r.checks.values()), r.checks
    for key, value in widths.items():
        assert r.reading[key] == pytest.approx(value, rel=0.15 if day == "2024-06-20" else 0.10), key


def test_xtcav_off_reads_a_short_bunch():
    """With the XTCAV off the beam isn't streaked: the time FWHM collapses (hence the step's XTCAV check)."""
    widths, r = synthetic_step("2026-03-23", xtcav=False)
    assert r.reading["time_fwhm_px"] < 0.3 * widths["time_fwhm_px"]


def test_drift_presets_move_the_beam():
    beam = model.Beam("2026-03-23", drift="nominal", seed=2)
    start = beam.reading()
    for _ in range(3000):
        beam.advance(1.0)
    moved = [abs(np.log(beam.reading()[k] / start[k])) for k in start]
    assert 0.005 < max(moved) < 1.0 and np.all(beam.drift[[0, 2, 4]] == 0)      # the amplitudes don't drift


@pytest.fixture(scope="module")
def machine():
    if flight.running():
        pytest.skip("a flight sim is running on this host: its ports are taken")
    flight.start(speed="fast", drift="none", seed=3)
    yield
    flight.stop()


def test_session(machine):
    """check_pvs, a background, a valid step near the plant, arming (refused with the feedbacks on), moves, a stuck
    setpoint, the XTCAV off, a dead PV, and undo, on the sim's machine."""
    from twobunch_deploy import actuate, session

    c = session.check_pvs()
    assert sorted(c["missing"]) == sorted(json.loads((flight.REPO / "sim/pv_values.json").read_text())["left_out"])
    flight.ops("beam", "off")
    background = session.take_background(shots=5, every_s=0.3)
    flight.ops("beam", "on")
    plant = flight.truth()["widths"]
    r = session.step(background)
    assert r.record["valid"], r.record["checks"]
    for key in plant:
        assert r.record["reading"][key] == pytest.approx(plant[key], rel=0.12)

    flight.ops("feedback", "on")
    with pytest.raises(RuntimeError, match="feedback is on"):
        actuate.arm("test")
    flight.ops("feedback", "off")
    time.sleep(0.5)
    actuate.arm("test")
    assert actuate.move("L2_P", 0.5)["state"] == "done" and actuate.move("L1X_A", -0.25)["state"] == "done"
    time.sleep(0.5)                                     # the sim reads its setpoints with each frame (5 a second)
    written = flight.truth()["written"]
    assert written["L2_P"] == pytest.approx(0.5, abs=0.01) and written["L1X_A"] == pytest.approx(-0.25, abs=1e-6)
    flight.fault("setpoint_stuck", kind="L2_P")
    with pytest.raises(RuntimeError, match="disarmed"):
        actuate.move("L2_P", 0.5)
    flight.clear()
    actuate.arm("test")
    ledgers = sorted(flight.DATA.glob("*_V2/ledger_*.jsonl"))
    assert [e["state"] for e in actuate.undo_all(ledgers[-2])] == ["done", "done"]
    actuate.disarm()

    flight.fault("xtcav_off")
    assert session.step(background, shots=2).record["checks"]["XTCAV on"] is False
    flight.clear()
    flight.fault("pv_dead", pv="TORO:CLTH:108:TMIT")     # recorded only: the step goes on and lists it
    assert "TORO:CLTH:108:TMIT" in session.step(background, shots=1).record["missing_pvs"]
    flight.clear()


def test_closed_loop_writes_what_the_ledger_says(machine):
    """A short unattended run of the stand-in policy: the sim's record of what was written is the ledger's net move."""
    from twobunch_deploy import actuate, advise, session

    actuate.disarm()                                    # whatever the session test left
    flight.ready(recentre=True)
    flight.ops("beam", "off")
    background = session.take_background(shots=5, every_s=0.3)
    flight.ops("beam", "on")
    before = flight.truth()["written"]
    for _ in range(3):
        advise.step(background)
    advise.record_goal("sim")
    actuate.arm("test", step_scale={k: 0.5 for k in advise.kinds()}, kinds=advise.kinds())
    advise.use_goal("sim")
    assert advise.run(background, schedule=[("sim", 2)]) == "the end of the schedule"
    time.sleep(0.5)
    net, after = actuate.state()["net"], flight.truth()["written"]
    for kind, n in net.items():
        assert after[kind] - before[kind] == pytest.approx(n, abs=2e-5), kind      # truth() rounds to 1e-5
    actuate.undo_all()
    actuate.disarm()
    advise.end_episode()
