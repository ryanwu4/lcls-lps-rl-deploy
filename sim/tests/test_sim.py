"""The flight sim: its frames read back through the package's own analysis, and a session against its machine."""
import time

import numpy as np
import pytest

from sim import camera, flight, model, tcav
from twobunch_deploy import acquire, screen


def synthetic_step(reading, seconds=15.0, seed=0):
    """A 15 s step of the sim's frames for a model reading, as the server makes them, without Channel Access."""
    from sim import server

    rng = np.random.default_rng(seed)
    cam, tog = camera.Camera(seed=seed), tcav.Toggler(server.TCAV_MV, seed=seed)
    machine = server.Machine.__new__(server.Machine)            # only _look's state: no channels, no server
    machine.rng, machine.toggler, machine.camera, machine.faults, machine.time = rng, tog, cam, {}, 0.0
    frames, amplitude, phase, pulse_ids = [], [], [], []
    for k in range(int(10 * seconds)):
        machine.time = 100.0 + 0.1 * k
        a, p = tog.readback(machine.time)
        frames.append(cam.frame(machine._look(reading, 1.0)))
        amplitude.append(a), phase.append(p), pulse_ids.append(36 * k)
    tags = acquire.tag(np.array(amplitude), np.array(phase))
    crops = np.stack([screen.trained_frame(f, cam.settings) for f in frames])
    background = np.zeros(crops.shape[1:])
    background[:screen.PIXEL_ROWS] = camera.DARK
    return screen.read_step(crops, tags, acquire.dropped(pulse_ids, tags, 1.0), background,
                            screen.x_positions(cam.settings["RESOLUTION"]), server.CALIBRATION, "+")


@pytest.mark.parametrize("state", ["E331", "E300", "golden"])
def test_frames_read_the_model(state):
    """At each state's start, the package reads what the machine model reads, within a few um."""
    beam = model.Beam(state, drift="none", seed=1)
    reading = beam.reading()
    r = synthetic_step(reading)
    assert all(r.checks.values()), r.checks
    assert abs(r.reading["spacing"] - reading["bunch_spacing"]) < 6e-6
    assert abs(r.reading["drive_sigma_z"] - reading["drive_sigma_z"]) < max(0.08 * reading["drive_sigma_z"], 4e-6)


def test_drift_presets_move_the_beam():
    beam = model.Beam("E331", drift="nominal", seed=2)
    start = beam.phases().copy()
    for _ in range(6000):
        beam.advance(0.1)
    assert 0.01 < np.abs(beam.phases() - start).max() < 5


@pytest.fixture(scope="module")
def machine():
    if flight.running():
        pytest.skip("a flight sim is running on this host: its ports are taken")
    flight.start(state="E331", speed="fast", drift="none", seed=3)
    yield
    flight.stop()


def test_session(machine):
    """check_pvs, a background, a valid step near the model, arming, moves, faults and undo, on the sim's machine."""
    from twobunch_deploy import actuate, session

    c = session.check_pvs()
    assert c["missing"] == []
    flight.ops("beam", "off")
    background = session.take_background(seconds=2)
    flight.ops("beam", "on")
    model_spacing = flight.truth()["reading_model"]["spacing_um"]
    r = session.step(background, flight.calibration(), seconds=flight.capture_s())
    assert r.record["valid"], r.record["checks"]
    assert abs(r.record["reading"]["spacing_um"] - model_spacing) < 8

    flight.ops("preq_feedback", "on")
    with pytest.raises(RuntimeError, match="feedback is on"):
        actuate.arm("test")
    flight.ops("preq_feedback", "off")
    time.sleep(0.5)
    actuate.arm("test")
    assert actuate.move_l1(0.25)["state"] == "done"
    assert actuate.move_l2(-0.3)["state"] == "done"
    assert np.allclose(flight.truth()["written_deg"], [0.25, -0.3], atol=0.05)
    flight.fault("mkb_error")
    with pytest.raises(RuntimeError, match="not applied"):
        actuate.move_l2(0.3)
    flight.clear()
    actuate.arm("test")
    ledgers = sorted(flight.DATA.glob("*_V2/ledger_*.jsonl"))
    assert [e["state"] for e in actuate.undo_all(ledgers[-2])] == ["done", "done"]
    actuate.disarm()

    flight.fault("pv_dead", pv="TORO:LI20:3163:TMITBR")     # recorded only: the step goes on and lists it (12-02)
    assert "TORO:LI20:3163:TMITBR" in session.step(background, flight.calibration(), seconds=1).record["missing_pvs"]
    flight.clear()
    assert session.step(background, flight.calibration(), seconds=flight.capture_s()).record["valid"]
