"""Camera frames and pulse IDs, read one at a time. The soft IOC and the archive's frames are in conftest.py."""
import json

import numpy as np
import pytest

from conftest import N_FRAMES, needs_lcls, snapshots
from twobunch_deploy import machine, pvs, session


def test_pulse_id_steps():
    # the wrap, a frame stamped with the next frame's ID, a frame one pulse early
    assert session.pulse_id_steps([130968, 0, 72, 144, 144, 216, 287, 360]) == \
        {0: 1, 71: 1, 72: 4, 73: 1}


def test_frames_disconnect_on_interrupt(monkeypatch):
    """An interrupt (Ctrl-C) during a read still disconnects the camera's channel."""
    made = []

    class PV:
        def __init__(self, name, auto_monitor=None):
            self.disconnected = False
            made.append(self)

        def get_with_metadata(self, **kw):
            raise KeyboardInterrupt

        def disconnect(self):
            self.disconnected = True

    monkeypatch.setattr(machine.epics, "PV", PV)
    with pytest.raises(KeyboardInterrupt):
        machine.frames(5, 0.1)
    assert len(made) == 1 and made[0].disconnected


def test_frames_leave_out_repeats_and_count_passes(monkeypatch):
    """A read with the timestamp of the read before (the camera hasn't published) is left out; reads go on until `n`
    frames pass `accept`, or 3 n reads."""
    stamps = iter([1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

    class PV:
        def __init__(self, name, auto_monitor=None):
            pass

        def get_with_metadata(self, **kw):
            t = next(stamps)
            return {"timestamp": t, "nanoseconds": int(t) * 72, "value": np.full(4, t)}

        def disconnect(self):
            pass

    monkeypatch.setattr(machine.epics, "PV", PV)
    monkeypatch.setattr(machine.time, "sleep", lambda s: None)
    got = machine.frames(3, 0.1, accept=lambda data: data[0] % 2 == 0)
    assert [f.timestamp for f in got] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]       # 2, 4 and 6 pass
    assert [f.pulse_id for f in got] == [72, 144, 216, 288, 360, 432]


def test_frames_tell_frames_apart_by_their_data_too(monkeypatch):
    """A camera whose timestamp doesn't advance: a read whose data differ from the last is a new frame; one with the
    same data and timestamp isn't."""
    data = iter([1, 1, 2, 3, 3, 4])

    class PV:
        def __init__(self, name, auto_monitor=None):
            pass

        def get_with_metadata(self, **kw):
            return {"timestamp": 5.0, "nanoseconds": 0, "value": np.full(4, next(data))}

        def disconnect(self):
            pass

    monkeypatch.setattr(machine.epics, "PV", PV)
    monkeypatch.setattr(machine.time, "sleep", lambda s: None)
    assert [int(f.data[0]) for f in machine.frames(4, 0.1)] == [1, 2, 3, 4]


@needs_lcls
def test_frames(replay):
    """Every frame read is one the IOC published, whole, in order, each once."""
    published = [np.asarray(s[pvs.CAMERA], np.int16) for s in snapshots()]
    replay()
    got = machine.frames(8, 0.25)
    index = [next(i for i, a in enumerate(published) if np.array_equal(f.data, a)) for f in got]
    assert len(got) == 8 and index == sorted(set(index))
    assert all(f.received >= f.timestamp for f in got) and all(f.pulse_id % 72 == 0 for f in got)


@needs_lcls
def test_capture_test(replay, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "DATA", tmp_path)
    replay()
    summary = session.capture_test(shots=6, every_s=0.25, n_saved=3)
    assert summary["frames"] == 6 and summary["lengths"] == [1024 * 1024] and summary["dtype"] == "int16"
    assert summary["counter"][1] > summary["counter"][0]                     # the IOC published frames meanwhile
    assert summary["timestamps_advanced"]
    assert set(summary["pulse_id_steps"]) <= {72 * k for k in range(1, N_FRAMES)}
    [record] = tmp_path.glob("*_S1/capture_test_*.json")
    assert json.loads(record.read_text())["frames"] == 6
    assert len(np.load(record.with_suffix(".npz"))["saved_data"]) == 3
