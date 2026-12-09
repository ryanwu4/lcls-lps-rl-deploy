"""Camera frames and pulse IDs, read one at a time. The soft IOC and the archive's frames are in conftest.py."""
import json

import numpy as np
import pytest

from conftest import N_FRAMES, needs_lcls, snapshots
from lcls_lps_deploy import machine, pvs, session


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
    frames pass `accept`, or 3 n distinct frames."""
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


class Clock:
    """A fake clock for machine.time.sleep: time passes only in the sleeps, which are kept."""

    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def camera(clock, period_s, value=lambda k: k):
    """A camera that publishes frame k = floor(t / period_s) (period_s None: never after the first), read by get."""

    class PV:
        def __init__(self, name, auto_monitor=None):
            pass

        def get_with_metadata(self, **kw):
            k = 0 if period_s is None else int(clock.t / period_s + 1e-9)
            return {"timestamp": 100.0 + k, "nanoseconds": 72 * k, "value": np.full(4, value(k))}

        def disconnect(self):
            pass

    return PV


def test_frames_wait_short_after_a_kept_frame_and_long_after_a_rejected_one(monkeypatch):
    """Ryan 12-09: 0.2 s from a kept shot (or a repeat) to the next read, 1 s from a rejected one, as Zihan's notebook
    reads."""
    clock = Clock()
    monkeypatch.setattr(machine.time, "sleep", clock.sleep)
    monkeypatch.setattr(machine.epics, "PV", camera(clock, 0.1))           # a new frame every 0.1 s
    odd = lambda data: data[0] % 2 == 0                                    # noqa: E731
    got = machine.frames(3, 0.2, accept=odd, retry_s=1.0)
    kept = [odd(f.data) for f in got]
    assert sum(kept) == 3
    assert clock.sleeps == [0.2 if k else 1.0 for k in kept[:-1]]


def test_frames_without_beam_keep_3n_frames_read_retry_s_apart(monkeypatch):
    """No frame passes: 15 frames for 5 shots, 1 s apart, as before 12-09 (a held step's size and time unchanged)."""
    clock = Clock()
    monkeypatch.setattr(machine.time, "sleep", clock.sleep)
    monkeypatch.setattr(machine.epics, "PV", camera(clock, 0.05))
    got = machine.frames(5, 0.2, accept=lambda data: False, retry_s=1.0)
    assert len(got) == 15 and set(clock.sleeps) == {1.0} and clock.t == 14.0


def test_frames_from_a_stopped_camera_are_one_after_the_longest_wait(monkeypatch):
    """A camera that stopped: its one frame, after 3 x 5 x 1 s of waits, its repeats polled 0.2 s apart (none kept)."""
    clock = Clock()
    monkeypatch.setattr(machine.time, "sleep", clock.sleep)
    monkeypatch.setattr(machine.epics, "PV", camera(clock, None))
    got = machine.frames(5, 0.2, accept=lambda data: True, retry_s=1.0)
    assert len(got) == 1 and set(clock.sleeps) == {0.2} and 14.5 < clock.t <= 15.0


def test_frames_from_a_camera_slower_than_the_reads_still_make_a_step(monkeypatch):
    """A camera publishing at 1 Hz, read every 0.2 s: the repeats aren't counted, and 5 distinct frames, about 1 s
    apart, arrive well inside the 15 s."""
    clock = Clock()
    monkeypatch.setattr(machine.time, "sleep", clock.sleep)
    monkeypatch.setattr(machine.epics, "PV", camera(clock, 1.0))
    got = machine.frames(5, 0.2, accept=lambda data: True, retry_s=1.0)
    assert [f.timestamp for f in got] == [100.0, 101.0, 102.0, 103.0, 104.0] and clock.t < 5.0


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
