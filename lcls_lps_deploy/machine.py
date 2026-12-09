"""Channel Access reads through pyepics. v1 is read-only: this module only ever reads.

- frames(): distinct frames of the XTCAV screen, read one at a time, each with its pulse ID
- get(): one read of a scalar PV in pvs.READ; camera_settings(): the screen camera's pixel size and image size
- updates(): every update of some scalar PVs while a block runs (the RF, XTCAV, bunch-length and beam PVs during
  frames())
- describe(): one read of several PVs with their metadata (the slow PVs at each step, check_pvs())
"""
from __future__ import annotations

import contextlib
import time
from typing import NamedTuple

import epics
import numpy as np

from . import pvs

READS_PER_FRAME = 3     # frames() keeps at most this many times the frames it is asked for


class Frame(NamedTuple):
    pulse_id: int       # timestamp nanoseconds & 0x1ffff
    timestamp: float    # EPICS timestamp of the frame, POSIX seconds
    received: float     # when the read returned it, POSIX seconds on this host
    data: np.ndarray    # the flat array as published; screen.crop reshapes it
    label: dict | None = None   # pvs.SNAPSHOT read once right after the frame (None per PV that didn't answer)


class Update(NamedTuple):
    name: str           # the PV
    pulse_id: int       # timestamp nanoseconds & 0x1ffff
    timestamp: float    # EPICS timestamp of the value, POSIX seconds
    value: float


def frames(n: int, every_s: float, accept=None, label: list[str] | None = None,
           retry_s: float | None = None) -> list[Frame]:
    """Distinct frames of the XTCAV screen, read one at a time until `n` of them pass `accept` (a function of the flat
    array; every frame passes if None). The next read comes `every_s` after a frame that passed or a read that
    repeated the last frame, and `retry_s` (`every_s` if None) after a frame that failed, as Zihan's notebook reads
    (0.2 s between the shots it averages, 1 s before a retry). Gives up after READS_PER_FRAME x n distinct frames, or
    once its waits add up to READS_PER_FRAME x n x retry_s seconds: without beam a step reads and keeps as many frames,
    as slowly, as with every read retry_s apart. Returns every distinct frame read, passed or not: with no beam fewer
    than n pass.

    Each read gets the IOC's current frame, its data, timestamp and pulse ID from the same reply; a read with the
    timestamp and the data of the read before (the camera hasn't published since) is left out, so a camera that has
    stopped gives one frame, its last, which is old (compare received and timestamp). The data too, as this camera's
    timestamps aren't checked yet (capture_test). (In the archive a repeated image always came with its frame counter
    unchanged, 12-09 audit, so a frozen frame with new timestamps isn't expected.) Single reads, not a monitor: a frame is 2 MB, published at up to the
    beam rate (at FACET a camera monitor left subscribed piled up 40 GB, 12-03).

    `label`: PVs read once right after each distinct frame, as Zihan's notebook labels a shot (pvs.SNAPSHOT); they
    connect once, within 1 s, and one that doesn't connect or answer reads None.
    """
    if set(label or []) - set(pvs.READ):
        raise ValueError(f"not in pvs.READ: {sorted(set(label) - set(pvs.READ))}")
    got, passed, last, labels = [], 0, None, []
    pv = epics.PV(pvs.CAMERA, auto_monitor=False)
    try:
        for name in label or []:
            labels.append(epics.PV(name, auto_monitor=False))
        deadline = time.time() + 1.0
        for p in labels:
            p.wait_for_connection(timeout=max(deadline - time.time(), 0.01))
        retry_s = every_s if retry_s is None else retry_s
        budget, slept, wait = READS_PER_FRAME * n * retry_s, 0.0, None
        while passed < n and len(got) < READS_PER_FRAME * n:
            if wait is not None:
                if slept + wait > budget + 1e-9:
                    break
                time.sleep(wait)
                slept += wait
            wait = every_s
            meta = pv.get_with_metadata(form="time", as_numpy=True, timeout=5)
            if meta is None:
                raise TimeoutError(f"no answer from {pvs.CAMERA}")
            if last is not None and meta["timestamp"] == last[0] and np.array_equal(meta["value"], last[1]):
                continue
            last = meta["timestamp"], meta["value"]
            received = time.time()
            snapshot = {p.pvname: p.get(timeout=0.5, use_monitor=False) if p.connected else None for p in labels}
            got.append(Frame(meta["nanoseconds"] & 0x1ffff, meta["timestamp"], received, meta["value"],
                             snapshot if label else None))
            if accept is None or accept(meta["value"]):
                passed += 1
            else:
                wait = retry_s
    finally:    # also on an interrupt
        pv.disconnect()
        for p in labels:
            p.disconnect()
    return got


def get(name: str, as_string: bool = False):
    """One read of a scalar PV, without subscribing. Raises ValueError if the name isn't in pvs.READ, so
    only reviewed PVs are read, and TimeoutError if the PV doesn't answer within 2 s.

    as_string gives an enum's label (e.g. "Positive") instead of its index.
    """
    if name not in pvs.READ:
        raise ValueError(f"{name} is not in pvs.READ")
    pv = epics.PV(name, auto_monitor=False)
    value = pv.get(timeout=2, as_string=as_string)
    pv.disconnect()
    if value is None:
        raise TimeoutError(f"no answer from {name}")
    return value


def camera_settings() -> dict:
    """The screen camera's readbacks in pvs.CAMERA_SETTINGS, keyed by PV suffix (e.g. "RESOLUTION")."""
    return {name.rsplit(":", 1)[1]: get(name) for name in pvs.CAMERA_SETTINGS}


class Updates(list):
    """updates()'s list, with `missing`: the PVs of `names` that didn't connect (not required, so left out)."""
    missing: list[str]


@contextlib.contextmanager
def updates(names: list[str], required: list[str] | None = None):
    """Every update of the scalar PVs `names` while the `with` block runs, in the list it yields.

    Subscribes when the block starts and disconnects when it ends. The first update of each PV is its current
    value, which can be old. Raises ValueError if a name isn't in pvs.READ, and TimeoutError if a PV in `required`
    (default: all of `names`) doesn't connect within 2 s; the others that don't are left out and listed in the
    list's `missing` (12-02: a PV only recorded, its IOC rebooting, no longer stops a step).
    """
    for name in names:
        if name not in pvs.READ:
            raise ValueError(f"{name} is not in pvs.READ")
    required = set(names if required is None else required)
    got = Updates()
    got.missing = []

    def keep(pvname, value, nanoseconds, timestamp, **_):     # runs in pyepics' Channel Access thread: only append
        got.append(Update(pvname, nanoseconds & 0x1ffff, timestamp, value))

    monitors = []
    try:                                                # from the first subscription on: an interrupt can't leave one
        for name in names:
            monitors.append(epics.PV(name, auto_monitor=epics.dbr.DBE_VALUE, callback=keep))
        deadline = time.time() + 2                      # 2 s for them all: they connect side by side
        for pv in monitors:
            if not pv.wait_for_connection(timeout=max(deadline - time.time(), 0.01)):
                if pv.pvname in required:
                    raise TimeoutError(f"no answer from {pv.pvname}")
                got.missing.append(pv.pvname)
        yield got
    finally:
        for pv in monitors:
            pv.disconnect()


def describe(names: list[str]) -> dict:
    """One read of each PV in `names` with its metadata, without subscribing: {name: {"value", "elements", "units",
    "host", "timestamp", "severity"}}, or {name: None} if it doesn't connect within 2 s of the call or then doesn't
    answer within 2 s. Raises ValueError if a name isn't in pvs.READ.

    Connects to all of them at once, with one 2 s deadline, so PVs that don't exist cost 2 s in all, not 2 s each.
    Reads one element: an array's value is its first element, and "elements" its length.
    """
    for name in names:
        if name not in pvs.READ:
            raise ValueError(f"{name} is not in pvs.READ")
    channels = [epics.PV(name, auto_monitor=False) for name in names]
    deadline = time.time() + 2
    try:
        got = {}
        for pv in channels:
            meta = None
            if pv.wait_for_connection(timeout=max(0.0, deadline - time.time())):
                meta = pv.get_with_metadata(count=1, timeout=2, form="time", with_ctrlvars=True, use_monitor=False)
            if meta is None:
                got[pv.pvname] = None
                continue
            value = meta["value"]
            got[pv.pvname] = {"value": value.item() if hasattr(value, "item") else value, "elements": pv.nelm,
                              "units": meta.get("units"), "host": pv.host, "timestamp": meta["timestamp"],
                              "severity": meta["severity"]}
        return got
    finally:
        for pv in channels:
            pv.disconnect()
