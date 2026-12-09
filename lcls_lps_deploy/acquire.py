"""Frames for one measurement step: the camera readbacks, then frames of the XTCAV screen read one at a time until
enough pass the reading's per-shot cuts (screen.accept), with every update of the RF, XTCAV, bunch-length and beam PVs
during the same capture, and a summary of each.

The shots are taken as Zihan Zhu's notebook takes them (get_img_and_proc_averaged): single reads of the image, a delay
between them, a shot without beam or with the beam on the screen's edge passed over for the next. There is no TCAV
tagging: the LCLS XTCAV doesn't toggle. Its readbacks are monitored with the rest; the step's "XTCAV on" check reads
them (session.step).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import machine, pvs

EVERY_S = 1.0           # s between reads (Zihan's get_img_and_proc retries after 1 s; the archive's 5 shots of an
                        # evaluation are about 5 s apart, its averaged reads 0.2 s)
SENTINEL = -10000.0     # an SCP readback's "no reading" (FACET's; none is known at LCLS, kept for the summaries)
# monitored during every capture: the RF, XTCAV, bunch-length and beam PVs
MONITORED = [*pvs.RF, *pvs.TCAV, *pvs.BLEN, *pvs.BEAM]


class Capture(NamedTuple):
    camera: dict            # the camera readbacks, read just before the frames (machine.camera_settings)
    frames: list            # every distinct frame read during the capture (machine.Frame), passed or not
    updates: list           # every update of MONITORED during the capture (machine.Update)
    missing: tuple = ()     # the MONITORED PVs that didn't connect (left out: none is required)


def capture(shots: int, accept=None, every_s: float = EVERY_S) -> Capture:
    """The camera readbacks, then frames read every `every_s` until `shots` of them pass `accept` (machine.frames),
    with the PVs in MONITORED monitored alongside (summarise); one that doesn't connect is left out and named in
    `missing`."""
    camera = machine.camera_settings()
    with machine.updates(MONITORED, required=[]) as updates:
        frames = machine.frames(shots, every_s, accept, label=pvs.SNAPSHOT)
    return Capture(camera, frames, list(updates), tuple(updates.missing))


def summarise(updates: list, name: str) -> dict:
    """The updates of the PV `name` during a capture: how many, the median of the finite ones other than
    the SENTINEL (None if none is), the first (the PV's value when the capture began: a monitor's first update is the
    current value) and the last (None if NaN), and how many read exactly 0, how many NaN and how many the SENTINEL. A
    BSA PV reads 0 for a missed shot, which barely moves a median."""
    values = [u.value for u in updates if u.name == name]
    if not values:
        return {"updates": 0}
    finite = [v for v in values if np.isfinite(v) and v != SENTINEL]
    return {"updates": len(values), "median": float(np.median(finite)) if finite else None,
            "first": number(values[0]), "last": number(values[-1]), "zeros": values.count(0),
            "nans": int(np.sum(~np.isfinite(values))), "sentinels": values.count(SENTINEL)}


def number(value: float) -> float | None:
    """`value` for a JSON record: a float, or None for NaN."""
    return None if np.isnan(value) else float(value)
