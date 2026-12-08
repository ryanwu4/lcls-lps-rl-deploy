"""The flight sim's beam: the four widths the XTCAV screen's reading gives at the knobs the beam sees, from a plant, and
how those knobs move.

The plant is a placeholder: a linear one per training day (plant.json, build_plant.py), as lcls-mbrl's training env's
LinearPlant: ln w = b0 + J^T (change / step), the change of each knob since the sim started. Anything with the same call
(the six knobs' changes, pvs.WRITE's order, in MeV and deg -> {width: px}) drops in for it: Beam(plant=...), e.g. a
surrogate from Jessie or Ryan. One that renders the crop itself can give camera.Camera its image instead (camera.py).

The change the beam sees is
    gain x (the setpoints' change since the start) + drift + jumps
- the setpoints' change: the package's writes, or ops' moves;
- gain: per knob, 1 by default (the mismatch setting);
- drift: mean-reverting on the three phases (the training env's: 0.05 deg per sqrt(20 s), tau 30 min) and on the widths'
  logs (0.01 per sqrt(20 s)), times the preset;
- jumps: sudden steps (ops' "jump").
Times are machine time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PLANT = Path(__file__).with_name("plant.json")
DRIFT = {"quiet": 0.5, "nominal": 1.0, "stressed": 3.0, "none": 0.0}     # times the training env's drift
PHASE_DRIFT, WIDTH_DRIFT, TAU = 0.05, 0.01, 1800.0                       # per sqrt(20 s) of machine time; s
PHASES = [1, 3, 5]                                                       # the phases among pvs.WRITE's knobs


class LinearPlant:
    """A training day's linear plant (plant.json)."""

    def __init__(self, day: str = "2026-03-23", path: Path = PLANT):
        p = json.loads(path.read_text())
        if day not in p["days"]:
            raise ValueError(f"day {day!r}: the plant has {sorted(p['days'])}")
        d = p["days"][day]
        self.day, self.widths = day, p["widths"]
        self.J, self.b0, self.step = np.array(d["J"]), np.array(d["b0"]), np.array(p["step"])

    def __call__(self, change: np.ndarray) -> dict:
        return dict(zip(self.widths, np.exp(self.b0 + self.J.T @ (np.asarray(change) / self.step))))


class Beam:
    """The knobs' change the beam sees and the plant's widths there (see the module docstring)."""

    def __init__(self, day: str = "2026-03-23", drift: str = "nominal", gain=None, seed: int | None = None,
                 plant=None):
        self.plant = plant or LinearPlant(day)
        self.rng = np.random.default_rng(seed)
        self.set_drift(drift)
        self.gain = np.ones(6) if gain is None else np.asarray(gain, float)
        self.written = np.zeros(6)              # the setpoints' change since the start
        self.drift = np.zeros(6)                # on the phases only
        self.width_drift = np.zeros(4)          # on the widths' logs
        self.jumps = np.zeros(6)
        self.time = 0.0

    def set_drift(self, preset: str) -> None:
        if preset not in DRIFT:
            raise ValueError(f"drift {preset!r}: one of {list(DRIFT)}")
        self.drift_preset, self.scale = preset, DRIFT[preset]

    def advance(self, dt: float) -> None:
        """Move the drift on by `dt` s of machine time (exact mean-reverting steps of the training env's size)."""
        self.time += dt
        a = np.exp(-dt / TAU)
        rms = np.sqrt(TAU / 2 / 20.0)            # the stationary rms of a step size per sqrt(20 s)
        for x, size, idx in ((self.drift, PHASE_DRIFT, PHASES), (self.width_drift, WIDTH_DRIFT, slice(None))):
            x[idx] = a * x[idx] + np.sqrt(1 - a * a) * rms * size * self.scale * self.rng.standard_normal(
                np.size(x[idx]))

    def change(self) -> np.ndarray:
        """The knobs' change the beam sees (MeV, deg)."""
        return self.gain * self.written + self.drift + self.jumps

    def reading(self) -> dict:
        """The plant's widths at the beam's knobs, with the widths' drift (px)."""
        w = self.plant(self.change())
        return {k: float(v * np.exp(d)) for (k, v), d in zip(w.items(), self.width_drift)}
