"""The flight sim's beam: what the machine model the policy was trained on reads on the screen at the beam's L1 and L2
phases (beam_map.npz, build_beam_map.py), at one named machine state, and how those phases move.

The beam's phases, in the model's frame (the surrogate's L1PhaseSet and L2PhaseSet, deg), are
    start + R(rotate) diag(gain) (written moves) + drift + wander (+ L2 jumps)
- written moves: the change of the L1 setpoints (PREQ) and of the LI12-14 subbooster setpoints since the sim started;
- gain: the beam's phase change per degree written (training drew L1 0.7-1.3 and L2 0.6-1.1, mean 0.85); the default
  is the home model, L1 1.0 and L2 0.85; the mismatch setting changes it, rotates the response or offsets the start;
- drift: mean-reverting about 0 (the handshake's assumption: 0.35-1 deg rms, tau 5-15 min, feedbacks hold the
  cavities), the size set by the drift preset;
- wander: a faster mean-reverting term standing in for training's white per-step phase wander (tau 20 s);
- L2 jumps: sudden steps at a rate per hour (training: 2 % of 20 s steps, 0.45 deg).
Times are machine time: in the fast mode the sim's clock runs faster than the wall clock.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import interpolate, ndimage

MAP = Path(__file__).with_name("beam_map.npz")

# rms (deg, L1 and L2) and tau (s) of the drift; wander rms (deg, L1 and L2) with its tau; L2 jumps per hour and their
# size (rms, deg)
DRIFT = {
    "quiet": {"rms": (0.2, 0.25), "tau": 600.0, "wander": (0.08, 0.12), "wander_tau": 20.0, "jumps_per_hour": 0.0,
              "jump": 0.45},
    "nominal": {"rms": (0.5, 0.6), "tau": 600.0, "wander": (0.15, 0.22), "wander_tau": 20.0, "jumps_per_hour": 3.6,
                "jump": 0.45},
    "stressed": {"rms": (1.0, 1.0), "tau": 300.0, "wander": (0.2, 0.3), "wander_tau": 20.0, "jumps_per_hour": 7.2,
                 "jump": 0.6},
    "none": {"rms": (0.0, 0.0), "tau": 600.0, "wander": (0.0, 0.0), "wander_tau": 20.0, "jumps_per_hour": 0.0,
             "jump": 0.0},
}
HOME = {"gain": (1.0, 0.85), "rotate_deg": 0.0, "offset_deg": (0.0, 0.0)}
SPACING_START = (120e-6, 250e-6)    # a start point reads a spacing in this range (m)


class BeamMap:
    """The map at one machine state: each reading as a function of the beam's (L1, L2) phases, smoothed over the
    grid's draw-to-draw scatter (one grid step) and interpolated linearly; outside the grid, the nearest edge."""

    def __init__(self, state: str, path: Path = MAP):
        d = np.load(path)
        self.keys = [str(k) for k in d["keys"]]
        self.l1, self.l2 = d["l1"], d["l2"]
        self.meta = json.loads(str(d["meta"]))
        states = [str(s) for s in d["states"]]
        if state not in states:
            raise ValueError(f"machine state {state!r}: the map has {states}")
        self.state = state
        self.ranges = self.meta["states"].get(state, {})
        self._f = {}
        for key, table in zip(self.keys, d[f"table_{state}"]):
            self._f[key] = interpolate.RegularGridInterpolator((self.l1, self.l2), _smooth(table))

    def __call__(self, l1: float, l2: float) -> dict:
        p = np.array([[np.clip(l1, self.l1[0], self.l1[-1]), np.clip(l2, self.l2[0], self.l2[-1])]])
        return {k: float(f(p)[0]) for k, f in self._f.items()}

    def start(self) -> tuple[float, float]:
        """A start point: the grid point nearest the centre of the state's DAQ ranges (the start box's centre for a
        state without DAQ runs) whose reading is valid with a spacing in SPACING_START."""
        if "l1_range" in self.ranges:
            centre = np.mean(self.ranges["l1_range"]), np.mean(self.ranges["l2_range"])
        else:
            centre = (-20.5, -43.0)                 # nf_screen_full.yaml's start_box centre
        g1, g2 = np.meshgrid(self.l1, self.l2, indexing="ij")
        best, where = np.inf, None
        for a, b in zip(g1.ravel(), g2.ravel()):
            r = self(a, b)
            if r["screen_valid_deployed"] > 0.9 and SPACING_START[0] <= r["bunch_spacing"] <= SPACING_START[1]:
                dist = np.hypot(a - centre[0], b - centre[1])
                if dist < best:
                    best, where = dist, (float(a), float(b))
        if where is None:
            raise RuntimeError(f"no readable start point in the map of {self.state}")
        return where


def _smooth(table: np.ndarray) -> np.ndarray:
    """Gaussian smoothing by one grid step, ignoring NaN cells; NaN cells are filled from their neighbours."""
    ok = np.isfinite(table)
    filled = np.where(ok, table, 0.0)
    num = ndimage.gaussian_filter(filled, 1.0, mode="nearest")
    den = ndimage.gaussian_filter(ok.astype(float), 1.0, mode="nearest")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


class Beam:
    """The beam's phases in the model frame and its reading there (see the module docstring)."""

    def __init__(self, state: str = "E331", drift: str = "nominal", mismatch: dict | None = None,
                 seed: int | None = None):
        self.map = BeamMap(state)
        self.rng = np.random.default_rng(seed)
        self.home = self.map.start()
        self.set_drift(drift)
        self.set_mismatch(mismatch)
        self.written = np.zeros(2)          # deg: written moves since the start, L1 and L2
        self.drift = np.zeros(2)
        self.wander = np.zeros(2)
        self.jumps = np.zeros(2)            # L2 only, and jump() faults
        self.time = 0.0                     # s, machine time

    def set_drift(self, preset: str) -> None:
        if preset not in DRIFT:
            raise ValueError(f"drift {preset!r}: one of {list(DRIFT)}")
        self.drift_preset, self.d = preset, DRIFT[preset]

    def set_mismatch(self, mismatch: dict | None) -> None:
        m = {**HOME, **(mismatch or {})}
        unknown = set(m) - set(HOME)
        if unknown:
            raise ValueError(f"mismatch keys {sorted(unknown)}: use {list(HOME)}")
        self.mismatch = {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in m.items()}
        t = np.radians(m["rotate_deg"])
        self.response = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag(m["gain"])

    def advance(self, dt: float) -> None:
        """Move the drift, wander and jumps on by `dt` s of machine time (exact mean-reverting steps)."""
        self.time += dt
        for x, rms, tau in ((self.drift, self.d["rms"], self.d["tau"]), (self.wander, self.d["wander"],
                                                                         self.d["wander_tau"])):
            a = np.exp(-dt / tau)
            x[:] = a * x + np.sqrt(1 - a * a) * np.asarray(rms) * self.rng.standard_normal(2)
        if self.d["jumps_per_hour"] and self.rng.random() < self.d["jumps_per_hour"] * dt / 3600:
            self.jumps[1] += self.d["jump"] * self.rng.standard_normal()

    def jump(self, l1: float = 0.0, l2: float = 0.0) -> None:
        self.jumps += (l1, l2)

    def phases(self) -> np.ndarray:
        """The beam's L1 and L2 phases (deg, model frame)."""
        return (np.array(self.home) + np.asarray(self.mismatch["offset_deg"]) + self.response @ self.written
                + self.drift + self.wander + self.jumps)

    def reading(self) -> dict:
        """The model's screen reading at the beam's phases: bunch_spacing (m, as the deployed split reads it: negative
        where it flips), drive_sigma_z (m), drive_charge_fraction, screen_valid_deployed (the fraction of draws whose
        split was valid), and the true spacing and drive sigma_z (the *_cloud keys)."""
        return self.map(*self.phases())
