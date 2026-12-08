"""The flight sim's XTCAV: Ryan Loney's toggler (XTCAV_analysis/ryan_loney_xtcav_toggler.py) and the amplitude and
phase readbacks the package tags frames by (acquire.tag).

The toggler cycles off 2 s, -90 deg for 4 s, off 2 s, +90 deg for 4 s. Off, the klystron is on standby and the
detector triggers on the standby pulse: the readbacks dip once at the switch (about 0 MV, then two pulses recovering)
and then read near the on amplitude while the phase slews to the next polarity (tau 0.25 s), as in TEST_15668; the
beam is unstreaked throughout. On, the beam is streaked and the readbacks read the amplitude (+-0.1 MV) and +-90 deg
plus a small offset per window (+-0.3 deg) and noise (0.25 deg). Readbacks update at 30 Hz (every 12 pulse IDs).
"""
from __future__ import annotations

import numpy as np

OFF_S, ON_S = 2.0, 4.0
CYCLE = [(0, OFF_S), (-1, ON_S), (0, OFF_S), (+1, ON_S)]    # (polarity for the beam, seconds); 0 = off (unstreaked)
SLEW_TAU = 0.25                                             # s: the phase readback's approach in an off window
MODES = ("toggling", "off", "plus", "minus")


class Toggler:
    def __init__(self, amplitude: float = 20.0, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.amplitude = amplitude
        self.mode = "toggling"
        self.phase_offset = 0.0         # deg added to every on-window phase readback (a fault)
        self._window = None             # (index into CYCLE, start time, target phase offset)
        self._t0 = None

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"TCAV mode {mode!r}: one of {MODES}")
        self.mode = mode
        self._t0 = None

    def polarity(self, t: float) -> int:
        """The beam's streak at machine time `t`: +1, -1, or 0 (unstreaked)."""
        if self.mode == "off":
            return 0
        if self.mode in ("plus", "minus"):
            return +1 if self.mode == "plus" else -1
        index, _, _ = self._at(t)
        return CYCLE[index][0]

    def readback(self, t: float) -> tuple[float, float]:
        """(amplitude MV, phase deg) at machine time `t`."""
        a = self.amplitude + 0.1 * self.rng.standard_normal()
        if self.mode == "off":
            return 0.02 + 0.01 * self.rng.standard_normal(), float(self.rng.uniform(-180, 180))
        if self.mode in ("plus", "minus"):
            sign = +1 if self.mode == "plus" else -1
            return a, sign * 90 + self.phase_offset + 0.25 * self.rng.standard_normal()
        index, start, offset = self._at(t)
        polarity, _ = CYCLE[index]
        if polarity:
            return a, polarity * 90 + offset + self.phase_offset + 0.25 * self.rng.standard_normal()
        since = t - start
        next_polarity = CYCLE[(index + 1) % len(CYCLE)][0]
        if since < 1 / 30:                                  # the trigger switch
            return 0.02 + 0.01 * self.rng.standard_normal(), float(self.rng.uniform(100, 160))
        if since < 3 / 30:
            a = self.amplitude * (0.88 if since < 2 / 30 else 0.95)
        target = next_polarity * 90 + offset + self.phase_offset
        start_phase = 10.0 * next_polarity
        return a, target + (start_phase - target) * np.exp(-since / SLEW_TAU) + 0.25 * self.rng.standard_normal()

    def _at(self, t: float):
        """The cycle's window at `t`: its index, start and phase offset (drawn per window)."""
        if self._t0 is None:
            self._t0 = t
        period = sum(s for _, s in CYCLE)
        n = int((t - self._t0) // period)
        start = self._t0 + n * period
        for index, (_, seconds) in enumerate(CYCLE):
            if t < start + seconds or index == len(CYCLE) - 1:
                if self._window is None or self._window[:2] != (n, index):
                    self._window = (n, index, 0.3 * float(self.rng.standard_normal()))
                return index, start, self._window[2]
            start += seconds
        raise AssertionError("unreachable")
