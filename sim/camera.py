"""Synthetic frames of the XTCAV dump screen for the flight sim: the 1024 x 1024 int16 array the image PV publishes, with
the beam drawn so that the package's crop and widths (screen.crop, screen.shot_widths) read the plant's widths back.

The beam is a product of a time profile (along the columns) and an energy profile (along the rows), each a core
Gaussian with a wider one underneath: three numbers per axis (the core's rms, the wide one's weight and its width over
the core's), set from a table so the axis's FWHM and rms, as screen.widths reads them on the crop (with the dark noise's
clipped pedestal), are the plant's. Per shot each
width jitters by the archive's single-shot noise (CONTEXT_jessie.md 6). Counts and noise follow the archive's frames
(dark ~40 counts, a crop of ~1e6 counts, 12 bit). With the XTCAV off the beam isn't streaked: a time profile of 3 px.

image(): a surrogate that renders the crop itself can return a 256 x 256 image instead of widths (Beam's plant hook),
and frame() places it on the screen as is.
"""
from __future__ import annotations

import functools

import numpy as np

from lcls_lps_deploy import screen

SHAPE, CROP = screen.SHAPE, screen.CROP
DARK, READ_NOISE, SATURATION = 40.0, 2.0, 4095
COUNTS = 1.5e6                      # beam counts in a frame at full charge: peaks of 400-1000 at the archive's widths
CENTRE = (430.0, 512.0)             # row, column of the beam on the screen
JITTER = {"time_fwhm_px": 0.064, "time_rms_px": 0.032, "energy_fwhm_px": 0.089, "energy_rms_px": 0.035}
UNSTREAKED_PX = 3.0                 # the time profile's rms with the XTCAV off


def profile(n: int, centre: float, core: float, wide: float, ratio: float) -> np.ndarray:
    """A core Gaussian of rms `core` px and, with weight `wide`, one `ratio` times as wide, centred at `centre`, summed
    to 1."""
    x = np.arange(n) - centre
    w = ratio * core
    p = (1 - wide) * np.exp(-0.5 * (x / core) ** 2) / core + wide * np.exp(-0.5 * (x / w) ** 2) / w
    return p / p.sum()


@functools.lru_cache(maxsize=None)
def table():
    """The (core, wide, ratio) grid and the FWHM and rms screen.widths reads on a crop's projection of each (px), with
    the pedestal the dark noise leaves after the crop's clip at 0: each pixel's clipped noise (sigma / sqrt(2 pi)) over
    the crop's 256 pixels across, against the beam's counts."""
    grid = [(c, w, r) for c in np.geomspace(1.0, 60.0, 80) for w in np.linspace(0.0, 0.8, 41) for r in (3.0, 5.0, 8.0)]
    pedestal = CROP * READ_NOISE / np.sqrt(2 * np.pi) / COUNTS
    out = np.array([screen.widths(profile(CROP, CROP / 2, *g) + pedestal)[:2] for g in grid])
    return np.array(grid), out


def shape(fwhm: float, rms: float) -> tuple[float, float, float]:
    """The (core, wide, ratio) of the table whose FWHM and rms are nearest `fwhm` and `rms` (in log)."""
    grid, out = table()
    k = np.nanargmin(np.log(out[:, 0] / fwhm) ** 2 + np.log(out[:, 1] / rms) ** 2)
    return tuple(float(v) for v in grid[k])


class Camera:
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self._bank = [np.clip(DARK + READ_NOISE * self.rng.standard_normal(SHAPE), 0, None) for _ in range(6)]

    def dark(self) -> np.ndarray:
        """A dark frame (float): one of the bank, rolled."""
        return np.roll(self._bank[self.rng.integers(len(self._bank))], int(self.rng.integers(SHAPE[0])), axis=0)

    def beam(self, widths: dict, counts: float, centre=CENTRE, streaked: bool = True, image=None) -> np.ndarray:
        """The beam's counts on the screen (float, noise-free but for the widths' shot jitter); `image`: a surrogate's
        256 x 256 crop, placed at `centre` instead."""
        out = np.zeros(SHAPE)
        if image is not None:
            r, c = int(centre[0]) - CROP // 2, int(centre[1]) - CROP // 2
            out[r:r + CROP, c:c + CROP] = np.asarray(image) * counts / max(np.sum(image), 1e-30)
            return out
        w = {k: v * np.exp(JITTER[k] * self.rng.standard_normal()) for k, v in widths.items()}
        t = profile(SHAPE[1], centre[1], *shape(w["time_fwhm_px"], w["time_rms_px"])) if streaked else \
            profile(SHAPE[1], centre[1], UNSTREAKED_PX, 0.0, 1.0)
        e = profile(SHAPE[0], centre[0], *shape(w["energy_fwhm_px"], w["energy_rms_px"]))
        return counts * np.outer(e, t)

    def frame(self, beam: np.ndarray | None) -> np.ndarray:
        """One frame, flat int16 as the image PV publishes it; `beam` None: no beam."""
        raw = self.dark()
        if beam is not None:
            raw = raw + beam + np.sqrt(np.maximum(beam, 0)) * self.rng.standard_normal(SHAPE)
        for _ in range(int(self.rng.poisson(3))):              # hot pixels
            raw[self.rng.integers(SHAPE[0]), self.rng.integers(SHAPE[1])] = self.rng.integers(1200, 3000)
        return np.clip(np.round(raw), 0, SATURATION).astype(np.int16).ravel()
