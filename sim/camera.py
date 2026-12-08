"""Synthetic DTOTR2 frames for the flight sim: the camera's ROI array as the RAW plugin publishes it, with the two
bunches drawn where the deployed analysis's hand crop looks (screen.trained_frame), so the package reads them as it
reads the machine's.

In the hand crop (rows: energy, 184 of them hold pixels; columns: x, the streak direction) each bunch is a band of rows
(drive about rows 104 +- 17.5, witness about 41 rows higher +- 4.9, as in TEST_15668's frames) and, in each row, a
Gaussian in x:
- unstreaked (TCAV off for the beam), about 5 columns wide, its centre moving with the row (the distortion the row
  correction removes: about 0.3 columns a row);
- streaked by the TCAV's polarity p = +-1, shifted by p S z (S the streak, screen m per m of z) for the bunch's
  arrival z and widened by its length, with part of the length correlated with energy (the chirp: a tilted band).
Counts, dark level and noise follow TEST_15668 and the live camera (dark 31 counts, read noise about 6 counts, about
5.6e5 counts of beam a frame, a few hot pixels).
"""
from __future__ import annotations

import numpy as np

from twobunch_deploy import screen

# The live camera readbacks (srv01, 11-05 check_pvs): the ROI contains the hand crop; pixel size 31.22 um.
LIVE = {"MinX_RBV": 368, "MinY_RBV": 8, "SizeX_RBV": 286, "SizeY_RBV": 942, "X_ORIENT": "Positive",
        "Y_ORIENT": "Positive", "IS_ROTATED": 1, "AcquireTime_RBV": 0.001, "Gain_RBV": 0.0, "RESOLUTION": 31.22,
        "ReverseX_RBV": "No", "ReverseY_RBV": "No", "ArraySizeX_RBV": 286, "ArraySizeY_RBV": 942,
        "NDArrayPort_RBV": "PS107", "ArraySize0_RBV": 286, "ArraySize1_RBV": 942}

ROWS = screen.PIXEL_ROWS            # crop rows that hold pixels
COLUMNS = screen.HAND_CROP[2] - screen.HAND_CROP[0]
# the crop's pixel (row i, column c) is the sensor's (row 270 + c, column 396 + i) at the trained orientation
SENSOR_ROW0 = screen.TRAINED["MinY_RBV"] + screen.HAND_CROP[0]
SENSOR_COL0 = screen.TRAINED["MinX_RBV"]

DARK, READ_NOISE, GAIN, SATURATION = 31, 6.3, 4.0, 4095
COUNTS = 7.0e5                      # beam counts in a frame at full charge
X0, DISTORTION = 222.0, 0.30        # unstreaked centre column, and its change per row
BANDS = {"drive": {"row": 104.0, "rows_rms": 14.0, "x_rms": 4.6, "chirp": 0.8},
         "witness": {"row": 145.0, "rows_rms": 4.9, "x_rms": 5.5, "chirp": 0.2}}
SEPARATION = 41.0                   # rows between the bands when the model's split is valid
KICK_ROWS = 1.6                     # rows the TCAV's energy kick moves the beam, signed by the polarity


class Camera:
    def __init__(self, settings: dict | None = None, seed: int | None = None):
        self.settings = dict(LIVE if settings is None else settings)
        self.rng = np.random.default_rng(seed)
        shape = self.settings["SizeY_RBV"], self.settings["SizeX_RBV"]
        self._bank = [np.clip(np.round(DARK + READ_NOISE * self.rng.standard_normal(shape)), 0, None).astype(np.int16)
                      for _ in range(8)]
        self._rows = np.arange(ROWS, dtype=float)[:, None]
        self._cols = np.arange(COLUMNS, dtype=float)[None, :]

    def crop(self, look: dict) -> np.ndarray:
        """The beam's counts in the hand crop's pixel rows (ROWS x COLUMNS, float), noise-free.

        `look`: polarity (+1, -1, or 0 for unstreaked), streak (S, m/m), spacing (m, drive minus witness z: positive
        with the witness trailing), sigma_z_drive and sigma_z_witness (m), drive_fraction, counts (total), separation
        (rows between the bands), arrival (m of z common to both bunches), row_shift and column_shift (pixels)."""
        pixel = self.settings["RESOLUTION"] * 1e-6
        p, s = look["polarity"], look["streak"]
        image = np.zeros((ROWS, COLUMNS))
        z = {"drive": look["spacing"] / 2, "witness": -look["spacing"] / 2}
        length = {"drive": look["sigma_z_drive"], "witness": look["sigma_z_witness"]}
        charge = {"drive": look["drive_fraction"], "witness": 1 - look["drive_fraction"]}
        for name, b in BANDS.items():
            centre_row = (BANDS["drive"]["row"] + (look["separation"] if name == "witness" else 0.0)
                          + look["row_shift"] + p * KICK_ROWS)
            u = (self._rows - centre_row) / b["rows_rms"]
            weight = charge[name] * np.exp(-0.5 * u * u) / b["rows_rms"]
            chirp = b["chirp"]
            mean_z = look["arrival"] + z[name] + chirp * length[name] * u
            centre = X0 + DISTORTION * (self._rows - 120.0) + look["column_shift"] + p * s * mean_z / pixel
            width = np.sqrt(b["x_rms"] ** 2 + (p * s * length[name] * np.sqrt(1 - chirp ** 2) / pixel) ** 2)
            image += weight * np.exp(-0.5 * ((self._cols - centre) / width) ** 2) / width
        total = image.sum()
        return image * (look["counts"] / total) if total > 0 else image

    def frame(self, look: dict | None) -> np.ndarray:
        """One frame of the camera's ROI, flat as the camera publishes it (int16); `look` None: no beam."""
        c = self.settings
        raw = self._bank[self.rng.integers(len(self._bank))].copy()
        raw = np.roll(raw, int(self.rng.integers(raw.shape[0])), axis=0)
        if look is not None and look["counts"] > 0:
            signal = self.crop(look)
            signal = np.clip(signal + np.sqrt(GAIN * signal) * self.rng.standard_normal(signal.shape), 0, None)
            # the crop's pixels in the ROI: crop (i, col) -> sensor (SENSOR_ROW0 + col, SENSOR_COL0 + i)
            r0, c0 = SENSOR_ROW0 - c["MinY_RBV"], SENSOR_COL0 - c["MinX_RBV"]
            block = signal.T                                    # (COLUMNS, ROWS): sensor rows x sensor columns
            rr = slice(max(r0, 0), min(r0 + COLUMNS, raw.shape[0]))
            cc = slice(max(c0, 0), min(c0 + ROWS, raw.shape[1]))
            if rr.start < rr.stop and cc.start < cc.stop:
                part = block[rr.start - r0:rr.stop - r0, cc.start - c0:cc.stop - c0]
                raw[rr, cc] = np.clip(raw[rr, cc] + np.round(part), 0, SATURATION).astype(np.int16)
        for _ in range(int(self.rng.poisson(5))):              # hot pixels
            raw[self.rng.integers(raw.shape[0]), self.rng.integers(raw.shape[1])] = self.rng.integers(1200, 3000)
        return raw.reshape(-1)
