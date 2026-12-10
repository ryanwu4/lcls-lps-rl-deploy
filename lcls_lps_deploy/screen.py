"""Image processing: Zihan Zhu's control-room crop of one frame of the XTCAV screen, the width estimator the policy's
training data were built with, each shot's cuts and the step reading.

crop() is crop_img_sc, the frozen copy of the control-room crop in Zihan's handoff (lps_handoff/lps_data.py; his
notebook's is the same), which reproduces the processed crops of 2025-10-22 and 2026-03-23. widths() is lcls-mbrl's
analysis/lcls_features.py, which built the per-shot widths the training data were made of, and the step reading is
the exponential of the mean over the step's shots of each width's logarithm, as the evaluation table was built
(analysis/critic/a1_structure.py) and the training env reads. Tests check them against those, against Zihan's notebook
functions and against the objectives his runs recorded.

Where Zihan's notebook computes live what lcls_features.py doesn't (a min-max normalised crop, a FWHM at the highest
interior peak, the peak cut), the training data's definition is kept; docs/LCLS_DIFFERENCES.md lists each.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import ndimage, signal

# The screen camera's readbacks in the archive's shifts (meas_shot_table.csv): 27.23 um/px on 2024-06, 27.47 since.
# Keys are the PV suffixes, as in pvs.CAMERA_SETTINGS.
TRAINED = {"RESOLUTION": 27.47, "ArraySize0_RBV": 1024, "ArraySize1_RBV": 1024}
SHAPE = (1024, 1024)    # crop_img_sc takes only this size
CROP = 256              # px: the crop's side, about the beam's centre
TOP_ROWS = 10           # crop_img_sc subtracts the mean of these rows after the background, and thresholds at
THRESHOLD = 10          # this times the mean of the same raw rows to locate the beam (the threshold only locates it)
EDGE_PX = 5             # crop_img_sc: the beam touches an edge if some row (column) is above threshold in all of the
                        # 5 outermost columns (rows)

# Each shot's cuts, the training data's: a shot is kept if it passes all of them, in this order; else it is rejected
# with the first it fails. The peak and sum cuts are those Zihan's processed folders were built with. His live cut
# (get_img_and_proc's threshold_peak, 850) isn't taken: on 2026-03-23 it rejected 32 % of the shots that pass 400, and
# the brighter ones it keeps read the time FWHM 7 % longer (mean ln shift 0.065 per evaluation, 5-shot noise ~0.03).
PEAK_MIN = 400.0                # counts: below this, missing beam
SUM_RANGE = (1e5, 1e7)          # counts
WIDTH_CUT = {"time_fwhm_px": 2.0, "energy_fwhm_px": 1.0}    # px: the training data's cut on each shot (a1_structure)
BEAM_FREE_RMS = 60.0            # px: a crop with both rms widths above this is noise, no beam (the shot table's beam_free
                                # frames read 70-78 px; every kept training shot, 9,595, reads 48 px or less on one axis)
WHOLE_TIME = True       # the time FWHM spans a double-horned profile (widths(whole=True), 12-10); False: the training
                        # data's peak_widths
WIDTHS = ("time_fwhm_px", "energy_fwhm_px", "time_rms_px", "energy_rms_px", "time_w90_px", "energy_w90_px")


class Crop(NamedTuple):
    image: np.ndarray | None    # CROP x CROP counts about the beam's centre, background-subtracted, clipped at 0; None
                                # without a beam to centre on, or for a frame of another size
    x: int | None               # the crop's centre column and row on the screen (crop_img_sc's x_mean, y_mean)
    y: int | None
    edges: tuple                # the screen edges the beam touches ("left", "right", "top", "bottom"): crop_img_sc's
                                # err


def crop(data: np.ndarray, background: np.ndarray) -> Crop:
    """crop_img_sc: subtract the background frame, then the mean of the top TOP_ROWS rows, and clip at 0; locate the
    beam at the centre of mass of the pixels above THRESHOLD times the raw top rows' mean; cut CROP x CROP about it from
    the unthresholded image, padding with 0 past the screen's edges."""
    if np.size(data) != SHAPE[0] * SHAPE[1]:
        return Crop(None, None, None, ())
    raw = np.asarray(data).reshape(SHAPE)
    image = raw - background
    image = image - np.mean(image[0:TOP_ROWS, :])
    image = np.clip(image, 0, np.inf)
    z = np.copy(image)
    z[z < THRESHOLD * np.mean(raw[0:TOP_ROWS, :])] = 0
    edges = tuple(side for side, touches in (("left", np.any(np.all(z[:, :EDGE_PX], axis=1))),
                                             ("right", np.any(np.all(z[:, -EDGE_PX:], axis=1))),
                                             ("top", np.any(np.all(z[:EDGE_PX, :], axis=0))),
                                             ("bottom", np.any(np.all(z[-EDGE_PX:, :], axis=0)))) if touches)
    with np.errstate(invalid="ignore", divide="ignore"):
        y, x = ndimage.center_of_mass(z)
    if np.isnan(x) or np.isnan(y):
        return Crop(None, None, None, edges)
    x, y = int(x), int(y)
    h = CROP // 2
    px0, px1 = max(0, h - x), max(0, x + h - SHAPE[1])
    py0, py1 = max(0, h - y), max(0, y + h - SHAPE[0])
    if px0 or px1 or py0 or py1:
        image = np.pad(image, ((py0, py1), (px0, px1)), mode="constant", constant_values=0)
        x += px0
        y += py0
    cut = image[y - h:y + h, x - h:x + h]
    if cut.shape != (CROP, CROP):
        return Crop(None, None, None, edges)
    return Crop(cut, x, y, edges)


def widths(p: np.ndarray, whole: bool = False) -> tuple:
    """lcls_features.widths of one projection (px): the FWHM of the projection smoothed by a 2 px Gaussian, at half its
    highest point (scipy's peak_widths); the rms and the 90 % core width of the projection clipped at 0; its mean.

    With `whole` (the time axis while WHOLE_TIME): the FWHM between the outermost crossings of that height, within the
    region about the highest point above a quarter of it. With one lobe above half height it is peak_widths' value."""
    ps = ndimage.gaussian_filter1d(p, 2)
    k = int(np.argmax(ps))
    fwhm = float(signal.peak_widths(ps, [k], rel_height=0.5)[0][0])
    if whole and fwhm > 0:
        fwhm = _whole_fwhm(ps, k)
    q = np.clip(p, 0, None)
    tot = q.sum()
    if tot <= 0:
        return fwhm, np.nan, np.nan, np.nan
    x = np.arange(len(q))
    mu = (q * x).sum() / tot
    rms = float(np.sqrt((q * (x - mu) ** 2).sum() / tot))
    c = np.cumsum(q) / tot
    w90 = float(np.interp(0.95, c, x) - np.interp(0.05, c, x))
    return fwhm, rms, w90, float(mu)


def _whole_fwhm(ps: np.ndarray, k: int) -> float:
    """peak_widths' height and interpolation at the outermost crossings: 12-10's double-horned current profile, its
    middle at about half height, read one horn (~13 px) or the whole bunch (~70 px) shot to shot. Lobes past a dip
    below a quarter of the highest point are left out: a separate blob, not the bunch."""
    prom, lb, rb = (v[0] for v in signal.peak_prominences(ps, [k]))
    _, _, left_q, right_q = (v[0] for v in signal.peak_widths(ps, [k], rel_height=0.75))
    lb, rb = max(lb, int(np.floor(left_q))), min(rb, int(np.ceil(right_q)))
    h = ps[k] - 0.5 * prom
    above = lb + np.flatnonzero(ps[lb:rb + 1] > h)
    i, j = max(above[0] - 1, lb), min(above[-1] + 1, rb)
    left = i + (h - ps[i]) / (ps[i + 1] - ps[i]) if ps[i] < h else i
    right = j - (h - ps[j]) / (ps[j - 1] - ps[j]) if ps[j] < h else j
    return float(right - left)


def shot_widths(image: np.ndarray) -> dict:
    """The widths of one crop (img[E, t]), as lcls_features.feats reads a processed crop: of its time projection (onto
    the columns) and its energy projection (onto the rows); with its sum and peak."""
    out = {}
    for name, axis in (("time", 0), ("energy", 1)):
        fwhm, rms, w90, mu = widths(image.sum(axis=axis), whole=WHOLE_TIME and name == "time")
        out.update({f"{name}_fwhm_px": fwhm, f"{name}_rms_px": rms, f"{name}_w90_px": w90, f"{name}_centre_px": mu})
    return {**out, "sum": float(image.sum()), "peak": float(image.max())}


def shot(data: np.ndarray, background: np.ndarray) -> dict:
    """One frame: its crop, its widths (None without a crop) and the first cut it fails, None if it is kept: "no beam"
    (nothing to centre on, or not a 1024 x 1024 frame), "edge" (the beam touches a screen edge), "no beam" again for a
    crop of noise (both rms widths above BEAM_FREE_RMS: the training data's beam_free frames), "peak" (below PEAK_MIN),
    "sum" (outside SUM_RANGE) or "widths" (a FWHM at or below WIDTH_CUT)."""
    c = crop(data, background)
    w = None if c.image is None else shot_widths(c.image)
    if w is None:
        rejected = "no beam"
    elif c.edges:
        rejected = "edge"
    elif min(w["time_rms_px"], w["energy_rms_px"]) > BEAM_FREE_RMS:
        rejected = "no beam"
    elif w["peak"] < PEAK_MIN:
        rejected = "peak"
    elif not SUM_RANGE[0] < w["sum"] < SUM_RANGE[1]:
        rejected = "sum"
    elif any(not w[k] > cut for k, cut in WIDTH_CUT.items()):
        rejected = "widths"
    else:
        rejected = None
    return {"crop": c, "widths": w, "rejected": rejected}


def accept(data: np.ndarray, background: np.ndarray) -> bool:
    """Whether a frame passes the shot cuts (shot())."""
    return shot(data, background)["rejected"] is None


def reading(kept: list[dict]) -> dict:
    """The step reading from its kept shots' widths: per width, the exponential of the mean of its natural logarithm
    (the training data's mean of ln widths over an evaluation's shots), in px."""
    return {k: float(np.exp(np.mean(np.log([w[k] for w in kept])))) for k in WIDTHS}


class StepReading(NamedTuple):
    shots: list             # each frame's shot(): its crop, widths and the cut it failed (None if kept)
    kept: list              # the indices of the kept frames
    median: np.ndarray | None   # the median of the kept crops; None without one
    reading: dict | None    # reading() of the kept shots; None without one
    checks: dict            # what a valid reading needs, each True or False


def read_step(frames: list[np.ndarray], background: np.ndarray, shots: int) -> StepReading:
    """One step's reading from its frames (flat arrays): each frame's shot(), and the reading of the kept ones. The
    reading is valid if all its checks pass: `shots` frames kept; and in at most half the frames read, no beam or too
    little (the peak or sum cut), the beam on a screen edge, or a width at the training cut. The last three say why
    shots were rejected: the first is a beam trip or the camera, the other two the beam itself (advise's beam state)."""
    per = [shot(data, background) for data in frames]
    kept = [i for i, s in enumerate(per) if s["rejected"] is None]
    half = len(per) / 2

    def rejected(*reasons):
        return sum(s["rejected"] in reasons for s in per)

    checks = {f"{shots} shots kept": len(kept) >= shots,
              f"beam: peak >= {PEAK_MIN:.0f} in most frames": rejected("no beam", "peak", "sum") <= half,
              "beam off the screen edges in most frames": rejected("edge") <= half,
              "widths above the training cut in most frames": rejected("widths") <= half}
    images = [per[i]["crop"].image for i in kept]
    return StepReading(per, kept, np.median(images, axis=0) if images else None,
                       reading([per[i]["widths"] for i in kept]) if kept else None, checks)
