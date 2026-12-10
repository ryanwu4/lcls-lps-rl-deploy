"""The reading against what the training data and Zihan's runs computed, on stored frames: the widths against lcls-mbrl's
analysis/lcls_features.py (which built the training data), the crop against Zihan's handoff (lps_handoff/lps_data.py),
his notebook and his processed crops, the reading against the evaluation table's mean of ln widths, and the widths and
objectives against what his BO run recorded. They run only where lcls-mbrl's data are (conftest.py)."""
import csv
import random

import numpy as np
import pytest
import yaml

from pathlib import Path

from conftest import (DUMP, FEATURES, HANDOFF, LCLS, NOTEBOOK, RAW, RUN, TABLE, background, functions, needs_lcls,
                      needs_sources)
from lcls_lps_deploy import bo, controller, pvs, screen

S3DF = "/sdf/data/ad/ard/u/zihanzhu/exp/lcls_tuning/"         # the raw shots' prefix, here lcls-mbrl/data/raw
FOLDERS = {"20251022_LPS_NC_HXR": "2025-10-22", "20260323_LPS_NC_HXR": "2026-03-23", "20250515_LPS_NC_HXR": "2025-05-15"}
KEYS = {"x_fwhm": "time_fwhm_px", "x_rms": "time_rms_px", "x_w90": "time_w90_px", "x_mu": "time_centre_px",
        "y_fwhm": "energy_fwhm_px", "y_rms": "energy_rms_px", "y_w90": "energy_w90_px", "y_mu": "energy_centre_px",
        "img_sum": "sum", "img_max": "peak"}


def features():
    return functions(FEATURES, ["widths", "feats"],
                     "import numpy as np\nfrom scipy.ndimage import gaussian_filter1d\nfrom scipy.signal import peak_widths")


def notebook():
    return functions(NOTEBOOK, ["crop_img_sc", "calculate_fwhm"],
                     "import numpy as np, scipy, scipy.ndimage\nfrom scipy.ndimage import gaussian_filter1d\n"
                     "from scipy.signal import find_peaks, peak_widths\norig_bins = 256")


def handoff():
    return functions(HANDOFF, ["crop_img_sc"], "import numpy as np, scipy.ndimage\nRAW_SHAPE = (1024, 1024)\nCROP = 256")


def table(shift: str) -> list[dict]:
    """The shot table's rows of `shift` with a raw and a processed file here, with their local paths (CONTEXT_jessie.md
    3.3: the S3DF prefixes map onto lcls-mbrl/data)."""
    with open(TABLE) as f:
        rows = [r for r in csv.DictReader(f) if r["shift"] == shift and r["raw_path"] and r["processed_path"]]
    out = []
    for r in rows:
        raw = LCLS / "data/raw" / r["raw_path"].removeprefix(S3DF)
        processed = LCLS / "data/processed" / Path(r["processed_path"]).parent.name / Path(r["processed_path"]).name
        if processed.exists() and raw.exists():
            out.append({**r, "raw": raw, "processed": processed})
    return out


def shots(shift: str, n: int, seed: int = 0) -> list[dict]:
    """`n` of them at random."""
    rows = table(shift)
    assert len(rows) >= n, f"{len(rows)} shots of {shift} here"
    return random.Random(seed).sample(rows, n)


def shift_background(folder: str) -> np.ndarray:
    return np.load(LCLS / "data/raw" / folder / "Data/lps/bkgrnd_img_avg.npy")


def image(path) -> np.ndarray:
    return np.asarray(np.load(path, allow_pickle=True).item()[pvs.CAMERA])


@needs_lcls
@needs_sources
def test_widths_are_lcls_features(monkeypatch):
    """Every width of every crop, as lcls_features.feats reads the same processed file, in all four folders."""
    monkeypatch.setattr(screen, "WHOLE_TIME", False)       # the training data's and his peak_widths
    feats = features()["feats"]
    for folder in ("train_dir", "test_dir", "new_train_dir", "new_test_dir"):
        for path in sorted((LCLS / "data/processed" / folder).glob("*.npy"))[:15]:
            expected = feats(str(path))
            got = screen.shot_widths(np.load(path))
            assert {KEYS[k]: v for k, v in expected.items()} == pytest.approx(
                {KEYS[k]: got[KEYS[k]] for k in expected}, rel=0, abs=0, nan_ok=True)


@needs_lcls
@needs_sources
@pytest.mark.parametrize("folder", list(FOLDERS))
def test_crop_is_zihans(folder):
    """The crop equals his handoff's crop_img_sc and his notebook's on raw shots of three shifts, the beam on an edge
    among them: the same image, centre and edge flag."""
    bg = shift_background(folder)
    theirs = {"handoff": handoff()["crop_img_sc"], "notebook": notebook()["crop_img_sc"]}
    for row in shots(FOLDERS[folder], 8):
        data = image(row["raw"])
        mine = screen.crop(data, bg)
        for name, crop_img_sc in theirs.items():
            cut, x, y, err = crop_img_sc(data, bg) if name == "handoff" else crop_img_sc(data.copy(), bg)
            assert (x, y, err) == (mine.x, mine.y, bool(mine.edges) or mine.image is None), name
            assert np.array_equal(cut, mine.image), name


@needs_lcls
@needs_sources
@pytest.mark.parametrize("folder", ["20251022_LPS_NC_HXR", "20260323_LPS_NC_HXR"])
def test_crop_reproduces_the_processed_crops(folder):
    """On the two shifts whose processed crops the frozen crop rebuilt (2025-10-22, 2026-03-23), the crop of a raw
    shot with the shift's background is its processed crop (to float rounding), and its widths the processed crop's."""
    bg = shift_background(folder)
    for row in shots(FOLDERS[folder], 10, seed=1):
        processed = np.load(row["processed"])
        mine = screen.crop(image(row["raw"]), bg).image
        np.testing.assert_allclose(mine, processed, rtol=0, atol=1e-9)
        a, b = screen.shot_widths(mine), screen.shot_widths(processed)
        assert a == pytest.approx(b, rel=1e-9, nan_ok=True)


@needs_lcls
@needs_sources
def test_fwhm_is_the_notebooks_on_its_live_frames(monkeypatch):
    """His live objective frame is the crop min-max normalised (get_img_and_proc) and its FWHMs calculate_fwhm's. The
    normalisation is a pure rescale (the crop is clipped at 0), so the widths are the crop's; calculate_fwhm takes the
    highest interior peak where widths() takes the highest point, the same on every frame of the run."""
    monkeypatch.setattr(screen, "WHOLE_TIME", False)       # the training data's and his peak_widths
    calculate_fwhm = notebook()["calculate_fwhm"]
    bg = background()
    for path in sorted(RUN.glob("*_[1-5]_data.npy"))[:40]:
        c = screen.crop(image(path), bg).image
        if c is None:
            continue
        live = (c - c.min()) / (c.max() - c.min() + 1e-8)
        mine = screen.shot_widths(c)
        assert calculate_fwhm(live.sum(axis=0)) == pytest.approx(mine["time_fwhm_px"], rel=1e-6)
        assert calculate_fwhm(live.sum(axis=1)) == pytest.approx(mine["energy_fwhm_px"], rel=1e-6)


@needs_lcls
def test_objectives_are_his_recorded_ones(monkeypatch):
    """On each of his run's 33 stored objective frames (_data_for_opt.npy, the min-max normalised crop his evaluation
    read): the time and energy FWHMs are the x_fwhm and y_fwhm his Xopt dump recorded, and bo.objective's mse_fwhm, with
    the goal's FWHMs those of his target (target1.npy, cropped with the shift's background), is his mse_fwhm. His mse_img
    (1000 x the pixel MSE to the normalised target) reproduces too, though bo.py doesn't take it."""
    monkeypatch.setattr(screen, "WHOLE_TIME", False)       # the training data's and his peak_widths
    data = yaml.safe_load(DUMP.read_text())["data"]
    rows = sorted(data["x_fwhm"], key=int)[::4]                     # his dump has 4 rows per evaluation
    recorded = {k: [float(data[k][r]) for r in rows] for k in ("x_fwhm", "y_fwhm", "mse_fwhm", "mse_img")}
    frames = sorted(RUN.glob("*_data_for_opt.npy"))
    assert len(frames) == len(rows) == 33
    target = screen.crop(np.load(RAW / "target1.npy").ravel(), background()).image
    target = (target - target.min()) / (target.max() - target.min() + 1e-8)
    goal = {"time_fwhm_px": screen.shot_widths(target)["time_fwhm_px"],
            "energy_fwhm_px": screen.shot_widths(target)["energy_fwhm_px"]}
    for i, path in enumerate(frames):
        frame = np.load(path)
        w = screen.shot_widths(frame)
        assert w["time_fwhm_px"] == pytest.approx(recorded["x_fwhm"][i], rel=1e-9)
        assert w["energy_fwhm_px"] == pytest.approx(recorded["y_fwhm"][i], rel=1e-9)
        assert bo.objective("x_fwhm", w, goal, []) == w["time_fwhm_px"]
        # his evaluation cast the target crop to float32 before normalising it: its FWHMs differ from ours by ~1e-6
        assert bo.objective("mse_fwhm", w, goal, []) == pytest.approx(recorded["mse_fwhm"][i], rel=1e-5)
        assert 1000 * np.mean((frame - target) ** 2) == pytest.approx(recorded["mse_img"][i], rel=1e-6)


@needs_lcls
@needs_sources
def test_reading_is_the_evaluation_mean_of_ln_widths(monkeypatch):
    """A step of an evaluation's five raw shots reads, per width, the exponential of the mean of the ln widths that
    lcls_features gives its processed crops: the evaluation table the policy trained on (analysis/critic/a1_structure.py:
    mean of np.log over an evaluation's shots)."""
    monkeypatch.setattr(screen, "WHOLE_TIME", False)       # the training data's and his peak_widths
    feats = features()["feats"]
    evaluations = {}
    for r in table("2026-03-23"):
        evaluations.setdefault(r["timestamp"], []).append(r)
    done = 0
    for _, group in sorted(evaluations.items()):
        read = screen.read_step([image(r["raw"]) for r in group], background(), 5)
        if len(group) != 5 or len(read.kept) != 5:
            continue
        expected = [feats(str(r["processed"])) for r in group]
        for key, mine in KEYS.items():
            if mine in controller.READING:
                np.testing.assert_allclose(np.log(read.reading[mine]), np.mean(np.log([e[key] for e in expected])),
                                           rtol=0, atol=1e-9)
        done += 1
        if done == 6:
            break
    assert done == 6


def test_shot_cuts_and_checks(monkeypatch):
    """Each shot's cuts in order (no beam, edge, peak, sum, widths; the "sum" beam bright rather than wide, as a beam
    wide in both would read as noise, BEAM_FREE_RMS), and the step's checks: kept shots, and in at most
    half the frames read, no beam, the beam on an edge, a width at the training cut."""
    bg = np.zeros(screen.SHAPE)
    y, x = np.mgrid[:1024, :1024]

    def beam(cx=500, cy=500, sx=20, sy=10, peak=2000.0):
        return (peak * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))).astype(np.int16).ravel()

    good, dark = beam(), np.zeros(1024 * 1024, np.int16)
    cases = {"good": good, "no beam": dark, "edge": beam(cx=2), "peak": beam(peak=300.0), "sum": beam(sx=40, sy=30),
             "size": np.zeros(100, np.int16)}
    got = {name: screen.shot(data, bg)["rejected"] for name, data in cases.items()}
    assert got == {"good": None, "no beam": "no beam", "edge": "edge", "peak": "peak", "sum": "sum", "size": "no beam"}
    monkeypatch.setattr(screen, "WIDTH_CUT", {"time_fwhm_px": 60.0})   # the smoothing keeps a FWHM above 4.7 px
    assert screen.shot(good, bg)["rejected"] == "widths"
    monkeypatch.undo()
    w = screen.shot(good, bg)["widths"]
    assert w["time_rms_px"] == pytest.approx(20, rel=0.01) and w["energy_rms_px"] == pytest.approx(10, rel=0.01)
    assert w["time_fwhm_px"] == pytest.approx(2.3548 * np.hypot(20, 2), rel=0.01)          # the 2 px smoothing
    read = screen.read_step([good] * 5 + [cases["edge"]] * 4, bg, 5)
    assert all(read.checks.values()) and read.kept == [0, 1, 2, 3, 4]
    assert read.reading["time_rms_px"] == pytest.approx(w["time_rms_px"])
    read = screen.read_step([good] * 2 + [cases["edge"]] * 3, bg, 5)
    assert [k for k, ok in read.checks.items() if not ok] == ["5 shots kept", "beam off the screen edges in most frames"]
    read = screen.read_step([dark] * 6, bg, 5)
    assert [k for k, ok in read.checks.items() if not ok] == ["5 shots kept", "beam: peak >= 400 in most frames"]
    assert read.reading is None and read.median is None


@needs_lcls
def test_frames_without_beam_are_no_beam():
    """Background frames (no beam on the screen) read against a zero background: noise that passes the peak, sum and
    width cuts (35 of 100 on 2025-03-05 without the rms rule), rejected as "no beam" by BEAM_FREE_RMS; and no kept shot
    of the replayed 2026-03-23 run comes near it."""
    frames = sorted((LCLS / "data/raw/20250305_LPS_NC_HXR/Data/lps/bkgrnd").glob("img_*.npy"))
    if not frames:
        pytest.skip("no 2025-03-05 background frames here")
    zero = np.zeros(screen.SHAPE)
    assert all(screen.shot(np.load(f).astype(float).ravel(), zero)["rejected"] == "no beam" for f in frames)
    kept = [s for s in (screen.shot(np.asarray(d[pvs.CAMERA], float), background())
                        for d in (np.load(p, allow_pickle=True).item() for p in sorted(RUN.glob("*_[1-5]_data.npy"))))
            if s["rejected"] is None]
    assert kept and max(min(s["widths"]["time_rms_px"], s["widths"]["energy_rms_px"]) for s in kept) < 50


def test_day_check_sign_needs_a_measured_slope():
    """The day check's L2 sign: from a slope 3 standard errors from 0 or more; a flat scan (a frozen camera, no
    response) reads "not measured" and keeps the step setting at 0.5; too few evaluations for the knobs that moved
    don't crash it."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("day_check", Path(__file__).parents[1] / "tools" / "day_check.py")
    dc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dc)
    rng = np.random.default_rng(0)
    base = {"L1S_A": 105.0, "L1S_P": -22.0, "L1X_A": 18.0, "L1X_P": -160.0, "L2_A": 5300.0, "L2_P": -38.0}

    def rows(slope_ln_per_deg, noise):
        out = []
        for d in np.r_[0, -np.arange(1, 6) * 0.1, np.arange(-4, 6) * 0.1]:
            t = 40 * np.exp(slope_ln_per_deg * d + noise * rng.standard_normal())
            out.append({"knobs": {**base, "L2_P": base["L2_P"] + d}, "switching": False, "noise_ln": {g: 0.03 for g in dc.GOALS},
                        "reading": {"time_fwhm_px": t, "energy_fwhm_px": 20 * np.exp(-0.5 * slope_ln_per_deg * d)}})
        return out
    good = rows(0.5, 0.03)
    s = dc.summary(good, dc.response(good))
    assert s["l2_phase_time_fwhm_sign_ok"] is True
    flat = rows(0.0, 0.0)
    s = dc.summary(flat, dc.response(flat))
    assert s["l2_phase_time_fwhm_sign_ok"] is None and s["step_setting"] == 0.5
    two = [{**r, "knobs": {**r["knobs"], "L1S_P": r["knobs"]["L1S_P"] + i}} for i, r in enumerate([good[0], good[5], good[-1]])]
    fit = dc.response(two)
    assert fit["moved"] == ["L1S_P", "L2_P"] and fit["per_step_gu"] == {}      # two knobs, three evaluations: no fit
    assert dc.summary(two, fit)["l2_phase_time_fwhm_sign_ok"] is None          # and no crash


def test_fwhm_reads_a_double_horned_profile_whole():
    """12-10: a double-horned time profile whose middle sat near half height read one horn (~13 px) or the whole bunch
    (~70 px) shot to shot. The time FWHM (WHOLE_TIME) takes the outermost crossings of peak_widths' height, leaving out
    a separate blob; on one lobe it is peak_widths' value, and the energy FWHM is always peak_widths'."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import peak_widths
    x = np.arange(256.0)
    one = 100 * np.exp(-0.5 * ((x - 128) / 10) ** 2)
    ps = gaussian_filter1d(one, 2)
    assert screen.widths(one, whole=True)[0] == peak_widths(ps, [int(np.argmax(ps))], rel_height=0.5)[0][0]
    horns = 50.0 * ((x > 93) & (x < 163)) + 50 * np.exp(-0.5 * ((x - 98) / 3) ** 2) + 48 * np.exp(-0.5 * ((x - 158) / 3) ** 2)
    whole = screen.widths(horns, whole=True)[0]
    assert 60 < whole < 75
    for dip in (5.0, 10.0):          # the middle below half height: peak_widths reads the higher horn alone
        p = horns - dip * ((x > 105) & (x < 151))
        assert screen.widths(p)[0] < 20 and screen.widths(p, whole=True)[0] == pytest.approx(whole)
    blob = horns + 80 * np.exp(-0.5 * ((x - 220) / 3) ** 2)          # past a gap to 0: not the bunch
    assert screen.widths(blob, whole=True)[0] == pytest.approx(whole)
    image = np.outer(one, horns - 10.0 * ((x > 105) & (x < 151)))    # img[E, t]
    w = screen.shot_widths(image)
    assert w["time_fwhm_px"] == pytest.approx(whole) and w["energy_fwhm_px"] == screen.widths(one)[0]
    assert screen.widths(np.zeros(256), whole=True)[0] == 0.0 and screen.widths(np.linspace(5.0, 0.0, 256), whole=True)[0] == 0.0
