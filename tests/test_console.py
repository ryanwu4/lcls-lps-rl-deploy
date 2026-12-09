"""The console's calls. check_pvs(), watch() and peek_strip() on the soft IOC run only where its data are
(conftest.py); status() runs everywhere on records written here.
"""
import datetime
import json

import numpy as np
import pytest

from conftest import BACKGROUND, NOT_NUMBERS, NOT_SERVED, background, needs_lcls, served, snapshots
from lcls_lps_deploy import pvs, screen, session


@needs_lcls
def test_check_pvs(replay, tmp_path, monkeypatch):
    """Every PV in pvs.READ answers on the soft IOC but the four XTCAV names and the four string or array labels it
    doesn't serve, with the value it serves."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    replay()
    summary = session.check_pvs()
    missing = NOT_SERVED + NOT_NUMBERS
    assert sorted(summary["missing"]) == sorted(missing) and summary["answered"] == len(pvs.READ) - len(missing)
    read = summary["read"]
    assert read[pvs.CAMERA]["elements"] == 1024 * 1024
    values = [served(s) for s in snapshots()]
    assert all(read[name]["value"] in [v[name] for v in values] for name in pvs.SLOW)
    assert all(r["age_s"] >= 0 for r in read.values() if r)
    [record] = tmp_path.glob("*_S9/check_pvs_*.json")
    assert json.loads(record.read_text()) == json.loads(json.dumps(summary))


def test_status(tmp_path, monkeypatch):
    """status() from today's records: two steps, the second valid, and a record of another call; yesterday's step
    doesn't count."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    today = f"{datetime.date.today():%Y-%m-%d}"
    yesterday = f"{datetime.date.today() - datetime.timedelta(days=1):%Y-%m-%d}"
    step = {"valid": False, "reading": None, "shots": 5, "background": "b.npz"}
    for date, name, record in [(yesterday, "step_090000", {**step, "valid": True}), (today, "step_100000", step),
                               (today, "step_100030", {**step, "valid": True, "reading": {"time_fwhm_px": 40.0}})]:
        (tmp_path / f"{date}_S5").mkdir(exist_ok=True)
        (tmp_path / f"{date}_S5" / f"{name}.json").write_text(json.dumps(record))
    (tmp_path / f"{today}_S9").mkdir()
    (tmp_path / f"{today}_S9" / "check_pvs_095900.json").write_text("{}")
    summary = session.status()
    assert {k: summary[k] for k in ("date", "records", "steps", "valid_steps")} == {
        "date": today, "records": 3, "steps": 2, "valid_steps": 1}
    assert summary["last_step"] == {"path": str(tmp_path / f"{today}_S5" / "step_100030.json"), "valid": True,
                                    "reading": {"time_fwhm_px": 40.0}, "shots": 5, "background": "b.npz"}
    monkeypatch.setattr(session, "DATA", tmp_path / "none")
    assert session.status() == {"date": today, "records": 0, "first": None, "latest": None, "steps": 0,
                                "valid_steps": 0}


@needs_lcls
def test_watch(replay, tmp_path, monkeypatch):
    """watch() on the soft IOC: each look is peek()'s newest frame (the same one again if none came since: the IOC
    keeps its last); only a summary is saved."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    published = [np.asarray(s[pvs.CAMERA], np.int16) for s in snapshots()]
    replay()
    looks = session.watch(session.load_background(BACKGROUND), seconds=3, every_s=1.0)
    assert len(looks) >= 2
    for look in looks:
        frames = [a for a in published if screen.shot(a, background())["widths"] == look["widths"]]
        assert frames and screen.shot(frames[0], background())["rejected"] == look["rejected"]
    [record] = tmp_path.glob("*_S3/watch_*.json")
    assert json.loads(record.read_text())["looks"] == json.loads(json.dumps(looks))
    assert not list(tmp_path.glob("*_S3/*.npz"))                  # no frames saved


@needs_lcls
def test_peek_strip(replay, tmp_path, monkeypatch):
    """peek_strip() on the soft IOC: each frame's rejection and widths, redone from the crops it saved, and the
    reading of the kept ones."""
    monkeypatch.setattr(session, "DATA", tmp_path)
    replay()
    summary = session.peek_strip(session.load_background(BACKGROUND), shots=8, every_s=0.25)
    [record] = tmp_path.glob("*_S3/peek_strip_*.json")
    saved = np.load(record.with_suffix(".npz"))
    frames = summary["per_frame"]
    assert summary["frames"] == len(saved["crops"]) == len(frames["pulse_id"])
    kept = [w for w, r in zip(frames["widths"], frames["rejected"]) if r is None]
    assert len(kept) == 8 and summary["reading"] == screen.reading(kept)
    for crop, w in zip(saved["crops"], frames["widths"]):
        if w is not None:
            assert screen.shot_widths(crop) == pytest.approx(w, rel=1e-12)       # the saved copy sums in
                                                                                    # another order
    assert json.loads(record.read_text()) == json.loads(json.dumps(summary))
    assert record.with_suffix(".png").stat().st_size > 0
