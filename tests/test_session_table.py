"""Tools/session_table.py on a day's records made by advise and actuate (a closed-loop run on the soft IOC), and
on a step record copied back beside them."""
import csv
import importlib.util
import json

import numpy as np
import pytest

from conftest import REPO, needs_lcls
from test_actuate import armed, fresh  # noqa: F401 (fixtures)
from test_advise import clean, fake, start  # noqa: F401 (clean: autouse)
from lcls_lps_deploy import advise, session

spec = importlib.util.spec_from_file_location("session_table", REPO / "tools" / "session_table.py")
session_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(session_table)


def test_local_paths_and_step_fields(tmp_path):
    """A host path maps under the copied-back data folder; a step record gives its reading, shots and PV medians, and
    the kept shots' time FWHM in each half of the capture."""
    host = "/home/physics/rwu4/lcls-lps-rl-deploy/data/2026-12-10_S5/step_121500.json"
    assert session_table.local(host, tmp_path) == tmp_path / "2026-12-10_S5" / "step_121500.json"
    path = session_table.local(host, tmp_path)
    path.parent.mkdir()
    path.write_text(json.dumps({"valid": True, "shots": 5, "kept": 3, "frames": 4,
                                "reading": {"time_fwhm_px": 40.0, "energy_fwhm_px": 20.0},
                                "rf": {"ACCL:LI22:1:PDES": {"median": -37.2}},
                                "tcav": {"TCAV:DMPH:360:0:FB_FAST_AACTCUHBR": {"median": 50.0}},
                                "drift": {"BLEN:LI24:886:BIMAXCUHBR": {"median": 3000.0}},
                                "beam": {"TORO:CLTH:108:TMIT": {"median": 1.05e9}},
                                "slow": {"FBCK:FB04:LG01:S5DES": 3300.0},
                                "per_frame": {"timestamp": [0.0, 1.0, 2.0, 3.0], "rejected": [None, None, "edge", None],
                                              "widths": [{"time_fwhm_px": 40.0}, {"time_fwhm_px": 44.0},
                                                         {"time_fwhm_px": 90.0}, {"time_fwhm_px": 38.0}]}}))
    fields = session_table.step_fields(path)
    assert fields["read_time_fwhm_px"] == 40.0 and fields["kept"] == 3 and fields["frames"] == 4
    assert fields["median ACCL:LI22:1:PDES"] == -37.2 and fields["median BLEN:LI24:886:BIMAXCUHBR"] == 3000.0
    assert fields["median TORO:CLTH:108:TMIT"] == 1.05e9 and fields["FBCK:FB04:LG01:S5DES"] == 3300.0
    # the halves split at 1.5 s; the rejected frame at 2 s is left out
    assert fields["time_fwhm_first_px"] == pytest.approx(42.0) and fields["time_fwhm_second_px"] == pytest.approx(38.0)
    assert session_table.step_fields(tmp_path / "missing.json") == {}


@needs_lcls
def test_table_of_a_closed_loop_run(armed, monkeypatch):     # noqa: F811
    """A run that stops with the budget used up: the episode's start, the run's start, two applied proposals each with
    its ledger writes (the 1 deg phase budgets at 0.5 deg a write), the undecided third, and the stop with its reason, in
    time order; written as CSV."""
    start(monkeypatch, *[fake() for _ in range(6)])
    monkeypatch.setattr(advise.policy(), "act", lambda inputs: np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    advise.run(None)
    day = advise._day()
    rows = session_table.table(day)
    assert [r["event"] for r in rows] == ["goal", "run started"] + ["proposal"] * 3 + ["run stopped"]
    proposals = rows[2:5]
    assert [p["decision"] for p in proposals] == ["applied (unattended)"] * 2 + [None]
    assert [p["writes"].count("done") for p in proposals] == [2, 2, 0]
    assert proposals[1]["applied_L1S_A"] == 0.0 and proposals[1]["change_L2_P"] == proposals[1]["applied_L2_P"]
    assert proposals[0]["time_fwhm_px"] == 40.0 and proposals[0]["goal_time_fwhm_px"] == pytest.approx(42.0)
    assert rows[-1]["detail"] == "the budget used up on every knob"
    monkeypatch.setattr("sys.argv", ["session_table.py", str(day)])          # the command line writes the same rows
    session_table.main()
    with open(day / "table.csv") as f:
        assert len(list(csv.DictReader(f))) == len(rows)
    assert session.DATA in day.parents
