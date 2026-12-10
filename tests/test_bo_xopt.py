"""bo.py against Zihan's notebook (cells 70 and 79 of Live_test_LPS_BO-20260323_ZZ.ipynb) and his 2026-03-23 run's
Xopt dump, with Xopt 2.7: his generator's settings are ours, field by field; given the same data, VOCS and torch seed,
our candidates are his notebook setup's; and they come close to the ones his run recorded, which can't be reproduced
exactly. His recorded candidates aren't reproduced exactly because the acquisition's optimiser starts from random points
(torch's generator, which his runs didn't seed) and stops at max_time, and ran on his torch and botorch versions; his
dump also holds four rows per evaluation (the evaluation returned arrays), which these tests feed as they are.

Xopt is in the ACR production environment, not in this repo's pixi environment: these are skipped there. Run them
where Xopt 2.7 is; this file imports only bo.py (numpy, Xopt), so pyepics needn't be there:

    PYTHONPATH=. python -m pytest tests/test_bo_xopt.py        # e.g. with lcls-mbrl's slac-rl environment's python
"""
import importlib.util
import json

import numpy as np
import pytest
import yaml

from conftest import DUMP, NOTEBOOK, REPO
from lcls_lps_deploy import bo

needs_xopt = pytest.mark.skipif(importlib.util.find_spec("xopt") is None,
                                reason="needs Xopt 2.7 (run where it is, e.g. slac-rl: tests/test_bo_xopt.py)")
needs_dump = pytest.mark.skipif(not DUMP.exists(), reason=f"needs Zihan's Xopt dump {DUMP}")


@pytest.fixture(autouse=True)
def episodes_apart():
    """conftest's would import advise, and with it pyepics: nothing here starts an episode."""


@pytest.fixture(autouse=True)
def test_policy():
    """conftest's would import advise too: nothing here uses the policy."""


def dump():
    """His run's VOCS, generator block and data rows (each variable and his objective, mse_lat_deter), in order."""
    d = yaml.safe_load(DUMP.read_text())
    names = list(d["vocs"]["variables"]) + list(d["vocs"]["objectives"])
    rows = [{n: float(d["data"][n][i]) for n in names} for i in sorted(d["data"][names[0]], key=int)]
    return d["vocs"], d["generator"], rows


def his_generator(vocs: dict, rows: list[dict]):
    """His notebook's setup (cells 70 and 79), as he ran it, on `vocs` and `rows`: the Xopt object's generator."""
    import pandas as pd
    from xopt import Evaluator, Xopt
    from xopt.generators.bayesian import UpperConfidenceBoundGenerator
    from xopt.vocs import VOCS

    vocs = VOCS.from_yaml(yaml.safe_dump(vocs)) if hasattr(VOCS, "from_yaml") else VOCS(**vocs)   # Xopt 3: no from_yaml
    evaluator = Evaluator(function=lambda inputs: {})
    generator = UpperConfidenceBoundGenerator(vocs=vocs)
    generator.numerical_optimizer.max_time = 60
    generator.n_interpolate_points = 3
    generator.gp_constructor.use_low_noise_prior = False
    X = Xopt(evaluator=evaluator, generator=generator, vocs=vocs)
    X.add_data(pd.DataFrame(rows))
    return X.generator


@needs_xopt
@needs_dump
def test_settings_are_his():
    """Our generator's settings, field by field, are those his dump recorded (all but its timings), serialised as Xopt
    dumped his; and his notebook's cell 79 sets the ones bo.SETTINGS names."""
    from xopt import Evaluator, Xopt

    vocs, recorded, _ = dump()
    ours = bo.generator(vocs["variables"], "mse_lat_deter", bo.SETTINGS)
    got = yaml.safe_load(Xopt(evaluator=Evaluator(function=lambda inputs: {}), generator=ours, vocs=ours.vocs).yaml())
    got = got["generator"]
    import xopt
    if int(xopt.__version__.split(".")[0]) >= 3:       # lcls-srv01's Xopt 3.3.0 (12-09): its optimiser's default cap
        recorded["numerical_optimizer"]["max_iter"] = 1000      # is 1000 iterations, his 2.7 runs' 2000; the rest is his

    def same(want, have, path):                     # each field he recorded; newer Xopt's added fields left out
        if isinstance(want, dict) and isinstance(have, dict):
            for k, v in want.items():
                assert k in have, f"{path}{k}"
                same(v, have[k], f"{path}{k}.")
        else:
            assert have == want, path

    same({k: v for k, v in recorded.items() if k != "computation_time"}, got, "")
    cell = next("".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
                if "UpperConfidenceBoundGenerator(vocs=vocs)" in "".join(c["source"]))
    assert "numerical_optimizer.max_time = 60" in cell and "n_interpolate_points = 3" in cell
    assert "use_low_noise_prior = False" in cell


@needs_xopt
@needs_dump
@pytest.mark.parametrize("rows, seed", [(12, 0), (12, 1), (40, 2)])
def test_candidates_are_his_notebooks(rows, seed):
    """Given his first `rows` rows of data, his VOCS and the same torch seed, bo.candidates() gives his notebook
    setup's next points (the candidate and the two interpolated to it from his last row), to 1e-9 of the box."""
    import torch

    vocs, _, data = dump()
    g = his_generator(vocs, data[:rows])
    torch.manual_seed(seed)
    his = g.generate(1)
    ours = bo.candidates(vocs["variables"], data[:rows], {**bo.SETTINGS, "objective": "mse_lat_deter", "seed": seed})
    assert len(his) == len(ours) == 3
    for h, o in zip(his, ours):
        for name, (lo, hi) in vocs["variables"].items():
            assert o[name] == pytest.approx(h[name], abs=1e-9 * (hi - lo)), name


@needs_xopt
@needs_dump
def test_candidates_come_close_to_his_recorded_ones():
    """The closest thing to his history: from his first 12, 24 and 36 rows, the best of 4 torch seeds puts our candidate
    within 5 % of the box (in every variable) of the one his run went to next. Not exact (the module's docstring), and
    it depends on the torch and botorch versions and the thread count: a failure in another environment (the ACR one)
    is a different optimiser path, not a change in bo.py, as long as test_candidates_are_his_notebooks passes."""
    vocs, _, data = dump()
    names, box = list(vocs["variables"]), np.array([b[1] - b[0] for b in vocs["variables"].values()])
    for rows in (12, 24, 36):
        recorded = np.array([data[rows + 8][n] for n in names])            # 3 evaluations of 4 rows: the third
        best = min(np.max(np.abs(np.array([c[-1][n] for n in names]) - recorded) / box)
                   for c in (bo.candidates(vocs["variables"], data[:rows],
                                           {**bo.SETTINGS, "objective": "mse_lat_deter", "seed": s}) for s in range(4)))
        assert best < 0.05, rows




@needs_xopt
def test_an_episode_through_real_xopt():
    """bo.Episode with Xopt itself: the start read N_INIT times (three rows at one point), then the generator's first
    candidate and the two points interpolated to it from where the beam is, all inside the box arm point +- budget."""
    manifest = json.loads((REPO / "policies/lcls_smoke_linear_6knob/policy.json").read_text())
    budget = np.array([1.0, 2.0, 1.0, 3.0, 20.0, 2.0])
    start = dict(zip(["ACCL:LI21:1:L1S_ADES", "ACCL:LI21:1:L1S_PDES", "ACCL:LI21:180:L1X_ADES",
                      "ACCL:LI21:180:L1X_PDES", "ACCL:LI22:1:ADES", "ACCL:LI22:1:PDES"],
                     [105.6, -26.0, 18.6, -165.0, 5230.0, -37.2]))
    p = bo.Policy(manifest, budget, start, {"seed": 0})
    reading = {"time_fwhm_px": 44.0, "energy_fwhm_px": 18.0, "time_rms_px": 38.0, "energy_rms_px": 40.0}
    e = bo.Episode(p, {"time_fwhm_px": 40.0, "energy_fwhm_px": 20.0}, reading)
    for k in range(2):
        e.advance(np.zeros(6), np.zeros(6), {**reading, "time_fwhm_px": 44.0 + k})
    points = [e.target, *e.queue]
    assert len(e.rows) == 3 and len(points) == 3 and np.ptp([[r[pv] for pv in start] for r in e.rows], axis=0).max() == 0
    np.testing.assert_allclose(points, [points[2] * j / 3 for j in (1, 2, 3)], atol=1e-9)  # from the start (net 0)
    assert np.all(np.abs(points[2]) <= budget + 1e-9) and np.any(points[2] != 0)
