"""The soft IOC the Channel Access tests share, and the code and data the comparisons use.

The soft IOC serves real frames of the LCLS XTCAV screen, each with the PV values Zihan Zhu's archive recorded with it
(raw shots of the 2026-03-23 shift), which are not in this repo, so these tests run only where lcls-mbrl's data are
(LCLS_MBRL, default next to this repo) and are skipped in CI. So are the comparisons with lcls-mbrl's
analysis/lcls_features.py, Zihan's handoff (lps_handoff/lps_data.py), his notebook and the objectives his runs recorded,
which need those. The BO comparisons also need Xopt 2.7 (test_bo.py).
"""
import ast
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lcls_lps_deploy import pvs

REPO = Path(__file__).resolve().parents[1]
LCLS = Path(os.environ.get("LCLS_MBRL", REPO.parent / "lcls-mbrl"))
SHIFT = LCLS / "data/raw/20260323_LPS_NC_HXR"
RAW = SHIFT / "Data/lps"
BACKGROUND = RAW / "bkgrnd_img_avg.npy"             # the shift's background, as Zihan's notebook took it
RUN = RAW / "xopt/2_mse_lat"                        # his BO run: 33 evaluations of 5 snapshots and an objective frame
DUMP = SHIFT / "20260323_2_mse_lat.yml"             # its Xopt dump: the data, VOCS and generator
N_FRAMES = 30                                       # the soft IOC's frames: the run's first 6 evaluations
needs_lcls = pytest.mark.skipif(not (BACKGROUND.exists() and RUN.exists()),
                                reason=f"needs the 2026-03-23 raw shots in {RAW}")
FEATURES = LCLS / "analysis/lcls_features.py"
HANDOFF = LCLS / "data/zihan_lps/lps_handoff/lps_data.py"
NOTEBOOK = LCLS / "Live_test_LPS_BO-20260323_ZZ.ipynb"
TABLE = LCLS / "meas_shot_table.csv"
needs_sources = pytest.mark.skipif(not (FEATURES.exists() and HANDOFF.exists() and NOTEBOOK.exists()),
                                   reason=f"needs lcls_features.py, lps_data.py and Zihan's notebook in {LCLS}")

# The PVs the soft IOC doesn't serve: the XTCAV's DMP0 names read None on 2026-03-23, and the notebook's were never
# recorded. Its DMPH names weren't recorded either: the IOC serves an on XTCAV under them (45-60 in the archive).
NOT_SERVED = ["TCAV:DMP0:360:0:FB_FAST_AACTCUHBR", "TCAV:DMP0:360:0:FB_FAST_PACTCUHBR"]   # read None on 03-23
NOT_NUMBERS = ["OTRS:DMPH:695:Image:TimeStampStr", "OTRS:DMPH:695:RESOLUTION.EGU", "PATT:SYS1:1:NSECHSTBR",
               "PATT:SYS1:1:SECHSTBR"]          # labels (pvs.SNAPSHOT) that are strings or arrays: the IOC serves numbers
MPS_LABELS = {"IOC:BSY0:MP01:PC_RATE": ["0 Hz", "1 Hz", "10 Hz", "30 Hz", "60 Hz", "120 Hz"],
              "BCS:MCC0:1:BEAMPMSV": ["FAULT", "OK"]}     # enum labels the IOC serves (pvs.MPS: the ones to read)
LABEL = ["ACCL:LI21:1:L1S_P", "ACCL:LI22:1:PDES", "OTRS:DMPH:695:Image:UniqueId_RBV", "BLEN:LI24:886:BIMAXCUHBR"]
FULL_LABEL = [n for n in pvs.SNAPSHOT if n not in NOT_SERVED + NOT_NUMBERS]     # every number the IOC serves of it
TCAV_STAND_IN = {"TCAV:DMPH:360:0:AACTCUHBR": 50.0, "TCAV:DMPH:360:0:PACTCUHBR": 80.0}   # not in the archive
# The setpoints the archive didn't record on 2026-03-23: L1S's from its SETDATA_0, L1X's as Zihan's notebook read them
SETPOINT_STAND_IN = {"ACCL:LI21:1:L1S_ADES": "ACCL:LI21:1:L1S_ADES:SETDATA_0",
                     "ACCL:LI21:1:L1S_PDES": "ACCL:LI21:1:L1S_PDES:SETDATA_0",
                     "ACCL:LI21:180:L1X_ADES": 18.6, "ACCL:LI21:180:L1X_PDES": -165.0}


TEST_POLICY = "lcls_smoke_linear_6knob"     # the six-knob layout the tests' actions and goals are written for


@pytest.fixture(autouse=True)
def test_policy(monkeypatch):
    """The tests run on TEST_POLICY, whatever advise.POLICY's default (the policy picked for the machine), with no
    day check loaded."""
    from lcls_lps_deploy import advise
    monkeypatch.setattr(advise, "POLICY", TEST_POLICY)
    monkeypatch.setattr(advise, "POLICIES", {"pretrain": TEST_POLICY, "expdata": TEST_POLICY})    # names, same knobs
    monkeypatch.setattr(advise, "_policies", {})
    monkeypatch.setattr(advise, "DAY_CHECK", None)          # restored after each test, also after load_day_check()
    monkeypatch.setattr(pvs, "SNAPSHOT", LABEL)     # a short label: the full one's ~50 reads a frame slow the replay
    from lcls_lps_deploy import actuate
    monkeypatch.setattr(actuate, "AMPLITUDE_PAUSE_S", 0.0)  # test_amplitude_writes_are_paced sets its own


@pytest.fixture(autouse=True)
def episodes_apart(monkeypatch):
    """Each use_goal() 2 ms after the last. Episode logs are named to the millisecond (episode_<HHMMSS_mmm>.jsonl);
    at the machine episodes start a step apart, but with instant stand-in readings two can start in the same
    millisecond, and the second then logs into the first's file."""
    import time

    from lcls_lps_deploy import advise          # here: test_bo_xopt.py runs where pyepics isn't
    use_goal = advise.use_goal

    def apart(*args, **kwargs):
        time.sleep(0.002)
        return use_goal(*args, **kwargs)
    monkeypatch.setattr(advise, "use_goal", apart)


def snapshots(n=N_FRAMES) -> list[dict]:
    """The run's first `n` snapshots (each a dict of the PVs Zihan's notebook read after an evaluation, the screen's
    image among them), in time order."""
    return [np.load(p, allow_pickle=True).item() for p in sorted(RUN.glob("*_[1-5]_data.npy"))[:n]]


def background() -> np.ndarray:
    return np.load(BACKGROUND)


def served(snapshot: dict) -> dict:
    """The scalar PV values the soft IOC serves with a frame: the snapshot's, the stand-ins for the PVs it lacks, and a
    different constant for each other PV in pvs.READ, so a test sees a PV read under another's name."""
    out = {}
    for i, name in enumerate(pvs.READ):
        if name in NOT_SERVED or name in NOT_NUMBERS or name in pvs.MPS or name == pvs.CAMERA:
            continue
        stand_in = SETPOINT_STAND_IN.get(name)
        value = snapshot.get(name) if stand_in is None else snapshot[stand_in] if isinstance(stand_in, str) else stand_in
        out[name] = float(TCAV_STAND_IN.get(name, 100.0 + i) if value is None else value)
    return out


def functions(path: Path, names: list[str], prelude: str = "") -> dict:
    """The functions `names` of the module or notebook at `path`, run without the rest of it (lcls_features.py reads
    sys.argv and pandas at import; the notebook needs the machine). A notebook's functions are taken from its code
    cells; `prelude` runs first (its imports)."""
    if path.suffix == ".ipynb":
        chunks = ["".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
    else:
        chunks = [path.read_text()]
    found = {}
    for chunk in chunks:
        try:
            tree = ast.parse(chunk)
        except SyntaxError:                 # a notebook cell with IPython magic
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names and node.name not in found:
                found[node.name] = ast.get_source_segment(chunk, node)
    namespace = {}
    exec(prelude + "\n" + "\n\n".join(found[n] for n in names), namespace)
    return {n: namespace[n] for n in names}


@pytest.fixture(scope="session")
def replay():
    """One soft IOC for the whole test run; replay(mode) serves its frames again from the first (soft_ioc.py).

    The soft IOC, and Channel Access for this process, use 127.0.0.1 and a free port only: the tests can't reach a
    real IOC, and no other host can see the soft IOC. pyepics reads these settings once, when it starts Channel Access,
    so all tests in a process share one IOC.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    env = {"EPICS_CA_ADDR_LIST": "127.0.0.1", "EPICS_CA_AUTO_ADDR_LIST": "NO", "EPICS_CA_SERVER_PORT": port,
           "EPICS_CAS_INTF_ADDR_LIST": "127.0.0.1", "EPICS_CAS_SERVER_PORT": port,
           "EPICS_CAS_BEACON_ADDR_LIST": "127.0.0.1", "EPICS_CAS_AUTO_BEACON_ADDR_LIST": "NO"}
    with pytest.MonkeyPatch.context() as mp:
        for k, v in env.items():
            mp.setenv(k, v)
        # the replay is N_FRAMES frames 0.2 s apart (6 s), then none: a step's 1 s wait after a rejected shot would
        # outlast it. Rejected shots are read at the IOC's rate here; machine.frames' waits are tested on a fake clock
        from lcls_lps_deploy import acquire      # here: it imports pyepics, and tests/test_bo_xopt.py runs without it
        mp.setattr(acquire, "RETRY_S", 0.25)
        ioc = subprocess.Popen([sys.executable, REPO / "tests/soft_ioc.py"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(REPO)})

        def start(mode="replay"):
            ioc.stdin.write(mode + "\n")
            ioc.stdin.flush()
            assert ioc.stdout.readline().strip() == "ready"

        try:
            yield start
        finally:
            ioc.kill()
            ioc.wait()
