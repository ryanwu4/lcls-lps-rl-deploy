"""Calls the notebooks make:
- check_env(): where and with what a session runs; save_record() saves records under DATA
- capture_test() of the camera frames and pulse IDs; geometry_test() of the camera settings and the crop
- backgrounds (take_background, pedestal, load_background), peek() and processing_test()
- tcav_test() of the XTCAV readbacks
- step(), one measurement step
- phases_test() of the RF PVs, drift_test() of the bunch-length and beam PVs; step() records all of them
- check_pvs() and status() for the console; watch() and peek_strip() to look at the frames between steps
- hold_test() and staircase() for the write session (the writes themselves are in actuate.py)
- start_pv_log() and stop_pv_log(), an optional record of the RF, bunch-length, beam and XTCAV PVs over a whole session

Records go in folders by kind, data/<date>_<kind>/ (S1 to S9 for the camera and PV checks and the steps, V2 for the
writes, goals' episodes and plans): the folder names of the FACET runner, kept so the tools read both."""
from __future__ import annotations

import datetime
import getpass
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
# Where every record goes, the armed-session lock, the ledgers and the goals among them: the repo's data/, or
# TWOBUNCH_DATA when it is set. On the host it is set before Jupyter starts, so every kernel shares one directory (a
# shared area with room for the steps: lcls-srv01's is still to be chosen). The docstrings below say data/ for it.
DATA = Path(os.environ.get("TWOBUNCH_DATA", REPO / "data"))

# (module the package imports, its distribution name for the version)
DEPENDENCIES = [("numpy", "numpy"), ("scipy", "scipy"), ("matplotlib", "matplotlib"), ("epics", "pyepics"),
                ("pandas", "pandas"), ("xopt", "xopt"), ("torch", "torch")]      # the last three: BO (bo.py)
# Channel Access settings. pyepics sets EPICS_CA_MAX_ARRAY_BYTES itself on its first CA call when it is
# unset, so check_env reads these before importing anything.
EPICS_VARS = ["EPICS_CA_ADDR_LIST", "EPICS_CA_AUTO_ADDR_LIST", "EPICS_CA_SERVER_PORT",
              "EPICS_CA_MAX_ARRAY_BYTES", "PYEPICS_LIBCA"]
# Pulse IDs count the 360 Hz pulses from 0 to 131039, then wrap. At 120 Hz consecutive shots are 3 apart.
PULSE_ID_PERIOD = 131040
PULSES_PER_SECOND = 360
SHOTS = 5               # shots per step: the archive's evaluations, and Zihan's get_img_and_proc_averaged
SETTLE_S = 5.0          # s from a write to the step's first frame: Zihan's evaluation sleeps 5 s after its writes
MPS_WAIT_S = 15.0       # a step waits this long for the MPS state (pvs.MPS), then holds; once it clears, SETTLE_S more
                        # (the RF re-locks after a trip): Ryan 12-09, as Zihan's check_fault_status waits


def check_env() -> dict:
    """Host, user, Python, package versions and EPICS settings of this session, the code it runs and where its
    records go (DATA).

    Imports the runtime dependencies (importing pyepics loads no Channel Access library) and reads no PV.
    """
    epics_env = {k: os.environ.get(k) for k in EPICS_VARS}
    env = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
           "user": getpass.getuser(), "python": sys.version.split()[0], "executable": sys.executable,
           "platform": platform.platform(), "git_commit": git_commit(), "code_sha256": code_sha256(),
           "epics_env": epics_env, "data": str(DATA), "packages": {}, "import_errors": {}}
    for module, dist in DEPENDENCIES:
        try:
            importlib.import_module(module)
            env["packages"][dist] = importlib.metadata.version(dist)
        except Exception as e:                      # record every failure, not only the first
            env["import_errors"][dist] = repr(e)
    return env


def git_commit() -> str:
    """Commit checked out in REPO, read from .git without running git; "unknown" if it can't be read."""
    try:
        head = (REPO / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head                             # detached HEAD
        ref = head.removeprefix("ref: ")
        if (REPO / ".git" / ref).exists():
            return (REPO / ".git" / ref).read_text().strip()
        for line in (REPO / ".git" / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return "unknown"


def code_sha256() -> str:
    """sha256 over the package's .py files (name and content, sorted by name).

    Identifies the code that runs whether or not it is committed; `pixi run code-hash` and CI print the
    same value for a checkout.
    """
    h = hashlib.sha256()
    for f in sorted((REPO / "lcls_lps_deploy").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def save_record(stage: str, name: str, record: dict) -> Path:
    """Write record as JSON to data/<date>_<stage>/<name>_<HHMMSS>.json and return the path."""
    now = datetime.datetime.now()
    path = DATA / f"{now:%Y-%m-%d}_{stage}" / f"{name}_{now:%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1))
    return path


def pulse_id_steps(pulse_ids: list[int]) -> dict[int, int]:
    """How often each step between consecutive pulse IDs occurs, counted across the wrap."""
    steps = Counter((b - a) % PULSE_ID_PERIOD for a, b in zip(pulse_ids, pulse_ids[1:]))
    return dict(sorted(steps.items()))


def capture_test(shots: int = 30, every_s: float | None = None, n_saved: int = 5) -> dict:
    """Read `shots` distinct camera frames (machine.frames, `every_s` apart) and summarise what arrived: how many, the
    camera's frame counter before and after (the frames it published meanwhile), whether each frame's timestamp is later
    than the last's (machine.frames also tells frames apart by their data), the pulse-ID steps between them, how old
    each frame was when it arrived, and the data's type, size and range.

    Saves the summary to data/<date>_S1/capture_test_<HHMMSS>.json and, next to it (.npz), every frame's pulse ID,
    timestamp and arrival time, plus `n_saved` raw frames spread over the capture.
    """
    import numpy as np                  # imported here, so that check_env() runs even without numpy or pyepics
    from . import acquire, machine, pvs

    every_s = acquire.EVERY_S if every_s is None else every_s
    counter = machine.get(pvs.CAMERA_COUNTER)
    start = time.time()
    frames = machine.frames(shots, every_s)
    summary = {"shots": shots, "every_s": every_s, "frames": len(frames), "seconds": time.time() - start,
               "counter": [counter, machine.get(pvs.CAMERA_COUNTER)]}
    if frames:
        latency = [f.received - f.timestamp for f in frames]
        summary.update({
            "timestamps_advanced": all(b.timestamp > a.timestamp for a, b in zip(frames, frames[1:])),
            "pulse_id_steps": pulse_id_steps([f.pulse_id for f in frames]),
            "latency_s": {"first": latency[0], "median": float(np.median(latency)), "max": max(latency)},
            "dtype": str(frames[0].data.dtype),
            "lengths": sorted({f.data.size for f in frames}),
            "min": int(min(f.data.min() for f in frames)),
            "max": int(max(f.data.max() for f in frames)),
        })
    path = save_record("S1", "capture_test", summary)
    if frames:
        saved = frames[::max(1, len(frames) // n_saved)][:n_saved]
        np.savez_compressed(path.with_suffix(".npz"), pulse_id=[f.pulse_id for f in frames],
                            timestamp=[f.timestamp for f in frames], received=[f.received for f in frames],
                            saved_pulse_id=[f.pulse_id for f in saved],
                            saved_data=np.stack([f.data for f in saved]))
    return summary


def geometry_test(shots: int = 3, background: Background | None = None) -> dict:
    """The camera settings against the archive's (screen.TRAINED), then the crop of each of `shots` frames
    (screen.crop): where the beam sits on the screen and which edges it touches. Without a background, a zero one.

    Saves the summary to data/<date>_S2/geometry_test_<HHMMSS>.json and, next to it, every frame's pulse ID and the
    newest raw frame (.npz), and viz.geometry's figure of the newest frame (.png).
    """
    import numpy as np                  # imported here, so that check_env() runs even without them
    from . import machine, screen, viz

    camera = machine.camera_settings()
    frames = machine.frames(shots, 0.2)
    if not frames:
        raise NoFrames("no frame: is the camera publishing?")
    image = np.zeros(screen.SHAPE) if background is None else background.image
    crops = [screen.crop(f.data, image) for f in frames]
    summary = {"camera": camera, "trained": screen.TRAINED,
               "differs": [k for k in screen.TRAINED if camera[k] != screen.TRAINED[k]],
               "frames": len(frames), "sizes": sorted({f.data.size for f in frames}),
               "centres": [[c.x, c.y] for c in crops], "edges": [list(c.edges) for c in crops],
               "background": None if background is None else background.path}
    path = save_record("S2", "geometry_test", summary)
    np.savez_compressed(path.with_suffix(".npz"), pulse_id=[f.pulse_id for f in frames], raw=frames[-1].data)
    fig = viz.geometry(frames[-1].data, crops[-1], f"XTCAV screen, pulse ID {frames[-1].pulse_id}")
    fig.savefig(path.with_suffix(".png"))
    return summary


class NoFrames(RuntimeError):
    """A step got no camera frame: the camera isn't publishing. advise.run() and plan count it as an acquisition hold,
    as a step whose camera readbacks didn't answer (TimeoutError)."""


class MpsFault(RuntimeError):
    """The MPS state didn't clear within MPS_WAIT_S: advise.run() and plan count it as an acquisition hold, and the next
    step waits again."""


def wait_for_mps() -> dict:
    """Before a step's frames, the MPS state as Zihan's check_fault_status reads it: each name in pvs.MPS must read its
    label. Polls every 0.1 s for up to MPS_WAIT_S; if it had to wait, SETTLE_S more once it clears. Raises MpsFault if
    it doesn't clear. A name that doesn't answer skips the check for this step, with a warning: the frames' own checks
    still hold a step without beam. Returns the state read and the seconds waited and settled, for the step's record."""
    from . import machine, pvs

    start, faulted = time.time(), False
    try:
        state = {name: machine.get(name, as_string=True) for name in pvs.MPS}
        while any(state[name] != ok for name, ok in pvs.MPS.items()):
            if not faulted:
                print(f"MPS: {state}, waiting up to {MPS_WAIT_S:.0f} s for {pvs.MPS}")
            faulted = True
            if time.time() - start > MPS_WAIT_S:
                raise MpsFault(f"MPS {state} after {MPS_WAIT_S:.0f} s (needs {pvs.MPS})")
            time.sleep(0.1)
            state = {name: machine.get(name, as_string=True) for name in pvs.MPS}
    except TimeoutError as err:
        print(f"WARNING the MPS state didn't answer ({err}): this step reads without the MPS check")
        return {"state": None, "waited_s": round(time.time() - start, 2), "settled_s": 0.0}
    waited = time.time() - start
    if faulted:
        print(f"MPS clear after {waited:.0f} s: settling {SETTLE_S:.0f} s")
        time.sleep(SETTLE_S)
    return {"state": state, "waited_s": round(waited, 2), "settled_s": SETTLE_S if faulted else 0.0}


class Background(NamedTuple):
    """A background for screen.crop, as take_background(), pedestal() and load_background() return it."""
    image: np.ndarray   # subtracted from each 1024 x 1024 frame
    path: str           # the .npz it is saved in (or the .npy of Zihan's notebook)
    record: dict        # the JSON record saved next to it: how it was taken, and the camera settings then


def screen_frames(shots: int, every_s: float):
    """The camera readbacks, and `shots` frames read after them, each as a 1024 x 1024 array."""
    import numpy as np
    from . import machine, screen

    camera = machine.camera_settings()
    frames = machine.frames(shots, every_s)
    if not frames:
        raise NoFrames("no frame: is the camera publishing?")
    return camera, frames, np.stack([np.asarray(f.data).reshape(screen.SHAPE) for f in frames])


def take_background(shots: int = 50, every_s: float = 0.5) -> Background:
    """A background taken with no beam on the screen (ops block it, or a beam-off window): the mean of `shots` frames
    read `every_s` apart, as Zihan's notebook takes its 50 (it averages 49 of them and a zero frame: 2 % low).

    Nothing here checks that the frames have no beam: the console's background checklist does, from the record and
    the figure.
    Saves data/<date>_S3/background_<HHMMSS>.json, .npz and .png (save_background).
    """
    camera, frames, images = screen_frames(shots, every_s)
    return save_background("background", images.mean(axis=0), camera, frames, images)


def pedestal(shots: int = 10, every_s: float = 0.5) -> Background:
    """A constant background, for a session without a beam-off window: the median of every pixel of `shots` frames
    with beam on. The beam covers a few percent of the screen, so the median is the dark level; the crop subtracts the
    top rows' mean after it anyway.

    Records the fraction of pixels THRESHOLD x the top rows' mean or more: the beam's share of the screen. Saves
    data/<date>_S3/pedestal_<HHMMSS>.json, .npz and .png (save_background).
    """
    import numpy as np
    from . import screen

    camera, frames, images = screen_frames(shots, every_s)
    image = np.full(screen.SHAPE, float(np.median(images)))
    above = float(np.mean(images >= screen.THRESHOLD * images[:, :screen.TOP_ROWS].mean()))
    return save_background("pedestal", image, camera, frames, images, fraction_above_threshold=above)


def save_background(name: str, image: np.ndarray, camera: dict, frames: list, images: np.ndarray,
                    n_saved: int = 5, **extra) -> Background:
    """Save a background to data/<date>_S3/<name>_<HHMMSS>: the record (.json: camera settings, frame count, each
    frame's max and mean, the background's min, mean and max, and `extra`), the background with `n_saved` of its frames
    and every frame's pulse ID (.npz), and viz.background's figure (.png)."""
    import numpy as np
    from . import viz

    record = {"camera": camera, "frames": len(frames), "frame_max": [int(f.max()) for f in images],
              "frame_mean": [round(float(f.mean()), 2) for f in images],
              "background": {"min": float(image.min()), "mean": float(image.mean()), "max": float(image.max())},
              **extra}
    path = save_record("S3", name, record)
    np.savez_compressed(path.with_suffix(".npz"), background=image, frames=images[:n_saved].astype(np.int16),
                        pulse_id=[f.pulse_id for f in frames])
    brightest = int(np.argmax(record["frame_max"]))
    fig = viz.background(image, images[brightest], f"{path.stem}: {len(frames)} frames; "
                         f"brightest pulse ID {frames[brightest].pulse_id}")
    fig.savefig(path.with_suffix(".png"))
    return Background(image, str(path.with_suffix(".npz")), record)


def load_background(path: str | Path) -> Background:
    """A background saved by take_background() or pedestal() (its .npz), with its record; or the .npy of Zihan's
    notebook (bkgrnd_img_avg.npy, 1024 x 1024), with an empty record."""
    import numpy as np

    path = Path(path)
    if path.suffix == ".npy":
        return Background(np.load(path).reshape(1024, 1024), str(path), {})
    with np.load(path) as saved:
        image = saved["background"]
    return Background(image, str(path), json.loads(path.with_suffix(".json").read_text()))


def peek(background: Background) -> dict:
    """The newest frame through the processing, drawn with its crop, projections and widths (newest).

    Captures one frame with the PVs (acquire.capture). Saves the summary to data/<date>_S3/peek_<HHMMSS>.json and, next
    to it, the raw frame and its crop (.npz) and the figure (.png).
    """
    import numpy as np
    from . import acquire

    capture = acquire.capture(1)
    if not capture.frames:
        raise NoFrames("no frame: is the camera publishing?")
    summary, crop, fig = newest(capture, background)
    path = save_record("S3", "peek", summary)
    np.savez_compressed(path.with_suffix(".npz"), raw=capture.frames[-1].data,
                        crop=np.zeros(0) if crop.image is None else crop.image)
    fig.savefig(path.with_suffix(".png"))
    return summary


def newest(capture, background: Background):
    """A capture's last frame through the processing, for peek() and watch(): its summary, its crop and its figure
    (viz.peek)."""
    from . import acquire, pvs, screen, viz

    frame = capture.frames[-1]
    start = time.perf_counter()
    s = screen.shot(frame.data, background.image)
    processing_s = time.perf_counter() - start
    tcav = {name: acquire.summarise(capture.updates, name).get("median") for name in pvs.TCAV_AMPLITUDES}
    c = s["crop"]
    summary = {"pulse_id": frame.pulse_id, "age_s": frame.received - frame.timestamp, "frames": len(capture.frames),
               "tcav_amplitude": tcav, "background": background.path, "camera": capture.camera,
               "processing_s": processing_s, "centre": [c.x, c.y], "edges": list(c.edges), "rejected": s["rejected"],
               "widths": s["widths"]}
    w = s["widths"]
    title = (f"XTCAV screen, pulse ID {frame.pulse_id}, {summary['age_s']:.2f} s old; "
             + ("kept" if s["rejected"] is None else f"rejected ({s['rejected']})") + "\n"
             + ("no crop" if w is None else
                f"time FWHM {w['time_fwhm_px']:.1f} px, rms {w['time_rms_px']:.1f}; energy FWHM "
                f"{w['energy_fwhm_px']:.1f} px, rms {w['energy_rms_px']:.1f}; peak {w['peak']:.0f}"))
    return summary, c, viz.peek(frame.data, c, w, title)


def watch(background: Background, seconds: float = 30, every_s: float = 1.0) -> list:
    """Peek() about every `every_s` for `seconds`, each figure replacing the last in the notebook. Holds the kernel
    while it runs: only between steps.

    Saves no frames: each look's pulse ID, rejection and widths, to data/<date>_S3/watch_<HHMMSS>.json. Returns the same
    list.
    """
    import matplotlib.pyplot as plt
    from IPython.display import clear_output, display
    from . import acquire

    looks = []
    end = time.time() + seconds
    while time.time() < end:
        start = time.time()
        capture = acquire.capture(1)
        if capture.frames:
            summary, _, fig = newest(capture, background)
            clear_output(wait=True)
            display(fig)
            plt.close(fig)
            looks.append({"pulse_id": summary["pulse_id"], "rejected": summary["rejected"],
                          "widths": summary["widths"]})
        time.sleep(max(0.0, every_s - (time.time() - start)))
    save_record("S3", "watch", {"seconds": seconds, "every_s": every_s, "background": background.path,
                                "looks": looks})
    return looks


def peek_strip(background: Background, shots: int = 16, every_s: float = 0.2) -> dict:
    """`shots` frames read `every_s` apart through the processing: the crops as small images with their widths and
    rejections (viz.strip), and each kept frame's widths against time; with the reading the kept ones give together
    (screen.reading).

    Saves the summary (each frame's pulse ID, rejection and widths) to data/<date>_S3/peek_strip_<HHMMSS>.json and,
    next to it, every frame's crop and pulse ID (.npz) and the figure (.png).
    """
    import numpy as np
    from . import acquire, screen, viz

    capture = acquire.capture(shots, every_s=every_s)
    if not capture.frames:
        raise NoFrames("no frame: is the camera publishing?")
    per = [screen.shot(f.data, background.image) for f in capture.frames]
    kept = [s["widths"] for s in per if s["rejected"] is None]
    pulse_ids = [f.pulse_id for f in capture.frames]
    summary = {"shots": shots, "frames": len(capture.frames), "background": background.path,
               "camera": capture.camera, "rejected": dict(Counter(str(s["rejected"]) for s in per)),
               "reading": screen.reading(kept) if kept else None,
               "per_frame": {"pulse_id": pulse_ids, "rejected": [s["rejected"] for s in per],
                             "widths": [s["widths"] for s in per]}}
    path = save_record("S3", "peek_strip", summary)
    images = [np.zeros((screen.CROP, screen.CROP)) if s["crop"].image is None else s["crop"].image for s in per]
    np.savez_compressed(path.with_suffix(".npz"), crops=np.stack(images), pulse_id=pulse_ids)
    t = [f.timestamp - capture.frames[0].timestamp for f in capture.frames]
    title = f"{len(per)} frames, {len(kept)} kept"
    viz.strip(images, per, t, title).savefig(path.with_suffix(".png"))
    return summary


def processing_test(backgrounds: list[Background], shots: int = 20, every_s: float = 0.2) -> dict:
    """`shots` frames through the processing, once with each background. For each: the fraction of frames kept, the
    rejections, the processing time per frame (crop to widths), and the medians of the kept frames' sum, peak and
    widths.

    Saves the summary to data/<date>_S3/processing_test_<HHMMSS>.json and, next to it, every frame's pulse ID and raw
    data (.npz): with the backgrounds' .npz, each frame's processing can be redone offline.
    """
    import numpy as np
    from . import machine, screen

    camera = machine.camera_settings()
    frames = machine.frames(shots, every_s)
    if not frames:
        raise NoFrames("no frame: is the camera publishing?")
    summary = {"camera": camera, "frames": len(frames), "backgrounds": []}
    for background in backgrounds:
        per, seconds_per_frame = [], []
        for f in frames:
            start = time.perf_counter()
            per.append(screen.shot(f.data, background.image))
            seconds_per_frame.append(time.perf_counter() - start)
        kept = [s["widths"] for s in per if s["rejected"] is None]
        keys = ("sum", "peak", *screen.WIDTHS)
        summary["backgrounds"].append({
            "background": background.path, "kept": len(kept) / len(frames),
            "rejected": dict(Counter(str(s["rejected"]) for s in per)),
            "processing_s": {"median": float(np.median(seconds_per_frame)), "max": max(seconds_per_frame)},
            "median": {k: float(np.median([w[k] for w in kept])) for k in keys} if kept else {}})
    path = save_record("S3", "processing_test", summary)
    np.savez_compressed(path.with_suffix(".npz"), pulse_id=[f.pulse_id for f in frames],
                        frames=np.stack([f.data for f in frames]))
    return summary


def tcav_test(seconds: float = 10) -> dict:
    """Every update of the XTCAV readbacks (pvs.TCAV) during `seconds`, without the camera (monitor_test): which of
    its names answer, how often, and what they read (on: an amplitude of 45-60 in the archive). Saves to
    data/<date>_S4/tcav_test_<HHMMSS>."""
    from . import pvs

    return monitor_test("S4", "tcav_test", list(pvs.TCAV), seconds, required=[])


def jsonable(label: dict | None) -> dict | None:
    """A frame's label for a JSON record: its scalars (numpy ones as numbers); arrays (the timing pattern's 2800 values)
    are only in the shot files (save_shots)."""
    import numpy as np
    if label is None:
        return None
    return {k: np.asarray(v).item() if isinstance(v, (np.generic, np.ndarray)) else v for k, v in label.items()
            if np.ndim(v) == 0}


def save_shots(folder: Path, frames: list, t: str) -> None:
    """Every frame of a step in Zihan's notebook format: values_<time>_<k>_data.npy, k from 1, each a dict of the
    frame's label (pvs.SNAPSHOT, read right after it) and the frame itself under pvs.CAMERA, so his tools and
    tools/day_check.py read our steps as they read his evaluations. `t`: the step's time, as his isotime()."""
    import numpy as np
    from . import pvs
    folder.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(frames, start=1):
        np.save(folder / f"values_{t}_{k}_data.npy", {**(f.label or {}), pvs.CAMERA: f.data}, allow_pickle=True)


def frame_arrays(capture) -> dict:
    """A capture's per-frame and per-update arrays, for an .npz."""
    return {"pulse_id": [f.pulse_id for f in capture.frames], "timestamp": [f.timestamp for f in capture.frames],
            "update_name": [u.name for u in capture.updates],
            "update_pulse_id": [u.pulse_id for u in capture.updates],
            "update_timestamp": [u.timestamp for u in capture.updates],
            "update_value": [u.value for u in capture.updates]}


class Reading(NamedTuple):
    """A step()'s reading: its record (saved as JSON at `path`), the median of its kept crops ("kept", under medians)
    and the capture's updates (machine.Update), for show()."""
    record: dict
    path: str
    medians: dict
    updates: list

    def show(self) -> None:
        """Draw the step (viz.step) and save the figure next to its record (.png)."""
        from . import viz

        viz.step(self.record, self.medians, self.updates).savefig(Path(self.path).with_suffix(".png"))


TCAV_ON = 20.0          # an XTCAV amplitude readback whose median over a step is above this says it was on (45-60 on)


def tcav_on(tcav: dict) -> bool:
    """The step's XTCAV check, from its readbacks' summaries (acquire.summarise, by name): on if any amplitude name that
    answered has a median above TCAV_ON, off if all that answered are below; with none answering it passes (which name
    answers is check_pvs()'s question). Any, not all: of the three names one may answer stale, or at 0."""
    from . import pvs

    summaries = [tcav.get(name) or {} for name in pvs.TCAV_AMPLITUDES]
    answered = [s["median"] for s in summaries if s.get("median") is not None]
    return not answered or any(a > TCAV_ON for a in answered)


def step(background: Background, shots: int = SHOTS, every_s: float | None = None, shots_folder=None) -> Reading:
    """One measurement step. Waits until SETTLE_S after this process's last write (actuate) and for the MPS state
    (wait_for_mps: MpsFault if it doesn't clear), then reads frames until
    `shots` of them pass the shot cuts (acquire.capture, screen.accept: `every_s` after a kept shot, acquire.EVERY_S if
    None; acquire.RETRY_S after a rejected one), and reads them as the training data were read (screen.read_step) with
    `background`.

    The reading is valid if all its checks pass: read_step's, and "XTCAV on" (tcav_on()).
    Everything the frames allow is computed and recorded either way. Saves data/<date>_S5/step_<HHMMSS>.json (the
    reading and its checks, counts, the summary of each RF, XTCAV, bunch-length and beam PV over the capture
    (acquire.summarise), each slow PV (pvs.SLOW) read just before it (None if it didn't answer), timing, peak memory,
    and each frame's pulse ID, timestamp, rejection, crop centre and widths) and .npz (every frame read, raw, so the
    processing can be redone offline with the background; every update; the median of the kept crops); and every frame
    with its label in Zihan's format (save_shots), in `shots_folder` (default: the record's folder's shots/).
    """
    import resource
    import numpy as np
    from . import acquire, actuate, machine, pvs, screen

    every_s = acquire.EVERY_S if every_s is None else every_s
    settle = max(0.0, SETTLE_S - (time.time() - actuate.written_at)) if actuate.written_at else 0.0
    time.sleep(settle)
    mps = wait_for_mps()
    start = time.perf_counter()
    before = machine.describe(list(pvs.SLOW))              # one read each, outside the capture
    read_before = time.perf_counter()
    capture = acquire.capture(shots, lambda data: screen.accept(data, background.image), every_s, acquire.RETRY_S)
    if not capture.frames:
        raise NoFrames("no frame: is the camera publishing?")
    captured = time.perf_counter()
    read = screen.read_step([f.data for f in capture.frames], background.image, shots)
    done = time.perf_counter()

    tcav = {name: acquire.summarise(capture.updates, name) for name in pvs.TCAV}
    checks = {**read.checks, "XTCAV on": tcav_on(tcav)}
    per = read.shots
    record = {
        "background": background.path, "shots": shots, "every_s": every_s, "retry_s": acquire.RETRY_S,
        "settle_s": settle, "mps": mps,
        "camera": capture.camera, "frames": len(capture.frames), "kept": len(read.kept),
        "rejected": dict(Counter(s["rejected"] for s in per if s["rejected"])),
        "updates": dict(Counter(u.name for u in capture.updates)), "missing_pvs": list(capture.missing),
        "reading": read.reading, "checks": checks, "valid": all(checks.values()),
        "rf": {name: acquire.summarise(capture.updates, name) for name in pvs.RF},
        "tcav": tcav,
        "drift": {name: acquire.summarise(capture.updates, name) for name in pvs.BLEN},
        "beam": {name: acquire.summarise(capture.updates, name) for name in pvs.BEAM},
        "slow": {name: None if before[name] is None else before[name]["value"] for name in pvs.SLOW},
        "timing_s": {"capture": captured - start, "read_before": read_before - start, "reading": done - captured},
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "per_frame": {"pulse_id": [f.pulse_id for f in capture.frames],
                      "timestamp": [f.timestamp for f in capture.frames],
                      "received": [f.received for f in capture.frames],
                      "rejected": [s["rejected"] for s in per],
                      "centre": [[s["crop"].x, s["crop"].y] for s in per],
                      "edges": [list(s["crop"].edges) for s in per],
                      "widths": [s["widths"] for s in per],
                      "label": [jsonable(f.label) for f in capture.frames]},
        "shots_time": datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()}   # the shot files' <time>
    path = save_record("S5", "step", record)
    save_shots(Path(shots_folder) if shots_folder else path.parent / "shots", capture.frames, record["shots_time"])
    arrays = {"frames": np.stack([f.data for f in capture.frames]), **frame_arrays(capture)}
    if read.median is not None:
        arrays["median_kept"] = read.median
    np.savez(path.with_suffix(".npz"), **arrays)       # not compressed: that took ~2 s a step (12-10)
    return Reading(record, str(path), {} if read.median is None else {"kept": read.median}, capture.updates)


def phases_test(seconds: float = 60) -> dict:
    """Every update of the RF PVs (pvs.RF) during `seconds`, without the camera (monitor_test). Saves to
    data/<date>_S6/phases_test_<HHMMSS>."""
    from . import pvs

    return monitor_test("S6", "phases_test", list(pvs.RF), seconds)


def drift_test(seconds: float = 60) -> dict:
    """Every update of the bunch-length and beam PVs (pvs.BLEN, pvs.BEAM) during `seconds`, without the camera
    (monitor_test). Saves to data/<date>_S8/drift_test_<HHMMSS>."""
    from . import pvs

    return monitor_test("S8", "drift_test", [*pvs.BLEN, *pvs.BEAM], seconds, required=[])


def monitor_test(stage: str, name: str, names: list[str], seconds: float, required: list[str] | None = None) -> dict:
    """Every update of the PVs `names` during `seconds`, without the camera. For each PV, what step() records
    (acquire.summarise) with the standard deviation, minimum and maximum of the finite values, the pulse-ID steps
    between updates and the age of the first update (for a setpoint, the time since it was last written). `required`:
    the PVs that must connect (default all; machine.updates), the others listed as missing.

    Saves the summary to data/<date>_<stage>/<name>_<HHMMSS>.json and, next to it, every update (.npz) and each PV
    against time (viz.phases, .png).
    """
    import numpy as np
    from . import acquire, machine, viz

    start = time.time()
    with machine.updates(names, required) as updates:
        time.sleep(seconds)
    missing, updates = updates.missing, list(updates)
    summary = {"seconds": seconds, "missing": missing, "pvs": {}}
    for pv in names:
        summary["pvs"][pv] = acquire.summarise(updates, pv)
        mine = [u for u in updates if u.name == pv]
        finite = [u.value for u in mine if np.isfinite(u.value)]
        if finite:
            summary["pvs"][pv].update(std=float(np.std(finite)), min=float(min(finite)), max=float(max(finite)))
        if mine:
            summary["pvs"][pv].update(pulse_id_steps=pulse_id_steps([u.pulse_id for u in mine]),
                                      first_age_s=start - mine[0].timestamp)
    path = save_record(stage, name, summary)
    np.savez_compressed(path.with_suffix(".npz"), name=[u.name for u in updates],
                        pulse_id=[u.pulse_id for u in updates], timestamp=[u.timestamp for u in updates],
                        value=[u.value for u in updates])
    viz.phases(updates, names, start, seconds).savefig(path.with_suffix(".png"))
    return summary


def check_pvs() -> dict:
    """One read of every PV in pvs.READ (machine.describe), for the start of a session: how many answer, which
    don't, and each one's value (an array's first element), element count, units, host, alarm severity and age (seconds
    since its timestamp: for a setpoint, since it was last written).

    Saves the summary to data/<date>_S9/check_pvs_<HHMMSS>.json.
    """
    from . import machine, pvs

    got = machine.describe(list(pvs.READ))
    now = time.time()
    summary = {"answered": sum(m is not None for m in got.values()), "pvs": len(got),
               "missing": [name for name, m in got.items() if m is None],
               "read": {name: None if m is None else {**m, "age_s": now - m["timestamp"]} for name, m in got.items()}}
    save_record("S9", "check_pvs", summary)
    return summary


def status() -> dict:
    """Today's session from its records on disk (data/<date>_*/), so it survives a kernel restart: how many
    records and when the first and latest were saved, how many steps were taken and how many were valid, and the
    latest step's path, reading and background."""
    today = f"{datetime.date.today():%Y-%m-%d}"
    records = sorted(DATA.glob(f"{today}_*/*.json"), key=lambda p: p.stat().st_mtime)
    step_paths = sorted(DATA.glob(f"{today}_S5/step_*.json"))
    steps = [json.loads(p.read_text()) for p in step_paths]
    saved = [datetime.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") for p in records]
    summary = {"date": today, "records": len(records), "first": saved[0] if saved else None,
               "latest": saved[-1] if saved else None, "steps": len(steps),
               "valid_steps": sum(step["valid"] for step in steps)}
    if steps:
        last = steps[-1]
        summary["last_step"] = {"path": str(step_paths[-1]), "valid": last["valid"], "reading": last["reading"],
                                "shots": last["shots"], "background": last["background"]}
    return summary


def hold_test(seconds: float = 600) -> dict:
    """Every update of the RF and bunch-length PVs during `seconds` with nothing written (monitor_test): with the
    bunch-length feedbacks off, the RF readbacks' scatter and the bunch-length drift. Saves to
    data/<date>_V2/hold_test_<HHMMSS>."""
    from . import pvs

    return monitor_test("V2", "hold_test", [*pvs.RF, *pvs.BLEN], seconds, required=list(pvs.RF))


def staircase(kind: str, step: float, n: int, hold_s: float = 10) -> dict:
    """The write session's staircase: `n` moves of `step` on one knob (actuate.move), then one more, which the budget
    must refuse, then `n` of -`step` back; `hold_s` of nothing before each move and after the last. Every update of the
    RF and bunch-length PVs is recorded throughout. For each move: its ledger entry, and the median of each of those
    PVs over the hold before it and the hold after it (each move's effect on the readbacks and the bunch length). Needs
    an armed session.

    Saves the summary to data/<date>_V2/staircase_<kind>_<HHMMSS>.json and every update (.npz).
    """
    import numpy as np
    from . import actuate, machine, pvs

    names = [*pvs.RF, *pvs.BLEN]
    moves, refused = [], None

    def move(delta):                    # the ledger entry, with when the move began and ended (this host's clock)
        start = time.time()
        entry = actuate.move(kind, delta)
        moves.append({**entry, "began": start, "ended": time.time()})

    with machine.updates(names, required=list(pvs.RF)) as updates:
        for delta in [step] * n + [None] + [-step] * n:
            time.sleep(hold_s)
            if delta is None:                                   # one more step up: the budget must refuse it
                try:
                    move(step)
                    move(-step)
                except ValueError as e:
                    refused = str(e)
                continue
            move(delta)
        time.sleep(hold_s)
    updates = list(updates)

    def medians(start, end):            # a PV that didn't update in the hold: the value it was holding
        out = {}
        for pv in names:
            mine = [u for u in updates if u.name == pv and np.isfinite(u.value)]
            values = [u.value for u in mine if start <= u.timestamp < end] or \
                [u.value for u in mine if u.timestamp < start][-1:]
            out[pv] = float(np.median(values)) if values else None
        return out

    summary = {"kind": kind, "step": step, "n": n, "hold_s": hold_s, "refused": refused,
               "moves": [{**m, "hold_before": medians(m["began"] - hold_s, m["began"]),
                          "hold_after": medians(m["ended"], m["ended"] + hold_s)} for m in moves]}
    path = save_record("V2", f"staircase_{kind}", summary)
    np.savez_compressed(path.with_suffix(".npz"), name=[u.name for u in updates],
                        pulse_id=[u.pulse_id for u in updates], timestamp=[u.timestamp for u in updates],
                        value=[u.value for u in updates])
    return summary


_pv_log: dict | None = None     # the running PV log: its thread and stop event


def start_pv_log(names: list[str] | None = None, file_s: float = 3600) -> None:
    """Optional (off unless started): a background thread records every update of `names` (default the RF,
    bunch-length, beam and XTCAV PVs) over the whole session, between steps and during holds too, one file per `file_s`
    (data/<date>_V2/pvlog_<HHMMSS>.npz: each update's PV, pulse ID, timestamp and value). Runs beside step()'s own
    monitors. stop_pv_log() saves the last file and ends it."""
    import threading

    import epics
    from . import pvs

    global _pv_log
    if _pv_log is not None:
        raise RuntimeError("the PV log is already running")
    names = names or [*pvs.RF, *pvs.BLEN, *pvs.BEAM, *pvs.TCAV]
    stop = threading.Event()
    epics.ca.use_initial_context()          # made here, in the main thread; CAThread attaches the log's thread to it
    thread = epics.ca.CAThread(target=_pv_log_loop, args=(names, file_s, stop), daemon=True)
    _pv_log = {"thread": thread, "stop": stop}
    thread.start()


def stop_pv_log() -> None:
    """End the PV log, saving its last file."""
    global _pv_log
    if _pv_log is not None:
        _pv_log["stop"].set()
        _pv_log["thread"].join()
    _pv_log = None


def _pv_log_loop(names: list[str], file_s: float, stop) -> None:
    import numpy as np
    from . import machine

    while not stop.is_set():
        began = datetime.datetime.now()
        try:
            with machine.updates(names, required=[]) as got:
                stop.wait(file_s)
        except Exception as e:                  # a PV that doesn't answer: say so and try again, the log keeps going
            print(f"PV log: {e!r}; trying again in 10 s")
            stop.wait(10)
            continue
        path = DATA / f"{began:%Y-%m-%d}_V2" / f"pvlog_{began:%H%M%S}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, name=[u.name for u in got], pulse_id=[u.pulse_id for u in got],
                            timestamp=[u.timestamp for u in got], value=[u.value for u in got])
