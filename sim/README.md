# Flight sim

The flight sim is offline practice for the LCLS runner, ported from the FACET-II two-bunch runner's (branch `flight-sim` there). It is a simulated machine that `lcls_lps_deploy`, `console.ipynb` and `monitor.ipynb` talk to unmodified, over Channel Access and PVAccess on 127.0.0.1, and it has off-nominal scenarios to rehearse.

The package on this branch is `lcls`'s, unchanged: the branch only adds `sim/`, and `pixi run code-hash` prints `lcls`'s hash. Nothing in `sim/` is imported by the package, and nothing here can reach a real IOC. The sim and every kernel that uses it set their EPICS addresses to 127.0.0.1 and the sim's own ports, and `attach()` refuses to run on lcls-srv01.

**The beam is a placeholder.** It is a linear plant per training day (`plant.json`, from lcls-mbrl's per-shift slopes `analysis/out/a8b_slopes.npz`, as the training env's `LinearPlant`), drawn on the screen as a blob whose widths the package reads back within about 5–10 %. The plant is one call: the knobs' changes in, the four widths out (`model.Beam(plant=...)`), so a better surrogate drops in for it; one that renders the crop itself can hand the camera its image (`camera.Camera.beam(..., image=...)`).

There are two ways to practise:
- **The guided notebook**, `sim/flight_sim.ipynb`: a session in five parts, then each off-nominal scenario with what goes wrong, what to run and what the runner should say. It runs in fast mode.
- **The real console**, `console.ipynb` on the *LPS flight sim* kernel, with `monitor.ipynb` beside it: the shift's own notebook, cell by cell.

## Set up (once)

From the checkout's root, on the branch `lcls-flight-sim` (linux-64, pixi):

```
pixi install
pixi run pytest sim/tests
```

The sim's tests take about four minutes: the frames read back as the plant's widths on four days, the drift, and two sessions against a running sim (skipped if one is already running on the host, its ports taken). `pixi run test` runs the package's own tests, as on `lcls`. Keep the threads down on a shared host (`OMP_NUM_THREADS=4`).

**One sim per host.** The sim listens on fixed ports on 127.0.0.1 only: Channel Access on 5184, PVAccess on 5195 and 5196 (the FACET sim's are 5164, 5175, 5176, so both can run). If one is running, `sim.start()` uses it and `sim.status()` shows its settings.

On a remote machine run Jupyter inside tmux there (from the checkout's root):

```
tmux new -s lps-sim
JUPYTER_PATH=$PWD/sim/jupyter pixi run jupyter notebook --no-browser --port=8891 --port-retries=0
```

and on your laptop `SERVER=you@your-server && ssh -N -L 8891:localhost:8891 $SERVER`, then open the URL Jupyter printed.

## How it works

- **The machine is its own process.** `sim.start()` launches `sim/server.py` in the background; it outlives the notebook and kernel that started it, as the real machine does when a kernel dies, until `sim.stop()`. Its log is `data/sim/<date>_SIM/server_<time>.log`.
- **Each kernel has to be attached.** `attach()` points the kernel's EPICS at the sim and its records (`session.DATA`) at `data/sim/`. `sim.start()` and the flight-sim kernel call it for you, before anything reads a PV (pyepics fixes its addresses at the first Channel Access call).
- **Speeds.** Frames come 5 a second of wall time either way. In fast mode the machine clock, and so the drift, runs 4× the wall clock; in real mode 1×. A step takes about 5–10 s (5 s settling after a write, then 5 shots 0.2 s apart, 1 s after a rejected one).
- **The beam drifts** as the training env assumed: the phases by a mean-reverting 0.34° rms (30 min), the widths by 7 % rms, in the nominal setting; `sim.ops("drift", "quiet")`, `"stressed"` or `"none"` change it.
- **Records** go to `data/sim/` in the checkout, laid out as `$TWOBUNCH_DATA` would be on the host.
- **Truth** is what the operator can't see: `sim.truth()` gives the knobs' change the beam sees, what moved them (written, drift, jumps) and the plant's widths; `sim.history()` plots that against the session's step readings and goals.

## Controls

`import sim.flight as sim` in any notebook gives these calls:

| Call | What it does |
|---|---|
| `sim.start(day, speed, drift, gain, seed, restart)` | Attach, then start the machine, or use the one that is running. `day`: the training day whose plant it uses (`2026-03-23` by default; `plant.json` has six); `speed` "fast" or "real"; `drift` quiet, nominal, stressed or none; `gain`: the beam's change per change written, six numbers (a machine that responds otherwise than the plant); `restart=True` replaces a running sim |
| `sim.ops(what, value)` | what ops would do (table below) |
| `sim.fault(name, **args)`, `sim.clear(name=None)` | something going wrong (table below), until cleared |
| `sim.later(seconds, kind, name, value=None, **args)` | an ops action (`kind="ops"`) or a fault (`kind="fault"`), after that many machine seconds |
| `sim.ready(recentre=False)` | back to how ops hand the machine over: no faults, feedbacks off, no ramps, the XTCAV on, beam on; `recentre=True` also undoes the drift |
| `sim.truth()`, `sim.history(since=None)` | what the operator can't see; the truth against the session's readings |
| `sim.status()`, `sim.help()`, `sim.stop()` | the running sim's settings; every fault and ops action; stop the machine |

| `sim.fault(...)` | What goes wrong |
|---|---|
| `"low_charge", factor=0.2` | beam charge × factor: the peak cut fails, an acquisition hold |
| `"beam_trip", seconds=10` | no beam for that many machine seconds, the MPS state faulted: each step waits up to 15 s, then holds |
| `"edge"` | the beam moves to the screen's left edge: a beam-state hold, and after three the alert |
| `"xtcav_off"` | the XTCAV trips (its cooling): its amplitude reads 0.3 and the beam isn't streaked: `hold, acquisition (XTCAV on)` |
| `"camera_stopped"` | the camera stops publishing: `no frame` holds |
| `"setpoint_stuck", kind="L2_P"` | puts complete but the setpoint doesn't change: the write's readback check fails and the session disarms |
| `"setpoint_timeout", seconds=8` | puts are slow to complete |
| `"mps", mev=0.3, seconds=30` | an amplitude write larger than `mev` (L2's × 10) trips the beam |
| `"pv_dead", pv=...` | one PV stops answering (default the BC2 energy BPM): recorded only, the step lists it |

| `sim.ops(what, value)` | What ops do |
|---|---|
| `"feedback"`: "on"/"off" | the bunch-length feedbacks writing the phase setpoints: `arm()` refuses while on |
| `"beam"`: "on"/"off" | beam on the screen (off: for a background) |
| `"xtcav"`: "on"/"off" | the XTCAV |
| `"move"`: `[kind, delta]` | someone moves a setpoint: the next write refuses and disarms, unless armed with that knob `external` |
| `"ramp"`: `[kind, per minute]` | a slow detune of a setpoint; `[kind, 0]` stops |
| `"jump"`: `[kind, delta]` | the beam's knob jumps (its setpoint doesn't) |
| `"drift"`, `"recentre"` | the drift's size; the beam retuned to where the sim started |

## What is simulated, and from what

| Part | Model | Source |
|---|---|---|
| PVs | Every name in `pvs.READ` but the two old XTCAV names in Zihan's shot label (None on 2026-03-23), at its starting value (the XTCAV's at stand-ins: no archived value of its live names); beam-rate PVs per frame with its pulse ID; the setpoints only when written; the MPS state (`pvs.MPS`) as enums, faulted while the beam is tripped (`beam_trip`, an MPS-sized amplitude write) | `pv_values.json`, the medians of Zihan's 2026-03-23 BO run's snapshots (`build_plant.py`); stand-ins marked |
| Writes | The six setpoints over CA (put with completion) | `actuate.py` |
| Beam | The plant's four widths at the knobs' change the beam sees: gain × written + drift + jumps | `plant.json` (`build_plant.py`), the training env's `LinearPlant` and drift |
| Frames | A 1024 × 1024 int16 screen, dark ~40 counts, the beam as a time × energy product of two-Gaussian profiles set so the crop's widths are the plant's, jittered per shot by the archive's single-shot noise | `camera.py`; CONTEXT_jessie.md §6 |

Not simulated: the real LPS shape (tilts, double horns, the FWHM jumps between spikes of the archive), losses, the energy feedback on L3, anything the package doesn't read. Dropped from FACET's sim: the TCAV toggler and its readback faults, the multiknob service and its faults, the SLC gateway, the movers, the sector-20 optics, the beam map of the FACET surrogate.

## Rebuilding the plant

`build_plant.py` writes `plant.json` and `pv_values.json`. It runs in lcls-mbrl's slac-rl environment, with lcls-mbrl next to this repo; see its docstring.
