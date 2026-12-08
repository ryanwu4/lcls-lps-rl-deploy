# Flight sim

The flight sim is offline practice for the runner. It is a simulated machine that `twobunch_deploy`, `console.ipynb` and `monitor.ipynb` talk to unmodified, over Channel Access and PVAccess on 127.0.0.1, and it has off-nominal scenarios to rehearse.

The package on this branch is main's, unchanged: the branch only adds `sim/`, and `pixi run code-hash` prints main's hash. Nothing in `sim/` is imported by the package, and nothing here can reach a real IOC. The sim and every kernel that uses it set their EPICS addresses to 127.0.0.1 and the sim's own ports, and `attach()` refuses to run on facet-srv01.

There are two ways to practise:

- **The guided notebook**, `sim/flight_sim.ipynb`, is the place to start. It walks a session in five parts, then gives each off-nominal scenario its own cells: what goes wrong, what to run, what the runner should say, and what to do about it at the machine. It runs in fast mode.
- **The real console**, `console.ipynb` on the *Two-bunch flight sim* kernel, with `monitor.ipynb` beside it. This is the shift's own notebook, cell by cell, in real time. A second notebook acts as the ops desk, to make things happen while a console cell runs.

## Set up (once)

You need:

- Linux x86-64: the pixi environment is `linux-64` only.
- [pixi](https://pixi.sh).
- About 2 GB of disk for the environment.
- No GPU: the beam map is precomputed.

**1. Get the branch.** Either make a fresh clone:

```
git clone -b flight-sim https://github.com/ryanwu4/facet2-twobunch-rl-deploy.git facet2-twobunch-rl-deploy-sim
cd facet2-twobunch-rl-deploy-sim
```

or add a worktree next to a clone you already have, so its checkout stays as it is:

```
git fetch origin
git worktree add ../facet2-twobunch-rl-deploy-sim flight-sim
cd ../facet2-twobunch-rl-deploy-sim
```

**2. Install the environment.** If `pixi --version` fails, install pixi first and open a new shell:

```
curl -fsSL https://pixi.sh/install.sh | bash
```

Then, from the checkout's root (each checkout gets its own `.pixi/`):

```
pixi install
```

**3. Check it works:**

```
pixi run pytest sim/tests
```

This takes about a minute and runs two tests:

- The frame test reads synthetic frames back through the package's analysis, at each machine state.
- The machine test starts a sim, runs a session against it, and stops it. The session covers `check_pvs`, a background, a step, arming, moves, faults and undo.

The machine test is skipped if a sim is already running on the host, since its ports are taken. `pixi run test` runs the package's own tests, as on main.

**One sim per host.** The sim listens on fixed ports on 127.0.0.1 only: Channel Access on 5164, and PVAccess on 5175 and 5176. On a shared machine, if someone else's sim is running, `sim.start()` finds it and uses it, and `sim.status()` shows its settings. Your records still go to your own checkout's `data/sim/`, but you are moving their beam. So practise on your own machine, or take turns.

### On a remote machine

Run Jupyter inside tmux there, so it survives the SSH connection dropping. From the checkout's root:

```
tmux new -s flight-sim
JUPYTER_PATH=$PWD/sim/jupyter pixi run jupyter notebook --no-browser --port=8890 --port-retries=0
```

`JUPYTER_PATH` adds the flight-sim kernel for the console (part B). It does no harm for the guided notebook.

Then on your laptop, open the tunnel and leave it running:

```
SERVER=you@your-server
ssh -N -L 8890:localhost:8890 $SERVER
```

Then open the URL that Jupyter printed, with its token, in the laptop's browser.

## How it works

**The machine is its own process.**
- `sim.start()` launches `sim/server.py` in the background.
- The machine outlives the notebook and kernel that started it, as the real machine does when a kernel dies. It runs until `sim.stop()`.
- Its log is `data/sim/<date>_SIM/server_<time>.log`.

**Each kernel has to be attached.**
- `attach()` points the kernel's EPICS at the sim and its records (`session.DATA`) at `data/sim/`. `sim.start()` and the flight-sim kernel both call it for you.
- It has to come before anything reads a PV: pyepics fixes its addresses at the first Channel Access call. A kernel that has already read a PV must be restarted, and `attach()` says so.
- Any number of kernels can attach to one sim. They share its beam, and they share the checkout's records: goals, ledgers, and the armed lock, which allows one armed session at a time.

**Speeds.** In fast mode the machine clock runs 4× the wall clock. In real mode it runs 1×.

| | fast | real |
|---|---|---|
| `SECONDS` (capture per step) | 4: the frames of a 15 s step | 15, as at the machine |
| one step, wall time | about 9–10 s | about 20 s |
| a 32-proposal trial | about 5–6 min | about 11–12 min |
| a crew block (three trials) | about 15–20 min | about 35–40 min |

The package's own waits stay in wall-clock time at either speed:
- `arm()`'s 10 s quiet check;
- the 60 s expiry of an approval;
- `plan.hold(..., minutes=...)` and `plan.watch(..., minutes=...)`. The default 30-minute hold is two machine hours in fast mode.

**The beam drifts** as the handshake assumed. In the nominal setting:
- 0.5–0.6° rms, reverting to the mean over about 10 minutes;
- a faster wander of 0.15–0.22°;
- an occasional L2 jump.

Over an hour or more the drift can carry the beam to where readings fail: spacing under 60 µm, or the bands merging. Holds, refused goals and the beam alert are then the sim working, not failing. To get back:
- `sim.ready(recentre=True)` retunes the beam to where the sim started, as ops would;
- `sim.ops("drift", "quiet")` or `sim.ops("drift", "none")` gives calmer practice.

**Records** go to `data/sim/` in the checkout, which git ignores. They are laid out as `$TWOBUNCH_DATA` is on srv01:

| Path | Contents |
|---|---|
| `goals.json` | the goals |
| `armed.lock` | the lock, while a session is armed |
| `<date>_S5/` | steps |
| `<date>_V2/` | ledgers and episode logs |
| `<date>_S9/` | `check_pvs` |
| `<date>_SIM/` | the sim's truth log and server logs |
| other `<date>_*/` folders | the other stages' records, such as backgrounds and tests |

Goals persist across days and restarts, as at the machine. To start clean, stop the sim and move `data/sim/` aside.

**Truth** is what the operator can't see:
- `sim.truth()` gives the beam's L1 and L2 phases, what moved them (written, drift, wander, jumps), and what the machine model reads there.
- `sim.history()` plots that truth against the session's step readings and goals. Use it after each part, or after a trial, to see what happened and why. `sim.history(since="14:30")` starts the plot at that time.

## A. The guided notebook

From the checkout's root:

```
pixi run jupyter notebook sim/flight_sim.ipynb
```

It runs on the default Python 3 kernel, and its first cell attaches. That cell:

- starts the sim (machine state E331, fast, nominal drift), or uses one that is already running at whatever speed that one has;
- sets `SECONDS` from the sim's speed;
- sets `STREAK_UM_PER_DEG = sim.calibration()`: 800 µm/deg is ops' calibration in the sim;
- sets `CUT_POLARITY = "+"`;
- defines three helpers that the later cells use:
  - `tidy()` ends any episode, undoes this session's writes, disarms, and runs `sim.ready(recentre=True)`.
  - `new_goal(name)` takes steps until three valid readings have no write between them, then records the goal.
  - `detuned_start()` arms, detunes by hand to the December start (L1 +0.5°, L2 −0.75°), and takes one step.

**Run Parts 1–5 once, top to bottom.** The later cells need their background and goal.

| Part | What it does | What to look for |
|---|---|---|
| 1. Session start | `check_env`, `check_pvs`, geometry, optics and capture tests | `check_pvs` answers 185 of 185; `check_env()`'s `data` ends in `data/sim` |
| 2. Pre-shift | `pre_shift(ENTERED)` | every row ok |
| 3. Background and frames | `sim.ops("beam", "off")` for the background, then `peek`, `peek_strip` and `tcav_test` | two energy bands in the frames; tags `+`, `−` and `off` |
| 4. Steps | one step, `r.show()`, `sim.truth()` | the reading within a few µm of `sim.truth()["reading_model"]` |
| 5a. Writes | `arm`, `move_l1`, `move_l2`, `state`, `undo_all`, `disarm` | the ledger, the budget used, undo back to the start |
| 5b. Goal and shadow mode | three steps, `record_goal`, three unarmed cycles | proposals logged, nothing written |
| 5c. Approved cycles | the detuned start, then four cycles | answer each `apply? [y/N]` within 60 s |
| 5d. Closed loop | `run()` for 16 proposals | interrupt (■) to stop early; `sim.history()` |
| 5e. Baselines | ES and no action from the same start, 16 proposals each | compare the three in `sim.history()` |

**Then the scenarios, in any order.** Each starts and ends with `tidy()`. Its text says what goes wrong (Set up), what to run (Run), what the runner should say (Expect), and what to do at the machine (Then).

| Group | Scenarios |
|---|---|
| Readings | no beam or too little charge; TCAV off or parked; the TCAV phase readback off ±90°; the bands merge and the beam alert; the streaked beam on the crop's edge; the TCAV sign pairing reversed (E331); the camera's ROI changed or the camera stopped; a wrong streak calibration |
| Writes | PREQ feedback left on; someone moves L1 under an armed session; the multiknob refuses, times out or moves only part of L2; a PREQ write doesn't take |
| Machine events | an L2 jump in the closed loop; stronger drift; a beam trip during a capture; a monitored PV or the SLC reads stop answering; an L2 klystron trips; movers outside the envelope |
| Operator events | Ctrl-C in the closed loop; the kernel dies mid-session; a proposal answered too late; the budget used up |
| A December block | MBRL, ES and no action, 32 proposals each, from one start: about 15 minutes |
| Beamtime changes (12-01) | simplex back to a goal; the watch with the feedbacks on; a hold while ops detune L1 by its PREQs (`external=["L1"]`); a hold while ops detune one L2 klystron; a block of return trials, shortened; a beam trip mid-block, waited out; the plan stopping on the beam alert |
| A machine that differs from the model | restart with another response (`mismatch`), then rerun Part 5 or the block |

**The kernel dies mid-session** is the one scenario with a manual step:
1. Run its first cell, which arms and makes two writes.
2. Restart the kernel (Kernel → Restart). The sim keeps running.
3. Run the next four cells: the attach, the console's settings cell, and the console's two cells from section 9.

The last of those takes over the lock, undoes the dead session's writes and disarms. This is the console's own recovery, as in `docs/shift_crew.md`.

`sim.stop()` in the last cell stops the machine. Or leave it running for the console.

## B. The real console on the sim

From the checkout's root:

```
JUPYTER_PATH=$PWD/sim/jupyter pixi run jupyter notebook console.ipynb
```

Then pick the kernel *Two-bunch flight sim* (Kernel → Change kernel). It is listed only when Jupyter was started with `JUPYTER_PATH` as above.

The kernel attaches before the first cell runs. If no sim is running, it starts one in real time (E331, nominal drift), so the first cell can take ten seconds or so. `session.check_env()["data"]` ending in `data/sim` confirms the kernel is on the sim. The console's cells don't know `sim`; to use the sim's controls in a cell, run `import sim.flight as sim` first.

**For fast mode**, start the sim before opening the console. The kernel then uses the running sim. From the checkout's root:

```
pixi run python -c "import sim.flight as sim; sim.start(speed='fast')"
```

Then set `SECONDS = 4` in the settings cell. The sim keeps running after this command exits.

### Section by section

The console runs as at the machine, with these differences:

| Section | On the sim |
|---|---|
| 0. How to use | as is |
| 1. Settings | `STREAK_UM_PER_DEG = 800` (`sim.calibration()`); `SECONDS = 15` in real time, `4` in fast mode; `NAME` is yours |
| 2. Session start | `check_env()`: the `data` ends in `data/sim`, and the code hash is main's; `check_pvs()`: 185 of 185; the geometry, optics and capture tests pass; `pre_shift(ENTERED)`: every row ok; the PV log works (it stops in section 10) |
| 3. Background and a first look | the beam must be off for the background, as ops would arrange: run `import sim.flight as sim; sim.ops("beam", "off")` in a cell, then the background cell, then `sim.ops("beam", "on")`. The rest as is |
| 4. Goal and shadow mode | as is |
| 5. Arm, and a first write | as is: the sim hands the machine over with the feedbacks off, so `arm()`'s quiet check passes |
| 6. A return trial by hand | as is; answer each `apply? [y/N]` within 60 s. Afterwards, `sim.history()` shows the trial against the truth |
| 7. Holds and watch by hand | holds and watches run for 30 wall minutes by default; add `minutes=5` to the call for practice. For the L1-override hold, arm with the commented `external=["L1"]` cell, then make ops detune L1 from the ops desk: `sim.ops("l1_ramp", 0.05)`, and `0` to stop. For the watch, turn the feedbacks on first: `sim.ops("preq_feedback", "on")` and `sim.ops("l2_feedback", "on")`, then `"off"` after it |
| 8. Trials for the shift crew | full length as the crew will run it: each block about 35–40 minutes in real time, each hold 30 minutes. For shorter practice, set `plan.PROPOSALS = 8` in a cell before the blocks (32 is the default) and add `minutes=5` to the holds |
| 9. After a dead kernel | to practise it, restart the kernel (Kernel → Restart) while armed. The sim keeps running. Then run the settings cell and the two section-9 cells. The first prints the records directory: on the sim that is `data/sim`, not srv01's shared area, which is expected here |
| 10. End of session | as is. Then `sim.stop()`, or leave the sim running for the next practice |
| 11. Reference | as is |

### The ops desk: a second notebook

While a console cell runs (`run()`, a block, a hold), the console kernel is busy. To act as ops or the machine during it, open a second notebook:

1. In Jupyter's file browser, File → New → Notebook.
2. Pick *Two-bunch flight sim*, save it under the checkout's root, and run `import sim.flight as sim`.

Then, while the console runs:

- `sim.fault("beam_trip", seconds=60)`, `sim.fault("merged")`, `sim.fault("mkb_error")`, and so on; `sim.clear()` ends them all.
- `sim.ops("preq_feedback", "on")`, `sim.ops("l2_jump", 1.0)`, `sim.ops("l1_ramp", 0.05)`, and so on.
- `sim.truth()`, and `sim.history()` for the plot so far.

`sim.help()` lists every fault and ops action. To have something happen mid-cell without a second notebook, schedule it in the console before the cell: `sim.later(120, "fault", "beam_trip", seconds=60)`. The 120 is machine seconds.

One catch: the dead-PV faults are `pv_dead`, `slc_dead` and `gateway_down`. When `sim.clear()` ends one, it also drops the Channel Access connections of the kernel that called it, so that kernel reconnects at once. The console kernel, if it didn't call it, takes a while to reconnect. Clear those three from the console itself, or allow a minute.

### The monitor

Open `monitor.ipynb` in a second tab on the *Two-bunch flight sim* kernel. It reads the records in `data/sim/`, so it shows the console's trials live, as it will on srv01.

### Keeping the checkout clean

Jupyter saves the notebooks' outputs, your settings edits and the kernel choice into the notebooks themselves. Don't commit them. Before pulling an update, keep a copy if you want the outputs, then restore the notebooks:

```
mkdir -p data/sim/notebooks && cp console.ipynb monitor.ipynb sim/flight_sim.ipynb data/sim/notebooks/ && git checkout -- console.ipynb monitor.ipynb sim/flight_sim.ipynb && git pull
```

## Controls

`import sim.flight as sim` in any notebook gives these calls:

| Call | What it does |
|---|---|
| `sim.start(state, speed, drift, mismatch, seed, restart)` | Attach, then start the machine, or use the one that is running. Arguments: `state` is E331, E300 or golden, the machine model's fitted states and the design one; `speed` is "fast" or "real"; `drift` is quiet, nominal, stressed or none; `mismatch` (below); `restart=True` replaces a running sim |
| `sim.ops(what, value)` | what ops would do (table below) |
| `sim.fault(name, **args)`, `sim.clear(name=None)` | something going wrong (table below), until cleared; `clear()` with no name ends them all |
| `sim.later(seconds, kind, name, value=None, **args)` | an ops action (`kind="ops"`) or a fault (`kind="fault"`), after that many machine seconds |
| `sim.ready(recentre=False)` | back to how ops hand the machine over: no faults, feedbacks off, no ramps, the TCAV toggling, beam on at 10 Hz, the camera's ROI as live. `recentre=True` also undoes the drift so far. What was written stays |
| `sim.truth()`, `sim.history(since=None)` | what the operator can't see; the truth against the session's readings |
| `sim.status()` | the running sim's state, speed, faults and settings |
| `sim.calibration()`, `sim.capture_s()` | ops' streak calibration (enter it as `STREAK_UM_PER_DEG`); the capture length for the running speed |
| `sim.help()` | every fault and ops action |
| `sim.stop()` | stop the machine |

Faults:

| `sim.fault(...)` | What goes wrong |
|---|---|
| `"low_charge", factor=0.15` | beam charge × factor: the intensity check fails |
| `"beam_trip", seconds=5` | no beam for that many machine seconds |
| `"tcav_phase_offset", deg=1.5` | the TCAV phase readbacks read off ±90°: frames tagged neither |
| `"calibration_error", frac=0.1` | the true streak is ops' calibration × (1 + frac) |
| `"tcav_sign_reversed"` | the beam's streak has the opposite sign to the readbacks (E331's pairing) |
| `"merged"` | the drive and witness energy bands overlap: no cut, or a misread one |
| `"edge", columns=190` | the TCAV's phase drifts: the streaked beam moves towards the crop's edges |
| `"camera_roi"`, `"camera_stopped"` | the camera's ROI misses the hand crop; the camera stops publishing |
| `"preq_stuck"`, `"preq_timeout", seconds=8` | PREQ puts complete but the setpoint doesn't change; PREQ puts are slow to complete |
| `"mkb_error"`, `"mkb_timeout", seconds=15`, `"mkb_partial"` | the multiknob refuses; answers late (and turns the knob then); moves LI12 and LI13 but not LI14 |
| `"pv_dead", pv=...` | one PV stops answering (default: the first sector-20 BPM x) |
| `"slc_dead"`, `"gateway_down"` | the SLC klystron PVs read before each capture stop answering; every SLC PV (mcc-dmz) stops, the subbooster setpoints among them |
| `"klystron_trip"` | an L2 klystron trips: L2's response drops 15 % and the beam's L2 phase moves 0.8° |

Ops actions:

| `sim.ops(what, value)` | What ops do |
|---|---|
| `"preq_feedback"`, `"l2_feedback"`: "on"/"off" | the BC11 bunch-length feedback writing PREQ; the LI12–14 trim moving the subbooster setpoints. On, they cancel the drift and overwrite any write |
| `"tcav"`: "toggling", "off", "plus", "minus" | the toggler running, the TCAV off, or parked at one polarity |
| `"beam"`: "on"/"off"; `"rate"`: 10 or 5 | beam on DTOTR2 (off for a background); the beam rate |
| `"camera_roi"`: "live" | restore the camera's ROI |
| `"move_l1"`, `"move_l2"`: degrees | someone moves both PREQs, or turns the L2 multiknob |
| `"l1_ramp"`, `"l2_klystron_ramp"`: degrees per machine minute | a slow detune of L1 through both PREQs, or of one LI13 klystron through SCP (the beam and that klystron's readback move, the subbooster setpoints don't); 0 stops |
| `"l1_jump"`, `"l2_jump"`: degrees | the beam's phase jumps |
| `"drift"`: "quiet", "nominal", "stressed", "none" | the drift's size (below) |
| `"movers"`: "2026-11-27" or "inside" | the sextupole movers as read on 11-27 (two outside the trained ±0.75 mm), or back inside |
| `"recentre"`: True | ops retune the beam to where the sim started |

Drift settings:

| `drift` | rms (L1, L2) | Reversion | Wander | L2 jumps |
|---|---|---|---|---|
| quiet | 0.2°, 0.25° | 10 min | 0.08°, 0.12° | none |
| nominal | 0.5°, 0.6° | 10 min | 0.15°, 0.22° | 3.6 an hour, 0.45° |
| stressed | 1.0°, 1.0° | 5 min | 0.2°, 0.3° | 7.2 an hour, 0.6° |
| none | 0 | | 0 | none |

The `mismatch` argument gives a machine that responds differently from the model the policy trained on. For example:

```
sim.start(state="E331", speed="fast", mismatch={"gain": [0.75, 0.6], "rotate_deg": 15}, restart=True)
```

- `gain` is beam degrees per written degree for L1 and L2; the model's are 1.0 and 0.85.
- `rotate_deg` rotates the L1/L2 response.
- `offset_deg` moves the start in the map.

Record goals again after a restart: the beam moved, and the stored goals stay as they were.

## Troubleshooting

| What you see | Why, and what to do |
|---|---|
| `flight sim already running (...): using it` | A sim from earlier is running: yours, or on a shared host someone else's. `sim.status()` shows it. To get a fresh one, use `sim.start(..., restart=True)` or `sim.stop()` |
| `Channel Access already started in this kernel, not on the sim` | The kernel read a PV before attaching. Restart it; on the plain Python kernel, run the notebook's first cell before anything else |
| *Two-bunch flight sim* isn't in the kernel list | Jupyter was started without `JUPYTER_PATH=$PWD/sim/jupyter`. Stop it and start it again as above, from the checkout's root |
| `the sim stopped` or `didn't start in 60 s` | Read the server log the message names, under `data/sim/<date>_SIM/`. A port taken by something else shows there |
| `arm()` refuses: `feedback is on` | A feedback is left on from a watch or a scenario. Run `sim.ops("preq_feedback", "off")`, or `sim.ready()` |
| `not armed` from a move or `undo_all()` | A failed write, or the plan's stop, disarmed the session, as at the machine. Arm again, then `undo_all()` if writes remain |
| Steps invalid one after another, goals refused, the beam alert | The drift carried the beam where readings fail. Check `sim.truth()`, then `sim.ready(recentre=True)` |
| A PV is still missing after `sim.clear()` | It was cleared from another kernel. Wait about a minute, or run `sim.clear()` in this one |

## What is simulated, and from what

| Part | Model | Source |
|---|---|---|
| PVs | Every name in `pvs.READ`, with its starting value, units and update rate: beam-rate PVs per shot with its pulse ID; TCAV readbacks at 30 Hz; subbooster setpoints posted every ~4 s and 0.3–1.2 s after a knob turn; LI14 4/5 swinging with the energy feedback | srv01 checks 11-05 (`check_pvs`) and 11-27 (`to_srv01/v2_pv_check*.py`); `pv_values.json` |
| Writes | The two PREQs over CA (put with completion); the L2 multiknob as an AIDA-PVA RPC moving LI12–14 | `actuate.py`, `tests/mkb_server.py` |
| Beam | The spacing, drive σz and charge fraction that the machine model reads at the beam's L1 and L2 phases, at a named machine state. Phases = start + gain × written + drift + wander + jumps | The new-frame surrogate (`nf_screen_full.yaml`, the policy's training model), sampled by `build_beam_map.py` into `beam_map.npz`; drift per the handshake (`model.py`) |
| Frames | Two energy bands, streaked ±S·z by the TCAV polarity and tilted by a chirp, with the row distortion, dark level, read noise and hot pixels. Rendered so the package's analysis reads the model's values back within ~3 µm | TEST_15668's frames (`camera.py`, `server.py` calibration) |
| TCAV | The toggler (off 2 s, −90° 4 s, off 2 s, +90° 4 s), with the readback dip and phase slew in the off windows | `ryan_loney_xtcav_toggler.py`, TEST_15668 (`tcav.py`) |
| Feedbacks | PREQ (BC11) and the LI12–14 trim, when ops turn them on: they write the setpoints to cancel the drift | `sim.ops` |

Not simulated:
- the policy's hidden machine states beyond the three in the map;
- losses and the injector;
- real camera artefacts beyond noise and hot pixels;
- anything the package doesn't read.

Limits worth knowing:

- **Streak calibration.** The sim's is 800 µm/deg at 20 MV, not the 1136 placeholder in the step tests. At 1136 the synthetic drive bands spread so thin that the deployed noise threshold cut their tails, and the analysis couldn't read the model's longer bunches (σz saturated near 90 µm). Readings match the model within about 3 µm in spacing, and within 4 µm or 8 % in drive σz.
- **Fast mode drift.** A step takes about 38 s of machine time in fast mode. That is inside training's 20–45 s, but the drift moves more per step than at a 20 s cadence.
- **The feedbacks are simple.** When on, they cancel the beam-side drift and overwrite any write. The beam-side drift itself is invisible in the klystron readbacks, as assumed for training.

## Rebuilding the beam map

`build_beam_map.py` writes `beam_map.npz`. It runs in the slac-rl environment with twobunch-s2e-rl next to this repo, since it needs that repo's trained surrogate and a GPU; see its docstring.

## Tests

```
pixi run pytest sim/tests
```

The frame test needs no server. The machine test starts one, which takes about a minute, and is skipped if a sim is already running on the host.
