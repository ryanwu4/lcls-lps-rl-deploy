# What differs from FACET, and why

This repo is the FACET-II two-bunch runner (`main`, 63a1bbe: the code run at the 12-03/04 beamtime) ported to the LCLS longitudinal phase space controller, on branch `lcls`; the flight sim is on `lcls-flight-sim`, as FACET's `flight-sim`. `git diff main..lcls` shows every change; this file gives each one's reason and source, by module.

Sources: **LCLS** (a fact of the machine: the task brief, lcls-mbrl's `CONTEXT_jessie.md` §2–§5, the shot table); **Zihan** (his live notebook `Live_test_LPS_BO-20260323_ZZ.ipynb`, its 2026-03-23 run and dump, his handoff `lps_handoff/`); **training** (what the policy's training data and env did: `analysis/lcls_features.py`, `analysis/critic/a1_structure.py`, `lcls_rl/env.py`, the fixed manifest); **BO fairness** (so the BO arm runs on the same footing as MBRL); **choice** (mine, where the sources don't decide: each also in the open questions when it matters on the day).

## Kept as FACET's

- **The records' layout**: FACET's per-stage folders (`<date>_S1` … `_S9`, `<date>_V2`), as at its 12-03/04 beamtime: the fork is from FACET's main 63a1bbe, before its one-folder-per-shift change (FACET PR #27, open). The MD is one daytime shift, so the midnight split doesn't arise; pull the whole day (`'<date>_*'`) so no folder is left out. Porting PR #27 conflicts in 25 files here (the package rename and the LCLS edits): after the MD, together with FACET's merge.

- **The package name, `lcls_lps_deploy`, and `TWOBUNCH_DATA`.** Every import and notebook cell reads as at FACET (`from lcls_lps_deploy import actuate, advise, plan, session`), and `git diff main..lcls` shows the files changed in place rather than renamed. A rename is one mechanical commit if Ryan wants it (choice).
- The module layout, the call sequence of a session, the stage folders (`<date>_S1` ... `_S9`, `_V2`), the record and ledger formats, `arm()` / budget / step setting / ledger / `undo_all()` / the lock / `held_interrupt()` / `external`, shadow mode, the approved cycle, `run()` and its stops, goals and their store, the beam-state alert, the plan's blocks, holds and watches, the monitor's views, the dead-kernel recovery. `controller.py` but for its reading's names.
- pixi, its lock and its pins (FACET's facet-srv01 versions: python 3.12.11, numpy 2.4.6, scipy 1.16.0, matplotlib 3.10.3, pyepics 3.5.8, epics-base 7.0.3.1); p4p stays in the environment for the flight sim, though the package no longer imports it.

## The calls Ryan types: FACET → LCLS

| FACET | LCLS | Why |
|---|---|---|
| `session.step(background, streak_um_per_deg=S, seconds=15, cut_polarity="+")` | `session.step(background, shots=5)` | 5 shots, uncalibrated px, no cut |
| `advise.step(background, S, seconds, cut_polarity)`, `advise.cycle(...)` | `advise.step(background, shots)`, `advise.cycle(background, shots)` | the same |
| `advise.run(background, S, schedule=..., seconds=..., cut_polarity=...)` | `advise.run(background, schedule=..., shots=SHOTS)` | the same |
| `plan.block(background, S, seconds=..., cut_polarity=...)`, `plan.hold(background, S, "A", c, ...)`, `plan.watch(...)` | `plan.block(background, shots=SHOTS)`, `plan.hold(background, "A", c, shots=SHOTS)`, `plan.watch(background, "A", c, shots=SHOTS)` | the same |
| `actuate.move_l1(d)`, `actuate.move_l2(d)` | `actuate.move(kind, d)`, `kind` one of `L1S_A`, `L1S_P`, `L1X_A`, `L1X_P`, `L2_A`, `L2_P` | six knobs |
| `actuate.arm(NAME, budget=..., step_scale=..., external=["L1"])` | `actuate.arm(NAME, budget=..., step_scale=..., external=["L2_P"], kinds=KINDS)` | the policy's knobs, last and by keyword: FACET's order kept |
| `advise.use_goal("A", controller="es")` | `advise.use_goal("A", controller="bo")` | BO replaces ES |
| `session.capture_test(seconds=10)`, `geometry_test(seconds)`, `peek_strip(background, seconds)`, `processing_test(bs, seconds)` | `capture_test(shots=10)`, `geometry_test(shots)`, `peek_strip(background, shots)`, `processing_test(bs, shots)` | frames read one at a time |
| `session.optics_test()` | — | FACET-only |
| `es.SETTINGS["decay_rate"] = 1.0` | `bo.SETTINGS["objective"] = "cost"` (an option; `mse_fwhm` is the default) | ES is gone |

## `pvs.py`

| Change | Reason | Source |
|---|---|---|
| The camera is `OTRS:DMPH:695:Image:ArrayData` (1024 × 1024 int16, rows energy, columns time), with its frame counter `Image:UniqueId_RBV` | the LCLS XTCAV dump screen | LCLS, Zihan |
| `CAMERA_SETTINGS` is the pixel size and image size only | the archive records no ROI or orientation PV of this camera; every shift's image was 1024 × 1024 | LCLS (shot table) |
| `TCAV` lists the XTCAV readbacks under three names (`TCAV:DMPH:360:0:FB_FAST_*`, `TCAV:DMP0:360:0:FB_FAST_*`, `TCAV:DMPH:360:0:*CUHBR`); none required | the archive used the first on 2024-06 and the second on 2024-10/12; the DMP0 names read None on 2026-03-23; the third is in a list of Zihan's notebook | LCLS, Zihan |
| `RF`: the six setpoints (`ACCL:LI21:1:L1S_ADES/PDES`, `ACCL:LI21:180:L1X_ADES/PDES`, `ACCL:LI22:1:ADES/PDES`) and readbacks (`L1S_A/P`, `L1X_A/P`, `ACCL:LI22:1:A_SUM/P_SUM`) replace FACET's L1 klystron and L2 subbooster groups | the LCLS knobs | LCLS, Zihan |
| `BLEN` is BC1's and BC2's monitors; `BEAM` the charge toroid, the four energy BPMs, the loss monitors, the beam permit, the gas detector and the screen's own scalars; `SLOW` the longitudinal feedback's setpoints and states, the setpoints' `SETDATA_0` and three soft PVs | what Zihan's evaluation read after each setting and his archive recorded with each shot | Zihan |
| `BC_CURRENT` (BC1, BC2 current setpoints) for `pre_shift()` | the machine's compression state, which moved 200–240 and 2770–4000 between shifts | LCLS (shot table) |
| FACET's `DRIFT`, `MOVERS`, `MAGNETS`, `MAGNETS_IN_DAQ`, `L2_STATIONS`, the multiknob names go | FACET-only (F2_live_model, the BC20 sextupoles, the FF optics, the SLC multiknob) | — |
| `WRITE` holds six kinds (`L1S_A`, `L1S_P`, `L1X_A`, `L1X_P`, `L2_A`, `L2_P`), each with its PV, unit, step and budget, in place of FACET's `L1` (two PREQs) and `L2` (the multiknob) | one absolute setpoint per knob, as Zihan's notebook writes them | LCLS, Zihan |
| The steps are the manifest's `action_step` (0.5 MeV, 0.5°, 0.5 MeV, 0.5°, 5 MeV, 0.5°) | one write is one policy action at a step setting of 1, as at FACET; Zihan: phase steps of 0.25–0.5° are reasonable | training, Zihan |
| The default budgets 1 MeV, 1°, 1 MeV, 3°, 20 MeV, 1° (L1S A/φ, L1X A/φ, L2 A/φ) | Ryan 12-08: ±1° per phase (±3° on L1X), the same for MBRL and BO; the phases policy trained at 0.5–4° | Ryan |
| `STEP_SCALE` 0.3–1.5 kept, `AMPLITUDE_STEP_SCALE` 0.1–1.5 | the env draws the step setting in 0.3–1.5; the amplitudes' safe step is known only on the day (the installed six-knob policy is trained at 0.3–1.5: below that is outside its envelope, and an MBRL episode warns) | training, Ryan 12-08 |

## `machine.py`

| Change | Reason | Source |
|---|---|---|
| `frames(n, every_s, accept)` reads the screen one frame at a time (a get per frame, with its own timestamp and pulse ID), leaving out a read with the last one's timestamp and data, until `n` frames pass `accept`, or after 3 n distinct frames or 3 n × `retry_s` seconds; the next read `every_s` after a kept frame or a repeat, `retry_s` after a rejected one (12-09); FACET's `frames(seconds)` monitored every frame. The data as well as the timestamp, because this camera's timestamps aren't checked yet (`capture_test()` records whether they advance) | a frame is 2 MB at up to 120 Hz: a monitor would carry ~250 MB/s, and FACET's leaked monitor killed two kernels at 25 MB/s (12-03); Zihan's notebook reads single frames with a delay | LCLS, Zihan |
| `camera_settings()` reads no enums | the LCLS camera settings are numbers | LCLS |

## `acquire.py`

| Change | Reason | Source |
|---|---|---|
| No TCAV tagging, no drop after a flip, no `readback()` by pulse ID | the LCLS XTCAV doesn't toggle: on or off is all a step needs | LCLS |
| `capture(shots, accept, every_s, retry_s)` reads until `shots` frames pass the shot cuts: 0.2 s after a kept shot (`EVERY_S`), 1 s after a rejected one (`RETRY_S`), with the RF, XTCAV, bunch-length and beam PVs monitored, none required | Ryan 12-09: tighter than the 1 s of 12-08. Zihan's `get_img_and_proc_averaged` reads 0.2 s apart and his `get_img_and_proc` retries after 1 s. The archive's 5 snapshots of an evaluation are 0.03 s apart (2024) or about 5 s apart (2025 on), with the same shot-to-shot spread (median sd of ln time FWHM 0.066 and 0.058), so the spacing doesn't change what a reading means. The 1 s after a rejected shot keeps a step without beam as before: 15 frames in about 15 s, so the plan's 20 holds in a row still mean about 5 minutes | Zihan, Ryan |

## `screen.py`

| Change | Reason | Source |
|---|---|---|
| `crop()` is Zihan's `crop_img_sc` (background, minus the top 10 rows' mean, clipped at 0; the beam's centre of mass above 10 × the raw top rows' mean; 256 × 256 about it; the edge flag) | the crop the training data were made with; it rebuilds the processed crops of 2025-03-05, 2025-10-22 and 2026-03-23 exactly (40 of 40 each), and those of 2024-12-04, 2025-04-23 and 2025-05-15 to a median 0.1–0.2 % in the four widths (at most 1–16 %): older builds | Zihan, training |
| `widths()` is `lcls_features.widths()`: the FWHM of the projection smoothed by a 2 px Gaussian at half its highest point, the rms and the 90 % core width of the projection clipped at 0 | the estimator that built the training data | training |
| Each shot is kept only if it passes, in order: a beam to centre on, no screen edge touched, peak ≥ 400, 1e5 < sum < 1e7, time FWHM > 2 px and energy FWHM > 1 px | the processed folders' quality cuts and the evaluation table's width cut, so the shots read are those the policy trained on. The edge cut is the crop's flag, which Zihan's live read rejects; the processed folders hold almost no flagged shot (0 of 670 sampled on 2025-10-22 and 2026-03-23, 3 of 229 on 2025-03-05) | training, Zihan |
| The reading is, per width, exp(mean over the kept shots of ln width), in px | the evaluation table's mean of ln widths over an evaluation's shots, and the env's reading | training |
| The step's checks: 5 shots kept; and in at most half the frames read, no beam (peak or sum), the beam on an edge, a width at the cut | FACET's checks were the two-bunch readings'; these say why a step has no reading | choice |
| FACET's hand crop, orientation, pedestal-by-row, noise processing, energy cut (valley, regions), band statistics, row correction, step cut and the two-bunch reading go | FACET-only | — |

## `session.py`, `viz.py`

| Change | Reason | Source |
|---|---|---|
| `step(background, shots=5)` replaces `step(background, streak_um_per_deg, seconds, drop_s, cut_polarity)` | 5 shots per evaluation as the archive and Zihan's averaged read; the widths are uncalibrated pixels as the training data, so no streak calibration; no cut polarity | training, Zihan |
| `step()` first waits until 5 s after this process's last write (`SETTLE_S`, `actuate.written_at`) | Zihan's evaluation sleeps 5 s after its writes | Zihan |
| The step's `XTCAV on` check (`session.tcav_on()`): on if any XTCAV amplitude name that answers reads a median above `TCAV_ON` (20; on, 45–60), off if all that answer read below; none answering passes | the XTCAV has had MPS faults (cooling): an unstreaked beam would read as a short bunch. Any, not all: of three names one may answer stale or at 0. Which name answers is `check_pvs()`'s question, so a missing name doesn't stop steps | LCLS, choice (the threshold) |
| The step record keeps every raw frame (`.npz`), the kept crops' median, each frame's rejection, crop centre, edges and widths | as FACET kept every hand crop: the processing can be redone offline with the background | choice |
| `take_background()` averages 50 frames 0.5 s apart; `load_background()` also takes Zihan's `bkgrnd_img_avg.npy` | Zihan's background (his loop averages 49 frames and a zero one: 2 % low; this one doesn't) | Zihan |
| `pedestal()` is the median of every pixel of the full screen | FACET's, for the whole frame | choice |
| `capture_test(shots, every_s)`, `geometry_test(shots, background)`, `peek_strip(shots)`, `processing_test(shots)`: frames instead of seconds; `tcav_test()` monitors the XTCAV readbacks only; `phases_test()` the RF PVs; `drift_test()` the bunch-length and beam PVs | the single-read frames, and the LCLS PV groups | LCLS |
| `optics_test()` and `PULSE_IDS_PER_FRAME` go | FACET-only (the FF optics against the DAQ; 10 Hz frames) | — |
| `viz` draws the crop with its projections (as Zihan's notebook), each frame's widths, the RF readbacks and the bunch lengths | the LCLS reading | Zihan |

## `actuate.py`

| Change | Reason | Source |
|---|---|---|
| One writer, `put_setpoint()`: a plain `PV.put(wait=True)` per setpoint, absolute; `turn_knob()` (AIDA-PVA multiknob), `put_preq()`, p4p and `pvaccess_version()` go | the LCLS knobs are plain CA setpoints in Zihan's notebook (he uses `caput`, waiting in his scans); no multiknob | LCLS, Zihan |
| `move(kind, delta)` replaces `move_l1()` / `move_l2()` | six knobs, one path | LCLS |
| `arm(name, budget, step_scale, external, kinds)`: a session arms the kinds it moves (the last parameter, so FACET's positional `arm(name, budget)` still means the budget); only those are read, checked quiet, written, ledgered and undone | the phases-only policy must never touch an amplitude PV | LCLS |
| The feedback check: none of the armed setpoints updates in 10 s | at FACET the PREQ feedback; at LCLS the bunch-length feedbacks are off and nothing else should write the setpoints | LCLS |
| One readback tolerance `TOL`, 1e-3 in the knob's unit, on the setpoint read back | the RF readbacks jitter (L1X phase ~0.2°): the check reads the setpoint, as FACET's L1 check (1e-3 deg on the PREQs: 2,394 writes at the 12-03/04 beamtime, none off, all read back exactly). The archive (12-09): L1S's `SETDATA_0` and L2's `ADES`/`PDES` read back the doubles Xopt wrote, to the dump's 1e-10 (about 2,400 values each); even single precision would be within 2.5e-4 MeV at L2's 5,300 MeV | choice; L1X's setpoints, and a read right after the write, are seen first at the console's first-write test |
| `written_at`, the time of the last write | step()'s settle | Zihan |
| The L2 settle wait and its "not applied" state go | the multiknob's | — |

## `controller.py`

| Change | Reason | Source |
|---|---|---|
| `READING` is the four widths `time_fwhm_px`, `energy_fwhm_px`, `time_rms_px`, `energy_rms_px` | the fixed LCLS manifest; FACET's unmodified module loads it and reproduces its reference to 6e-7 | training |
| The stand-in policy `lcls_smoke_linear_6knob` (BPTT on the linear plant), its `episodes.npz` from `LclsDeltaEnv` (`tools/env_episodes.py`); FACET's `nf_screen_full_s0` goes | the trained policy isn't exported yet; the episodes check the inputs against the training env itself | training |

## `advise.py`

| Change | Reason | Source |
|---|---|---|
| `KINDS` maps the manifest's controls (the training data's knob columns) to the knobs; `kinds()` is the policy's | six or three knobs | training |
| `POLICY` is `lcls_ph7_trim_s1` (the 12-08 pick; the smoke policy stays as the tests' and as a stand-in); `policy()` reloads when it changes; `STAND_IN` names a stand-in in `pre_shift()` and `use_goal()` | the console's settings cell sets the policy; a stand-in must not pass unnoticed | Ryan 12-08 |
| `controller="bo"` (Zihan's BO) in place of `"es"`; `"simplex"` and `"none"` kept | BO is LCLS's baseline; ES is gone (below) | BO fairness |
| BO and simplex moves longer than one write are made in several, each within the step | as FACET's simplex | BO fairness |
| Beam-state holds: the beam on the screen's edges, a width at the training cut; acquisition: shots kept, no beam, the XTCAV off | the LCLS checks; a beam trip isn't our moves | choice |
| The drive-fraction drop hold, the witness-trailing check and the L2 dead zone (`MIN_L2_MOVE`) go | FACET-only | — |
| A goal keeps every width (`controller.READING`), not only the policy's goals | BO's `mse_fwhm` reads both FWHMs; the monitor draws them | choice |
| `pre_shift()` reads the XTCAV amplitude under each name, the camera's pixel size, the policy's setpoints, the BC currents and the beam rate (BC2 bunch-length updates in 2 s), with the entered budget and step setting; the magnets and movers go | the LCLS machine state; FACET's optics and movers are FACET-only | LCLS |
| The episode log's first line has the policy's kinds and goals | the tools read the arrays by knob, and the monitor (in its own kernel, with the module's default policy) scores each trial by its own goals | choice |
| Proposal lines print each goal's width and goal, and only the knobs that move | six knobs | choice |

## `bo.py` (new), `simplex.py`, `es.py` (gone)

| Change | Reason | Source |
|---|---|---|
| `bo.py`: Xopt 2.7's `UpperConfidenceBoundGenerator` with Zihan's settings (beta 2, `n_interpolate_points` 3, `numerical_optimizer.max_time` 60, `gp_constructor.use_low_noise_prior` False; the rest Xopt's defaults, as his dump records them), imported only when a BO episode starts | his notebook's setup; Xopt is in the ACR environment, not in pixi | Zihan |
| Its variables are the knobs' setpoint PVs (his VOCS names) in the box arm point ± the session's budget | the same box and budget as the MBRL arm; his 2026-03-23 box (0.4–6 units wide) was about that day's operating point, which moves between shifts | BO fairness |
| Each interpolated point is one proposal and the reading there one row of data; the same shots per step, readings, write limits and ledger as MBRL | his `X.step()` evaluates each of the three points | Zihan, BO fairness |
| Its first rows are the start read 3 times | his notebook's printed initial points (three equal ones); his 2_mse_lat run started from three different points near the start | Zihan, choice (open question) |
| Its default objective is his `mse_fwhm` (the px distance from the goal's two FWHMs, as in his notebook); the goal cost (`cost`, the training reward's goal part), `x_fwhm` and `y_fwhm` are options (`bo.SETTINGS["objective"]`) | DECIDED by Ryan 12-08: match the existing BO objective. The FWHMs are his `calculate_fwhm` (2 px smoothing, half of the highest peak) on the same reading | Ryan, Zihan |
| Validation: `tests/test_bo_xopt.py` (where Xopt is) checks our generator's settings field by field against his dump's, our candidates against his notebook setup's given the same data, VOCS and torch seed (to 1e-9 of the box), and our closeness to his recorded candidates (best of 4 seeds within 5 % of the box); `tests/test_processing.py` that our reading path's FWHMs and `mse_fwhm` (and his `mse_img`) on his stored objective frames are his recorded values (to 1e-9; 1e-5 for `mse_fwhm`, his target being float32) | Ryan's request (12-08). His history can't be reproduced exactly: the acquisition's optimiser starts from torch's random points, unseeded in his runs, stops at `max_time`, and ran on his torch and botorch versions; his dump has four rows per evaluation | — |
| `simplex.py` works for any number of knobs and holds `cost()`; its `REACHED` is 1e-6 | ES's module held the cost; no L2 dead zone at LCLS | choice |
| `es.py` goes, and its tests | its dither is for two controls, tuned in FACET's deploy simulation; BO is LCLS's baseline | — |

## `plan.py`, `monitor.py`, `tools/session_table.py`

| Change | Reason | Source |
|---|---|---|
| A block's controllers are both policies (`pretrain`, `expdata`; Ryan 12-09), BO and no action | the 12-10 comparison | BO fairness |
| A block detunes the policy's knobs together, each a quarter to a half of its default budget, random signs | FACET's rule | choice (open question) |
| `hold()` and `watch()` lose ES's decay setting | ES is gone | — |
| The monitor scores a trial by its readings' goal cost (mean, fraction within 1) and draws each goal's error (%) and each knob's net move; `EXPECTED` is empty | the LCLS objective; no LCLS flight-sim ranges yet | choice |
| `health()` draws the charge, BC1/BC2 bunch length, the RF readbacks; `hold_series()` the goals' widths, the moves, the charge, an external knob | the LCLS PVs | LCLS |
| `session_table.py` writes one column per knob and per width, and the kept shots' time FWHM per half of the capture | the LCLS records | choice |

## `tests/`

| Change | Reason |
|---|---|
| The soft IOC (`tests/soft_ioc.py`) serves the 2026-03-23 BO run's first 30 raw shots (`data/raw/20260323_LPS_NC_HXR`), each with the PVs the archive recorded with it and stand-ins for the rest (not the XTCAV's DMP0 and notebook names), at 5 Hz, in "replay", "nobeam" and "edge" modes; the setpoints are writable. FACET's served TEST_15668's DAQ frames | LCLS data, as FACET used its DAQ's |
| `LCLS_MBRL` (default lcls-mbrl next to this repo) replaces `DTOTR2_DAQ`; `needs_lcls` and `needs_sources` replace `needs_daq`, `needs_yiheng`, `needs_features`, `needs_v7` | where the data and the comparisons' sources are |
| `tests/mkb_server.py` (the multiknob stand-in), `test_es.py`, `test_drift.py`, `test_tcav.py`, `test_phases.py`, `test_geometry.py` go; the PV tests are in `test_step.py`, the reading's comparisons in `test_processing.py` (against lcls_features.py, Zihan's handoff and notebook, his processed crops and his dump), `test_camera.py` the single reads | the FACET-only harness and analyses |
| `test_bo.py` (anywhere; Xopt stubbed) and `test_bo_xopt.py` (where Xopt 2.7 is; skipped by `pixi run test`) are new | the BO baseline's validation |
| The other test files keep FACET's tests, scenario by scenario, on six knobs and the LCLS checks | the same invariants |

## Notebooks and docs

- `console.ipynb`: FACET's sections 1–11 in the same order, with the LCLS settings (`advise.POLICY`, `KINDS`, `SHOTS`, the budgets per knob, the amplitudes' step setting 0.5), the LCLS checklists (feedbacks, 120 Hz, the XTCAV name, MPS, the stand-in policy), BO in place of ES.
- `console.ipynb`, 12-09 (Ryan, after a review of the defaults): the `check_pvs()` cell leaves the PVs that don't answer out of every step's monitors and labels (`acquire.MONITORED`, `pvs.SNAPSHOT`; each cost its 2 s or 1 s connection wait at every step); `undo_all()` 0.2 s a write with the phases policy (`actuate.UNDO_PAUSE_S`; FACET's 1 s let its feedbacks follow, and the BC feedbacks are off here; the six-knob policy keeps 1 s); the PV log cell commented (its note: off at LCLS); room for 60 GB; a fresh goal `A` before every hold (`plan.new_goal`, public since 12-09, which `plan.block` uses for its goal), as Ryan ran FACET's holds from 12-03 evening.
- `monitor.ipynb`, `commissioning.ipynb` (one section per stage, with the archive's values as pass values), `docs/shift_crew.md` (both policies, BO, no action; an MPS trip), `docs/next_controller_handshake.md` (the LCLS manifest and the runner's assumptions), `README.md`.

## The flight sim (branch `lcls-flight-sim`)

As FACET's `flight-sim`, a branch of `lcls` that adds only `sim/` (and the README's line for it): its first commit is FACET's `sim/` verbatim and the port is on top, so `git diff facet/flight-sim lcls-flight-sim -- sim/` shows the sim's changes.

| Change | Reason | Source |
|---|---|---|
| The beam is a placeholder linear plant per training day (`sim/plant.json`: lcls-mbrl's shrunk per-shift slopes `a8b_slopes.npz`, the day's median knobs and ln widths), behind one call (`model.Beam(plant=...)`: the knobs' changes in, four widths out); FACET's beam map of its surrogate goes | no LCLS surrogate yet; the training env's `LinearPlant` | training, choice |
| The camera draws a 1024 × 1024 frame whose crop reads the plant's widths back within about 5–10 % (two-Gaussian profiles per axis from a table; the archive's single-shot jitter) | the reading must be exercised as on the machine | choice |
| The PVs start at the medians of Zihan's 2026-03-23 snapshots (`sim/pv_values.json`); the XTCAV's DMP0 and notebook names aren't served | as that day read them | Zihan |
| Frames 5 a second of wall time; `speed` scales only the drift | single reads at 1 s don't need more, and a 1024² frame costs CPU | choice |
| Faults: low charge, beam trip, beam on the edge, XTCAV off, camera stopped, stuck or slow setpoints, an MPS trip on a large amplitude write, a dead PV; ops: the bunch-length feedbacks, beam, XTCAV, moves, ramps, jumps, drift | the LCLS hazards (MPS on amplitude steps, the XTCAV's cooling faults) | LCLS |
| Its own ports (CA 5184, PVA 5195/5196), control PV (`LPSSIM:CTRL`) and kernel (*LPS flight sim*); `attach()` refuses on lcls-srv01 | the FACET sim may run on the same host | choice |
| Dropped from FACET's sim: the TCAV toggler and its faults, the multiknob service and its faults, the SLC gateway faults, the movers, the klystron trip, the machine states, the mismatch's rotation (a per-knob gain stays); the guided notebook trimmed to Parts 1–5 and the LCLS faults | FACET-only, or not needed for the first LCLS practice | — |

## Taken from Zihan's notebook, and not

Taken:
- the six knob PVs and that they're written absolutely with a plain put; the readback and beam PVs he recorded;
- the image PV, and reading it one frame at a time with a delay, a rejected frame passed over for the next;
- `crop_img_sc` (as frozen in his handoff), and his background (50 frames; his `.npy` loads as is);
- the 5 s settle after a write;
- 5 shots per evaluation;
- the BO: Xopt 2.7 UCB and his generator settings, his VOCS names, the interpolation in 3 points, his width objectives as options;
- his FWHM: our estimator equals his `calculate_fwhm` on his frames (min-max normalisation is a pure rescale of a crop clipped at 0).

Not taken, and why:
- **his live peak cut (850 counts):** on 2026-03-23 it rejects 32 % of the shots that pass the training data's 400, and the brighter shots it keeps read the time FWHM 7 % longer (mean ln shift 0.065 per evaluation, against a 5-shot noise of ~0.03); the reading must match the training data;
- **the min-max normalisation:** a pure rescale, which the widths don't see; the crops stay in counts, so the sum and peak cuts can be applied;
- **`mse_img` and `mse_lat` as objectives:** `mse_img` needs a target image (it reproduces from his `target1.npy`, but it isn't the readings MBRL uses), `mse_lat` his VAE, whose weights aren't here;
- **the VAE and the RF-to-latent surrogate:** not here, and not needed to run or compare;
- **his recorder (`CVCRiverCI`):** it crashed and is unused;
- **his VOCS bounds as numbers:** they are 2026-03-23's operating point; the box is the arm point ± the budget;
- **`reset_original()` / `reset_tuning_start()` writes and the ramp cell:** absolute jumps to stored points; `undo_all()` and one-step writes do this here;
- **the 2 % low background:** his loop averages a zero frame;
- **the commented-out constraints (loss, BPMs, beam permit):** off in his runs; the PVs are recorded each step instead.

## Open questions (a default is in place for each)

1. **The peak cut: 400, not Zihan's 850.** DECIDED by Ryan 12-08: 400 (the training data's cut). The training data's processed crops were cut at 400; his live reads at 850. On 2026-03-23 (one shift, 33 evaluations) the 850 cut rejects 32 % of the shots that pass 400, and the brighter shots it keeps read the time FWHM longer by a mean ln shift of 0.065 per evaluation (spread 0.15 across evaluations; the 5-shot noise is ~0.03): the reading would no longer be the training data's. `screen.PEAK_MIN = 850` switches to his, if Ryan prefers his cut.
2. **Amplitude step and range limits** (Zihan): the default per-write step at setting 1 is the manifest's 0.5 MeV (L1S, L1X) and 5 MeV (L2), and the console arms the amplitudes at 0.5× (0.25 MeV, 2.5 MeV); budgets 1, 1 and 20 MeV. Large amplitude steps can trip MPS.
3. **The PV names on lcls-srv01**: the XTCAV's, ANSWERED by Zihan 12-09 (`TCAV:DMPH:360:0:AACTCUHBR`/`PACTCUHBR`, now the only `pvs.TCAV`); whether `ACCL:LI22:1:ADES/PDES` is the right L2 write (Zihan's notebook writes it); the setpoints' readback against `TOL` (1e-3): L1S and L2 answered from the archive (exact doubles); L1X's setpoints were never recorded, so the first-write test is their check.
4. **`TCAV_ON` = 20**: no archived value of Zihan's amplitude name, so the console sets it on the day to half the amplitude `check_pvs()` prints (Ryan 12-09).
5. **The camera ROI**: none of its ROI or orientation PVs is in the archive, so none is read; if ops change the ROI or binning, the image is no longer 1024 × 1024 and every frame reads "no beam". Its PVs, if Ryan wants them checked, need names from the IOC.
6. **The read interval** (`acquire.EVERY_S` = 0.2 s after a kept shot, `RETRY_S` = 1 s after a rejected one) and whether the camera's image PV publishes distinct frames at that rate (`capture_test()`: 10 frames in about 2–3 s; a slower camera's repeats aren't counted, so steps then come at its rate); whether its timestamps carry the pulse ID. Back to 1 s between shots: `acquire.EVERY_S = 1.0` in the console's settings cell.
7. **BO**: its objective on the day: DECIDED by Ryan 12-08, his `mse_fwhm` (the default now). Still open: its initial points (the start three times, or three random points near it as in his 2_mse_lat run); `n_init` 3; unseeded on the day.
8. **The return-trial detune**: all the policy's knobs together at a quarter to a half of each default budget (FACET's rule), or along the strong direction only (L2 φ, L1S φ).
9. **The records directory** on lcls-srv01 (`TWOBUNCH_DATA`): DECIDED by Ryan 12-09, in Zihan's data area, our own folder: `/u1/lcls/ml_tuning/lps_rl` (README). Still to check on the host: that it is writable, and its free space (about 15 MB a step: each frame in the step's .npz and in Zihan's format in shots/).
10. **The ACR environment on lcls-srv01**: ANSWERED 12-09 (Ryan ran `lps_env_check.sh` there): `python3_rhel7_env` (`/usr/local/lcls/package/anaconda/envs/python3_rhel7_env`, on physics's PATH, nothing to activate), Python 3.12.11, numpy 2.4.6, scipy 1.16.0, matplotlib 3.10.3, pyepics 3.5.8 (the pins), pandas 2.3.1, torch 2.7.1, notebook 7.4.4, and **Xopt 3.3.0**, not his runs' 2.7.0. With 3.3.0, bo.py's generator is his field for field but for the acquisition optimiser's default cap (1000 iterations, 2.7's 2000), and tests/test_bo_xopt.py passes against his notebook's candidates under both versions. libca is the site's EPICS R7.0.3.1; EPICS_CA_MAX_ARRAY_BYTES 80000000.
11. **The policy**: ANSWERED 12-08 (`lcls_ph7_trim_s1`, six knobs `lcls_all5_s0_seed0`, with envelopes and episodes). Was: the trained one's name, its `envelope` (setpoints, budget, step setting, goal range, step period), and the phases-only version; `episodes.npz` from the exporter.
12. **The XTCAV names**: DONE 12-09: `pvs.TCAV` is Zihan's two names, and the console's `check_pvs()` cell leaves whatever doesn't answer out of each step's reads (trimming `pvs.TCAV` at runtime would not reach `acquire.MONITORED`, built at import).
13. **The package name**: DECIDED by Ryan 12-08: `lcls_lps_deploy` (pixi project `lcls-lps-deploy`).

## Decisions recorded

- 12-09 evening, Ryan: two policies, by name (`advise.POLICIES`): `pretrain`, Ryan's `lcls_ph7_trim_s1`, and `expdata`, Jessie's `jd_data_ph_s1` (copied from her export; both replayed by tests/test_controller.py), phases only by default; every block runs both with BO and no action (`plan.CONTROLLERS`), one detune and goal; holds 15 min, `pretrain`, `expdata`, BO, no action, each on a fresh goal `A` (`plan.new_goal`). The L2-sign guard applies to both (both trained with 20 % flipped L2 sign).
- 12-09 evening, Ryan: the MPS state before each step, as Zihan's Badger environment checks it (`check_fault_status`): `IOC:BSY0:MP01:PC_RATE` must read `120 Hz` and `BCS:MCC0:1:BEAMPMSV` `OK` (`pvs.MPS`); a step waits up to 15 s (`session.MPS_WAIT_S`), then settles 5 s once it clears; still faulted, an acquisition hold (`session.MpsFault`). A name that doesn't answer skips the check with a warning (the frames' checks still hold a step without beam); the console's `check_pvs()` cell drops one that doesn't answer and prints whether the check is on.
- 12-09 evening, Ryan: 5 shots a step, kept (Zihan's BO reads one; the policies trained with 3–8).
- 12-09, Ryan: the six-knob policy, if it runs, in its own block at the console's `SIX_KNOB_BUDGET` (phases ±2°, L1X ±3°, inside its trained 2–4°; amplitudes at ops' limits); amplitude writes within one move (a detune, a BO or simplex move) are `actuate.AMPLITUDE_PAUSE_S` (1 s) apart.
- 12-08 ~21:45: the six-knob policy is `lcls_all5_s0_seed0` (v5): at the default amplitude limits (1 / 1 / 20 MeV, step setting 0.5) and at small ones (0.3 / 0.3 / 5 MeV, 0.2) it scores best of the six-knob policies, also against those trained across wider and finer amplitude limits (v7 `lcls_all7_trim_s1`, v8); Gauss-Newton is better still in simulation, but has no arm on the machine.
- 12-08 evening, Ryan: plan.scan(), the morning's one-knob scan for the day check (L2 phase +-0.5 deg in 0.1 deg moves, a step at each, then undo_all() and tools/day_check.py on the scan's own shots, saved as day_check.json); the console runs it after arming and loads it for the L2-sign guard.
- 12-08 evening, Ryan: each shot is labelled as Zihan's notebook labels it: pvs.SNAPSHOT (his pvname_list, without his two images) is read once right after each frame (machine.frames(label=...)), kept in the step record per frame (scalars) and saved with the frame as his values_<time>_<k>_data.npy in the step's `shots/` folder, so his tools and tools/day_check.py read our steps (tests/test_step.py checks the day check reads a step as one evaluation with the step's reading). The monitored readbacks and their summaries stay as they were.
- 12-08 evening, Ryan: a code guard on the L2-phase sign: advise.load_day_check(file) loads tools/day_check.py's result; if it found the time FWHM falling with L2 phase (the opposite of all 8 archived days), apply() refuses MBRL proposals, which stay shadow (BO, simplex and no action unaffected); without a loaded day check use_goal() says the guard is off. The hold budget is the trials' (+-1 deg, L1X +-3 deg): holds are unlikely to fit in the slot.
- 12-08 evening, the pick by Ryan's criterion (lcls-mbrl NOTES 12-08 ~18:40): `lcls_ph7_trim_s1` (phases, trained across budgets 0.5-4 deg so the +-1 deg session is inside its envelope) is advise.POLICY's default and the console's; the six-knob `lcls_all7_trim_s1` at first, replaced the same evening by `lcls_all5_s0_seed0` (below). The v5 candidates stay in policies/ as fallbacks. The tests run on the smoke policy (tests/conftest.py TEST_POLICY), whatever the default.
- 12-08, Ryan: the session limits, the same for MBRL and BO: phases +-1 deg (L1X +-3 deg; pvs.WRITE's budgets and the console's BUDGET), writes of 0.25 deg (the console's STEP_SCALE 0.5; 1.0 on the phases only when tools/day_check.py calls the day shallow); the return trials' detune a quarter to a half of it (plan.DETUNE); trials are return trials mostly, move-to-target allowed (by hand: a goal recorded at the target state, undo_all(), use_goal(name, controller), run()); 32 proposals a trial, the controllers' order shuffled per block as at FACET; the headline score is BO's mse_fwhm (px), the goal error second.
- 12-08, Ryan: BO's objective is his existing `mse_fwhm` (open question 7); no Gauss-Newton arm on the machine (it stays in simulation); the policy is chosen in the paired simulation on the machine-like plants, with the flipped-sign plants as a floor.
- 12-08, Ryan: the peak cut stays at 400, the training data's cut (open question 1).
- 12-08, Ryan: the package is `lcls_lps_deploy` (pixi project `lcls-lps-deploy`); every `twobunch_deploy` import and call is renamed (open question 13). This is the one deliberate naming difference from FACET.
- 12-08 (review): a reading whose widths leave the policy's trained window (its manifest's `envelope.window_px`) is a beam-state hold (`advise.TRAINED_WINDOW`), as the training env holds such a step; with no window in the manifest nothing changes. FACET has no equivalent (its readings had no upper width limit to train against).
