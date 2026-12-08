# lcls-lps-rl-deploy

Runs the LCLS longitudinal phase space (LPS) controller on the machine: bunch length and energy spread, read on the XTCAV dump screen, moved by the L1S, L1X and L2 RF setpoints. The controller itself is trained in lcls-mbrl (`lcls_rl`).

This is the FACET-II two-bunch runner ([facet2-twobunch-rl-deploy](https://github.com/ryanwu4/facet2-twobunch-rl-deploy), whose `main` is this repo's `main`) ported to LCLS: the same modules, calls, notebooks, checklists, ledger and undo, changed only where LCLS needs it. `git diff main..lcls` shows every change; `docs/LCLS_DIFFERENCES.md` says why, and lists the open questions. The package keeps its name, `lcls_lps_deploy`, so the imports and the notebooks' cells are FACET's.

**v1 is read-only.** It reads the XTCAV screen (`OTRS:DMPH:695`) one frame at a time and a few RF, XTCAV, bunch-length and beam PVs, and turns the frames into the readings the controller uses: the widths of Zihan Zhu's control-room crop, as the training data were built.

**v2 adds writes, in one module.** `lcls_lps_deploy/actuate.py` is the only code that writes: the six RF setpoints (`ACCL:LI21:1:L1S_ADES/PDES`, `ACCL:LI21:180:L1X_ADES/PDES`, `ACCL:LI22:1:ADES/PDES`), each write at most one policy action, within a budget per session, only after `arm()`, each logged before and after in a ledger that `undo_all()` reverses. `tests/test_read_only.py` fails on a write call anywhere else, and pins `actuate.py`'s to its one write function. The policy (`controller.py`) proposes moves from each valid reading (`advise.py`); unarmed it only logs them (shadow mode), armed a person approves each one, and `advise.py` applies it through `actuate.py`'s moves, with the same checks, budget and ledger. Zihan's Bayesian optimisation (`bo.py`) can propose in the policy's place, through the same path.

## Stages

The FACET stages, ported. Each is tested offline; none has been run on lcls-srv01 yet.

| Stage | Adds |
|---|---|
| S0 | Skeleton, environment check (no PV read) |
| S1 | Camera frames, read one at a time, and pulse IDs |
| S2 | Frame geometry: image size, pixel size, the crop |
| S3 | Background, the crop and widths, `peek()` |
| S4 | XTCAV readbacks (on or off; no tagging) |
| S5 | Step readings: 5 shots through the training data's cuts |
| S6 | The six RF setpoints and readbacks |
| S8 | Bunch length, beam and slow PVs |
| S9 | The v1 console (`console.ipynb`) |
| W1 (v2) | The write path (`actuate.py`): `arm`, `move`, `undo_all`, the ledger; `hold_test`, `staircase` |
| P1 (v2) | The policy (`controller.py`) and its inputs, checked against the training env; goals, episodes and proposals (`advise.py`): shadow mode, the approved cycle, the closed loop |
| B (v2) | The baselines in the policy's place: Zihan's BO (`bo.py`, Xopt 2.7's UCB with his settings): `advise.use_goal(name, controller="bo")`; simplex (`simplex.py`); `controller="none"` for the no-action trial; the crew's trials (`plan.py`, `docs/shift_crew.md`) |

## Layout

| File | Contents |
|---|---|
| `lcls_lps_deploy/pvs.py` | Every PV the package may read, and the six it may write |
| `lcls_lps_deploy/machine.py` | Channel Access reads (pyepics): single reads of the screen's frames, monitors of the scalars |
| `lcls_lps_deploy/acquire.py` | Frames for one measurement step, the PVs monitored over it |
| `lcls_lps_deploy/screen.py` | Zihan's crop (`crop_img_sc`), the training data's widths (`lcls_features.py`), the shot cuts and the step reading |
| `lcls_lps_deploy/session.py` | The calls the notebooks make |
| `lcls_lps_deploy/actuate.py` | The only writes (v2): arming, the moves, the ledger, undo |
| `lcls_lps_deploy/viz.py` | Plots |
| `lcls_lps_deploy/controller.py` | The policy in numpy and its inputs, built as training built them |
| `lcls_lps_deploy/advise.py` | Goals, episodes, proposals, the approved cycle and the closed loop; writes only through `actuate.py` |
| `lcls_lps_deploy/bo.py` | Zihan's Bayesian optimisation in the policy's place, the baseline (Xopt, imported only for it) |
| `lcls_lps_deploy/simplex.py` | Nelder–Mead in the policy's place, a baseline that needs no tuning; the goal cost |
| `lcls_lps_deploy/monitor.py` | The monitor notebook's views, read-only from the records: trials, scores, blocks, holds, the session's health, the newest step |
| `lcls_lps_deploy/plan.py` | The trials as one call each (return-trial blocks, holds, the watch), for the shift crew |
| `policies/<name>/` | An exported policy: manifest, weights, and the reference data its tests check (`lcls_smoke_linear_6knob` is a stand-in) |
| `monitor.ipynb` | Live views of the trials, in a second tab with its own kernel while the console runs them |
| `console.ipynb` | The calls for a session at the machine, with its checklists |
| `commissioning.ipynb` | One section per stage |
| `tests/` | Offline tests; never imported by the package |
| `sim/` | The flight sim: offline practice for the console against a simulated machine, with off-nominal scenarios; set-up and use in `sim/README.md` |
| `tools/session_table.py` | One table per session day from the copied-back records (run here, not on the host) |
| `tools/env_episodes.py` | A policy's `episodes.npz` from the training env, until the exporter writes it |
| `docs/LCLS_DIFFERENCES.md` | Every difference from FACET's `main`, with its reason; what was taken from Zihan's notebook; the open questions |
| `docs/next_controller_handshake.md` | What the LCLS controller assumes, its manifest, and its handshake with this runner |
| `docs/shift_crew.md` | How a shift crew runs the trials without Ryan |

## Offline

```
pixi run test        # all tests
pixi run code-hash   # sha256 of the package source
```

The camera tests run the package's Channel Access calls against a soft IOC (`tests/soft_ioc.py`, caproto) that serves real LCLS frames under the screen's PV name (the 2026-03-23 shift's raw shots), each with the PV values Zihan's archive recorded with it, and stand-ins for the rest, on 127.0.0.1 only; its RF setpoints can be written, for the write-path tests. Other tests compare the crop and widths with lcls-mbrl's `analysis/lcls_features.py`, Zihan's `lps_handoff/lps_data.py`, his notebook and his processed crops, and the objectives his BO run recorded. Those data are not in this repo (they are Zihan's, read-only), so these tests run only where lcls-mbrl is next to this repo (or at `LCLS_MBRL`), and are skipped in CI. The first Channel Access call starts EPICS's standard `caRepeater` helper process, which keeps running afterwards.

The controller tests need nothing but the policy's own files: its reference inputs and actions from the torch policy, and episodes of its training env whose inputs `controller.py` must rebuild step by step.

BO's validation against Zihan's notebook needs Xopt 2.7, which the ACR production environment has and the pixi environment doesn't (adding it would fetch torch): `tests/test_bo_xopt.py` is skipped by `pixi run test`. Run it where Xopt is, for instance with lcls-mbrl's slac-rl environment (it imports only `bo.py`, so pyepics needn't be there; a few threads are enough):

```
OMP_NUM_THREADS=4 PYTHONPATH=. /home/rwu4/miniconda3/envs/slac-rl/bin/python -m pytest tests/test_bo_xopt.py
```

## On the machine

Uses the ACR production Python environment as it is; nothing is installed. Get the branch onto lcls-srv01 (account physics), then from the repo root start Jupyter inside tmux so it survives the SSH tunnel dropping:

```
tmux new -s lps
# activate the ACR production Python environment; then check_env() must show pandas, xopt and torch (BO) as well
D=/u1/lcls/physics/data/lps_rl && mkdir -p $D && touch $D/.w && rm $D/.w && df -h $D && export TWOBUNCH_DATA=$D
export JUPYTER_TOKEN=$(openssl rand -hex 24) && echo $JUPYTER_TOKEN      # FACET 12-03: the shared account's config hid the token
jupyter notebook --no-browser --ip=127.0.0.1 --port=18881 --port-retries=0     # a fixed port, never moved silently
```

The `mkdir`/`touch` line fails loudly if the records area isn't writable (else the records fall back to the repo's `data/` without a word). The token goes into the browser address on the tunnel's local port.

**Getting the code there and the records back (as at FACET; not yet tried on lcls-srv01).** On bend, `git bundle create ../to_srv01/lps.bundle lcls && git bundle verify ../to_srv01/lps.bundle`, copy it with FACET's `to_srv01.sh` (its host is `fphysics@facet-srv01`: edit to `physics@lcls-srv01`), then on the host `git clone -b lcls lps.bundle lcls-lps-rl-deploy` (or `git fetch` and `git checkout -B lcls` into an existing checkout, saving any edited `*.ipynb` first). The tunnel: `TARGET=physics@lcls-srv01 /home/rwu4/photoinjector-rl/to_srv01/jupyter_tunnel_srv01.sh 18881`. The records: this runner keeps FACET's per-stage folders (`<date>_S1` … `_S9`, `<date>_V2`; FACET's one-folder-per-shift layout, its PR #27, is not in this fork), so pull with FACET's pre-shift-folder script and every default overridden: `SRC=/u1/lcls/physics/data/lps_rl SRV=physics@lcls-srv01 STAGE=/sdf/home/r/rwu4/transfer/lps_rl DEST=/home/rwu4/photoinjector-rl/lcls-lps-rl-deploy/data/lcls NOTEBOOKS=0 /home/rwu4/photoinjector-rl/to_srv01/from_srv01_before_shift_folders.sh '2026-12-10_*'` (the whole day's folders at once, so none is left out; forgetting an override writes into FACET's staged records). The current `from_srv01.sh` expects shift folders and doesn't fit. Copy the console and monitor notebooks into the day's `_V2` folder before each pull, so the pulled copy shows what was run.

Open `commissioning.ipynb` through the tunnel and run the stage's section; once v1 is assembled, `console.ipynb` for a session. Records, the armed-session lock, the ledgers and the goals go to `$TWOBUNCH_DATA` (`check_env()` shows it), or to the repo's `data/` (git-ignored) when it is unset. Set it before Jupyter starts, so every kernel uses the same lock.

## License

Apache-2.0
