# The LCLS controller: what it assumes, the handshake, and the runner's work list

**Written 2026-12-08, for the 12-10 machine development shift. The manifest format is the training side's (lcls-mbrl `lcls_rl`, fixed 12-08); this file says what the runner (this repo) does with it.** The FACET version of this file, for the FACET-II two-bunch controller, is on `main`.

**Who this is for.** The training side, when it exports a policy for the machine, and Ryan when he reviews the runner. The rules for this repo still hold (README, and Ryan's rules for machine code): minimal code, `actuate.py` the only module that writes, checks done once per shift in the console checklist rather than at runtime.

## 1. In one paragraph

The controller is a BPTT delta policy trained in lcls-mbrl's `LclsDeltaEnv` (`lcls_rl/env.py`: FACET's `delta_env_v5` semantics on an LCLS plant). It moves the six RF setpoints of L1S, L1X and L2 (or, in its alternate version, their three phases), from readings of the XTCAV dump screen: the time and energy FWHM and rms of the processed crop, in pixels. Its inputs are FACET's blocks, so this repo's `controller.py` is FACET's but for the reading's names.

## 2. What the controller assumes about the machine

- L3 on crest with its energy feedback on; the L1, L1X and L2 bunch-length feedbacks off (nothing else writes the six setpoints: `arm()` checks).
- 120 Hz; a step of 5 shots read 0.2 s apart (1 s after a rejected shot; 1 s apart before 12-09), 5 s after the last write: a step period of 10–40 s (the env's `period_s`).
- The XTCAV on, at a calibration that changes from day to day: the widths are in pixels, uncalibrated, as the training data were.
- The amplitudes moved in small steps (a large one can trip MPS): the session's step setting per knob (0.3–1.5 of the action step) covers it.
- Moves sometimes declined (5 % in training), and the session's budget clipping them.

## 3. The handshake

### 3.1 Files

`policies/<name>/`, as FACET's: `policy.json` (the manifest), `weights.npz` (the network and the input normalisers `obs_mean`, `obs_var`), `reference.npz` (`inputs`, `actions` of the torch policy, which `controller.Policy.act` must reproduce) and `episodes.npz` (episodes of the training env, whose inputs `controller.Episode` must rebuild step by step: per episode `i`, `goals_i`, `readings_i`, `actions_i` (as the env fed them back, 0 when declined), `changes_i`, `inputs_i`, `budget_i`, `step_scale_i`). Until the exporter writes `episodes.npz`, `tools/env_episodes.py` does, from the env itself.

### 3.2 `policy.json`

The fields `controller.py` and `advise.py` read:

| Field | LCLS value | Read by |
|---|---|---|
| `controls` | the training data's knob columns: `l1s_amp_mev`, `l1s_phase_deg`, `l1x_amp_mev`, `l1x_phase_deg`, `l2_amp_mev`, `l2_phase_deg` (all six), or the three phases | `advise.KINDS` maps them to the knobs of `pvs.WRITE` (`L1S_A` ... `L2_P`) |
| `action_step` | per unit action, in the knob's unit: 0.5 MeV, 0.5°, 0.5 MeV, 0.5°, 5 MeV, 0.5° | at most `pvs.WRITE`'s step (`advise.policy()` checks) |
| `actuators` | all `direct` | `controller.Policy` refuses others |
| `blocks` | FACET's: `cumulative_change`, `features`, `goal_error`, `error_trend`, `last_action`, `gain_estimate`, `history`, then `step_scale` | `controller.Policy` refuses another layout |
| `history` | 15 | `controller.Episode` |
| `episode_length` | 20 in the stand-in | the episode restarts after it |
| `features` | the four widths `time_fwhm_px`, `energy_fwhm_px`, `time_rms_px`, `energy_rms_px`, and the goals' `<key>_goal`; each `log10`, z-scored by its `mean` and `std` | `controller.Episode` |
| `goals` | `time_fwhm_px`, `energy_fwhm_px`; `goal_key` the key + `_goal`, `log10`, `scale` 0.05 | the goal error, the goal cost (`simplex.cost`, equal weights as the env's reward) |
| `network` | linear, elu, layernorm, tanh layers, as FACET's | `controller.Policy.act` |
| `envelope` | not exported yet: §3.4 | `pre_shift()`, `record_goal()`, the proposal line |
| `env` | the training env's settings | recorded only |

### 3.3 Inputs (230 for six knobs; n knobs, 2 goals)

`cumulative_change` (n), `features` (4 widths + 2 goals), `goal_error` (2), `error_trend` (2), `last_action` (n), `gain_estimate` (n, zeros), `history` (14 × (2 + 2n)), `step_scale` (n): 230 for n = 6, 134 for the three phases.

### 3.4 The `envelope` block (data only; the console checklist reads it)

What `advise.py` reads when present, each a `[low, high]` range:
- `setpoints`: `{control: [low, high]}` in its unit, the setpoints the policy trained around;
- `budget` and `step_scale`: `{control: [low, high]}`, the env's draws (`budget` 1–3 MeV, 2–4°, 1–3 MeV, 3–6°, 20–50 MeV, 2–4°; `step_scale` 0.3–1.5);
- `goal_px`: `{goal key: [low, high]}`, the goals' trained range;
- `step_period_s`: the env's `period_s` (10–40);
- `tcav`, `charge_pC`, `bc_current` (`{PV: [low, high]}` for the BC1 and BC2 current setpoints), when the training data constrain them.

### 3.5 One step, and what the runner does for each part

1. Five shots that pass the training data's cuts (`screen.py`), 5 s after the last write.
2. The reading: per width, exp of the mean of the shots' ln widths (the env's reading is the mean of ln widths over an evaluation's shots).
3. Invalid: no proposal, the episode doesn't advance (a hold), as training's hold-on-invalid.
4. The proposal: the action times the session's step, clipped to its budget; declined or shadow is "asked for nothing, got nothing" (action and change 0), as the env feeds a declined proposal back.
5. Applied: each knob's change written, and the next inputs from the action and the change written.

### 3.6 Conventions

- Widths in pixels of the 256 × 256 processed crop, time along the columns (x) and energy along the rows (y): the crop is `img[E, t]`.
- `log10` in the manifest; the reading's widths in pixels.
- Amplitudes in MeV, phases in degrees, as the setpoint PVs.

## 4. The runner's work list

Done on the `lcls` branch (docs/LCLS_DIFFERENCES.md has each with its reason): the knobs and their single writer; the screen's reads, crop and widths; the reading; the checks and holds; the BO baseline; the console. Open, for the shift (the open questions in docs/LCLS_DIFFERENCES.md): the PV names checked on lcls-srv01; the amplitude limits; the trained policy and its envelope; the BO objective and initial points; the records directory.

## 5. A session with the policy (checklist order)

The console's order: session start (`check_env`, `check_pvs`, `geometry_test`, `capture_test`), `pre_shift`, background and a first look, `tcav_test`, one step, goal and shadow mode (the parasitic hour), arm and a first write, the return trials (pretrain, expdata, BO, no action), holds, end of session.

## References

- lcls-mbrl: `lcls_rl/env.py` (the training env), `analysis/lcls_features.py` (the width estimator), `CONTEXT_jessie.md` (the data, the machine constraints).
- Zihan Zhu: `Live_test_LPS_BO-20260323_ZZ.ipynb` (the live notebook: PVs, crop, settle, BO), `lps_handoff/lps_data.py` (the frozen crop).
- This repo's FACET `main`: the runner this one is ported from.
