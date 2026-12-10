# Shift crew: running the LPS controller trials

This is how to keep the LPS controller trials running on a shift without Ryan. You run whole trials from section 8 of `console.ipynb` (*Trials for the shift crew*); section 11 of the console lists every call. The trials only call the console's own functions, so everything they do is recorded as it is when Ryan runs them. Ask Ryan whenever something here doesn't match what you see. The [cheat sheet](#cheat-sheet) at the end has the shift's steps and the calls on one screen.

## What runs

- **Return trials** (`plan.block`): the controller brings the beam back to where it was after a deliberate detune. Each block records a goal where the beam is, detunes the policy's knobs by a random amount, and gives each of four controllers, in random order, 32 proposals to recover: the two policies, `pretrain` (Ryan's) and `expdata` (Jessie's), Zihan's BO, and no action (Ryan 12-09). A trial in which the controller uses up its budget on every knob ends there, as a result. After each trial it undoes every write, back to the starting setpoints. The block cell runs two blocks.
- **Holds** (`plan.hold`): one controller keeps the beam on goal `A` for 15 minutes while the machine drifts. The cycle is `pretrain`, `expdata`, BO, no action, each on a fresh goal `A` recorded from the beam as it is (Ryan 12-09, as at FACET). Nothing is undone between holds, so each starts where the last one left the beam.
- **Watch** (`plan.watch`, disarmed): the same 15 minutes with ops' bunch-length feedbacks on, or during the parasitic hour before our slot. Our side only records here, which is why you disarm. `plan.hold` refuses to run disarmed, and `plan.watch` armed.

A beam trip, the camera stopping or a PV that doesn't answer is waited out: the trial takes another step, up to 20 in a row in a block and until its 15 minutes are up in a hold or a watch. Before each step's frames the runner reads the MPS state as Zihan's BO does (rate `120 Hz`, BCS permit `OK`): if it isn't, it prints `MPS: ..., waiting up to 15 s`, and once it clears it settles 5 s first; still faulted, the step is `hold, acquisition (MPS ...)` and the next step waits again. A watch also goes on through the beam alert, as it writes nothing. PVs that are only recorded may be missing from a step; the step then lists them under `missing_pvs`. An XTCAV that trips (it has had MPS faults from its cooling) shows as `hold, acquisition (XTCAV on)`: ask ops, and the trial waits.

Every trial adds one line to `plan_<HHMMSS>.jsonl` in the `_V2` folder of the records directory, dated when this kernel logged its first trial. Every step, write and proposal is saved as usual.

## Before you start

Normally Ryan hands over a running session. Check that:
- Jupyter is running on lcls-srv01 inside tmux, with `TWOBUNCH_DATA` set. `session.check_env()["data"]` should show the shared area Ryan set.
- `console.ipynb` has a background, and its settings cell (section 1) has `advise.POLICIES` (the two policies by name), `SHOTS`, the budgets and `STEP_SCALE` set. Enter your own name there as `NAME` and run the cell: it only sets values. The last step looks right (`r.show()`, or `advise._readings[-1]["reading"].show()` after a trial cell).
- `actuate.state()` says whether the session is armed, by whom, and how far it has moved.
- Ops have the beam as the pre-shift checklist says: L3 on crest with its energy feedback on, every other longitudinal feedback off (BC1 and BC2 bunch length and energy), 120 Hz, the XTCAV on and the screen in.
- The morning scan has run (`plan.scan()`, section 5) and its day check is loaded. If it found the L2-phase sign opposite to every archived day, the L2-sign guard keeps both policies (`pretrain`, `expdata`) shadow: a block prints `skipped: the L2-sign guard ...` for the MBRL trial and runs BO and no action; that is expected, not a fault. After a dead kernel the next MBRL episode reloads today's newest scan by itself.

## Running

1. **Arm** with the arm cell just above the trial's cell in section 8: return-trial blocks at `BUDGET`, holds at `HOLD_BUDGET` (the same limits: ±1° per phase, ±3° on L1X). The commented `external=[...]` line in section 7 is for holds while ops detune a knob by hand; don't use it. Only one session can be armed at a time. After a dead kernel, see *When it stops* before arming.
2. **Run the cell** for the trial type. It prints one line per proposal and one per trial. Each step takes about 10 s after a write (5 s settling, then 5 shots 0.2 s apart, 1 s after a rejected shot) and about 5 s without one; a block of the three controllers, about 20 min with its undos (a quarter less than with shots 1 s apart, flight sim 12-09). BO may move a phase by up to the whole box in one proposal (many 0.25° writes back to back), the policy by one write. Each hold prints when goal `A` was recorded: it should be the goal Ryan handed over.
3. **Switching** between blocks and holds: let the cell finish, or interrupt it (see Ctrl-C below). Then run the `actuate.undo_all()` cell below it (or keep the setpoints, and say which in the e-log), the `actuate.disarm()` cell, and the other arm cell.
4. **Watch**: before ops turn their feedbacks on, run `actuate.undo_all()` (or keep), then `actuate.disarm()`. Once the feedbacks are on they move the setpoints, and our writes can no longer be undone. Ask ops to turn the bunch-length feedbacks on, run the watch cell, and ask ops to turn them off again. Note the times in the e-log.

## When it stops

The plan stops by itself when something needs a person. Read the last message; after `plan stopped: <reason>.`, its next sentence says what the plan did:
- **`plan stopped: ... N writes undone, back to the arm point; disarmed`** (the beam alert, 21 holds in a row in a block, or an error): the beam was unreadable or something failed, and the plan has undone the session's writes. Look at the beam (`session.peek(background)`) and the last step's figure (`advise._readings[-1]["reading"].show()`). If it looks as usual, arm and run the cell again. If not, ask ops and call Ryan.
- **`plan stopped: ... nothing (not armed: ...)`**: during a watch, this means an error stopped it (the beam alert doesn't): read the message, look at the beam, and run the watch cell again. In a block or a hold, the session had disarmed itself before the plan could undo: a write didn't land as expected, or something else moved a setpoint. Its moves are still on the machine. Call Ryan before arming again; the newest `ledger_*.jsonl` in the `_V2` folders shows what moved.
- **`can't be undone`**: an undo found a setpoint not where our last write left it (ops or a feedback moved it). It has disarmed. Call Ryan.
- **An MPS trip** after a write: the beam is gone and every step holds. Tell ops; once they restore the beam, `actuate.state()` and the last write's knob in the ledger tell Ryan what moved last.
- **Anything else** (for instance `no goal return: ...` before a block's first detune, or `block() needs an armed session at its arm point`): check `actuate.state()`. Armed with a `net` that isn't 0 means moves are still on the machine: `actuate.undo_all()`, or call Ryan. Not armed, or armed with `net` 0, means nothing is left on the machine: look at the beam and run the cell again, or call Ryan if the message doesn't make sense.
- **Ctrl-C**: to stop a running cell yourself, interrupt the kernel (the ■ button, or Kernel → Interrupt). Never press Ctrl-C in the tmux window: that stops Jupyter and every kernel with it. Everything stops where it is; a write in progress finishes first. Then decide whether to undo (`actuate.undo_all()` returns to the arm point) or keep the setpoints, and disarm.
- **The kernel died** (Jupyter says so, and restarts it): if only the browser or the SSH tunnel dropped, the kernel still runs in tmux and the trial carries on, so reconnect. If it died, its writes stay on the machine. Don't run the console from the top: its background cell would take a new background with the beam on. Run the settings cell (section 1, your name as `NAME`), then the two cells in section 9 (*After a dead kernel*) instead:
  1. The first prints where the records go, which must be the shared area (else Jupyter restarted without `TWOBUNCH_DATA`: call Ryan). It takes the background and the shots per step from the newest step, and reads the dead session's lock (`dead`, `None` if it wasn't armed: nothing to undo). If it prints `a write was in flight`, stop there and call Ryan.
  2. The second, if there is something to undo, arms with the dead session's knobs and settings at twice its budget (taking over its lock), undoes its writes back to where it armed, and disarms. Twice the budget, because reversing another session's writes counts against this session's budget, and on the way back can reach up to twice the dead session's.

  Then arm as usual and run the trial's cell again; after a watch, don't arm: run the watch cell again. If the undo stops with `can't be undone`, call Ryan. Note in the e-log when it died, which trial was running and what was undone.

  (Ryan, for `a write was in flight`: the dead ledger's last line is that write, `pending`. If its setpoint reads its before value plus its delta, it landed: arm as the second cell does, reverse it by hand with `actuate.move(kind, -delta)`, then `actuate.undo_all(dead["ledger"])` and disarm. If it reads its before value, it didn't land and the undo can go ahead.)

## End of shift

Undo or keep the setpoints, then disarm. If keeping, ops reset each feedback's setpoint to the current reading before turning it back on. If the PV log was started, `session.stop_pv_log()`. Write in the e-log what ran: blocks, holds, watches, and any stops with their messages. Copying the records back is Ryan's job.

## Cheat sheet

### The shift

In `console.ipynb`: your name and the settings in section 1; the block, holds and watch cells, each with its arm, undo and disarm cells, in section 8; the two cells for a dead kernel in section 9; every call in section 11.

| To | Run, in order |
|---|---|
| See how the trials are going | Open `monitor.ipynb` in a second tab and run its live cell (it only reads the records; interrupt it to stop): the status line, the newest step, and each trial's goal cost against proposal number |
| Take over from Ryan | `session.check_env()["data"]` (the shared area), `actuate.state()` (armed? by whom? how far moved?), `session.status()` (today's steps so far), `session.peek(background)` (the beam as usual?) |
| Run return-trial blocks | The return-trial arm cell (`BUDGET`), then the block cell (two blocks). A block ends where it started and still armed, so the cell can be run again |
| Run holds | The holds arm cell (`HOLD_BUDGET`), then the holds cell: a fresh goal `A` from the beam as it is, then `pretrain`; again before `expdata`, BO, no action; 15 min each (1 h) |
| Switch between blocks and holds | let the cell finish, or interrupt the kernel (■); the `actuate.undo_all()` cell below it (or keep the setpoints, and say so in the e-log); the `actuate.disarm()` cell; the other arm cell |
| Watch with ops' feedbacks on | `actuate.undo_all()` (or keep) and `actuate.disarm()` before ops turn the bunch-length feedbacks on; the watch cell (15 min); ops turn them off; the times in the e-log |
| After `plan stopped: ... writes undone ...` | Undone and disarmed already. `session.peek(background)` and the last step's figure: as usual, arm and run the cell again; otherwise ask ops and call Ryan |
| After `plan stopped: ... nothing (not armed ...`, or `can't be undone` | In a watch: run the watch cell again. Otherwise the moves are still on the machine: call Ryan before arming again |
| If the kernel died | Only the browser or tunnel dropped? Reconnect: it still runs. Otherwise not the console from the top: the settings cell, then the two cells in section 9, then arm as usual and run the trial's cell again (after a watch: no arming, the watch cell again). `a write was in flight`, `can't be undone`, or a second death: call Ryan |
| End the shift | `actuate.undo_all()` or keep; `actuate.disarm()`; if keeping, ops reset the feedbacks' setpoints before turning them on; `session.stop_pv_log()` if started; the e-log |

### The calls

| Call | What it does |
|---|---|
| `session.check_env()` | Which code is running (its hash) and where the records go (`["data"]`). Reads no PV |
| `session.status()` | Today's records (since midnight), read from disk: how many steps, how many valid, the latest reading. Works after a kernel restart |
| `session.peek(background)` | The newest camera frame through the processing, with its crop and widths: is the beam on the screen and off its edges? Moves nothing |
| `advise._readings[-1]["reading"].show()` | The last step's figure (also saved next to its record) |
| `actuate.arm(NAME, budget=BUDGET, ..., kinds=KINDS)` | Lets this kernel write the policy's knobs, at the default budget. Records the setpoints now (the arm point). Refuses if this or another kernel is armed, or if something is writing a setpoint. Moves nothing |
| `actuate.arm(NAME, budget=HOLD_BUDGET, ..., kinds=KINDS)` | The same, for holds: the trials' limits (Ryan 12-08) |
| `actuate.state()` | Armed or not and by whom, the net move per knob since arming, the ledger file, and any write that started but didn't finish. Disarmed, only whether a lock is held |
| `actuate.undo_all()` | Reverses this session's writes, newest first, back to the arm point; still armed afterwards. Writes already undone are skipped, so running it again is safe. It disarms instead, undoing nothing more, if a setpoint no longer reads what we wrote (`can't be undone`). `actuate.undo_all(dead["ledger"])` reverses a dead kernel's session, from its ledger file |
| `actuate.disarm()` | Stops this kernel writing and frees the lock for another. Moves nothing: the setpoints stay where they are |
| `plan.block(...)` (the block cell runs two) | One block of return trials: records goal `return` where the beam is, draws one detune, then `pretrain`, `expdata`, BO and no action in random order, each detuned, given 32 proposals and undone. Needs an armed session with nothing written since arming or the last `undo_all()` |
| `plan.hold(..., "A", controller)` (the holds cell) | One controller keeping the beam on goal `A` for 15 min. Nothing is undone at the end. Refuses unarmed |
| `plan.watch(...)` (the watch cell) | The same 15 min disarmed, proposing and logging without writing. Refuses armed |
| Interrupt the kernel (■, or Kernel → Interrupt) | Stops the running cell where it is; a write in progress finishes first. Nothing is undone or disarmed. Never Ctrl-C in the tmux window |

The full list, with the calls of Ryan's day and where each record goes, is section 11 of the console.
