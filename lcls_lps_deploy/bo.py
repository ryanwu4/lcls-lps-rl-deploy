"""Bayesian optimisation (BO), Zihan Zhu's baseline (Live_test_LPS_BO-20260323_ZZ.ipynb), in the policy's place. It has
simplex.py's interface, so advise runs it through the same goals, proposals, holds, decisions, logs and run()
(use_goal(name, controller="bo")), on the same readings, shots per step, write limits, budget and ledger as the policy.
A drop-in option: nothing else depends on it.

The search is his: Xopt 2.7's UpperConfidenceBoundGenerator with his notebook's settings (generator()), imported only
when a BO episode starts. The ACR production environment has Xopt 2.7.0 (his notebook printed it); this repo's pixi
environment doesn't, and tests/test_bo.py checks this module against his setup where Xopt is. As in his runs:
- the variables are the knobs' setpoint PVs (his VOCS names), here the policy's knobs, in the session's box: the arm
  point +- the session's budget (his 2026-03-23 box was 0.4-6 units wide about that day's operating point);
- the first N_INIT rows of data are the start, read N_INIT times (his evaluate_data of three equal points);
- each candidate is reached in n_interpolate_points steps from the last point read (Xopt's interpolation), each step
  one proposal, a move that may take several writes (advise.apply()), and the reading there the next row of data.
The objective, minimised: his mse_fwhm by default (Ryan 12-08: match the existing BO objective), or the goal cost
(simplex.cost, the training reward's goal part) or his other width objectives (OBJECTIVES), from the same reading. Only a reading at the point asked for is a row of data: after a
declined, expired or failed proposal BO asks for the same point again. A goal change starts its data again from where
the beam is.
"""
from __future__ import annotations

import numpy as np

from . import simplex

# His cell 79 (generator, numerical_optimizer.max_time, n_interpolate_points, use_low_noise_prior) and Xopt's default
# beta, which his dump records; n_init: his three equal initial points; seed: torch's, set before each generate (None:
# unseeded, as in his runs).
SETTINGS = {"beta": 2.0, "n_interpolate_points": 3, "max_time": 60, "use_low_noise_prior": False, "n_init": 3,
            "objective": "mse_fwhm", "seed": None}
OBJECTIVES = ("cost", "x_fwhm", "y_fwhm", "mse_fwhm")
REACHED = simplex.REACHED


def objective(name: str, reading: dict, goal: dict, goals: list) -> float:
    """The objective `name` of a reading: "cost", the goal cost (simplex.cost); his x_fwhm and y_fwhm (the time and
    energy FWHM, px); his mse_fwhm, the distance in px from the goal's two FWHMs."""
    if name == "cost":
        return simplex.cost(reading, goal, goals)
    fx, fy = reading["time_fwhm_px"], reading["energy_fwhm_px"]
    if name == "x_fwhm":
        return fx
    if name == "y_fwhm":
        return fy
    if name == "mse_fwhm":
        return float(np.sqrt((fx - goal["time_fwhm_px"]) ** 2 + (fy - goal["energy_fwhm_px"]) ** 2))
    raise ValueError(f"objective {name!r}: one of {OBJECTIVES}")


def generator(bounds: dict, objective_name: str, settings: dict):
    """His generator: Xopt's UpperConfidenceBoundGenerator on the VOCS of `bounds` ({PV: [low, high]}) and the
    objective minimised, with his settings."""
    from xopt.generators.bayesian import UpperConfidenceBoundGenerator
    from xopt.vocs import VOCS

    vocs = VOCS(variables={name: list(b) for name, b in bounds.items()}, objectives={objective_name: "MINIMIZE"})
    g = UpperConfidenceBoundGenerator(vocs=vocs)
    g.beta = settings["beta"]
    g.numerical_optimizer.max_time = settings["max_time"]
    g.n_interpolate_points = settings["n_interpolate_points"]
    g.gp_constructor.use_low_noise_prior = settings["use_low_noise_prior"]
    return g


def candidates(bounds: dict, rows: list[dict], settings: dict) -> list[dict]:
    """The generator's next points ({PV: value}) from the data `rows` ({PV: value, objective: value}): his X.step()'s
    generate, the candidate and the points interpolated to it from the last row."""
    import pandas as pd

    g = generator(bounds, settings["objective"], settings)
    g.add_data(pd.DataFrame(rows))
    if settings["seed"] is not None:
        import torch
        torch.manual_seed(settings["seed"])
    return g.generate(1)


class Policy:
    """BO's rule: act(inputs) gives each control's action, the change to the point BO asks for over the session's step
    (it may exceed 1: several writes). `manifest`: the policy's, for its controls, action steps and goals; `budget`: the
    session's budget per control; `start`: each control's setpoint PV and its value at the arm point, in the controls'
    order: the box is start +- budget."""

    def __init__(self, manifest: dict, budget, start: dict, settings: dict | None = None):
        self.name = "bo"
        self.settings = {**SETTINGS, **(settings or {})}
        if self.settings["objective"] not in OBJECTIVES:
            raise ValueError(f"objective {self.settings['objective']!r}: one of {OBJECTIVES}")
        self.budget = np.asarray(budget, float)
        self.start = dict(start)
        self.bounds = {pv: [v - b, v + b] for (pv, v), b in zip(self.start.items(), self.budget)}
        self.manifest = {"name": self.name, "controls": manifest["controls"], "action_step": manifest["action_step"],
                         "goals": manifest["goals"], "blocks": [{"name": "bo_state"}], "settings": self.settings,
                         "budget": self.budget.tolist(), "start": self.start, "bounds": self.bounds}

    def act(self, inputs: np.ndarray) -> np.ndarray:
        """inputs (Episode.inputs()): the net move, the point asked for (as a net move), the session's step (n each)."""
        n = len(self.budget)
        net, target, step = inputs[:n], inputs[n:2 * n], inputs[2 * n:3 * n]
        return (target - net) / step


class Episode:
    """BO's state for one episode, with simplex.Episode's interface: the net move from where the session was armed
    (`net` at the start), the point asked for, the rows of data, the latest reading's objective (score).
    `step_scale`: the session's step setting, which only sets the per-write limit."""

    scaled = False                          # no step-setting input
    over = False                            # no episode length: BO isn't restarted

    def __init__(self, policy: Policy, goal: dict, reading: dict, step_scale=None, net=None):
        n = len(policy.manifest["controls"])
        self.policy, self.goal, self.steps = policy, dict(goal), 0
        self.step_scale = np.ones(n) if step_scale is None else np.asarray(step_scale, float)
        self.step = np.asarray(policy.manifest["action_step"], float) * self.step_scale     # the session's step
        self.net = np.zeros(n) if net is None else np.asarray(net, float)
        self.score = self._score(reading)
        self._start()

    def _score(self, reading: dict) -> float:
        return objective(self.policy.settings["objective"], reading, self.goal, self.policy.manifest["goals"])

    def _start(self) -> None:
        """New data, its first row the latest reading where the beam is."""
        self.rows, self.queue = [], []
        self._read()

    def _read(self) -> None:
        """The latest reading is a row of data at the current point; then the next point to ask for: the start again
        until N_INIT rows, else the next of the generator's points (a new candidate when they are used up)."""
        row = {pv: v + d for (pv, v), d in zip(self.policy.start.items(), self.net)}
        self.rows.append({**row, self.policy.settings["objective"]: self.score})
        if not self.queue:
            if len(self.rows) < self.policy.settings["n_init"]:
                self.queue = [self.net.copy()]
            else:
                start = np.array(list(self.policy.start.values()))
                self.queue = [np.array([c[pv] for pv in self.policy.start]) - start
                              for c in candidates(self.policy.bounds, self.rows, self.policy.settings)]
        self.target = self.queue.pop(0)

    def inputs(self) -> np.ndarray:
        """The net move, the point asked for (a control already within REACHED of it asks for no move), the session's
        step."""
        there = np.abs(self.net - self.target) <= REACHED
        return np.concatenate([self.net, np.where(there, self.net, self.target), self.step])

    def advance(self, action: np.ndarray, change: np.ndarray, reading: dict) -> None:
        """The step's action (or 0 if declined), the change it made (as written) and the reading after it. Only a
        reading at the point asked for is a row of data."""
        self.net = self.net + np.asarray(change, float)
        self.score = self._score(reading)
        self.steps += 1
        if np.all(np.abs(self.net - self.target) <= REACHED):
            self._read()

    def set_goal(self, goal: dict, reading: dict) -> None:
        """A new goal mid-episode (a run() schedule): new data from where the beam is, against the new goal."""
        self.goal = dict(goal)
        self.score = self._score(reading)
        self._start()
