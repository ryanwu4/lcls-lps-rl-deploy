"""Controller.py against the reference data exported with each policy: the numpy runner against the torch policy
(reference.npz, from the export), and the inputs against the training env's own, step by step (episodes.npz, from
lcls-mbrl's LclsDeltaEnv: tools/env_episodes.py)."""
import json
import shutil

import numpy as np
import pytest

from lcls_lps_deploy import advise, controller

NAME = "lcls_smoke_linear_6knob"
READING = {"time_fwhm_px": 45.0, "energy_fwhm_px": 18.0, "time_rms_px": 40.0, "energy_rms_px": 38.0}
GOAL = {"time_fwhm_px": 40.0, "energy_fwhm_px": 20.0}


REFERENCED = sorted(p.name for p in controller.POLICIES.iterdir() if (p / "episodes.npz").exists())


@pytest.fixture(scope="module")
def policy():
    return controller.Policy(NAME)


@pytest.fixture(scope="module", params=REFERENCED)
def referenced(request):
    """Every policy in policies/ with reference episodes (the stand-in and the trained candidates)."""
    return controller.Policy(request.param)


def test_runner_reproduces_the_torch_policy(referenced):
    policy = referenced
    with np.load(controller.POLICIES / policy.name / "reference.npz") as ref:
        actions = np.array([policy.act(x.astype(float)) for x in ref["inputs"]])
        np.testing.assert_allclose(actions, ref["actions"], atol=1e-5)
    assert np.abs(actions).max() > 0.9                  # the reference reaches the saturated range


def test_inputs_reproduce_the_training_env(referenced):
    """Episodes of the training env with the policy's actions, random ones and runs at full scale that the budget
    clips, some declined (0), at session step settings: the change of each action and the inputs after it."""
    policy = referenced
    m = policy.manifest
    with np.load(controller.POLICIES / policy.name / "episodes.npz") as e:
        episodes = [{k: e[f"{k}_{i}"] for k in ("goals", "readings", "actions", "changes", "inputs", "budget",
                                                 "net0", "step_scale") if f"{k}_{i}" in e.files}
                    for i in range(sum(f.startswith("goals_") for f in e.files))]
    for e in episodes:
        readings = [dict(zip(controller.READING, r)) for r in e["readings"]]
        goals = [{g["key"]: v for g, v in zip(m["goals"], row)} for row in np.atleast_2d(e["goals"])]
        net0 = e.get("net0", np.zeros(len(m["controls"])))         # net since arm when the episode began (the detune)
        episode = controller.Episode(policy, goals[0], readings[0], step_scale=e.get("step_scale"))
        # the env works in float32: a goal error (log10, / 0.05) is resolved to about 1e-5
        np.testing.assert_allclose(episode.inputs(), e["inputs"][0], atol=1e-4)
        for t, action in enumerate(e["actions"]):
            change = controller.clip(action, episode.step, net0 + episode.change, e["budget"])
            # the env and the runner clip against the net change since arm
            np.testing.assert_allclose(change, e["changes"][t], atol=1e-5, rtol=1e-6)
            episode.advance(action, change, readings[t + 1])
            if len(goals) > t + 1 and goals[t + 1] != goals[t]:    # a goal change after this reading, as the env makes
                episode.set_goal(goals[t + 1], readings[t + 1])
            np.testing.assert_allclose(episode.inputs(), e["inputs"][t + 1], atol=1e-4)
    done = [e for e in episodes if len(e["actions"]) == m["episode_length"]]
    assert len(done) >= 2 and all(e["step_scale"] is not None for e in episodes)
    assert any((np.abs(e["changes"] - e["actions"] * np.asarray(m["action_step"]) * e["step_scale"]) > 1e-4).any()
               for e in done)                                                           # some were clipped
    assert any((np.abs(e["actions"]).sum(axis=1) == 0).any() for e in done)             # some were declined
    assert any((e["step_scale"] != 1).any() for e in done)                              # at a step setting


def test_episode_ends_at_the_training_length(policy):
    episode = controller.Episode(policy, GOAL, READING)
    for _ in range(policy.manifest["episode_length"]):
        assert not episode.over
        episode.advance(np.zeros(6), np.zeros(6), READING)
    assert episode.over


def test_refuses_inputs_it_doesnt_build(tmp_path, monkeypatch):
    shutil.copytree(controller.POLICIES / NAME, tmp_path / NAME)
    path = tmp_path / NAME / "policy.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, "actuators": ["blen_dlog", "direct"]}))
    monkeypatch.setattr(controller, "POLICIES", tmp_path)
    with pytest.raises(ValueError, match="doesn't build"):
        controller.Policy(NAME)


def test_a_step_setting_policy_takes_its_scale_as_the_last_input(policy, tmp_path, monkeypatch):
    """The policy was trained with the session step setting (its last block step_scale): the scale ends its inputs (1 by
    default), and the session's step is action_step times it. A policy without the block refuses a scale."""
    assert policy.manifest["blocks"][-1]["name"] == "step_scale"
    reading, goal, scale = READING, GOAL, [0.5, 1.5, 0.3, 1.0, 1.0, 0.75]
    np.testing.assert_allclose(controller.Episode(policy, goal, reading).inputs()[-6:], np.ones(6))
    e = controller.Episode(policy, goal, reading, step_scale=scale)
    np.testing.assert_allclose(e.inputs()[-6:], scale)
    np.testing.assert_allclose(e.step, np.asarray(policy.manifest["action_step"]) * scale)
    m = json.loads(json.dumps(policy.manifest))
    m["blocks"], m["inputs"] = m["blocks"][:-1], m["inputs"] - 6
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "policy.json").write_text(json.dumps(m))
    shutil.copy(controller.POLICIES / NAME / "weights.npz", tmp_path / "plain" / "weights.npz")
    monkeypatch.setattr(controller, "POLICIES", tmp_path)
    with pytest.raises(ValueError):
        controller.Episode(controller.Policy("plain"), goal, reading, step_scale=[0.5] * 6)


def test_a_phases_only_manifest(tmp_path, monkeypatch):
    """A policy of the three phases (the alternate version): its inputs are built in its manifest's block sizes, and
    advise moves the three phase knobs only."""
    m = json.loads((controller.POLICIES / NAME / "policy.json").read_text())
    phases = ["l1s_phase_deg", "l1x_phase_deg", "l2_phase_deg"]
    n, g, h = 3, len(m["goals"]), m["history"]
    sizes = {"cumulative_change": n, "features": len(m["features"]), "goal_error": g, "error_trend": g,
             "last_action": n, "gain_estimate": n, "history": (h - 1) * (g + 2 * n), "step_scale": n}
    m.update(controls=phases, action_step=[0.5] * 3, actuators=["direct"] * 3,
             blocks=[{"name": k, "size": v} for k, v in sizes.items()], inputs=sum(sizes.values()))
    rng = np.random.default_rng(0)
    w = {"obs_mean": np.zeros(m["inputs"]), "obs_var": np.ones(m["inputs"]), "w0": rng.normal(size=(128, m["inputs"])),
         "b0": np.zeros(128), "w2": np.ones(128), "b2": np.zeros(128), "w3": rng.normal(size=(128, 128)),
         "b3": np.zeros(128), "w5": np.ones(128), "b5": np.zeros(128), "w6": rng.normal(size=(3, 128)), "b6": np.zeros(3)}
    (tmp_path / "phases").mkdir()
    (tmp_path / "phases" / "policy.json").write_text(json.dumps(m))
    np.savez(tmp_path / "phases" / "weights.npz", **w)
    monkeypatch.setattr(controller, "POLICIES", tmp_path)
    monkeypatch.setattr(advise, "POLICY", "phases")
    p = advise.policy()
    e = controller.Episode(p, GOAL, READING)
    assert len(e.inputs()) == m["inputs"] and p.act(e.inputs()).shape == (3,)
    assert advise.kinds() == ["L1S_P", "L1X_P", "L2_P"]
