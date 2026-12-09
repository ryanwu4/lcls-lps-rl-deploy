"""check_env() reports the session's environment without touching Channel Access; records save as JSON."""
import json
import re
import subprocess
import sys

from lcls_lps_deploy import session


def test_check_env():
    """Every dependency is either found (with its version) or an import error; here the BO ones (pandas, Xopt, torch),
    which the ACR environment has and the pixi one doesn't, may be missing, the others not."""
    env = session.check_env()
    bo = {"pandas", "xopt", "torch"}
    assert set(env["import_errors"]) <= bo
    assert set(env["packages"]) | set(env["import_errors"]) == {d for _, d in session.DEPENDENCIES}
    assert {"numpy", "scipy", "matplotlib", "pyepics"} <= set(env["packages"])
    assert set(env["epics_env"]) == set(session.EPICS_VARS)
    assert re.fullmatch(r"[0-9a-f]{64}", env["code_sha256"])
    assert re.fullmatch(r"[0-9a-f]{40}|unknown", env["git_commit"])
    json.dumps(env)                                 # the record must be JSON-serialisable


def test_check_env_loads_no_channel_access():
    """In a fresh interpreter, so a test that uses Channel Access can't hide a CA call here."""
    code = "import epics; from lcls_lps_deploy import session; session.check_env(); print(epics.ca.libca is None)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=session.REPO)
    assert out.stdout.strip() == "True"


def test_records_directory(tmp_path):
    """DATA is TWOBUNCH_DATA when set (srv01's shared area), else the repo's data/; check_env records it. In fresh
    interpreters, since DATA is read once at import."""
    code = "from lcls_lps_deploy import session; print(session.DATA); print(session.check_env()['data'])"
    env = {k: v for k, v in __import__("os").environ.items() if k != "TWOBUNCH_DATA"}
    unset = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           cwd=session.REPO, env=env)
    assert unset.stdout.split() == [str(session.REPO / "data")] * 2
    set_ = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          cwd=session.REPO, env={**env, "TWOBUNCH_DATA": str(tmp_path)})
    assert set_.stdout.split() == [str(tmp_path)] * 2


def test_save_record(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "DATA", tmp_path)
    path = session.save_record("S0", "check_env", {"a": 1})
    assert path.parent.parent == tmp_path and path.parent.name.endswith("_S0")
    assert json.loads(path.read_text()) == {"a": 1}
