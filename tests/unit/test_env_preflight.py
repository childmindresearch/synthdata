"""Unit tests for the check that every enabled model can run, done before a run starts.

Changed in 0.59.0 with the check itself: an environment that already matches
its lock file is no longer synced, an install shows uv's own output instead of
capturing it, empty submodules are fetched, and all problems are reported
together instead of the first one only.
"""

import json
import subprocess

import pytest

from synthdata.config import Config, select_models
from synthdata.generation import env_preflight as ep
from synthdata.generation.registry import enabled_generators
from synthdata.generation.tabpfn_backend import TabPFNGenerator, missing_weights

pytestmark = pytest.mark.unit


def _env(tmp_path, sources=()):
    env_dir = tmp_path / "envs" / "cdtd"
    env_dir.mkdir(parents=True)
    (env_dir / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    return ep.SidecarEnv("cdtd", str(env_dir), [str(s) for s in sources])


def _fake_run(calls, *, current=False, sync_code=0, probe_code=0, probe_out=None):
    probe_out = probe_out or json.dumps({"torch": "2.9.1+cu130", "cuda": True, "devices": 1})

    def run(cmd, **kwargs):
        calls.append(cmd)
        assert "VIRTUAL_ENV" not in kwargs["env"]
        if cmd[1] == "sync" and cmd[-1] == "--check":
            return subprocess.CompletedProcess(cmd, 0 if current else 1, "", "outdated")
        if cmd[1] == "sync":
            assert "capture_output" not in kwargs  # uv's progress reaches the terminal
            return subprocess.CompletedProcess(cmd, sync_code)
        return subprocess.CompletedProcess(
            cmd, probe_code, probe_out + "\n", "No module named torch"
        )

    return run


def _environments(gen_cfg):
    envs = [g.environment(gen_cfg) for g in enabled_generators(gen_cfg)]
    return [env for env in envs if env is not None]


def test_only_enabled_generators_with_an_environment_have_one_checked():
    cfg = Config()  # both on by default
    envs = _environments(cfg.generation)
    assert [e.model for e in envs] == ["tabularargn", "cdtd"]
    assert envs[0].sources == []
    assert envs[1].sources == ["submodules/cdtd_simple"]
    cfg.generation.cdtd.enabled = False
    assert [e.model for e in _environments(cfg.generation)] == ["tabularargn"]
    cfg.generation.tabularargn.enabled = False
    assert _environments(cfg.generation) == []


def test_a_missing_environment_is_installed_from_its_lock_file_then_probed(tmp_path, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/parent/venv")
    source = tmp_path / "cdtd_simple"
    source.mkdir()
    (source / "cdtd.py").write_text("")
    env = _env(tmp_path, [source])
    calls = []
    monkeypatch.setattr(ep.subprocess, "run", _fake_run(calls))

    lines = []
    status = ep.check_env(env, uv="uv", log=lines.append)

    install = ["uv", "sync", "--frozen", "--project", env.env_dir]
    assert calls[:2] == [[*install, "--check"], install]
    assert calls[2][:5] == ["uv", "run", "--project", env.env_dir, "--no-sync"]
    assert len(lines) == 1 and "installing" in lines[0]
    assert status.endswith("torch 2.9.1+cu130, CUDA available (1 GPU)")


def test_an_installed_environment_is_left_alone(tmp_path, monkeypatch):
    # Checking it needs no internet access, so an offline machine can run it.
    env = _env(tmp_path)
    calls, lines = [], []
    monkeypatch.setattr(ep.subprocess, "run", _fake_run(calls, current=True))

    ep.check_env(env, uv="uv", log=lines.append)

    assert [c[1] for c in calls] == ["sync", "run"]
    assert calls[0][-1] == "--check"
    assert lines == []


def test_sync_off_skips_the_sync_but_still_imports_torch(tmp_path, monkeypatch):
    env = _env(tmp_path)
    calls = []
    out = json.dumps({"torch": "2.9.1", "cuda": False, "devices": 0})
    monkeypatch.setattr(ep.subprocess, "run", _fake_run(calls, probe_out=out))

    status = ep.check_env(env, sync=False, uv="uv")

    assert [c[1] for c in calls] == ["run"]
    assert "no CUDA (runs on CPU)" in status


def test_an_empty_submodule_names_the_command_that_fetches_it(tmp_path, monkeypatch):
    source = tmp_path / "cdtd_simple"
    source.mkdir()  # an uninitialised submodule is an empty folder
    env = _env(tmp_path, [source])
    monkeypatch.setattr(ep.subprocess, "run", lambda *a, **k: pytest.fail("no uv call"))

    with pytest.raises(ep.EnvPreflightError, match="git submodule update --init"):
        ep.check_env(env, uv="uv")


def test_an_empty_submodule_of_the_repository_is_fetched(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "REPO_ROOT", tmp_path)
    (tmp_path / ".git").mkdir()
    source = tmp_path / "submodules" / "cdtd_simple"
    source.mkdir(parents=True)
    env = _env(tmp_path, [source])
    uv_calls = []
    run_uv = _fake_run(uv_calls, current=True)

    def run(cmd, **kwargs):
        if cmd[0] != "git":
            return run_uv(cmd, **kwargs)
        assert cmd == ["git", "submodule", "update", "--init", "submodules/cdtd_simple"]
        (source / "cdtd.py").write_text("")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ep.subprocess, "run", run)
    ep.check_env(env, uv="uv")
    assert uv_calls

    # With compute.sync_envs off nothing is fetched.
    (source / "cdtd.py").unlink()
    with pytest.raises(ep.EnvPreflightError, match="git submodule update --init"):
        ep.check_env(env, sync=False, uv="uv")


def test_a_missing_project_and_missing_uv_fail_clearly(tmp_path, monkeypatch):
    with pytest.raises(ep.EnvPreflightError, match="no uv project"):
        ep.check_env(ep.SidecarEnv("tabularargn", str(tmp_path / "nowhere")))
    env = _env(tmp_path)
    monkeypatch.setattr(ep.shutil, "which", lambda name: None)
    with pytest.raises(ep.EnvPreflightError, match="not on PATH"):
        ep.check_env(env)


def test_a_failed_install_says_what_to_do_without_internet_access(tmp_path, monkeypatch):
    env = _env(tmp_path)
    calls = []
    monkeypatch.setattr(ep.subprocess, "run", _fake_run(calls, sync_code=2))

    with pytest.raises(ep.EnvPreflightError, match="failed \\(exit 2.*synthdata-setup"):
        ep.check_env(env, uv="uv")
    assert len(calls) == 2  # the check and the install, no import


def test_torch_that_does_not_import_stops_the_run(tmp_path, monkeypatch):
    env = _env(tmp_path)
    monkeypatch.setattr(ep.subprocess, "run", _fake_run([], probe_code=1))

    with pytest.raises(
        ep.EnvPreflightError, match="(?s)cannot import its packages.*No module named torch"
    ):
        ep.check_env(env, sync=False, uv="uv")


def test_an_environment_never_installed_is_reported_as_such(tmp_path, monkeypatch):
    env = _env(tmp_path)

    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, "", "Traceback ...\nModuleNotFoundError: No module named 'torch'"
        )

    monkeypatch.setattr(ep.subprocess, "run", run)
    with pytest.raises(ep.EnvPreflightError, match="not installed yet.*synthdata-setup") as error:
        ep.check_env(env, sync=False, uv="uv")
    assert "torch" not in str(error.value)


def test_messages_use_the_names_of_generation_models():
    gen = Config().generation
    select_models(gen, ["ctgan", "arf", "mst"])
    synthcity, dp = enabled_generators(gen)
    assert synthcity.label(gen) == "ctgan, arf"
    env = dp.environment(gen)
    assert env is not None and env.label == "mst"
    assert ep.SidecarEnv("cdtd", "envs/cdtd").label == "cdtd"


def _only_environments(cfg):
    cfg.generation.synthcity.enabled = cfg.generation.tabpfn.enabled = False


def test_run_preflight_logs_each_environment(monkeypatch):
    cfg = Config()
    _only_environments(cfg)
    cfg.generation.cdtd.enabled = False
    cfg.compute.sync_envs = False
    seen = []
    monkeypatch.setattr(
        ep, "check_env", lambda env, sync, log: seen.append((env.model, sync)) or f"{env.model}: ok"
    )
    lines = []

    assert ep.run_preflight(cfg, log=lines.append) == ["tabularargn: ok"]
    assert seen == [("tabularargn", False)]
    assert lines == ["synthdata-run: tabularargn: ok"]


def test_every_problem_is_reported_at_once(monkeypatch):
    cfg = Config()
    _only_environments(cfg)
    cfg.generation.dp.enabled = True

    def check(env, sync, log):
        if env.model == "cdtd":
            return "cdtd: ok"
        raise ep.EnvPreflightError(f"{env.model}: broken")

    monkeypatch.setattr(ep, "check_env", check)
    with pytest.raises(ep.EnvPreflightError) as error:
        ep.check_generators(cfg.generation, log=lambda line: None)
    text = str(error.value)
    assert text.startswith("2 generators are not ready:\n- tabularargn: broken\n- dp: broken\n")
    assert "generation.models" in text


class TestTabPFNSetup:
    @pytest.fixture
    def tabpfn(self, monkeypatch, tmp_path):
        """TabPFN with an empty weights folder and no token anywhere."""
        browser_auth = pytest.importorskip("tabpfn.browser_auth")
        from tabpfn import model_loading

        monkeypatch.delenv("TABPFN_TOKEN", raising=False)
        monkeypatch.setattr(browser_auth, "_TOKEN_FILE", tmp_path / "no_token")
        monkeypatch.setattr(browser_auth, "_CLIENT_TOKEN_FILE", tmp_path / "no_client_token")
        monkeypatch.setattr(model_loading, "get_cache_dir", lambda: tmp_path)
        return TabPFNGenerator()

    def test_a_missing_token_is_a_problem_only_while_weights_are_missing(self, tabpfn, monkeypatch):
        gen = Config().generation
        assert "TABPFN_TOKEN" in tabpfn.setup_problem(gen, may_download=True)
        monkeypatch.setenv("TABPFN_TOKEN", "x")
        assert tabpfn.setup_problem(gen, may_download=True) is None
        # With nothing to be downloaded, a token alone is not enough.
        assert "not downloaded" in tabpfn.setup_problem(gen, may_download=False)
        monkeypatch.delenv("TABPFN_TOKEN")
        for path in missing_weights(gen.tabpfn.model_version):
            path.write_text("")
        # A machine without internet access that has the weights can run.
        assert tabpfn.setup_problem(gen, may_download=True) is None
        assert tabpfn.setup_problem(gen, may_download=False) is None

    def test_an_unknown_version_is_a_problem_before_the_run(self, tabpfn):
        gen = Config().generation
        gen.tabpfn.model_version = "v4"
        assert "it knows: v2" in tabpfn.setup_problem(gen, may_download=True)

    def test_setup_downloads_only_the_missing_weights(self, tabpfn, monkeypatch):
        from tabpfn import model_loading

        gen = Config().generation
        gen.tabpfn.model_version = "v2.5"  # a file each for the classifier and the regressor
        files = {which: path for path, which in missing_weights("v2.5").items()}
        files["classifier"].write_text("")
        fetched = []

        def download(to, *, version, which):
            fetched.append((to, version.value, which))
            return "ok"

        monkeypatch.setattr(model_loading, "download_model", download)
        tabpfn.download(gen, lambda line: None)
        assert fetched == [(files["regressor"], "v2.5", "regressor")]

        monkeypatch.setattr(model_loading, "download_model", lambda *a, **k: [OSError("offline")])
        with pytest.raises(RuntimeError, match="offline"):
            tabpfn.download(gen, lambda line: None)
