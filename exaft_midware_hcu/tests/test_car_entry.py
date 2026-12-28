import importlib.util
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from exaft_megatron_patch import migration, migration_runtime
from test_car_control import fixture


def launcher():
    path = Path(__file__).resolve().parents[1] / "scripts/run_megatron_migration.py"
    spec = importlib.util.spec_from_file_location("car_launcher_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("incarnation", [0, 1])
def test_car_worker_uses_adaptive_runtime_and_can_restart_survivor(tmp_path, monkeypatch, incarnation):
    plan, _ = fixture(tmp_path)
    migration.write_json(tmp_path / "plan.json", plan.to_dict())
    migration.write_json(tmp_path / "launch.json", dict(repo=str(tmp_path), python="python3",
        training_args=["--global-batch-size", "4"], master_addr="localhost", master_port=30620,
        timeout=1, fault_mode=True, car_profile={"schema": "exaft.car.profile.v1", "configurations": {}}))
    module = launcher()
    captured = {}

    class Child:
        pid = 99

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def popen(command, **kwargs):
        captured.update(command=command, **kwargs)
        return Child()

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    monkeypatch.setenv("EXAFT_ENABLE", "0")  # The supervisor/probe must not auto-install training hooks.
    assert module.worker(tmp_path, 0, incarnation) == 0
    assert captured["env"]["EXAFT_HSDP_RECOVERY_STRATEGY"] == "car"
    assert captured["env"]["EXAFT_ENABLE"] == "1"
    assert captured["env"]["EXAFT_MIGRATION_GENERATION"] == str(incarnation)
    assert captured["command"] == ["python3", str(tmp_path / "Megatron-LM/pretrain_gpt.py"), "--global-batch-size", "4"]


def test_installer_dispatches_car_without_installing_static_hsdp(monkeypatch):
    import exaft_megatron_patch
    runtime = SimpleNamespace(FaultTolerantDataIterator=object, RUNTIME=SimpleNamespace(installed=False))
    monkeypatch.setitem(sys.modules, "exaft_megatron_patch.runtime", runtime)
    path = Path(exaft_megatron_patch.__file__).with_name("installer.py")
    spec = importlib.util.spec_from_file_location("exaft_megatron_patch._car_installer_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    monkeypatch.setattr(migration_runtime, "install_migration_runtime", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setenv("EXAFT_RECOVERY_MODE", "hsdp")
    monkeypatch.setenv("EXAFT_HSDP_RECOVERY_STRATEGY", "car")
    monkeypatch.setenv("EXAFT_ENABLE", "1")
    monkeypatch.setenv("EXAFT_PATCH_ENABLE", "1")
    module.install()
    assert calls == [{"car_mode": True}]
    assert runtime.RUNTIME.installed


def test_car_controller_and_probe_disable_hooks_after_sourcing_before_python(tmp_path, monkeypatch):
    from exaft_megatron_patch import car_session
    plan, model = fixture(tmp_path)
    migration.write_json(tmp_path / "plan.json", plan.to_dict())
    migration.write_json(tmp_path / "profile.json", model.to_dict())
    module = launcher()
    commands = []

    def popen(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(wait=lambda timeout: 0)

    def supervise(root, plan, handles, launch, probe, model, timeout, no_fault):
        probe()
        return {"status": "PASS", "strategy": "migration"}

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    monkeypatch.setattr(car_session, "supervise", supervise)
    for key in ("EXAFT_ENABLE", "EXAFT_PATCH_ENABLE", "EXAFT_BYPASS_ENABLE",
                "EXAFT_DETECT_ENABLE", "EXAFT_HSDP_RECOVERY_WATCHER"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("LD_PRELOAD", "/example/interposer.so")
    module.run(SimpleNamespace(plan=str(tmp_path / "plan.json"), car_profile=str(tmp_path / "profile.json"),
        run_dir=str(tmp_path / "run"), training_args=["--train-iters", "10"], python="python3",
        master_addr="localhost", master_port=30620, timeout=1, fault_mode=True,
        verify_state=False, no_fault=False))
    assert len(commands) == 5
    for command in commands:
        remote = shlex.split(command[-1])[-1] if command[0] == "ssh" else command[-1]
        sourced, launched = remote.rsplit("&&", 1)
        assert "env.sh" in sourced and "megatron_env.sh" in sourced
        tokens = shlex.split(launched)
        assert tokens[:2] == ["exec", "env"]
        python_index = tokens.index("python3")
        env = dict(token.split("=", 1) for token in tokens[2:python_index])
        for key in ("EXAFT_ENABLE", "EXAFT_PATCH_ENABLE", "EXAFT_BYPASS_ENABLE",
                    "EXAFT_DETECT_ENABLE", "EXAFT_HSDP_RECOVERY_WATCHER"):
            assert env[key] == "0"
        assert env["LD_PRELOAD"] == ""
        assert env["MEGATRON_SKIP_UNIFIED_MEMORY_BUILD"] == "1"
    assert "--probe" in commands[-1][-1]
