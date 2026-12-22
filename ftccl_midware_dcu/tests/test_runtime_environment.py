# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, os.environ.get("MEGATRON_HOME", str(ROOT.parent / "Megatron-LM")))
import ftccl_megatron_patch
from ftccl_megatron_patch import state


@pytest.fixture
def clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("FTCCL_", "FTCCl_", "OMPI_")) or key in (
            "RANK", "LOCAL_RANK", "WORLD_SIZE", "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "PYTHONPATH", "LD_PRELOAD",
        ):
            monkeypatch.delenv(key)


@pytest.mark.parametrize("value", ["0", "false", "no", "off"])
def test_public_disable_skips_installer_and_disables_interposer(clean_env, monkeypatch, value):
    calls = []
    installer = types.ModuleType("ftccl_megatron_patch.installer")
    installer.install = lambda: calls.append(True)
    monkeypatch.setitem(sys.modules, installer.__name__, installer)
    monkeypatch.setenv("FTCCL_ENABLE", value)
    monkeypatch.setenv("FTCCL_PATCH_ENABLE", "1")
    monkeypatch.setenv("FTCCL_BYPASS_ENABLE", "1")
    monkeypatch.setenv("FTCCL_DETECT_ENABLE", "1")
    ftccl_megatron_patch.install()
    assert not calls
    assert not state.enabled()
    assert os.environ["FTCCL_BYPASS_ENABLE"] == "0"
    assert os.environ["FTCCL_DETECT_ENABLE"] == "0"


def test_public_entry_maps_mpi_ranks_without_overriding_training(clean_env, monkeypatch):
    installer = types.ModuleType("ftccl_megatron_patch.installer")
    installer.install = lambda: None
    monkeypatch.setitem(sys.modules, installer.__name__, installer)
    for key, value in {
        "FTCCL_ENABLE": "1", "OMPI_COMM_WORLD_RANK": "5",
        "OMPI_COMM_WORLD_LOCAL_RANK": "1", "OMPI_COMM_WORLD_SIZE": "12",
        "HIP_VISIBLE_DEVICES": "6,2", "FTCCL_GLOBAL_BATCH_SIZE": "96",
    }.items():
        monkeypatch.setenv(key, value)
    ftccl_megatron_patch.install()
    assert os.environ["RANK"] == "5"
    assert os.environ["LOCAL_RANK"] == "1"
    assert os.environ["WORLD_SIZE"] == "12"
    assert state.recovery_mode() == "hsdp"
    assert os.environ["HIP_VISIBLE_DEVICES"] == "6,2"
    assert os.environ["FTCCL_GLOBAL_BATCH_SIZE"] == "96"
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("FTCCL_RECOVERY_MODE", "dp")
    ftccl_megatron_patch.install()
    assert os.environ["RANK"] == "3"
    assert state.recovery_mode() == "dp"


def test_legacy_default_is_preserved(clean_env):
    assert state.enabled()
    assert state.recovery_mode() == "dp"


@pytest.mark.parametrize("public,legacy,want", [
    ("/site/new/librccl.so", None, "/site/new/librccl.so"),
    (None, "/site/old/librccl.so", "/site/old/librccl.so"),
    ("/site/new/librccl.so", "/site/old/librccl.so", "/site/new/librccl.so"),
])
def test_runtime_resolves_public_backend_with_legacy_compatibility(clean_env, monkeypatch, public, legacy, want):
    from ftccl_megatron_patch import runtime
    if public:
        monkeypatch.setenv("FTCCL_BACKEND_LIBRARY", public)
    if legacy:
        monkeypatch.setenv("FTCCL_FCCL_LIBRARY", legacy)
    assert runtime._find_fccl_library() == want


def test_disabled_python_startup_does_not_import_megatron(clean_env):
    env = dict(os.environ, FTCCL_ENABLE="0", PYTHONPATH=str(ROOT / "python"))
    result = subprocess.run([sys.executable, "-c",
                             "import sys; assert 'megatron' not in sys.modules; print('DISABLED_PASS')"],
                            env=env, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "DISABLED_PASS"
    assert "failed to install" not in result.stderr


def test_enabled_startup_finds_adapter_and_configured_megatron(clean_env, tmp_path):
    megatron_home = os.environ.get("MEGATRON_HOME")
    if not megatron_home:
        pytest.skip("MEGATRON_HOME is required for the external Megatron integration test")
    env = dict(os.environ, FTCCL_ROOT=str(ROOT.parent),
               MEGATRON_HOME=megatron_home,
               FTCCL_ENABLE="1", MEGATRON_SKIP_UNIFIED_MEMORY_BUILD="1")
    code = "from ftccl_megatron_patch.runtime import RUNTIME; assert RUNTIME.installed; print('ATTACH_PASS')"
    result = subprocess.run(["bash", "-c", 'source "$1"; exec "$2" -c "$3"',
                             "bash", str(ROOT / "scripts/megatron_env.sh"), sys.executable, code],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ATTACH_PASS"
    assert "failed to install" not in result.stderr


def test_source_helper_preserves_allocation_and_does_not_invent_model_settings(clean_env, tmp_path):
    env = dict(os.environ, FTCCL_ROOT=str(ROOT.parent),
               FTCCL_BACKEND_LIBRARY="/site/lib/librccl.so",
               FTCCL_MIDWARE_LIBRARY="/site/lib/libftccl_midware.so",
               FTCCL_BYPASS_DIR=str(tmp_path / "sync"),
               HIP_VISIBLE_DEVICES="6,2", NCCL_SOCKET_IFNAME="site-net")
    keys = ["FTCCL_FCCL_LIBRARY", "LD_PRELOAD", "HIP_VISIBLE_DEVICES",
            "NCCL_SOCKET_IFNAME", "FTCCL_BYPASS_WORLD_SIZE", "FTCCL_BYPASS_DEAD_RANK",
            "FTCCL_PATCH_GLOBAL_BATCH_SIZE_AFTER_BYPASS", "FTCCL_TRANSFORMER_IMPL",
            "FTCCL_NORMALIZATION", "FTCCL_GLOBAL_BATCH_SIZE", "FTCCL_ENABLE"]
    command = 'source "$1"; ' + '; '.join(f'printf "%s\\0" "${{{key}-}}"' for key in keys)
    result = subprocess.run(["bash", "-c", command, "bash", str(ROOT / "scripts/megatron_env.sh")],
                            env=env, capture_output=True, check=True)
    values = result.stdout.decode().split("\0")[:-1]
    assert values == ["/site/lib/librccl.so", "/site/lib/libftccl_midware.so", "6,2",
                      "site-net", "", "", "", "", "", "", "1"]


@pytest.mark.parametrize("visible,override,want", [("6,2", None, "6,2"),
                                                  (None, None, None),
                                                  ("6,2", "3,1", "3,1")])
def test_generated_worker_respects_device_visibility(clean_env, tmp_path, visible, override, want):
    spec = importlib.util.spec_from_file_location(
        "generic_launch_test", ROOT / "scripts/run_megatron_hsdp_real_kill_demo.py")
    launcher = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = launcher
    spec.loader.exec_module(launcher)
    probe = tmp_path / "probe.py"
    probe.write_text("import json,os,time\ntime.sleep(0.2)\nprint(json.dumps(dict(os.environ)))\n")
    worker = launcher.make_worker_script([sys.executable, str(probe)], {}, tmp_path, tmp_path, tmp_path)
    env = dict(os.environ, OMPI_COMM_WORLD_RANK="0", OMPI_COMM_WORLD_LOCAL_RANK="0")
    if visible is not None:
        env["HIP_VISIBLE_DEVICES"] = visible
    if override is not None:
        env["FTCCL_DCU_VISIBLE_DEVICES_ORDER"] = override
    subprocess.run(["bash", str(worker)], env=env, check=True, capture_output=True)
    actual = json.loads((tmp_path / "rank0.log").read_text())
    assert actual.get("HIP_VISIBLE_DEVICES") == want


@pytest.mark.parametrize("public", [None, "/selected/public/librccl.so"])
def test_worker_restores_selected_backend_after_site_environment(clean_env, tmp_path, public):
    spec = importlib.util.spec_from_file_location(
        "generic_backend_test", ROOT / "scripts/run_megatron_hsdp_real_kill_demo.py")
    launcher = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = launcher
    spec.loader.exec_module(launcher)
    scripts = tmp_path / "ftccl_midware_dcu/scripts"
    scripts.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/megatron_env.sh", scripts / "megatron_env.sh")
    (tmp_path / "env.sh").write_text('export FTCCL_FCCL_LIBRARY=/site/default/librccl.so\n')
    probe = tmp_path / "probe.py"
    probe.write_text("import json,os,time\ntime.sleep(0.2)\nprint(json.dumps(dict(os.environ)))\n")
    base_env = {"FTCCL_FCCL_LIBRARY": "/selected/legacy/librccl.so",
                "FTCCL_ENABLE": "0", "MEGATRON_SKIP_UNIFIED_MEMORY_BUILD": "1",
                "PYTHONPATH": "", "LD_PRELOAD": ""}
    if public:
        base_env["FTCCL_BACKEND_LIBRARY"] = public
    worker = launcher.make_worker_script([sys.executable, str(probe)], base_env,
                                        tmp_path, tmp_path, tmp_path)
    env = dict(os.environ, OMPI_COMM_WORLD_RANK="0", OMPI_COMM_WORLD_LOCAL_RANK="0")
    env.pop("MEGATRON_SKIP_UNIFIED_MEMORY_BUILD", None)
    subprocess.run(["bash", str(worker)], env=env, check=True, capture_output=True)
    actual = json.loads((tmp_path / "rank0.log").read_text())
    expected = public or "/selected/legacy/librccl.so"
    assert actual["FTCCL_FCCL_LIBRARY"] == actual["FTCCL_BACKEND_LIBRARY"] == expected
    assert actual["FTCCL_ENABLE"] == "0"
    assert actual["MEGATRON_SKIP_UNIFIED_MEMORY_BUILD"] == "1"
