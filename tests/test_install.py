"""The installers and the bits that differ on Windows."""
import subprocess
from pathlib import Path

from allyolo import config

ROOT = Path(__file__).resolve().parents[1]


def test_venv_programs(monkeypatch):
    monkeypatch.setattr(config, "WINDOWS", False)
    assert config.venv_bin("envs/x") == Path("envs/x/bin/python") and config.venv_bin("t", "uv") == Path("t/bin/uv")
    monkeypatch.setattr(config, "WINDOWS", True)
    assert config.venv_bin("envs/x") == Path("envs/x/Scripts/python.exe") and config.venv_bin("t", "uv") == Path("t/Scripts/uv.exe")


def test_install_sh_parses_and_helps():
    assert subprocess.run(["bash", "-n", str(ROOT / "install.sh")]).returncode == 0
    r = subprocess.run(["bash", str(ROOT / "install.sh"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--no-models" in r.stdout


def test_windows_scripts():
    bat = (ROOT / "install.bat").read_bytes()
    ps1 = (ROOT / "install.ps1").read_bytes()
    assert b"install.ps1" in bat and b"-ExecutionPolicy Bypass" in bat
    for b in (bat, ps1):
        assert b.isascii()                                  # Windows PowerShell 5.1 reads files without a BOM as ANSI
    assert b'".[web,pretty,dev]"' in ps1 and b"setup ultralytics --yes" in ps1


def test_browse_paths_use_forward_slashes(tmp_path):
    from allyolo.web import system as S
    (tmp_path / "videos").mkdir()
    cfg = config.Config(tmp_path)
    cfg.data.setdefault("web", {})["roots"] = [str(tmp_path)]
    r = S.browse(cfg, str(tmp_path / "videos"))
    assert "\\" not in r["path"] and r["path"].endswith("/videos") and r["parent"] == tmp_path.resolve().as_posix()
