"""将唯一源码真源 geoloc_tool/ 同步到 Antigravity 与 DSH 两个独立插件目录。

用法：
    python scripts/sync_plugins.py
    python scripts/sync_plugins.py --install-antigravity
"""
import argparse
import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_PKG = REPO_ROOT / "geoloc_tool"
AGY_PLUGIN_SRC = REPO_ROOT / "plugins" / "antigravity" / "geoloc-tool"
DSH_PLUGIN_SRC = REPO_ROOT / "plugins" / "dsh-geoloc"

_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "node_modules", ".git", ".DS_Store")


def _replace_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=_IGNORE)


def sync_embedded_core() -> None:
    for plugin_root in (AGY_PLUGIN_SRC, DSH_PLUGIN_SRC):
        target = plugin_root / "python" / "geoloc_tool"
        _replace_tree(SRC_PKG, target)
        print(f"[SYNC] {SRC_PKG} -> {target}")


def _sync_tree_inplace(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=_IGNORE, dirs_exist_ok=True)


def install_antigravity_plugin() -> Path:
    user_home = Path(os.environ.get("USERPROFILE") or Path.home())
    dst = user_home / ".gemini" / "config" / "plugins" / "geoloc-tool"
    _sync_tree_inplace(AGY_PLUGIN_SRC, dst)
    print(f"[INSTALL] {AGY_PLUGIN_SRC} -> {dst}")
    return dst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="同步 geoloc_tool 内核到独立插件目录")
    parser.add_argument(
        "--install-antigravity",
        action="store_true",
        help="同时将独立 Antigravity 插件同步安装到 ~/.gemini/config/plugins/geoloc-tool/",
    )
    args = parser.parse_args(argv)

    if not SRC_PKG.exists():
        raise FileNotFoundError(f"找不到源码目录: {SRC_PKG}")

    sync_embedded_core()
    if args.install_antigravity:
        install_antigravity_plugin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
