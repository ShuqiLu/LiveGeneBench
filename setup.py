"""Minimal setuptools hook to bundle `benchmark/v2.3/` into wheel installs without duplicating files."""
from pathlib import Path
from setuptools import setup

REPO_ROOT = Path(__file__).resolve().parent
BENCH_ROOT = REPO_ROOT / "benchmark" / "v2.3"

data_files: list[tuple[str, list[str]]] = []
if BENCH_ROOT.is_dir():
    by_dir: dict[str, list[str]] = {}
    for fp in sorted(BENCH_ROOT.rglob("*")):
        if fp.is_file():
            rel_parent = fp.parent.relative_to(BENCH_ROOT).as_posix()
            target_dir = "share/livegenebench/benchmark/v2.3" if rel_parent == "." else f"share/livegenebench/benchmark/v2.3/{rel_parent}"
            by_dir.setdefault(target_dir, []).append(fp.relative_to(REPO_ROOT).as_posix())
    data_files = sorted(by_dir.items())

setup(data_files=data_files)
