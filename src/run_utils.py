"""Helpers that every experiment script uses to create its run folder.

Why: project plan requires each run to write results/<YYYYMMDD-HHMM>_<name>/ with
a copy of the config, the git commit hash and a log file, so that every number
in the paper can be traced back to the exact code and settings that made it.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_data_root(cli_value: str | None = None) -> Path:
    """Return the dataset folder: CLI argument first, then the DATA_ROOT env var.

    We fail loudly instead of guessing a path, so a run can never silently use
    the wrong data.
    """
    value = cli_value or os.environ.get("DATA_ROOT")
    if not value:
        raise SystemExit("Set DATA_ROOT (or pass --data-root) to the folder that contains the 8 MVTec AD 2 categories.")
    root = Path(value)
    if not root.is_dir():
        raise SystemExit(f"DATA_ROOT does not exist: {root}")
    return root


def git_commit_hash() -> str:
    """Current commit hash, with '-dirty' if there are uncommitted changes."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                        cwd=PROJECT_ROOT, text=True).strip()
        return commit + ("-dirty" if dirty else "")
    except subprocess.CalledProcessError:
        return "no-commit"


def make_run_dir(name: str, config: dict) -> tuple[Path, logging.Logger]:
    """Create the run folder, save config + git hash, and return a logger that writes to run.log."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_dir = PROJECT_ROOT / "results" / f"{stamp}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / "git_commit.txt").write_text(git_commit_hash() + "\n")

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.info("run folder: %s", run_dir)
    return run_dir, logger


def save_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def file_key(image_path: str) -> str:
    """Unique, flat file name (no extension) for one dataset image, used for cached maps and depth.

    Why: the file stem alone is NOT unique in every dataset. MVTec AD reuses 000.png in every defect
    folder, and our corruption suite reuses it in every condition, so stem-named maps overwrote each
    other (found 2026-12-05). The whole relative path, with '/' replaced by '__', is unique.
    """
    return str(Path(image_path).with_suffix("")).replace("\\", "/").replace("/", "__")


def cached_file(folder: Path, image_path: str, for_writing: bool = False) -> Path:
    """Path of the cached .npy for an image: new unique name; reading falls back to the old stem name.

    The fallback keeps runs made before 2026-12-05 readable. It is only safe for datasets whose stems
    are unique (MVTec AD 2, RobustAD; checked 2026-12-05), which are the only ones with old-style files.
    """
    new = folder / (file_key(image_path) + ".npy")
    if for_writing or new.exists():
        return new
    old = folder / (Path(image_path).stem + ".npy")
    return old if old.exists() else new
