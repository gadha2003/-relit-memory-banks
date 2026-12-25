"""Build a table (manifest) with one row per image in MVTec AD 2.

Why: every later step (feature caching, evaluation per lighting condition,
clipping statistics) needs to know, for each image, its category, split,
normal/defective label, scene id, lighting condition and mask path. Parsing
filenames in one place avoids hard-coded assumptions scattered over the code.

Folder layout found on disk (checked 2026-12-04):
    <category>/train/good/000_regular.png
    <category>/validation/good/000_regular.png
    <category>/test_public/{good,bad}/000_<lighting>.png
    <category>/test_public/ground_truth/bad/000_<lighting>_mask.png
    <category>/test_private/000_regular.png          (no labels)
    <category>/test_private_mixed/000_mixed.png      (no labels)

Note: "000" in test_public/good and "000" in test_public/bad are DIFFERENT
scenes. A scene is identified by (category, split, label, scene_id).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from PIL import Image

CATEGORIES = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]
SPLITS = ["train", "validation", "test_public", "test_private", "test_private_mixed"]
# Every lighting tag we expect in a filename. An unknown tag raises an error
# rather than being silently ignored.
LIGHTINGS = ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "shift_4", "mixed"]

_NAME_RE = re.compile(r"^(?P<scene>\d+)_(?P<lighting>[a-z_0-9]+?)\.png$")


def parse_filename(name: str) -> tuple[int, str]:
    """'012_shift_2.png' -> (12, 'shift_2'). Raises ValueError on anything unexpected."""
    match = _NAME_RE.match(name)
    if not match or match["lighting"] not in LIGHTINGS:
        raise ValueError(f"Unexpected image filename: {name}")
    return int(match["scene"]), match["lighting"]


def _image_info(path: Path) -> dict:
    """Read only the image header (fast): size, PIL mode."""
    with Image.open(path) as img:
        return {"width": img.width, "height": img.height, "mode": img.mode}


def _rows_for_folder(root: Path, category: str, split: str, label: str, folder: Path) -> list[dict]:
    rows = []
    for path in sorted(folder.glob("*.png")):
        scene, lighting = parse_filename(path.name)
        mask_path = ""
        if label == "bad":
            mask = root / category / "test_public" / "ground_truth" / "bad" / f"{path.stem}_mask.png"
            if not mask.exists():
                raise FileNotFoundError(f"Missing ground-truth mask for {path}")
            mask_path = mask.relative_to(root).as_posix()
        rows.append({
            "category": category, "split": split, "label": label, "scene_id": scene,
            "lighting": lighting, "image_path": path.relative_to(root).as_posix(),
            "mask_path": mask_path, **_image_info(path),
        })
    return rows


def build_manifest(root: Path) -> pd.DataFrame:
    """Walk the dataset folder and return the manifest. Reads headers only, never modifies files."""
    found = sorted(p.name for p in root.iterdir() if p.is_dir())
    if found != sorted(CATEGORIES):
        raise ValueError(f"Category folders differ from expectation: {found}")

    rows: list[dict] = []
    for cat in CATEGORIES:
        rows += _rows_for_folder(root, cat, "train", "good", root / cat / "train" / "good")
        rows += _rows_for_folder(root, cat, "validation", "good", root / cat / "validation" / "good")
        for label in ("good", "bad"):
            rows += _rows_for_folder(root, cat, "test_public", label, root / cat / "test_public" / label)
        # Private splits: labels are hidden on the server.
        rows += _rows_for_folder(root, cat, "test_private", "unknown", root / cat / "test_private")
        rows += _rows_for_folder(root, cat, "test_private_mixed", "unknown", root / cat / "test_private_mixed")
    df = pd.DataFrame(rows)
    df["channels"] = df["mode"].map({"L": 1, "RGB": 3})
    return df


def check_manifest(df: pd.DataFrame, root: Path) -> list[str]:
    """Sanity checks. Returns a list of human-readable problems (empty list = all good)."""
    problems: list[str] = []

    unknown_modes = set(df["mode"]) - {"L", "RGB"}
    if unknown_modes:
        problems.append(f"unexpected image modes (not 8-bit L/RGB): {unknown_modes}")

    # One image size and one colour mode per category.
    for cat, g in df.groupby("category"):
        sizes = set(zip(g["width"], g["height"]))
        if len(sizes) > 1:
            problems.append(f"{cat}: several image sizes {sizes}")
        if g["mode"].nunique() > 1:
            problems.append(f"{cat}: mixed colour modes {set(g['mode'])}")

    # Train/validation should be regular lighting only.
    tv = df[df["split"].isin(["train", "validation"])]
    if (tv["lighting"] != "regular").any():
        problems.append("train/validation contain non-regular lighting")

    # In test_public every scene should appear under the same set of lightings for its category.
    tp = df[df["split"] == "test_public"]
    for cat, g in tp.groupby("category"):
        per_scene = g.groupby(["label", "scene_id"])["lighting"].apply(frozenset)
        if per_scene.nunique() > 1:
            problems.append(f"{cat}: test_public scenes have different lighting sets")

    # Masks must have the same size as their image (check a header per mask).
    for _, r in tp[tp["label"] == "bad"].iterrows():
        with Image.open(root / r["mask_path"]) as m:
            if (m.width, m.height) != (r["width"], r["height"]):
                problems.append(f"mask size mismatch: {r['mask_path']}")
    return problems
