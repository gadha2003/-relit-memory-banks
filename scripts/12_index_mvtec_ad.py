"""Step 12: manifest for the original MVTec AD (CC BY-NC-SA 4.0), same columns as the MVTec AD 2 manifest.

Used as the base of our CONTROLLED lighting-corruption suite (scripts/13): clean images where we
apply known lighting changes, so the true illumination and the clipped pixels are known exactly.
Layout (verified 2026-12-04): <cat>/train/good, <cat>/test/<defect>, <cat>/ground_truth/<defect>/<stem>_mask.png
Paths relative to data/mvtec_ad. lighting = "regular" (the corruption script adds the conditions).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.run_utils import PROJECT_ROOT  # noqa: E402

ROOT = PROJECT_ROOT / "data" / "mvtec_ad"


def main() -> None:
    rows, sid = [], 0
    for cat_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for split, sub in (("train", "train"), ("test_public", "test")):
            for ddir in sorted((cat_dir / sub).iterdir()):
                for f in sorted(ddir.glob("*.png")):
                    im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                    mask = cat_dir / "ground_truth" / ddir.name / f"{f.stem}_mask.png"
                    bad = ddir.name != "good"
                    assert not bad or mask.exists(), mask
                    rows.append({"category": cat_dir.name, "split": split, "label": "bad" if bad else "good",
                                 "defect_type": ddir.name, "scene_id": sid, "lighting": "regular",
                                 "image_path": f.relative_to(ROOT).as_posix(),
                                 "mask_path": mask.relative_to(ROOT).as_posix() if bad else "",
                                 "width": im.shape[1], "height": im.shape[0],
                                 "mode": "L" if im.ndim == 2 else "RGB", "channels": 1 if im.ndim == 2 else 3})
                    sid += 1
    df = pd.DataFrame(rows)
    out = PROJECT_ROOT / "results" / "manifest_mvtec_ad.csv"
    df.to_csv(out, index=False)
    print(df.groupby(["category", "split"]).size().unstack().to_string())
    print(df.groupby("category")[["width", "height", "mode"]].first().to_string())
    print("saved", out)


if __name__ == "__main__":
    main()
