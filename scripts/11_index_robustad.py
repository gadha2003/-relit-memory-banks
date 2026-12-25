"""Step 11: manifest for RobustAD MetalParts (CC BY 4.0), same columns as the MVTec AD 2 manifest.

Role in the paper: a DEVELOPMENT set with REAL lighting change, separate from MVTec AD 2. Method
variants are chosen here, frozen, then evaluated once on MVTec AD 2 test_public (project plan rule 1).

Mapping (from the folder/file names, verified 2026-12-04):
  metal_parts_data_dir_train/normal   -> split train   (180 normal; the train folder's anomalies are NOT used)
  metal_parts_data_dir_test0          -> test_public, lighting "regular"      (no shift)
  metal_parts_data_dir_test1          -> test_public, lighting "shift_light"  ("Lighting_Ambient_Light_Var")
  test2-6 (position, rotation, scale, background) -> split "test_other", lighting = shift name (not used yet)
Paths are relative to data/robustad/MetalParts (pass that folder as data_root).
Every image is its own "scene" (no cross-lighting correspondence in this dataset).
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.run_utils import PROJECT_ROOT  # noqa: E402

ROOT = PROJECT_ROOT / "data" / "robustad" / "MetalParts"
SPLITS = {"test0": ("test_public", "regular"), "test1": ("test_public", "shift_light"),
          "test2": ("test_other", "position"), "test3": ("test_other", "rotation"), "test4": ("test_other", "scale"),
          "test5": ("test_other", "background_1"), "test6": ("test_other", "background_2")}


def main() -> None:
    rows, sid = [], 0
    folders = [("train", "train", "regular")] + [(k, *v) for k, v in SPLITS.items()]
    for key, split, lighting in folders:
        d = ROOT / f"metal_parts_data_dir_{key}"
        labels = ["normal"] if split == "train" else ["normal", "anomaly"]
        for lab in labels:
            for f in sorted((d / lab).glob("*.jpg")):
                with Image.open(f) as im:          # header only: exact size (a half-size decode rounds odd widths)
                    w, h = im.size
                mask = d / "masks" / (f.stem + ".png")
                rows.append({"category": "metal_parts", "split": split, "label": "good" if lab == "normal" else "bad",
                             "scene_id": sid, "lighting": lighting, "image_path": f.relative_to(ROOT).as_posix(),
                             "mask_path": mask.relative_to(ROOT).as_posix() if lab == "anomaly" and mask.exists() else "",
                             "width": w, "height": h, "mode": "RGB", "channels": 3})
                sid += 1
    df = pd.DataFrame(rows)
    missing = df[(df["label"] == "bad") & (df["mask_path"] == "")]
    assert missing.empty, f"{len(missing)} anomalous images without a mask"
    out = PROJECT_ROOT / "results" / "manifest_robustad_metalparts.csv"
    df.to_csv(out, index=False)
    print(df.groupby(["split", "lighting", "label"]).size().to_string())
    print("saved", out)


if __name__ == "__main__":
    main()
