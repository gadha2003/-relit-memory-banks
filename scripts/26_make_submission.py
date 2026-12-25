"""Step 26: build an MVTec AD 2 server submission from saved maps (frozen rules, nothing tuned).

Methods:
  step22 - the pre-registered step-22 rule (docs/prereg_step22.md), unchanged: guided-filtered keep / ours maps, gate
           share_relit > max held-out share -> ours_gf else keep_gf, per-region verdicts; "just lighting" and
           "cannot inspect" regions are mapped to NORMAL (project plan rule 5: the server cannot score abstention).
  b2     - the B2 baseline map with its own SuperADD threshold (for the "beats B2 on hidden data" comparison).
Continuous map written = the chosen map divided by its own threshold (1.0 = threshold, so one scale for all
images of a category); inside just-lighting / cannot-inspect regions it is set to 0 (= normal). Binary map =
exactly the mask scored on test_public.

--split test_public (VERIFY mode): writes nothing, scores against the ground truth and checks that the counts equal
those of the step-22 run (or of B2's per-image file). Do this before every real build.

Output (real build): results/<ts>_submission_<method>/submission/anomaly_images/<cat>/<split>/NNN_<regular|mixed>.tiff
(float16, zlib-compressed, at the model's output size - the server upsamples bilinearly; --full-size to upsample here) and anomaly_images_thresholded/.../NNN_*.png ({0, 255},
nearest). Then run the official checker (third_party/.../check_and_prepare_data_for_upload.py) on that folder.
Usage: python scripts/26_make_submission.py --method step22 --split test_private test_private_mixed [--categories ..]
       python scripts/26_make_submission.py --method step22 --split test_public          (verify)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.postprocess import binarize  # noqa: E402
from src.data.io import load_image, load_mask  # noqa: E402
from src.eval.evaluate import map_path  # noqa: E402
from src.eval.metrics import resize_to, seg_counts  # noqa: E402
from src.run_utils import PROJECT_ROOT, get_data_root, load_config, make_run_dir  # noqa: E402
from src.verify.map_refine import guided_filter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

s22 = import_module("22_adaptive_verdicts")        # same helpers as the pre-registered run: p95, dark_share, verdicts
CATS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]


def heldout_thresholds(method: str, runs: dict, cat: str, root: Path, pct: float, factor: float) -> dict:
    """Thresholds (and the gate tau_s) from held-out NORMAL training maps only, exactly as scripts/22 / scripts/20."""
    if method == "b2":
        idx = pd.read_csv(runs["b2"] / "heldout_maps" / cat / "index.csv")
        maps = [np.load(runs["b2"] / "heldout_maps" / cat / f"{i}.npy").astype(np.float32) for i in idx["i"]]
        return {"b2": s22.p95(maps, pct) * factor}
    rk, ro = runs["keep"], runs["ours"]
    idx = pd.read_csv(rk / "heldout_maps" / cat / "index.csv")
    dual = pd.read_csv(rk / "dual_maps" / f"index_{cat}.csv")
    dh = dual[dual.split == "heldout"].reset_index(drop=True)
    assert (dh["image_path"].values == idx["image_path"].values).all(), "held-out order differs"
    kg, og, rel = [], [], []
    for i, p in zip(idx["i"], idx["image_path"]):
        im = load_image(root / p)
        kg.append(guided_filter(np.load(rk / "heldout_maps" / cat / f"{i}.npy").astype(np.float32), im))
        og.append(guided_filter(np.load(ro / "heldout_maps" / cat / f"{i}.npy").astype(np.float32), im))
        rel.append(np.load(rk / dh.loc[i, "relit_path"]).astype(np.float32))
    return {"keep_gf": s22.p95(kg, pct) * factor, "ours_gf": s22.p95(og, pct) * factor,
            "relit": s22.p95(rel, pct) * factor, "tau_s": float(dh["share_relit"].max())}


def image_maps(method: str, runs: dict, r: pd.Series, image: np.ndarray, th: dict, dual: pd.DataFrame | None,
               bin_args: tuple, with_ci: bool = False):
    """(continuous map in threshold units, binary mask) at map resolution for one test image; with_ci=True also
    returns whether the image has a cannot-inspect region (scripts/27, Retake)."""
    if method == "b2":
        m = np.load(map_path(runs["b2"] / "maps", r)).astype(np.float32)
        res = (m / th["b2"], binarize(m, th["b2"], *bin_args))
        return (*res, False) if with_ci else res
    k = guided_filter(np.load(map_path(runs["keep"] / "maps", r)).astype(np.float32), image)
    o = guided_filter(np.load(map_path(runs["ours"] / "maps", r)).astype(np.float32), image)
    d = dual.loc[r["image_path"]]
    relit = np.load(runs["keep"] / d["relit_path"]).astype(np.float32)
    routed = float(d["share_relit"]) > th["tau_s"]
    m, t = (o, th["ours_gf"]) if routed else (k, th["keep_gf"])
    mask = binarize(m, t, *bin_args)
    labels, verdicts = s22.region_verdicts(mask, s22.dark_share(image, k.shape), relit, th["relit"])
    vmap = np.array(["none"] + verdicts)[labels]
    normal = (vmap == "just_lighting") | (vmap == "cannot_inspect")
    res = (np.where(normal, 0.0, m / t), mask & ~normal)
    return (*res, "cannot_inspect" in verdicts) if with_ci else res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["step22", "b2"])
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--categories", nargs="+", default=CATS)
    ap.add_argument("--keep-name", default="b2_vitl14_relight_illumnorm_keep")
    ap.add_argument("--ours-name", default="b2_vitl14_relight_illumnorm")
    ap.add_argument("--b2-name", default="b2_vitl14")
    ap.add_argument("--check-against", default="results/20261209-1017_adaptive_verdicts_vitl14/adaptive_jl_ci",
                    help="verify mode: per-image csvs to reproduce (B2: results/20261207-0017_segf1_variants_vitl14_v2/b2)")
    ap.add_argument("--out", default=None, help="existing submission run folder to continue")
    ap.add_argument("--full-size", action="store_true",
                    help="write anomaly TIFFs at full image size (default: model output size; the server upsamples)")
    args = ap.parse_args()
    verify = args.split == ["test_public"]
    names = {"b2": args.b2_name} if args.method == "b2" else {"keep": args.keep_name, "ours": args.ours_name}
    first = {k: s22.run_for(n, args.categories[0]) for k, n in names.items()}
    cfg = load_config(next(iter(first.values())) / "config.yaml")
    root = get_data_root(cfg.get("data_root"))
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    bin_args = (cfg["closing_radius"], cfg["closing_angles"], cfg["closing_lower_factor"], cfg["binary_erosion"])
    if not verify:
        out = PROJECT_ROOT / args.out if args.out else make_run_dir(
            f"submission_{args.method}", {"method": args.method, "splits": args.split, **names,
                                          "tiff_size": "full" if args.full_size else "model_output",
                                          "prereg": "docs/prereg_step22.md"})[0]
        sub = out / "submission"
    bad = 0
    for cat in args.categories:
        runs = {k: s22.run_for(n, cat) for k, n in names.items()}
        th = heldout_thresholds(args.method, runs, cat, root, cfg["threshold_percentile"], cfg["threshold_factor"])
        print(f"{cat}: thresholds {', '.join(f'{k} {v:.5f}' for k, v in th.items())}", flush=True)
        ref = pd.read_csv(PROJECT_ROOT / args.check_against / f"per_image_{cat}.csv").set_index("image_path") \
            if verify else None
        for split in args.split:
            dual = None
            if args.method == "step22":
                f = "index_{}.csv".format(cat if split == "test_public" else f"{cat}_{split}")
                dual = pd.read_csv(runs["keep"] / "dual_maps" / f).query("split == 'test'").set_index("image_path")
            rows = manifest[(manifest["category"] == cat) & (manifest["split"] == split)]
            for _, r in rows.iterrows():
                stem = Path(r["image_path"]).stem
                if not verify and (sub / "anomaly_images_thresholded" / cat / split / f"{stem}.png").exists():
                    continue                                     # resume: written last, so the pair is complete
                image = load_image(root / r["image_path"])
                cont, mask = image_maps(args.method, runs, r, image, th, dual, bin_args)
                h, w = int(r["height"]), int(r["width"])
                full_mask = resize_to(mask, (h, w), nearest=True).astype(bool)
                if verify:
                    gt = load_mask(root / r["mask_path"]) if r["mask_path"] else np.zeros((h, w), bool)
                    got = seg_counts(full_mask, gt)
                    want = tuple(int(ref.loc[r["image_path"], f"{x}_superadd"]) for x in ("tp", "fp", "fn"))
                    if tuple(map(int, got)) != want:
                        bad += 1
                        print(f"  MISMATCH {r['image_path']}: {got} vs {want}", flush=True)
                    continue
                for kind in ("anomaly_images", "anomaly_images_thresholded"):
                    (sub / kind / cat / split).mkdir(parents=True, exist_ok=True)
                # The server enlarges anomaly maps itself with bilinear interpolation (benchmark.mvtec.com, Tip 1),
                # so by default we send the map at the model's own output size: ~16x smaller upload, same result.
                # The binary PNG stays at full size: it is exactly the mask we score locally, and enlarging a 0/255
                # mask with bilinear interpolation would create in-between values the server's handling of is unknown.
                cont32 = cont.astype(np.float32)
                if args.full_size:
                    cont32 = cv2.resize(cont32, (w, h), interpolation=cv2.INTER_LINEAR)
                tifffile.imwrite(sub / "anomaly_images" / cat / split / f"{stem}.tiff", cont32.astype(np.float16),
                                 compression="zlib")
                Image.fromarray(full_mask.astype(np.uint8) * 255).save(
                    sub / "anomaly_images_thresholded" / cat / split / f"{stem}.png")
            print(f"  {cat} {split}: {len(rows)} images", flush=True)
    if verify:
        print("VERIFY OK: identical to the scored run" if bad == 0 else f"VERIFY FAILED: {bad} images differ")
    else:
        print(f"submission folder: {sub}\nnext: python third_party/mvtec_ad2_code_utils/MVTecAD2_public_code_utils/"
              f"check_and_prepare_data_for_upload.py {sub}")


if __name__ == "__main__":
    main()
