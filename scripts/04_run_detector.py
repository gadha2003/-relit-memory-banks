"""Step 4: run a baseline detector (B1 PatchCore or B2 DINO kNN, chosen by `method` in the config)
and evaluate it on test_public per lighting condition.

Usage:
  python scripts/04_run_detector.py --config configs/b2_vits14.yaml                 # all config categories
  python scripts/04_run_detector.py --config configs/b2_vits14.yaml --smoke         # 1 category, 10 train / 10 test
  python scripts/04_run_detector.py --categories fabric                             # override categories
  python scripts/04_run_detector.py --config X --categories fabric --resume results/<run>  # continue a stopped run

Resume (added 2026-12-07 so long ViT-L runs can be paused): finished categories (per_image_<cat>.csv) are
skipped; if the category's bank was saved, it is reloaded instead of refitting; test maps already on disk
are not recomputed. Banks and maps are written to a temporary name first and renamed when complete, so a
run stopped mid-write never leaves a broken file behind.

Per category: fit (memory bank + threshold) -> predict every test_public image and save its map
(float16 .npy, 1/4 resolution) -> evaluate the saved maps (src/eval/evaluate.py).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.b1_patchcore import PatchCoreDetector  # noqa: E402
from src.baselines.b2_dino_knn import DinoKnnDetector  # noqa: E402
from src.data.io import load_image  # noqa: E402
from src.eval.evaluate import evaluate_category, map_path  # noqa: E402
from src.run_utils import PROJECT_ROOT, cached_file, get_data_root, load_config, make_run_dir, save_json  # noqa: E402


def make_relight_augment(cat: str, cfg: dict, root: Path):
    """(image, path, rng) -> relit copies, using the cached depth of that training image (scripts/10)."""
    from src.verify.relight import relight_from_depth
    cache = PROJECT_ROOT / "results" / "cache" / "depth" / cat

    def augment(image, path, rng):
        # scripts/10 names the cache by the manifest (data-root-relative) path, so strip the root first
        d = np.load(cached_file(cache, str(Path(path).relative_to(root)))).astype(np.float32)
        bins = int(cfg.get("light_bins", 0))
        if bins:   # lighting-matched retrieval: copy b is lit from azimuth sector b (returned in bin order)
            step = 360.0 / bins
            return [relight_from_depth(image, d, rng, {**cfg.get("relight", {}), "azimuth": (b * step, (b + 1) * step)})[0]
                    for b in range(bins)]
        return [relight_from_depth(image, d, rng, cfg.get("relight", {}))[0] for _ in range(cfg["relight_copies"])]
    return augment


def make_2d_augment(cfg: dict):
    """(image, path, rng) -> copies with 2-D (geometry-free) transforms: control for the relit bank."""
    from src.verify.photometric2d import transform_2d

    def augment(image, path, rng):
        return [transform_2d(image, rng)[0] for _ in range(cfg["aug2d_copies"])]
    return augment


def save_lmr_heldout(det, cat: str, cfg: dict, train: pd.DataFrame, run_dir: Path) -> None:
    """Held-out NORMAL maps of every LMR variant (same layout as scripts/19), for guided-filter thresholds later.
    The 'matched' maps also go to run_dir/heldout_maps so scripts/20 can treat the run like any other."""
    train = train.reset_index(drop=True)                     # the training rows fit() saw (fewer in a smoke test)
    held = train[train.index % cfg["threshold_fraction"] == 0]
    index = pd.DataFrame({"i": range(len(held)), "image_path": held["image_path"].values,
                          "bin": det.heldout_bins})
    for v in det.LMR_VARIANTS:
        dirs = [run_dir / "variants" / v / "heldout_maps" / cat] + ([run_dir / "heldout_maps" / cat] if v == "matched" else [])
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            for i, m in enumerate(det.heldout[v]):
                np.save(d / f"{i}.npy", m.astype(np.float16))
            index.to_csv(d / "index.csv", index=False)
    det.heldout = None                                       # free RAM


def b2_bank_for(cfg: dict, cat: str) -> Path:
    """The saved bank of the B2 run named cfg['trac']['b2_name'] for this category (TRAC-AD-style competitor).
    Run folders are named <stamp>_<name>_<cat> (one per category) or <stamp>_<name> (all categories)."""
    name = cfg["trac"]["b2_name"]
    for pattern in (f"20??????-????_{name}_{cat}", f"20??????-????_{name}"):
        hits = sorted(p for p in (PROJECT_ROOT / "results").glob(pattern) if (p / "banks" / f"{cat}.pt").exists())
        if hits:
            return hits[-1] / "banks" / f"{cat}.pt"
    raise FileNotFoundError(f"no saved bank of {name} for {cat}")


def save_heldout_maps(det, cat: str, cfg: dict, train: pd.DataFrame, run_dir: Path) -> None:
    """Held-out normal maps kept by the fit, in the scripts/19 layout (for guided-filter thresholds later).
    Used when the bank itself is not saved (disk space)."""
    train = train.reset_index(drop=True)
    held = train[train.index % cfg["threshold_fraction"] == 0]
    assert len(held) == len(det.heldout_maps)
    out = run_dir / "heldout_maps" / cat
    out.mkdir(parents=True, exist_ok=True)
    for i, m in enumerate(det.heldout_maps):
        np.save(out / f"{i}.npy", m.astype(np.float16))
    pd.DataFrame({"i": range(len(held)), "image_path": held["image_path"].values}).to_csv(out / "index.csv",
                                                                                        index=False)
    det.heldout_maps = None


def open_existing_run(run_dir: Path, name: str) -> logging.Logger:
    """Logger that appends to an existing run folder's run.log (for --resume)."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.info("RESUMING run folder: %s", run_dir)
    return logger


def ram_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b2_vits14.yaml")
    ap.add_argument("--smoke", action="store_true", help="1 category, <=10 train and <=10 test images")
    ap.add_argument("--categories", nargs="+", default=None, help="override the config's category list")
    ap.add_argument("--resume", default=None, help="existing run folder to continue")
    ap.add_argument("--fit-only", action="store_true", help="stop after the bank is saved (scripts/21 --save-union then "
                    "writes the test maps, and --resume evaluates them)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.categories:
        cfg["categories"] = args.categories
    root = get_data_root(cfg.get("data_root"))
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    cats = cfg["categories"][:1] if args.smoke else cfg["categories"]
    suffix = ("_smoke" if args.smoke else "") + ("_" + "-".join(args.categories) if args.categories else "")
    if args.resume:
        run_dir = PROJECT_ROOT / args.resume
        log = open_existing_run(run_dir, cfg["name"] + suffix)
    else:
        run_dir, log = make_run_dir(cfg["name"] + suffix, {**cfg, "smoke": args.smoke, "resolved_data_root": str(root)})
    manifest = pd.read_csv(PROJECT_ROOT / cfg["manifest"], keep_default_na=False)
    log.info("torch %s, GPU %s, system RAM available %.1f GB", torch.__version__, torch.cuda.get_device_name(0),
             psutil.virtual_memory().available / 1e9)

    method = cfg.get("method", "b2")
    det = {"b1": PatchCoreDetector, "b2": DinoKnnDetector}[method](cfg, log=log)
    log.info("method %s", method)
    all_rows, summary, thresholds = [], {}, {}
    if args.resume and (run_dir / "per_condition.csv").exists():
        all_rows = pd.read_csv(run_dir / "per_condition.csv").to_dict("records")
    if args.resume and (run_dir / "thresholds.json").exists():
        import json
        thresholds = json.loads((run_dir / "thresholds.json").read_text())
    for cat in cats:
        if args.resume and (run_dir / f"per_image_{cat}.csv").exists():
            log.info("%s already finished, skipped", cat)
            continue
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        train = manifest[(manifest["category"] == cat) & (manifest["split"] == "train")]
        val = manifest[(manifest["category"] == cat) & (manifest["split"] == "validation")]
        test = manifest[(manifest["category"] == cat) & (manifest["split"] == "test_public")]
        if args.smoke:
            train, val, test = train.head(10), val.head(3), test.groupby("label").head(5)
        log.info("=== %s: %d train, %d test_public images", cat, len(train), len(test))

        augment = None
        if cfg.get("relight_copies", 0) > 0:          # method 3: physically relit copies in the memory bank
            augment = make_relight_augment(cat, cfg, root)
        elif cfg.get("aug2d_copies", 0) > 0:          # control: same number of copies, 2-D transforms (TRAC-AD family)
            augment = make_2d_augment(cfg)
        bank_file = run_dir / "banks" / f"{cat}.pt"
        if args.resume and bank_file.exists() and method == "b2":
            log.info("%s: reloading the saved bank (no refit)", cat)
            det = DinoKnnDetector.load(bank_file, log=log, on_demand=bool(cfg.get("knn_on_demand")))
        elif cfg.get("trac") and method == "b2":      # competitor: TRAC-AD-style correction on B2's saved bank
            src_bank = b2_bank_for(cfg, cat)
            log.info("%s: TRAC on the saved B2 bank %s", cat, src_bank)
            det.fit_trac_on_saved_bank(src_bank, [root / p for p in train["image_path"]],
                                       [root / p for p in val["image_path"]])
        elif augment is not None:
            det.fit([root / p for p in train["image_path"]], [root / p for p in val["image_path"]], augment=augment)
        else:
            det.fit([root / p for p in train["image_path"]], [root / p for p in val["image_path"]])
        t_fit = time.time() - t0
        thresholds[cat] = dict(det.thresholds)
        save_json(thresholds, run_dir / "thresholds.json")
        if cfg["save_bank"] and not bank_file.exists():
            (run_dir / "banks").mkdir(exist_ok=True)
            tmp = bank_file.with_suffix(".tmp")
            det.save(tmp)
            os.replace(tmp, bank_file)
        ram_after_fit = ram_gb()
        if getattr(det, "heldout_maps", None) is not None:
            save_heldout_maps(det, cat, cfg, train, run_dir)
        if args.fit_only:
            log.info("%s: fit %.0fs, bank saved, stopping (--fit-only)", cat, t_fit)
            return
        lmr = bool(cfg.get("light_bins")) and method == "b2"
        if lmr and getattr(det, "heldout", None) is not None:
            save_lmr_heldout(det, cat, cfg, train, run_dir)

        bins_file = run_dir / f"bins_{cat}.csv"
        bins_rows = pd.read_csv(bins_file).to_dict("records") if lmr and bins_file.exists() else []
        for _, r in test.iterrows():
            p = map_path(run_dir / "maps", r, for_writing=True)
            if p.exists():                                   # resume: already computed
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            image = load_image(root / r["image_path"])
            if lmr:   # all four LMR maps; the main 'matched' map goes to maps/ (written last = completion marker)
                res = det.predict_bins(image)
                for v in det.LMR_VARIANTS:
                    q = map_path(run_dir / "variants" / v / "maps", r, for_writing=True)
                    q.parent.mkdir(parents=True, exist_ok=True)
                    np.save(q.with_name(q.stem + "_tmp.npy"), res[v].astype(np.float16))
                    os.replace(q.with_name(q.stem + "_tmp.npy"), q)
                bins_rows.append({"image_path": r["image_path"], "lighting": r["lighting"], "bin": res["bin"],
                                  "share_relit": res["share_relit"],
                                  **{f"cost_{b}": x for b, x in enumerate(res["bin_cost"])}})
                pd.DataFrame(bins_rows).to_csv(bins_file, index=False)
                amap = res["matched"]
            else:
                amap = det.predict(image)
            tmp = p.with_name(p.stem + "_tmp.npy")
            np.save(tmp, amap.astype(np.float16))
            os.replace(tmp, p)
        t_pred = time.time() - t0 - t_fit
        peak_vram = torch.cuda.max_memory_allocated() / 1e9

        if lmr:   # evaluate every LMR variant with its own held-out threshold (variants/<v>/per_image_<cat>.csv)
            for v in det.LMR_VARIANTS:
                vd = run_dir / "variants" / v
                pc, pi = evaluate_category(test, vd / "maps", root, det.variant_thresholds[v], cfg)
                pi.to_csv(vd / f"per_image_{cat}.csv", index=False)
                pc.insert(0, "category", cat)
                old = pd.read_csv(vd / "per_condition.csv") if (vd / "per_condition.csv").exists() else pd.DataFrame()
                pd.concat([old, pc], ignore_index=True).to_csv(vd / "per_condition.csv", index=False)
                log.info("LMR %s\n%s", v, pc[pc["lighting"].isin(["regular", "ALL"]) | pc["lighting"].str.startswith("shift")]
                         .round(4).iloc[:, :8].to_string(index=False))
        per_cond, per_image = evaluate_category(test, run_dir / "maps", root, det.thresholds, cfg)
        per_image.to_csv(run_dir / f"per_image_{cat}.csv", index=False)
        all_rows += [{"category": cat, **r} for r in per_cond.to_dict("records")]
        summary[cat] = {"thresholds": det.thresholds, "fit_s": round(t_fit), "predict_s": round(t_pred),
                        "total_s": round(time.time() - t0), "peak_vram_gb": round(peak_vram, 3),
                        "ram_gb_after_fit": round(ram_after_fit, 2), "ram_gb_end": round(ram_gb(), 2),
                        "overall": per_cond[per_cond["lighting"] == "ALL"].iloc[0].to_dict()}
        log.info("%s done: fit %.0fs, predict %.0fs, total %.0fs | peak VRAM %.2f GB | RAM %.2f GB",
                 cat, t_fit, t_pred, time.time() - t0, peak_vram, ram_gb())
        log.info("\n%s", per_cond.round(4).to_string(index=False))
        pd.DataFrame(all_rows).to_csv(run_dir / "per_condition.csv", index=False)   # save after each category

    df = pd.DataFrame(all_rows)
    save_json({"categories": summary,
               "mean_over_categories_ALL": df[df["lighting"] == "ALL"][[c for c in df.columns if c.startswith("seg_f1_")] + ["au_pro_005", "image_auroc"]]
               .mean().round(4).to_dict()}, run_dir / "metrics.json")
    log.info("saved %s", run_dir)


if __name__ == "__main__":
    main()
