"""Step 29: paper tables, read ONLY from saved result files (nothing recomputed, nothing tuned).

Every table names its source folders, so every number in the paper traces back to a file in results/ (project plan).
Writes docs/paper_tables.md (tracked in git) and the same tables as CSV in results/<ts>_paper_tables/.

Tables:
  1  main SegF1 table (B2, 3 competitors, ours_gf, step 22) per dataset / category / lighting, with paired-test marks
  2  official server scores (copied from results/server_submissions.md, read from the leaderboard)
  3  AU-PRO@0.05 on MVTec AD 2 (scripts/28 output, if present)
  4  ablations: ViT-L pipeline steps, ViT-S components, backbone size
  5  trust: verdict counts and precision (step 22), clipped-pixel shares
  6  image level: AUROC and decision rates (scripts/27), server ClassF1
  7  runtime and memory from the run logs
Significance mark "*": the 95% paired scene-bootstrap interval of (method - B2) excludes 0 (scripts/15 files).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
sys.path.insert(0, str(ROOT))
from src.run_utils import make_run_dir  # noqa: E402

MV = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]
DATASETS = {
    "MVTec AD 2 test_public": dict(
        cats=MV, var="20261207-0017_segf1_variants_vitl14_v2", s22="20261209-1017_adaptive_verdicts_vitl14",
        trac="20261215-0654_segf1_variants_vitl14_trac", hist="20261215-1805_segf1_variants_vitl14_histmatch",
        clahe="20261216-0405_segf1_variants_vitl14_clahe"),
    "RobustAD metal_parts": dict(
        cats=["metal_parts"], var="20261214-0206_segf1_variants_vitl14_robustad",
        s22="20261214-0208_adaptive_verdicts_vitl14_robustad", trac="20261215-0752_segf1_variants_vitl14_trac_robustad",
        hist="20261215-1904_segf1_variants_vitl14_histmatch_robustad",
        clahe="20261216-0504_segf1_variants_vitl14_clahe_robustad"),
    "Corruption suite (MVTec AD)": dict(
        cats=["bottle", "hazelnut", "metal_nut"], var="20261214-0212_segf1_variants_vitl14_corrupt",
        s22="20261214-0217_adaptive_verdicts_vitl14_corrupt", trac="20261215-0757_segf1_variants_vitl14_trac_corrupt",
        hist="20261215-1909_segf1_variants_vitl14_histmatch_corrupt",
        clahe="20261216-0509_segf1_variants_vitl14_clahe_corrupt"),
}
LIGHTS = ["regular", "shift_all"]


def summary(folder: str) -> pd.DataFrame:
    return pd.read_csv(R / folder / "summary.csv")


def seg(folder: str, variant: str, cat: str, light: str) -> float:
    s = summary(folder)
    v = s[(s.variant == variant) & (s.category == cat) & (s.lighting == light)]["seg_f1"]
    return float(v.iloc[0]) if len(v) else float("nan")


def paired(path: Path, cat: str, light: str, metric: str = "seg_f1_superadd") -> str:
    """'*' if the 95% interval of (B - A) excludes 0, '' if not, '?' if no paired file exists."""
    if not path.exists():
        return "?"
    p = pd.read_csv(path)
    r = p[(p.category == cat) & (p.lighting == light) & (p.metric == metric)]
    if not len(r):
        return "?"
    return "*" if (r.diff_lo.iloc[0] > 0 or r.diff_hi.iloc[0] < 0) else ""


def per_condition(folder: str, col_pref=("seg_f1_superadd", "seg_f1")) -> pd.DataFrame:
    df = pd.read_csv(R / folder / "per_condition.csv")
    col = next(c for c in col_pref if c in df.columns)
    return df.rename(columns={col: "segf1"})


def fmt(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:.3f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def table_main() -> tuple[str, pd.DataFrame]:
    out, rows_all = [], []
    for ds, d in DATASETS.items():
        rows = []
        for cat in d["cats"] + (["mean"] if len(d["cats"]) > 1 else []):
            row = {"category": cat}
            for light in LIGHTS:
                cats = d["cats"] if cat == "mean" else [cat]
                vals = {
                    "B2": [seg(d["var"], "b2", c, light) for c in cats],
                    "TRAC-AD-style": [seg(d["trac"], "b2", c, light) for c in cats],
                    "HistMatch": [seg(d["hist"], "b2", c, light) for c in cats],
                    "CLAHE": [seg(d["clahe"], "b2", c, light) for c in cats],
                    "ours_gf": [seg(d["var"], "ours_gf", c, light) for c in cats],
                    "step22": [seg(d["s22"], "adaptive_jl_ci", c, light) for c in cats],
                }
                for k, v in vals.items():
                    m = sum(v) / len(v)
                    mark = ""
                    if cat != "mean" and k == "ours_gf":
                        f = R / d["var"] / "ours_gf" / "paired_vs_b2_superadd.csv"
                        if not f.exists():          # RobustAD / suite: the paired test was written by the step-22 run
                            f = R / d["s22"] / "ours_gf" / "paired_vs_b2_superadd.csv"
                        mark = paired(f, cat, light)
                    if cat != "mean" and k == "step22":
                        mark = paired(R / d["s22"] / "adaptive_jl_ci" / "paired_vs_b2_superadd.csv", cat, light)
                    if cat != "mean" and k in ("TRAC-AD-style", "HistMatch", "CLAHE"):
                        src = {"TRAC-AD-style": d["trac"], "HistMatch": d["hist"], "CLAHE": d["clahe"]}[k]
                        mark = paired(R / src / "b2" / "paired_vs_b2_superadd.csv", cat, light)
                    row[f"{light} {k}"] = fmt(m) + mark
                    rows_all.append({"dataset": ds, "category": cat, "lighting": light, "method": k, "seg_f1": m,
                                     "sig_vs_b2": mark})
            rows.append(row)
        df = pd.DataFrame(rows)
        for light in LIGHTS:
            sub = df[["category"] + [c for c in df.columns if c.startswith(light)]]
            sub.columns = ["category"] + [c.split(" ", 1)[1] for c in sub.columns[1:]]
            out.append(f"**{ds}, {light}** (sources: {d['var']}, {d['s22']}, {d['trac']}, {d['hist']}, {d['clahe']})"
                       f"\n\n{md_table(sub)}\n")
    return "\n".join(out), pd.DataFrame(rows_all)


def table_server() -> str:
    """Copied from results/server_submissions.md (read from the leaderboard, 2026-12-16)."""
    txt = (R / "server_submissions.md").read_text(encoding="utf-8")
    lines = [ln for ln in txt.splitlines() if re.match(r"LR-(B2|Ours), SegF1", ln)]
    main = [ln for ln in txt.splitlines() if ln.startswith("| 1 |") or ln.startswith("| 2 |")]
    body = "\n".join(f"- {ln}" for ln in lines)
    rows = "\n".join(main)
    return ("Source: results/server_submissions.md\n\n| # | upload | name | archive | config | test_private | "
            "test_private_mixed |\n|---|---|---|---|---|---|---|\n" + rows + "\n\nPer category (SegF1):\n\n" + body + "\n")


def table_aupro() -> tuple[str, pd.DataFrame | None]:
    found = sorted(R.glob("*_aupro_variants/aupro.csv"))
    if not found:
        return "AU-PRO not computed yet (scripts/28).\n", None
    a = pd.read_csv(found[-1])
    if a.category.nunique() < len(MV):
        return f"AU-PRO incomplete in {found[-1].parent.name}.\n", None
    p = a.pivot_table(index="category", columns=["lighting", "method"], values="au_pro_005")
    p.loc["mean"] = p.mean()
    rows = []
    for cat, r in p.iterrows():
        row = {"category": cat}
        for light in ["regular", "shift_all", "ALL"]:
            for m in ["b2", "ours_gf", "step22"]:
                row[f"{light} {m}"] = fmt(r[(light, m)])
        rows.append(row)
    return (f"Source: results/{found[-1].parent.name}/aupro.csv (maps identical to the server submissions; "
            f"B2 reproduces the earlier per_condition.csv AU-PRO exactly)\n\n{md_table(pd.DataFrame(rows))}\n"), a


def table_ablation() -> str:
    out = []
    # A: ViT-L pipeline steps
    steps = [("B2 (baseline)", "var", "b2"), ("+ relit bank + illum. norm (ours, raw)", "var", "ours"),
             ("+ guided filter (ours_gf)", "var", "ours_gf"), ("original-preserving bank (keep_gf)", "s22", "keep_gf"),
             ("+ gate (adaptive)", "s22", "adaptive"), ("+ just-lighting verdict (adaptive_jl)", "s22", "adaptive_jl"),
             ("+ cannot-inspect verdict = step 22", "s22", "adaptive_jl_ci")]
    rows = []
    for name, key, v in steps:
        row = {"variant": name}
        for ds, d in DATASETS.items():
            for light in LIGHTS:
                vals = [seg(d[key], v, c, light) for c in d["cats"]]
                row[f"{ds.split()[0]} {light}"] = fmt(sum(vals) / len(vals))
        rows.append(row)
    out.append("**A. ViT-L, pipeline steps, SegF1 (mean over categories)** (sources: the 'var' and 's22' folders of "
               "table 1; MVTec = mean of 8, Corruption = mean of 3)\n\n" + md_table(pd.DataFrame(rows)) + "\n")
    # B: ViT-S components
    comp = {
        "MVTec AD 2 pilot (can, sheet_metal, wallplugs)": [
            ("B2", "20261205-0145_eval_b2_vits14"), ("relit bank only", "20261205-0150_eval_b2_vits14_relight"),
            ("illum. norm only", "20261205-0340_b2_vits14_illumnorm"),
            ("2-D augmentation + norm (control)", "20261205-2133_b2_vits14_aug2d_illumnorm"),
            ("relit bank + norm (ours)", "20261205-0426_b2_vits14_relight_illumnorm")],
        "Corruption suite (bottle, hazelnut, metal_nut)": [
            ("B2", "20261205-0047_b2_vits14_mvtecad_corrupt"), ("relit bank only", "20261205-0103_b2_vits14_relight_mvtecad_corrupt"),
            ("illum. norm only", "20261205-0146_b2_vits14_illumnorm_mvtecad_corrupt"),
            ("2-D augmentation + norm (control)", "20261205-2059_b2_vits14_aug2d_illumnorm_mvtecad_corrupt"),
            ("relit bank + norm (ours)", "20261205-0232_b2_vits14_relight_illumnorm_mvtecad_corrupt")],
        "RobustAD metal_parts": [
            ("B2", "20261204-2038_eval_b2_vits14_robustad"), ("relit bank only", "20261204-2042_eval_b2_vits14_relight_robustad"),
            ("illum. norm only", "20261205-0210_b2_vits14_illumnorm_robustad"),
            ("relit bank + norm (ours)", "20261205-0309_b2_vits14_relight_illumnorm_robustad")],
    }
    for ds, runs in comp.items():
        rows = []
        for name, f in runs:
            if not (R / f / "per_condition.csv").exists():
                rows.append({"variant": name, "source": f + " (MISSING)"})
                continue
            pc = per_condition(f)
            row = {"variant": name}
            for light in LIGHTS:
                sub = pc[pc.lighting == light]
                row[f"SegF1 {light}"] = fmt(sub.segf1.mean())
                if "au_pro_005" in pc.columns:
                    row[f"AU-PRO {light}"] = fmt(sub.au_pro_005.mean())
            row["source"] = f
            rows.append(row)
        out.append(f"**B. ViT-S components, {ds}** (mean over categories; raw maps, SuperADD threshold)\n\n"
                   + md_table(pd.DataFrame(rows)) + "\n")
    # C: backbone size, pilot categories
    rows = []
    pilot = ["can", "sheet_metal", "wallplugs"]
    for bb, fb, fo in [("ViT-S", "20261205-0145_eval_b2_vits14", ["20261205-0426_b2_vits14_relight_illumnorm"]),
                       ("ViT-B", "20261205-1705_b2_vitb14", ["20261205-1801_b2_vitb14_relight_illumnorm",
                                                            "20261205-1922_b2_vitb14_relight_illumnorm_sheet_metal",
                                                            "20261205-1948_b2_vitb14_relight_illumnorm_wallplugs"])]:
        b = per_condition(fb)
        o = pd.concat([per_condition(f) for f in fo])
        row = {"backbone": bb}
        for light in LIGHTS:
            row[f"B2 {light}"] = fmt(b[(b.lighting == light) & b.category.isin(pilot)].segf1.mean())
            row[f"ours {light}"] = fmt(o[(o.lighting == light) & o.category.isin(pilot)].segf1.mean())
        rows.append(row)
    d = DATASETS["MVTec AD 2 test_public"]
    row = {"backbone": "ViT-L"}
    for light in LIGHTS:
        row[f"B2 {light}"] = fmt(sum(seg(d["var"], "b2", c, light) for c in pilot) / 3)
        row[f"ours {light}"] = fmt(sum(seg(d["var"], "ours", c, light) for c in pilot) / 3)
    rows.append(row)
    out.append("**C. Backbone size, SegF1 mean of can / sheet_metal / wallplugs (raw maps, no guided filter)** "
               "(sources: ViT-S 20261205-0145 / 0426, ViT-B 20261205-1705 / 1801 / 1922 / 1948, ViT-L "
               f"{d['var']})\n\n" + md_table(pd.DataFrame(rows)) + "\n")
    # D: physical vs 2-D relighting at ViT-L (the control behind novelty claim 1; rule in docs/prereg_aug2d_vitl.md).
    # In these folders "b2*" is the 2-D control, because scripts/20 calls its first run "b2".
    for ds, f, cats in [
            ("MVTec AD 2", "20261217-0625_segf1_variants_vitl14_aug2d",
             ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]),
            ("Corruption suite", "20261217-0724_segf1_variants_vitl14_aug2d_corrupt", ["bottle", "hazelnut", "metal_nut"])]:
        p = pd.read_csv(R / f / "ours_gf" / "paired_vs_aug2d_illumnorm_gf_superadd.csv")
        p = p[p.metric == "seg_f1_superadd"].set_index(["category", "lighting"])
        rows = []
        for c in cats:
            row = {"category": c}
            for light in ["regular", "shift_all"]:
                r = p.loc[(c, light)]
                star = " *" if r.diff_lo > 0 or r.diff_hi < 0 else ""
                row[f"2-D {light}"], row[f"physical {light}"] = fmt(r.A), fmt(r.B)
                row[f"diff {light} [95% CI]"] = f"{r['diff']:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]{star}"
            rows.append(row)
        row = {"category": "mean"}
        for light in ["regular", "shift_all"]:
            a, b = (sum(p.loc[(c, light), k] for c in cats) / len(cats) for k in ("A", "B"))
            row[f"2-D {light}"], row[f"physical {light}"], row[f"diff {light} [95% CI]"] = fmt(a), fmt(b), f"{b - a:+.3f}"
        rows.append(row)
        out.append(f"**D. ViT-L, physical vs 2-D relighting, {ds}** (SegF1, both with illum. norm and guided filter; "
                   f"* = interval excludes 0; source: {f})\n\n" + md_table(pd.DataFrame(rows)) + "\n")
    out.append(table_components_vitl())
    out.append("**E. Missing cells (would need new GPU runs; none started)**\n\n"
               "- 2-D control on RobustAD (ViT-S has no aug2d run there).\n"
               "- ViT-S components on all 8 MVTec AD 2 categories (only the 3 pilot categories have every component).\n"
               "- ViT-B: pilot categories only.\n"
               "- project plan's original ablations (alignment, smooth field, gamma, per-channel vs grey, k) belong to the "
               "dropped smooth-field method and no longer apply (docs/method_notes.md, History).\n")
    return "\n".join(out)


# F: ViT-L component ablation (rule in docs/prereg_components_vitl.md). In each 'comp' folder scripts/20's names mean
# b2* = illum. norm only and ours* = relit bank only; B2 and ours themselves come from the 'base' folder (table 1 sources).
COMPONENTS = [
    ("MVTec AD 2", "20261207-0017_segf1_variants_vitl14_v2", "20261221-1941_segf1_variants_vitl14_components", MV),
    ("Corruption suite", "20261214-0212_segf1_variants_vitl14_corrupt",
     "20261221-0128_segf1_variants_vitl14_components_corrupt", ["bottle", "hazelnut", "metal_nut"]),
    ("RobustAD", "20261214-0206_segf1_variants_vitl14_robustad",
     "20261222-0001_segf1_variants_vitl14_components_robustad", ["metal_parts"])]


def table_components_vitl() -> str:
    """Table 4F: SegF1 (guided-filter versions) of B2, each component alone and both, plus what each component adds
    on top of the other (paired scene-bootstrap, scripts/15)."""
    def paired(folder: str, name: str) -> pd.DataFrame:
        p = pd.read_csv(R / folder / f"paired_vs_{name}_superadd.csv")
        return p[p.metric == "seg_f1_superadd"].set_index(["category", "lighting"])

    rows, gains = [], []
    for ds, base, comp, cats in COMPONENTS:
        versions = [("B2", base, "b2_gf"), ("illum. norm only", comp, "b2_gf"), ("relit bank only", comp, "ours_gf"),
                    ("both = ours_gf", base, "ours_gf")]
        for name, folder, v in versions:
            row = {"dataset": ds, "version": name}
            for light in LIGHTS:
                row[light] = fmt(sum(seg(folder, v, c, light) for c in cats) / len(cats))
            rows.append(row)
        for part, folder, other in [("relit bank (ours_gf - illum. norm only)", "ours_gf", "illumnorm_only_gf"),
                                    ("illum. norm (ours_gf - relit bank only)", "ours_gf", "relight_only_gf")]:
            p = paired(f"{base}/{folder}", other)
            row = {"dataset": ds, "component added": part}
            for light in LIGHTS:
                q = p.xs(light, level="lighting").loc[cats]
                up = [c for c in cats if q.loc[c, "diff_lo"] > 0]
                dn = [c for c in cats if q.loc[c, "diff_hi"] < 0]
                row[f"mean diff {light}"] = f"{q['diff'].mean():+.3f}"
                row[f"sig. better / worse {light}"] = (f"{len(up)} / {len(dn)}"
                                                       + (f" (+ {', '.join(up)}; - {', '.join(dn)})" if up or dn else ""))
            gains.append(row)
    srcs = ", ".join(f"{c} (B2 and ours from {b})" for _, b, c, _ in COMPONENTS)
    return ("**F. ViT-L components: what each part does** (SegF1, guided-filter versions, mean over categories; rule "
            "written before the run: docs/prereg_components_vitl.md; sources: " + srcs + ")\n\n"
            + md_table(pd.DataFrame(rows)) + "\n\nWhat each component adds when the other is already in (paired "
            "scene-bootstrap, 95% interval excludes 0 = significant):\n\n" + md_table(pd.DataFrame(gains)) + "\n")


def table_trust() -> str:
    out = []
    for ds, d in DATASETS.items():
        t = pd.read_csv(R / d["s22"] / "trust.csv")
        t = t[t.lighting.isin(["regular", "shift_all", "ALL"])]
        for c in ["jl_precision", "gt_share_in_jl", "gt_share_in_ci"]:
            t[c] = t[c].map(fmt)
        out.append(f"**{ds}** (source: {d['s22']}/trust.csv)\n\n{md_table(t)}\n")
    cl = pd.read_csv(R / "20261204-1035_clipping_stats" / "test_public_pct_clipped_near.csv")
    dc = pd.read_csv(R / "20261204-1035_clipping_stats" / "test_public_pct_defect_pixels_clipped_near.csv")
    out.append("**Clipped pixels (value <= 5 or >= 250 in any channel), % of all pixels, MVTec AD 2 test_public** "
               "(source: 20261204-1035_clipping_stats/test_public_pct_clipped_near.csv)\n\n" + md_table(cl.astype(object).fillna("–")) + "\n")
    out.append("**% of DEFECT pixels that are clipped** (source: .../test_public_pct_defect_pixels_clipped_near.csv)\n\n"
               + md_table(dc.astype(object).fillna("–")) + "\n")
    return "\n".join(out)


def table_image() -> str:
    s = pd.read_csv(R / "20261210-2154_image_level_vitl14" / "summary.csv")
    s = s[s.lighting.isin(["regular", "shift_all", "ALL"])]
    m = s.groupby(["method", "lighting"])[["auroc", "risk", "miss_rate", "false_reject_rate"]].mean().reset_index()
    for c in ["auroc", "risk", "miss_rate", "false_reject_rate"]:
        m[c] = m[c].map(fmt)
    return ("**MVTec AD 2 test_public, mean of 8 categories** (source: 20261210-2154_image_level_vitl14/summary.csv; "
            "rule fixed in docs/prereg_image_level.md; risk = wrong decisions among decided images)\n\n" + md_table(m)
            + "\n\n**Server ClassF1** (results/server_submissions.md): LR-B2 73.90 / 76.79, LR-Ours 60.84 / 65.97 "
              "(test_private / test_private_mixed).\n")


def table_runtime() -> str:
    counts = pd.read_csv(R / "manifest.csv", keep_default_na=False).groupby(["category", "split"]).size().unstack()
    done_pat = re.compile(r"(\w+) done: fit (\d+)s, predict (\d+)s, total (\d+)s \| peak VRAM ([\d.]+) GB")
    queue_done = {}                                   # run folder name -> its "done" line, from the queue logs
    for log in list(R.glob("*_log.txt")) + list(R.glob("*_stdout.txt")):
        current = None
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.search(r"run folder: .*[\\/](\S+)$", line)
            if m:
                current = m.group(1)
            d = done_pat.search(line)
            if d and current:
                queue_done.setdefault(current, d)
    rows = []
    for name, label in [("b2_vitl14", "B2"), ("b2_vitl14_relight_illumnorm", "ours (relit bank + norm)"),
                        ("b2_vitl14_relight_illumnorm_keep", "keep bank (needed by step 22)"),
                        ("b2_vitl14_trac", "TRAC-AD-style"), ("b2_vitl14_histmatch", "HistMatch"),
                        ("b2_vitl14_clahe", "CLAHE")]:
        fit = pred = ntest = ntrain = 0
        vram = 0.0
        ok = 0
        for c in MV:
            runs = sorted(p for p in R.glob(f"20*_{name}_{c}")          # exact run names only (not eval_/synthcal_)
                          if re.fullmatch(rf"\d{{8}}-\d{{4}}_{name}_{c}", p.name) and (p / "run.log").exists())
            if not runs:
                continue
            txt = (runs[-1] / "run.log").read_text(encoding="utf-8", errors="replace")
            done = done_pat.search(txt) or queue_done.get(runs[-1].name)   # some runs logged "done" only in the queue log
            if not done:
                continue
            ok += 1
            fit += int(done.group(2)); pred += int(done.group(3)); vram = max(vram, float(done.group(5)))
            ntrain += counts.loc[c, "train"]; ntest += counts.loc[c, "test_public"]   # image counts: manifest
        if ok:
            rows.append({"method": label, "categories": ok, "fit total (h)": f"{fit / 3600:.1f}",
                         "fit per train image (s)": f"{fit / ntrain:.1f}",
                         "predict per test image (s)": f"{pred / ntest:.1f}", "peak VRAM (GB)": f"{vram:.2f}"})
    return ("Source: run.log of each per-category run (results/2026*_<method>_<category>). Batch timings on the "
            "RTX 3050 Laptop (4 GB), ViT-L, include image loading and tiling; not the official MVTec runtime "
            "snippet. Step 22 needs both the ours and the keep run, plus CPU post-processing (gate, guided filter, "
            "verdicts; not timed). TRAC-AD-style 'fit' reuses B2's saved bank (kNN index + response basis only). "
            "Depth estimation for relighting (scripts/10, Depth Anything V2-Small) was cached separately and is not "
            "included. Fit time is paid once per category; 'predict' is the per-image cost at inspection time.\n\n"
            + md_table(pd.DataFrame(rows)) + "\n")


def main() -> None:
    out = make_run_dir("paper_tables", {"script": "scripts/29_paper_tables.py"})[0]
    t1, main_df = table_main()
    main_df.to_csv(out / "main_segf1.csv", index=False)
    t3, a = table_aupro()
    parts = [
        "# Paper tables (generated by scripts/29_paper_tables.py from saved result files; do not edit by hand)\n",
        "SegF1 = pixel F1 at the SuperADD threshold (P95 x 1.421 of held-out normal maps), pooled over images. "
        "'*' = paired 95% scene-bootstrap interval of (method - B2) excludes 0; '?' = no paired file. "
        "Backbone DINOv2 ViT-L/14 unless stated. Means are plain averages over categories.\n",
        "## 1. Main results: SegF1\n", t1,
        "## 2. Official server (hidden test sets)\n", table_server(),
        "## 3. AU-PRO@0.05, MVTec AD 2 test_public\n", t3,
        "## 4. Ablations\n", table_ablation(),
        "## 5. Trust\n", table_trust(),
        "## 6. Image level\n", table_image(),
        "## 7. Runtime and memory\n", table_runtime(),
    ]
    text = "\n".join(parts)
    (out / "paper_tables.md").write_text(text, encoding="utf-8")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "paper_tables.md").write_text(text, encoding="utf-8")
    print(f"written docs/paper_tables.md and {out}")


if __name__ == "__main__":
    main()
