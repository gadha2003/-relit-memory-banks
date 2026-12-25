"""The lighting check: a plug-in on top of the B2 detector that gives every suspicious region a verdict.

For one test image:
  1. Host detector: anomaly map + the nearest normal bank entry of every token.
     Candidate regions = connected components of the binarised map (SuperADD threshold).
     If there are none, nothing else is done (fast path).
  2. Retrieve + align: for a grid of tokens over the whole image (and every token inside
     a candidate region) take the nearest normal patch's crop from the RAW training
     image, and shift it by up to +-radius px to best match the test crop (ZNCC).
  3. Clipping mask: pixels clipped in test or reference are excluded from every fit.
  4. Photometric fit per patch: gain + offset per channel.
  5. Smooth illumination field: robust low-order polynomial fit of gain and offset over
     the grid patches. Per patch we then measure
        d_dev = how far its own fit is from the field (in units of the field's spread),
        d_res = mismatch with the reference AFTER the field's correction (relative to a typical patch).
     Optional (rescore): undo the field on the whole image and run the detector again;
        d_rescore = max anomaly score in the region after correction / threshold.
  6. Verdict per region:
        cannot_inspect  if a large share of the region is clipped AND the field says that
                        clipping is what this lighting would do anyway (or the reference is
                        clipped too) -> the true appearance is unknowable;
        just_lighting   if the region agrees with the field (small d_dev and d_res, and,
                        with rescore, it is no longer anomalous after correction) and has no
                        clipping that lighting cannot explain;
        defect          otherwise (the safe default).
     Clipping that lighting does NOT explain (test saturated where the field predicts a
     normal value) counts as evidence FOR a defect: sheet_metal defects are often saturated.
  7. Output map: defect regions unchanged; just_lighting and cannot_inspect regions are
     suppressed below the threshold (cannot_inspect = "normal" for the server, project plan
     rule 5), and an abstention mask is returned separately for the trust evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.baselines.postprocess import binarize
from src.verify.align import align_references, extract_crops
from src.verify.field import SmoothField
from src.verify.geometry import ReferenceStore, to_verify_res, token_centers
from src.verify.photometric import fit_gain_offset

VERDICTS = ("defect", "just_lighting", "cannot_inspect")


def decide_verdict(g: dict, tau_dev: float, tau_res: float, tau_clip: float, tau_rescore: float = 1.0) -> str:
    """The verdict rule, in one place (used by the pipeline AND by threshold tuning).

    g: region features d_dev, d_res, d_rescore (nan if rescoring is off), clip_explained, clip_unexplained.
    tau_rescore: after undoing the fitted lighting, the region's peak score must fall below
    tau_rescore x threshold (1.0 = just below the threshold; smaller = stricter).
    """
    if g["clip_explained"] >= tau_clip:
        return "cannot_inspect"
    rescore_ok = np.isnan(g["d_rescore"]) or g["d_rescore"] < tau_rescore
    if g["d_dev"] <= tau_dev and g["d_res"] <= tau_res and g["clip_unexplained"] < tau_clip and rescore_ok:
        return "just_lighting"
    return "defect"


@dataclass
class CheckResult:
    amap: np.ndarray                     # host anomaly map (map resolution)
    final_map: np.ndarray                # after the lighting check
    abstain: np.ndarray                  # bool, cannot_inspect regions (map resolution)
    labels: np.ndarray                   # int region labels of the candidate mask (0 = background)
    regions: list[dict] = field(default_factory=list)
    rescored_map: np.ndarray | None = None
    unusable: np.ndarray | None = None   # bool, map resolution: cells where comparison is impossible


def _gather_shifted(windows: np.ndarray, shift: np.ndarray, radius: int, s: int) -> np.ndarray:
    n = windows.shape[0]
    rows = np.arange(n)[:, None, None]
    oy = (radius + shift[:, 0])[:, None, None] + np.arange(s)[None, :, None]
    ox = (radius + shift[:, 1])[:, None, None] + np.arange(s)[None, None, :]
    return windows[rows, oy, ox]


class LightingCheck:
    def __init__(self, detector, store: ReferenceStore, cfg: dict):
        self.det, self.store, self.cfg = detector, store, cfg

    # ---------- patch level ----------
    def _patch_fits(self, tv: np.ndarray, tclip: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                    nn: np.ndarray, src: np.ndarray, hw_full: tuple[int, int], grid: tuple[int, int]) -> dict:
        """Retrieve, align and fit every requested token. Returns per-patch arrays."""
        c = self.cfg
        f, s, r = c["verify_downscale"], c["crop_px"], c["align_radius"]
        centers = token_centers(*hw_full, *grid, rows, cols, f)
        test = extract_crops(tv, centers, s)                                 # N x s x s x C
        tclipc = extract_crops(tclip, centers, s)                            # N x s x s
        ref_src = src[nn[rows, cols]]                                        # N x 3 (img, row, col)
        rh, rw = self.store.full_hw
        ref_centers = token_centers(rh, rw, *grid, ref_src[:, 1], ref_src[:, 2], f)
        n, C = len(rows), tv.shape[2]
        windows = np.zeros((n, s + 2 * r, s + 2 * r, C), np.float32)
        rclipw = np.zeros((n, s + 2 * r, s + 2 * r), bool)
        for img_idx in np.unique(ref_src[:, 0]):                             # one reference image at a time
            sel = np.flatnonzero(ref_src[:, 0] == img_idx)
            windows[sel] = extract_crops(self.store.images[img_idx], ref_centers[sel], s + 2 * r)
            rclipw[sel] = extract_crops(self.store.clips[img_idx], ref_centers[sel], s + 2 * r)
        aligned, zncc, shift = align_references(test, windows, r)
        rclip = _gather_shifted(rclipw, shift, r, s)
        valid = ~(tclipc | rclip).reshape(n, -1)
        fit = fit_gain_offset(aligned.reshape(n, -1, C), test.reshape(n, -1, C), valid, c["shrink_eps"],
                              gain_bounds=tuple(c["gain_bounds"]), offset_bounds=tuple(c["offset_bounds"]))
        return {"centers": centers, "test": test, "aligned": aligned, "tclip": tclipc, "rclip": rclip,
                "valid": valid, "zncc": zncc, **fit}

    # ---------- image level ----------
    def run(self, image: np.ndarray, rescore: bool | None = None) -> CheckResult:
        c = self.cfg
        rescore = c["rescore"] if rescore is None else rescore
        T = self.det.threshold
        amap, nns = self.det.predict(image, return_nn=True)
        binary = binarize(amap, T, c["closing_radius"], c["closing_angles"], c["closing_lower_factor"],
                          c["binary_erosion"])
        n_lab, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
        res = CheckResult(amap=amap, final_map=amap.copy(), abstain=np.zeros_like(binary), labels=labels)
        if n_lab <= 1:
            return res                                                       # no candidates: nothing to check

        h, w = image.shape[:2]
        f, ds = c["verify_downscale"], c["eval_downscale"]
        tv, tclip = to_verify_res(image, f, c["clip_low"], c["clip_high"])
        nn = nns[c["retrieval_layer"]].numpy()
        src = self.det.banks[c["retrieval_layer"]].source.numpy()
        gh, gw = nn.shape

        # Which tokens: a regular grid (for the field) + every token whose centre is in a candidate region.
        R, Cc = np.mgrid[0:gh, 0:gw]
        R, Cc = R.ravel(), Cc.ravel()
        cen_map = token_centers(h, w, gh, gw, R, Cc, ds)
        lab_of_tok = labels[np.clip(cen_map[:, 0].astype(int), 0, labels.shape[0] - 1),
                            np.clip(cen_map[:, 1].astype(int), 0, labels.shape[1] - 1)]
        on_grid = (R % c["field_stride"] == 0) & (Cc % c["field_stride"] == 0)
        for k in range(1, n_lab):                                            # tiny region without a token centre
            if not (lab_of_tok == k).any():
                ys, xs = np.nonzero(labels == k)
                d = (cen_map[:, 0] - ys.mean()) ** 2 + (cen_map[:, 1] - xs.mean()) ** 2
                lab_of_tok[np.argmin(np.where(lab_of_tok == 0, d, np.inf))] = k
        use = on_grid | (lab_of_tok > 0)
        P = self._patch_fits(tv, tclip, R[use], Cc[use], nn, src, (h, w), (gh, gw))
        tok_lab, tok_grid = lab_of_tok[use], on_grid[use]

        # Smooth field from the grid patches, weighted by fit quality.
        wts = np.clip(P["zncc"], 0, 1) * P["valid_frac"] * tok_grid
        hw_v = tv.shape[:2]
        gf = SmoothField(c["field_degree"]).fit(P["centers"], P["gain"], wts, hw_v)
        of = SmoothField(c["field_degree"]).fit(P["centers"], P["offset"], wts, hw_v)
        G, O = gf.predict(P["centers"]), of.predict(P["centers"])
        G = np.clip(G, c["gain_bounds"][0], c["gain_bounds"][1])
        z = np.sqrt((((P["gain"] - G) / gf.sigma) ** 2 + ((P["offset"] - O) / (of.sigma + 1.0)) ** 2).mean(1))
        corrected = (P["test"] - O[:, None, None, :]) / G[:, None, None, :]
        err = np.abs(corrected - P["aligned"]).mean(-1).reshape(len(z), -1)
        err = np.where(P["valid"], err, np.nan)
        with np.errstate(all="ignore"):
            d_res_patch = np.nanmedian(err, 1)
        d_res_patch = np.where(np.isnan(d_res_patch), np.inf, d_res_patch)   # no usable pixel = no evidence
        good = (wts > 0) & np.isfinite(d_res_patch)
        r_typ = np.median(d_res_patch[good]) + 1e-6 if good.any() else 1.0

        if rescore:
            Gfull = cv2.resize(gf.predict_grid(*hw_v).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            Ofull = cv2.resize(of.predict_grid(*hw_v).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            Gfull = np.clip(Gfull, c["gain_bounds"][0], c["gain_bounds"][1])
            img = image.astype(np.float32)
            if img.ndim == 2:
                img = img[..., None]
            Gfull = Gfull.reshape(h, w, -1); Ofull = Ofull.reshape(h, w, -1)
            relit = np.clip((img - Ofull) / Gfull, 0, 255).astype(np.uint8)
            res.rescored_map = self.det.predict(relit[..., 0] if image.ndim == 2 else relit)

        # Which pixels can be compared at all? Per fitted token, the share of its crop that is
        #   explained-unusable = reference clipped (its true look is unknown), or test clipped where the
        #                        field predicts saturation anyway (lighting accounts for it);
        #   unexplained        = test clipped although the field predicts a normal value (defect evidence).
        margin, lo, hi = c["clip_explain_margin"], c["clip_low"], c["clip_high"]
        pred = G[:, None, None, :] * P["aligned"] + O[:, None, None, :]
        pred_sat = ((pred >= hi - margin) | (pred <= lo + margin)).any(-1)
        explained = P["rclip"] | (P["tclip"] & pred_sat)
        tok_expl = explained.reshape(len(z), -1).mean(1)
        tok_unexpl = (P["tclip"] & ~explained).reshape(len(z), -1).mean(1)
        # Abstention is decided per TOKEN CELL, not per region: only the parts of a region where
        # comparison is impossible become "cannot inspect"; the rest of the region is still judged.
        unusable_grid = np.zeros((gh, gw), bool)
        unusable_grid[R[use], Cc[use]] = tok_expl >= c["tau_clip"]
        res.unusable = cv2.resize(unusable_grid.astype(np.uint8), (labels.shape[1], labels.shape[0]),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)

        for k in range(1, n_lab):
            rmask = labels == k
            t_all = np.flatnonzero(tok_lab == k)
            t = t_all[tok_expl[t_all] < c["tau_clip"]]                      # usable tokens of this region
            ci_part = rmask & res.unusable
            judged = rmask & ~res.unusable
            if len(t) == 0 or not judged.any():                              # nothing comparable left
                ci_part, judged = rmask, np.zeros_like(rmask)
                feats = {"d_dev": np.nan, "d_res": np.nan, "d_rescore": np.nan, "clip_explained": 1.0,
                         "clip_unexplained": float(np.mean(tok_unexpl[t_all]))}
                verdict = "cannot_inspect"
            else:
                feats = {"d_dev": float(np.median(z[t])), "d_res": float(np.median(d_res_patch[t]) / r_typ),
                         "d_rescore": float(res.rescored_map[judged].max() / T) if rescore else float("nan"),
                         "clip_explained": float(np.mean(tok_expl[t])),
                         "clip_unexplained": float(np.mean(tok_unexpl[t]))}
                verdict = decide_verdict(feats, c["tau_dev"], c["tau_res"], c["tau_clip"], c.get("tau_rescore", 1.0))
            ys, xs = np.nonzero(rmask)
            tt = t if len(t) else t_all
            res.regions.append({
                "region": k, "area_px_map": int(rmask.sum()), "cannot_inspect_px_map": int(ci_part.sum()),
                "y0": int(ys.min()), "x0": int(xs.min()), "y1": int(ys.max()), "x1": int(xs.max()),
                "n_tokens": len(t_all), "n_usable_tokens": len(t),
                "max_score_over_T": float(amap[rmask].max() / T), **feats,
                "region_gain": float(np.median(P["gain"][tt])), "region_offset": float(np.median(P["offset"][tt])),
                "field_gain": float(np.median(G[tt])), "field_offset": float(np.median(O[tt])),
                "zncc": float(np.median(P["zncc"][tt])), "verdict": verdict})
            # Suppress (below threshold) what is not a defect: the judged part if just_lighting,
            # and the cannot_inspect part always ("normal" for the server; abstention kept separately).
            sup = ci_part | (judged if verdict == "just_lighting" else np.zeros_like(judged))
            if verdict == "cannot_inspect":
                sup = rmask
            if sup.any():
                if rescore:
                    res.final_map[sup] = np.minimum(amap[sup], res.rescored_map[sup])
                peak = res.final_map[sup].max()
                if peak >= T * c["suppress_to"]:
                    res.final_map[sup] *= T * c["suppress_to"] / peak
            res.abstain |= ci_part
        return res
