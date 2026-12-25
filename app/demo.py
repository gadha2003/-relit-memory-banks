"""Demo app (Gradio, runs only on this computer): the same photo judged by the baseline and by our method.

Start: app\run_demo.bat, then open http://127.0.0.1:7860
The page only collects the inputs and draws the outputs; all judging is in app/engine.py.
"""
from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")        # nothing leaves this computer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.engine import CATEGORIES, NAMES, ROOT, Inspector, draw_b2, draw_ours, to_view  # noqa: E402
from app.lighting import apply_lighting  # noqa: E402
from src.data.io import load_image, load_mask  # noqa: E402
from src.run_utils import get_data_root  # noqa: E402

DATA = get_data_root()
MAN = pd.read_csv(ROOT / "results" / "manifest.csv", keep_default_na=False)
TEST = MAN[MAN.split == "test_public"]
SIZE = MAN.groupby("category")[["width", "height", "channels"]].first()
INSPECTOR, LOCK = Inspector(), threading.Lock()
RESULTS: OrderedDict = OrderedDict()                              # last few results, so going back is instant
LIGHT_NAMES = {"regular": "Regular", "overexposed": "Overexposed", "underexposed": "Underexposed",
               "shift_1": "Shifted light 1", "shift_2": "Shifted light 2", "shift_3": "Shifted light 3"}


# ---------- inputs ----------
def scenes(cat: str) -> list[tuple[str, str]]:
    d = TEST[TEST.category == cat][["label", "scene_id"]].drop_duplicates().sort_values(["label", "scene_id"])
    return [(f"{'Defective' if l == 'bad' else 'Good'} part {int(s)}", f"{l}:{int(s)}") for l, s in d.values]


def lightings(cat: str, scene: str) -> list[tuple[str, str]]:
    label, sid = scene.split(":")
    have = set(TEST[(TEST.category == cat) & (TEST.label == label) & (TEST.scene_id == int(sid))].lighting)
    return [(n, k) for k, n in LIGHT_NAMES.items() if k in have] + [(k, k) for k in sorted(have - set(LIGHT_NAMES))]


def pick_category(cat: str):
    s = scenes(cat)
    li = lightings(cat, s[0][1])
    return gr.update(choices=s, value=s[0][1]), gr.update(choices=li, value=li[0][1]), None


def pick_scene(cat: str, scene: str, light: str):
    li = lightings(cat, scene)
    return gr.update(choices=li, value=light if light in [v for _, v in li] else li[0][1])


def base_image(cat: str, scene: str, light: str, upload: str | None) -> tuple[np.ndarray, np.ndarray | None]:
    """(image, true defect mask or None). An uploaded photo replaces the dataset photo."""
    if upload:
        img = load_image(upload)
        if img.ndim == 3:
            img = img[..., :3]
        if SIZE.loc[cat, "channels"] == 1 and img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif SIZE.loc[cat, "channels"] == 3 and img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        w, h = int(SIZE.loc[cat, "width"]), int(SIZE.loc[cat, "height"])
        if abs(img.shape[1] / img.shape[0] / (w / h) - 1) > 0.05:
            raise gr.Error(f"This photo has the wrong shape for '{cat}'. Expected about {w} x {h} pixels.")
        return (img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)), None
    label, sid = scene.split(":")
    r = TEST[(TEST.category == cat) & (TEST.label == label) & (TEST.scene_id == int(sid)) & (TEST.lighting == light)].iloc[0]
    return load_image(DATA / r.image_path), load_mask(DATA / r.mask_path) if r.mask_path else None


def preview(cat, scene, light, upload, *sliders):
    """Only the photo with the simulated light (instant); the detector runs when Inspect is pressed."""
    return to_view(apply_lighting(base_image(cat, scene, light, upload)[0], *sliders))


# ---------- outputs ----------
def banner(title: str, decision: str, score: float) -> str:
    css = {"Accept": "ok", "Reject": "no", "Retake photo": "redo"}[decision]
    return (f"<div class='banner {css}'><span>{title}</span><b>{decision}</b>"
            f"<small>image score {score:.2f} (Reject above 1.00)</small></div>")


def summary(res) -> str:
    n = {v: sum(r.verdict == v for r in res.regions) for v in NAMES}
    gate = (f"{res.share_relit:.0%} of the patches matched a relit copy better than an original photo "
            f"(limit {res.tau_s:.0%})")
    light = f"**Strong lighting change:** {gate}, so the relit memory bank was used." if res.routed else \
        f"**No strong lighting change:** {gate}, so the bank that keeps all original patches was used."
    note = ("\n\nThe part is still accepted: its strongest region is no more unusual than the most unusual good part "
            "kept aside during training. The map marks regions more readily than the whole-part decision rejects."
            if n["defect"] and res.decision == "Accept" else "")
    return (f"{light}\n\n**Regions:** {n['defect']} real defect, {n['just_lighting']} just lighting, "
            f"{n['cannot_inspect']} cannot inspect. Click one in our picture, or choose its number, to see why.{note}")


def inspect(cat, scene, light, upload, show_truth, *sliders, progress=gr.Progress()):
    key = (cat, scene, light, upload, sliders)
    image, truth = base_image(cat, scene, light, upload)
    with LOCK:                                                    # one image at a time: 4 GB GPU
        if INSPECTOR.category != cat:
            progress(0.05, desc=f"Loading the memory banks for {cat} (under a minute)")
            INSPECTOR.load(cat)
        if key not in RESULTS:
            progress(0.4, desc="Inspecting the photo (about half a minute)")
            RESULTS[key] = INSPECTOR.inspect(apply_lighting(image, *sliders))
            while len(RESULTS) > 12:
                RESULTS.popitem(last=False)
    res = RESULTS[key]
    ids = [(f"{i + 1}: {NAMES[r.verdict]}", i) for i, r in enumerate(res.regions)]
    first = max(range(len(ids)), key=lambda i: (res.regions[i].verdict == "defect", res.regions[i].score)) if ids else None
    return ((cat, key), *views(res, truth, show_truth), banner("Baseline (B2)", res.b2_decision, res.b2_score),
            banner("Our method", res.decision, res.score), summary(res), gr.update(choices=ids, value=first),
            *explain((cat, key), first))


def clear():
    """The inputs changed: remove the old verdicts, so they can never be read as belonging to the new photo."""
    return (None, None, None, "", "", "Press Inspect to judge this photo.", gr.update(choices=[], value=None),
            None, None, None, "")


def views(res, truth, show_truth):
    t = truth if show_truth else None
    return draw_b2(res, t), draw_ours(res, t)


def redraw(state, show_truth):
    if not state or state[1] not in RESULTS:
        return gr.update(), gr.update()
    cat, scene, light, upload, _ = state[1]
    return views(RESULTS[state[1]], base_image(cat, scene, light, upload)[1], show_truth)


def explain(state, i):
    """Evidence for one region: three crops and the rule that gave the verdict."""
    empty = (None, None, None, "Nothing suspicious was found in this photo.")
    if i is None or not state or state[1] not in RESULTS:
        return empty
    res = RESULTS[state[1]]
    r = res.regions[int(i)]
    with LOCK:
        if INSPECTOR.category != state[0]:
            INSPECTOR.load(state[0])
        ev = INSPECTOR.evidence(res, r)
    why = {"cannot_inspect": f"{r.dark:.0%} of this region is black, so the camera saw nothing there (limit 50%). "
                             "The method does not guess.",
           "just_lighting": "It looks unusual, but every part of it is close enough to a relit normal patch "
                            f"(distance {r.relit_score:.3f}, below the limit 1). The light explains it.",
           "defect": f"Even relit normal patches do not explain it (distance {r.relit_score:.3f}, limit 1)."}[r.verdict]
    text = (f"### Region {int(i) + 1}: {NAMES[r.verdict]}\n{why}\n\n"
            f"| Measure | Value | Limit |\n|---|---|---|\n| Anomaly score | {r.score:.3f} | 1.00 |\n"
            f"| Distance to relit normal patches | {r.relit_score:.3f} | 1.00 |\n| Black pixels | {r.dark:.0%} | 50% |")
    return ev["test"], ev["original"], ev["relit"], text


def click(state, evt: gr.SelectData):
    """Region under the mouse in our picture (nothing changes when the click misses every region)."""
    if not state or state[1] not in RESULTS:
        return gr.update()
    res = RESULTS[state[1]]
    view_w = to_view(res.image).shape[1]
    s = res.labels.shape[1] / view_w
    x, y = int(evt.index[0] * s), int(evt.index[1] * s)
    win = res.labels[max(0, y - 6):y + 7, max(0, x - 6):x + 7]    # small tolerance for thin regions
    hit = win[win > 0]
    return int(np.bincount(hit).argmax()) - 1 if hit.size else gr.update()


# ---------- page ----------
CSS = """
.gradio-container {max-width: 1500px !important}
h1 {color: #0F2A5C}
.banner {padding: 10px 16px; border-radius: 6px; color: #fff; display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap}
.banner b {font-size: 24px; color: #fff} .banner small {opacity: .95; color: #fff} .banner span {color: #fff}
.ok {background: #1F5FBF} .no {background: #B3261E} .redo {background: #555E6E}
.key span {display: inline-block; width: 14px; height: 14px; margin: 0 6px 0 16px; vertical-align: -2px}
"""
KEY = ("<div class='key'><span style='background:#D62728;margin-left:0'></span>Real defect"
       "<span style='background:#F5C400'></span>Just lighting<span style='background:#878787'></span>Cannot inspect"
       "<span style='background:#fff;border:3px solid #006EFF'></span>True defect (dataset label)</div>")


def build() -> gr.Blocks:
    cat0 = "walnuts"
    sc0 = scenes(cat0)
    with gr.Blocks(title="Seeing Defects, Not Lighting") as page:
        state = gr.State(None)
        gr.Markdown("# Seeing Defects, Not Lighting\nThe same photo, judged by a strong baseline and by our method. "
                    "Both learned only from good parts.")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                cat = gr.Dropdown(CATEGORIES, value=cat0, label="Product")
                scene = gr.Dropdown(sc0, value=sc0[0][1], label="Part")
                light = gr.Radio(lightings(cat0, sc0[0][1]), value="regular", label="Real lighting (dataset photos)")
                with gr.Accordion("Simulated lighting", open=True):
                    exposure = gr.Slider(0.2, 3.0, 1.0, step=0.05, label="Exposure")
                    gamma = gr.Slider(0.4, 2.5, 1.0, step=0.05, label="Gamma (above 1 = darker mid-tones)")
                    glare = gr.Slider(0, 255, 0, step=5, label="Glare strength")
                    glare_x = gr.Slider(0, 1, 0.5, step=0.02, label="Glare position, left to right")
                    glare_y = gr.Slider(0, 1, 0.5, step=0.02, label="Glare position, top to bottom")
                    reset = gr.Button("Reset simulated lighting", size="sm")
                with gr.Accordion("Use your own photo", open=False):
                    upload = gr.Image(type="filepath", image_mode=None, sources=["upload"], label="Photo of this product")
            with gr.Column(scale=3):
                shown = gr.Image(preview(cat0, sc0[0][1], "regular", None, 1.0, 1.0, 0, 0.5, 0.5), label="Photo to inspect",
                                 interactive=False, height=360, buttons=["fullscreen"])
                with gr.Row():
                    go = gr.Button("Inspect", variant="primary", scale=3)
                    truth = gr.Checkbox(True, label="Show the true defect outline", scale=1)
                gr.HTML(KEY)
                with gr.Row():
                    with gr.Column():
                        b2_banner = gr.HTML()
                        b2_view = gr.Image(label="Baseline (B2)", interactive=False, buttons=["fullscreen"])
                    with gr.Column():
                        our_banner = gr.HTML()
                        our_view = gr.Image(label="Our method (click a region)", interactive=False, buttons=["fullscreen"])
                info = gr.Markdown("Press Inspect to judge this photo.")
                region = gr.Dropdown([], label="Region", interactive=True)
                with gr.Row():
                    ev_test = gr.Image(label="This region", interactive=False, height=240, buttons=[])
                    ev_orig = gr.Image(label="Closest normal patch (original light)", interactive=False, height=240, buttons=[])
                    ev_relit = gr.Image(label="Source of the closest relit patch", interactive=False, height=240, buttons=[])
                ev_text = gr.Markdown()

        sliders = [exposure, gamma, glare, glare_x, glare_y]
        source = [cat, scene, light, upload]
        evidence = [ev_test, ev_orig, ev_relit, ev_text]
        cat.input(pick_category, cat, [scene, light, upload])
        scene.input(pick_scene, [cat, scene, light], light)
        reset.click(lambda: (1.0, 1.0, 0, 0.5, 0.5), None, sliders)
        gr.on([c.change for c in source + sliders], preview, source + sliders, shown, show_progress="hidden",
              trigger_mode="always_last")
        outputs = [state, b2_view, our_view, b2_banner, our_banner, info, region] + evidence
        gr.on([c.change for c in source + sliders], clear, None, outputs, show_progress="hidden")
        go.click(inspect, source + [truth] + sliders, outputs,
                 concurrency_limit=1, show_progress_on=[our_view])
        truth.change(redraw, [state, truth], [b2_view, our_view])
        region.input(explain, [state, region], evidence)
        our_view.select(click, state, region).then(explain, [state, region], evidence)
    return page


if __name__ == "__main__":
    build().queue().launch(server_name="127.0.0.1", server_port=7860, share=False, css=CSS, footer_links=[],
                           theme=gr.themes.Default(primary_hue="blue", font=["Segoe UI", "Arial", "sans-serif"],
                                                   font_mono=["Consolas", "monospace"]))
