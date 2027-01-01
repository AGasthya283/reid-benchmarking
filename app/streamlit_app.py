"""reid-benchmarking - Streamlit testing platform.

    streamlit run app/streamlit_app.py

Pages
  Leaderboard   benchmark results for every tracker x ReID run, speed, per-sequence view
  Video viewer  side-by-side playback of two runs on a sequence (ID colours, trails, ID switches vs GT)
  Live replay   a sequence streamed as a simulated camera feed, tracked online frame by frame
  Test bench    change tracker hyper-parameters / ReID model, re-run on chosen sequences, get
                HOTA / IDF1 / IDSW against GT in seconds, compared with the benchmark default
  Test videos   run the full detector -> ReID -> tracker chain on a simulated test video or an
                uploaded clip and download the annotated result
  Models        add detectors and ReID checkpoints by uploading their files

The sidebar has the pages in three groups, the benchmark data (dataset, detector, set of results) that every page
uses, and the status: outdated files, evaluated runs and embedding caches.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reidbench.cache import NO_REID, Cache  # noqa: E402
from reidbench.config import config_path, load_config, result_sets  # noqa: E402
from reidbench.data import load_sequences, write_eval_gt  # noqa: E402
from reidbench.detect import load_dets  # noqa: E402
from reidbench.gpu import GpuMonitor, cpu_name, resolve_device  # noqa: E402
from reidbench.runners import NEEDS_REID, RUNNERS, TRACKER_NAMES  # noqa: E402
from reidbench.viz import (by_frame, draw_frame, id_switch_frames, load_gt, load_mot,  # noqa: E402
                           render_sequence_video)

st.set_page_config(page_title="ReID Benchmark Lab", page_icon="🎯", layout="wide")

# categorical slots 1-8 (validated colour-blind-friendly palette), neutral grey for the no-ReID baseline
REID_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4"]
NONE_COLOR = "#8c8c86"


# ------------------------------------------------------------------------------------------ data
# not cached: a newly registered checkpoint shows up on the next rerun
try:
    CFG = load_config()
    DEFAULT_DATASET = CFG["dataset"]["name"]
    dataset = st.session_state.get("dataset")
    if dataset not in CFG["datasets"]:
        dataset = None
    if dataset is not None:
        CFG = load_config(dataset=dataset)
    if st.session_state.get("shown_dataset", CFG["dataset"]["name"]) != CFG["dataset"]["name"]:
        st.session_state.pop("detector", None)  # start with the default detector of the new dataset
    st.session_state["shown_dataset"] = CFG["dataset"]["name"]
    picked = st.session_state.get("detector")
    if picked not in CFG["detectors"]:
        st.session_state["detector"] = CFG["detector"]["name"]
    elif picked != CFG["detector"]["name"]:
        CFG = load_config(detector=picked, dataset=dataset)
except (OSError, ValueError, yaml.YAMLError) as e:
    st.error(f"Cannot load the config: {e}")
    st.stop()
DET = CFG["detector"]["name"]
DETECTORS = CFG["detectors"]
DATASET = CFG["dataset"]["name"]
OBJECT = CFG["dataset"].get("object", "person")
OTHER_DATASET = DATASET != DEFAULT_DATASET
CLI = (f"--dataset {DATASET} " if OTHER_DATASET else "") + f"--detector {DET}"  # options for the scripts
RESULTS_KEY = f"results_{DATASET}_{DET}" if OTHER_DATASET else f"results_{DET}"
RESULT_SETS = result_sets(CFG, ROOT)
RESULTS = st.session_state.get(RESULTS_KEY)  # the choice in the sidebar
if RESULTS not in RESULT_SETS:
    RESULTS = next(iter(RESULT_SETS))
RUN_DIR = RESULT_SETS[RESULTS]
CACHE = Cache(CFG, ROOT)
SPLIT_DIR = ROOT / CFG["dataset"]["split_dir"]
REID_KEYS = list(CFG["reid_models"])
TRACKERS = [t for t in CFG["trackers"] if t in RUNNERS]


def color_of(reid_names):
    """Config order first, so a model keeps its colour; names only found in old results come after."""
    keys = REID_KEYS + sorted(set(reid_names) - set(REID_KEYS) - {NO_REID})
    return {k: REID_COLORS[i % len(REID_COLORS)] for i, k in enumerate(keys)} | {NO_REID: NONE_COLOR}


@st.cache_resource
def _load_sequences(split_dir, names):
    return {s.name: s for s in load_sequences(split_dir, names)}


def sequences():
    if not SPLIT_DIR.is_dir():
        return {}
    return _load_sequences(str(SPLIT_DIR), CFG["dataset"].get("sequences"))


def have_sequences(images=False):
    """False, with a message saying what is missing, when the page cannot work."""
    seqs = sequences()
    if not seqs:
        st.info(f"No sequences found in `{CFG['dataset']['split_dir']}`. Get the dataset and convert it with `scripts/prepare_dataset.py` (see the README), or "
                "set `dataset.split_dir` in the config.")
    elif images and not all(s.frames for s in seqs.values()):
        st.info(f"This page shows video frames, but some sequences in `{CFG['dataset']['split_dir']}` have no images.")
    else:
        return True
    return False


def has_gt(seq_name):
    return (sequences()[seq_name].root / "gt" / "gt.txt").exists()


def gt_of(seq_name):
    return load_gt(sequences()[seq_name].root) if has_gt(seq_name) else np.zeros((0, 7))


def det_path(seq):
    return CACHE.dets(seq)


def emb_path(reid, seq):
    return CACHE.emb(reid, seq)


def gmc_path(seq):
    return CACHE.gmc(seq)


def dets_outdated(seq):
    return det_path(seq).exists() and not CACHE.dets_current(seq)


def cached_ready(seq, reid, cache=None):
    cache = cache or CACHE
    ok = cache.dets_current(seq) and cache.gmc(seq).exists()
    return ok and (reid == NO_REID or cache.emb_current(reid, seq))


def how_to_run():
    """The commands that make what a page is missing. The benchmark needs the detections first."""
    benchmark = f"`python scripts/run_benchmark.py {CLI}`"
    if sequences() and all(CACHE.dets_current(s) for s in sequences()):
        return f"Run {benchmark}."
    weights, first = weights_file(CFG["detector"]), ""
    if weights is not None and not weights.is_file():
        first = (f"The weights of `{DET}` are missing, so get them first: run `scripts/setup.sh` or use the "
                 "**Models** page. ")
    return f"{first}Run `python scripts/run_detection.py {CLI}` and then {benchmark}."


def suggest_detectors(names):
    if names:
        st.info(f"Ready to use here: {', '.join(f'`{d}`' for d in names)}. Pick one as **Detector** in the sidebar.")


def detectors_with_caches(seqs, reids):
    """Other detectors that a page can use now, for at least one of the sequences and ReID settings."""
    caches = {d: Cache({**CFG, "detector": spec}, ROOT) for d, spec in DETECTORS.items() if d != DET}
    return [d for d, cache in caches.items() if any(cached_ready(s, r, cache) for s in seqs for r in reids)]


def detectors_with_tracks():
    """Other detectors with tracks to show. The published results have scores only."""
    return [d for d, spec in DETECTORS.items() if d != DET and any(
        (run / "timing.json").exists() and (run / "data" / f"{s}.txt").exists()
        for folder in result_sets({**CFG, "detector": spec}, ROOT).values()
        for run in (folder / "trackers").glob("*__*") for s in sequences())]


@st.cache_data
def _load_dets(path, mtime):
    return load_dets(path)


def load_dets_c(seq):
    return _load_dets(str(det_path(seq)), det_path(seq).stat().st_mtime)


@st.cache_data(max_entries=8)
def _load_emb(path, mtime):  # mtime: reload after a model is re-embedded
    e = np.load(path).astype(np.float32)
    n = np.linalg.norm(e, axis=1, keepdims=True)
    return np.divide(e, n, out=np.zeros_like(e), where=n > 0)


def load_emb_c(reid, seq):
    if reid == NO_REID:
        return None
    p = emb_path(reid, seq)
    return _load_emb(str(p), p.stat().st_mtime)


def run_tags():
    d = RUN_DIR / "trackers"
    if not d.exists():
        return []
    hidden = outdated_runs()
    return sorted(p.name for p in d.iterdir() if (p / "timing.json").exists() and p.name not in hidden)


def outdated_runs():
    """Runs made with a model, detections or settings that have been replaced since."""
    dirs = sorted((RUN_DIR / "trackers").glob("*__*"))
    return [d.name for d in dirs if CACHE.run_outdated(d, list(sequences()))]


def metrics():
    hidden = outdated_runs()
    p = RUN_DIR / "metrics.json"
    return {t: m for t, m in (json.loads(p.read_text()) if p.exists() else {}).items() if t not in hidden}


def speed():
    p = RUN_DIR / "speed.json"
    if not p.exists():
        return None
    sp = json.loads(p.read_text())
    # same rules as the report: not from another computer, and not of a replaced detector
    if sp.get("cpu") != cpu_name() and any((RUN_DIR / "trackers").glob("*/inputs.json")):
        return None
    made, now = sp.get("detector_fingerprint"), CACHE.det_fingerprint()
    if made and now and made != now:
        return None
    # leave out speeds measured with another checkpoint of the same name (older files do not say)
    sp["reid"] = {k: v for k, v in sp["reid"].items() if k not in REID_KEYS or not (v or {}).get("fingerprint")
                  or CACHE.fingerprint(k) in (None, v["fingerprint"])}
    return sp


def tag_label(tag):
    tr, reid = tag.split("__", 1)
    return f"{TRACKER_NAMES.get(tr, tr)} + {reid}"


def reid_options(include_none=True):
    return REID_KEYS + ([NO_REID] if include_none else [])


# -------------------------------------------------------------------------------------- page layout
# sidebar groups: {heading: {page: icon}}
PAGE_GROUPS = {
    "Results": {"Leaderboard": ":material/leaderboard:", "Video viewer": ":material/compare:"},
    "Try it out": {"Live replay": ":material/play_circle:", "Test bench": ":material/tune:",
                   "Test videos": ":material/movie:"},
    "Setup": {"Models": ":material/deployed_code:"},
}
PAGE_ICONS = {page: icon for group in PAGE_GROUPS.values() for page, icon in group.items()}


def page_title(name):
    st.title(f"{PAGE_ICONS[name]} {name}")


def page_style():
    """Only looks: without these rules the sidebar is a plain list of radio buttons that works the same."""
    nav = ".st-key-page [role=radiogroup]"
    text = "[data-testid=stMarkdownContainer]"
    rules = [
        "[data-testid=stMainBlockContainer] {padding-top: 3.5rem}",
        "[data-testid=stMainBlockContainer] h1 {font-size: 2rem}",
        "[data-testid=stMainBlockContainer] h3 {font-size: 1.35rem}",
        f".st-key-page, .st-key-page > div, {nav} {{width: 100%}}",
        f"{nav} {{gap: 2px}}",
        f"{nav} > * {{width: 100%; position: relative}}",
        f"{nav} label {{width: 100%; margin: 0; padding: 6px 10px; border-radius: 8px}}",
        # the round button, in the markup of newer and of older Streamlit versions; never the page name
        f"{nav} div:has(+ {text}), {nav} > label > div:first-child:not(:has({text})) {{display: none}}",
        f"{nav} label:hover {{background: #8882}}",
        f"{nav} label:has(input:checked) {{background: #2a78d62e}}",
        f"{nav} label:has(input:checked) p {{font-weight: 600}}",
        f"{nav} label:has(input:focus-visible) {{outline: 2px solid #2a78d6}}",
    ]
    first = 1
    for heading, pages in PAGE_GROUPS.items():
        item = f"{nav} > :nth-child({first})"
        rules.append(f"{item} {{margin-top: {'1.4rem' if first == 1 else '2.1rem'}}}")
        rules.append(f"{item}::before {{content: '{heading}'; position: absolute; top: -1.4rem; left: 2px; "
                     "font-size: .8rem; font-weight: 600; opacity: .7}")
        first += len(pages)
    st.html("<style>" + "\n".join(rules) + "</style>")


# ----------------------------------------------------------------------------------- leaderboard
def page_leaderboard():
    page_title("Leaderboard")
    ds, seqs = CFG["dataset"], sequences()
    data = (f"{len(seqs)} sequences, {sum(s.length for s in seqs.values())} frames" if seqs
            else "dataset not on this machine")
    st.caption(f"{ds['name']} ({ds.get('benchmark', 'MOT17')} rules, {data}) · detector `{DET}` · "
               f"{', '.join(ds.get('eval_classes') or ['pedestrian'])} class · online results (no interpolation)")
    m = metrics()
    if not m:
        st.info(f"No `metrics.json` in `results/{RUN_DIR.name}` yet. {how_to_run()} "
                "Pages that only need the caches work as soon as those exist.")
        others = [d for d, spec in DETECTORS.items()
                  if d != DET and any((p / "metrics.json").exists()
                                      for p in result_sets({**CFG, "detector": spec}, ROOT).values())]
        if others:
            st.info(f"Results exist for: {', '.join(f'`{d}`' for d in others)}. Pick one as **Detector** in the "
                    "sidebar.")
        return
    rows = []
    for tag, per in m.items():
        tr, reid = tag.split("__", 1)
        c = per["COMBINED_SEQ"]
        rows.append({"Tracker": TRACKER_NAMES.get(tr, tr), "ReID": reid, **{k: c[k] for k in
                     ["HOTA", "AssA", "IDF1", "IDP", "IDR", "IDSW", "DetA", "MOTA", "MOTP", "FP", "FN"] if k in c}})
    df = pd.DataFrame(rows)
    sp = speed()
    if sp:
        df["ReID ms/crop"] = df["ReID"].map(lambda r: (sp["reid"].get(r) or {}).get("ms_per_crop_bs32") or np.nan)

    best = df.loc[df["HOTA"].idxmax()]
    c1, c2, c3, c4 = (c.container(border=True) for c in st.columns(4))
    c1.metric("Best HOTA", f"{best['HOTA']:.2f}", help=f"{best['Tracker']} + {best['ReID']}")
    c1.caption(f"{best['Tracker']} + `{best['ReID']}`")
    bi = df.loc[df["IDF1"].idxmax()]
    c2.metric("Best IDF1", f"{bi['IDF1']:.2f}")
    c2.caption(f"{bi['Tracker']} + `{bi['ReID']}`")
    bs = df.loc[df["IDSW"].idxmin()]
    c3.metric("Fewest ID switches", int(bs["IDSW"]))
    c3.caption(f"{bs['Tracker']} + `{bs['ReID']}`")
    c4.metric("Runs evaluated", len(df))
    c4.caption(f"{df['Tracker'].nunique()} trackers ×  \n{df['ReID'].nunique()} ReID settings")

    import altair as alt

    tabs = st.tabs(["All runs", "Per sequence"] + (["Speed"] if sp else []))
    with tabs[0]:
        metric = st.segmented_control("Metric", [k for k in ["HOTA", "AssA", "IDF1", "IDP", "IDR", "IDSW", "MOTA", "MOTP"]
                                                 if k in df], default="HOTA") or "HOTA"
        colors = color_of(df["ReID"])
        order = [k for k in colors if k in set(df["ReID"])]
        chart = (alt.Chart(df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=18)
                 .encode(x=alt.X("ReID:N", sort=order, title=None, axis=alt.Axis(labels=False, ticks=False)),
                         y=alt.Y(f"{metric}:Q", title=metric, scale=alt.Scale(zero=metric != "HOTA")),
                         color=alt.Color("ReID:N", scale=alt.Scale(domain=order, range=[colors[k] for k in order]),
                                         legend=alt.Legend(orient="top", title=None)),
                         column=alt.Column("Tracker:N", title=None, sort=list(TRACKER_NAMES.values()),
                                           header=alt.Header(labelFontSize=13, labelOrient="bottom")),
                         tooltip=["Tracker", "ReID", alt.Tooltip(f"{metric}:Q", format=".2f"),
                                  alt.Tooltip("IDF1:Q", format=".2f"), "IDSW"])
                 .properties(width=170, height=280)
                 .configure_view(stroke=None).configure_axis(gridColor="#8882", domain=False))
        st.altair_chart(chart)

        st.subheader("All runs")
        st.dataframe(df.sort_values(["Tracker", "HOTA"], ascending=[True, False]), hide_index=True,
                     column_config={k: st.column_config.NumberColumn(format="%.2f") for k in
                                    ["HOTA", "AssA", "IDF1", "IDP", "IDR", "DetA", "MOTA", "MOTP", "ReID ms/crop"]})

    with tabs[1]:
        st.subheader("Per sequence")
        seq_rows = []
        for tag, per in m.items():
            tr, reid = tag.split("__", 1)
            for s, v in per.items():
                if s != "COMBINED_SEQ":
                    seq_rows.append({"run": f"{TRACKER_NAMES.get(tr, tr)} + {reid}", "sequence": s, "HOTA": v["HOTA"],
                                     "IDF1": v["IDF1"], "IDSW": v["IDSW"]})
        sdf = pd.DataFrame(seq_rows)
        pm = st.segmented_control("Per-sequence metric", ["HOTA", "IDF1", "IDSW"], default="HOTA", key="psm")
        pm = pm or "HOTA"
        piv = sdf.pivot(index="run", columns="sequence", values=pm)
        st.dataframe(piv.style.format("{:.1f}" if pm != "IDSW" else "{:.0f}")
                     .background_gradient(cmap="Blues" if pm != "IDSW" else "Oranges", axis=0))
    if sp:
        with tabs[2]:
            speed_section(sp)


def speed_section(sp):
    device = sp.get("device")
    label = f"{device} ({sp['gpu_name']})" if device == "cuda" and sp.get("gpu_name") else device
    st.subheader(f"Speed (isolated, {label or 'CPU'})")  # files without "device" were measured on CPU
    det = sp.get("detector_s_per_frame")
    st.caption(f"{sp.get('threads', '?')} threads" + (f" · detector {det:.2f} s/frame" if det is not None else ""))
    rows = {}
    for name, entry in sp["reid"].items():
        row = {k.replace("_", " "): v for k, v in (entry or {}).items() if k != "gpu"}
        gpu = (entry or {}).get("gpu")
        if gpu:
            row |= {"GPU util %": gpu.get("util_mean"), "peak VRAM MB": gpu.get("vram_peak_mb")}
        rows[name] = row
    df = pd.DataFrame.from_dict(rows, orient="index").apply(pd.to_numeric, errors="coerce")
    st.dataframe(df, column_config={c: st.column_config.NumberColumn(format="%.1f") for c in df.columns})
    if any((e or {}).get("gpu") for e in sp["reid"].values()):
        st.caption("GPU figures are for the whole GPU, so they include any other process using it.")


# ---------------------------------------------------------------------------------- video viewer
def frame_image(seq_name, f, tracks_by_f, sw, gt_by_f, show_gt, title, trail):
    s = sequences()[seq_name]
    img = s.image(f)
    trails = None
    if trail:
        trails = {}
        for ff in range(max(1, f - trail), f + 1):
            for r in tracks_by_f.get(ff, []):
                trails.setdefault(int(r[1]), []).append((r[2] + r[4] / 2, r[3] + r[5]))
        alive = {int(r[1]) for r in tracks_by_f.get(f, [])}
        trails = {k: v for k, v in trails.items() if k in alive}
    im = draw_frame(img, tracks_by_f.get(f), gt_by_f.get(f) if show_gt else None, switched=sw.get(f),
                    title=title, trails=trails)
    return im[:, :, ::-1]


@st.cache_data(max_entries=16)
def _load_tracks(path, mtime):
    return load_mot(path)


def tracks_path(tag, seq):
    return RUN_DIR / "trackers" / tag / "data" / f"{seq}.txt"


def run_tracks(tag, seq):
    p = tracks_path(tag, seq)
    return _load_tracks(str(p), p.stat().st_mtime)


def page_viewer():
    page_title("Video viewer")
    ready = {s: [t for t in run_tags() if tracks_path(t, s).exists()] for s in sequences()}
    ready = {s: tags for s, tags in ready.items() if tags}
    if not have_sequences(images=True):
        return
    if not ready:
        st.info(f"No tracking results on disk yet. {how_to_run()}")
        suggest_detectors(detectors_with_tracks())
        return
    settings = st.container(border=True)
    c = settings.columns([1, 2, 2])
    seq = c[0].selectbox("Sequence", list(ready))
    tags = ready[seq]
    a = c[1].selectbox("Run A", tags, format_func=tag_label, index=0)
    b = c[2].selectbox("Run B", tags, format_func=tag_label, index=min(1, len(tags) - 1))
    o = settings.columns(3)
    show_gt = o[0].toggle("Show GT boxes", False)
    trail = o[1].slider("Trail (frames)", 0, 60, 20)
    mode = o[2].radio("Mode", ["Scrub frames", "Render MP4"], horizontal=True)
    s = sequences()[seq]
    gt = gt_of(seq)
    gt_by = by_frame(gt)
    runs = {}
    for t in (a, b):
        tr = run_tracks(t, seq)
        runs[t] = (by_frame(tr), id_switch_frames(tr, gt), len(np.unique(tr[:, 1])) if len(tr) else 0)
    st.caption("Red boxes = display-time ID switch vs GT (the GT identity under the box was last covered by "
               "another track id). The benchmark IDSW counts come from `reidbench/metrics`.")
    if mode == "Scrub frames":
        f = st.slider("Frame", 1, s.length, 1)
        cols = st.columns(2)
        for col, t in zip(cols, (a, b)):
            tb, sw, nid = runs[t]
            col.image(frame_image(seq, f, tb, sw, gt_by, show_gt, tag_label(t), trail), use_container_width=True)
            n_sw = sum(len(v) for k, v in sw.items() if k <= f)
            col.caption(f"{nid} track ids in sequence · {n_sw} display ID switches up to frame {f}")
    else:
        cols = st.columns(2)
        for col, t in zip(cols, (a, b)):
            out = RUN_DIR / "videos" / t / f"{seq}.mp4"
            if not out.exists() or out.stat().st_mtime < tracks_path(t, seq).stat().st_mtime:
                with col:
                    bar = st.progress(0.0, text=f"Rendering {tag_label(t)} ...")
                    render_sequence_video(s, out, tracks=run_tracks(t, seq), gt=gt, title=tag_label(t), scale=0.5,
                                          show_gt=show_gt, trail_len=trail, progress=lambda p: bar.progress(p))
                    bar.empty()
            col.video(str(out))
            col.caption(tag_label(t))


# ----------------------------------------------------------------------------------- live replay
def page_live():
    page_title("Live replay")
    st.caption("A benchmark sequence is streamed as a simulated camera feed and tracked online, frame by "
               "frame, from the cached detections / embeddings / camera motion (identical to the benchmark run). "
               "For the full live chain including the detector, use **Test videos**.")
    if not have_sequences(images=True):
        return
    settings = st.container(border=True)
    c = settings.columns(4)
    seq = c[0].selectbox("Sequence", list(sequences()))
    tracker = c[1].selectbox("Tracker", TRACKERS, format_func=TRACKER_NAMES.get)
    reids = [r for r in reid_options(tracker not in NEEDS_REID) if cached_ready(seq, r)]
    if not reids:
        st.warning("No detection / embedding / camera-motion caches for this sequence yet. "
                   + how_to_run())
        suggest_detectors(detectors_with_caches([seq], reid_options(tracker not in NEEDS_REID)))
        return
    reid = c[2].selectbox("ReID", reids)
    speedup = c[3].select_slider("Playback", [0.25, 0.5, 1.0, 2.0, 4.0, "max"], value=1.0)
    o = settings.columns(4)
    show_dets = o[0].toggle("Show detections", False)
    show_gt = o[1].toggle("Show GT", False)
    trail = o[2].slider("Trail", 0, 60, 30)
    start_f = o[3].number_input("Start frame", 1, sequences()[seq].length, 1)
    go = st.button("Start stream", type="primary", icon=":material/play_arrow:")
    view = st.empty()
    stats = st.empty()
    if not go:
        view.image(sequences()[seq].image(int(start_f))[:, :, ::-1], use_container_width=True,
                   caption="press Start - the stream restarts on every change")
        return
    from reidbench.online import CachedSource, OnlineTracker

    s = sequences()[seq]
    src = CachedSource(load_dets_c(seq), load_emb_c(reid, seq), np.load(gmc_path(seq)))
    trk = OnlineTracker(tracker, CFG["trackers"][tracker], s, src, reid != NO_REID, CFG["output_filter"])
    gt_by = by_frame(gt_of(seq))
    hist, ids_seen, t_trk = {}, set(), []
    period = None if speedup == "max" else 1.0 / (s.fps * float(speedup))
    t_next = time.perf_counter()
    for f in range(1, s.length + 1):
        rows, std, t = trk.step(f)
        t_trk.append(t["tracker_ms"])
        if f < start_f:
            continue
        for r in rows:
            hist.setdefault(int(r[1]), []).append((r[2] + r[4] / 2, r[3] + r[5]))
            hist[int(r[1])] = hist[int(r[1])][-max(trail, 1):]
            ids_seen.add(int(r[1]))
        alive = {int(r[1]) for r in rows}
        im = draw_frame(s.image(f), rows, gt_by.get(f) if show_gt else None,
                        dets=std if show_dets else None,
                        trails={k: v for k, v in hist.items() if k in alive} if trail else None,
                        title=f"{seq} #{f}  {TRACKER_NAMES[tracker]} + {reid}")
        if period:
            t_next += period
            time.sleep(max(0.0, t_next - time.perf_counter()))
        view.image(im[:, :, ::-1], use_container_width=True)
        stats.markdown(f"**frame** {f}/{s.length} · **active tracks** {len(rows)} · **ids so far** "
                       f"{len(ids_seen)} · **detections** {len(std)} · **association** "
                       f"{np.mean(t_trk[-30:]):.1f} ms/frame")
    st.success("Stream finished.")


# ------------------------------------------------------------------------------------ test bench
PARAM_SPECS = {  # (min, max, step) for the sliders; anything else in the config is shown read-only
    "deepocsort": {"det_thresh": (0.1, 0.9, 0.05), "iou_threshold": (0.05, 0.6, 0.05),
                   "w_association_emb": (0.0, 1.5, 0.05), "alpha_fixed_emb": (0.5, 1.0, 0.01),
                   "aw_param": (0.0, 1.0, 0.05), "inertia": (0.0, 0.5, 0.05), "max_age": (5, 120, 5),
                   "min_hits": (1, 6, 1)},
    "tracktrack": {"det_thr": (0.1, 0.9, 0.05), "init_thr": (0.1, 0.95, 0.05), "match_thr": (0.3, 0.95, 0.05),
                   "penalty_p": (0.0, 0.5, 0.05), "penalty_q": (0.0, 0.8, 0.05), "tai_thr": (0.2, 0.9, 0.05),
                   "max_time_lost_s": (0.5, 5.0, 0.5)},
    "fasttracker": {"track_thresh": (0.1, 0.9, 0.05), "match_thresh": (0.3, 0.95, 0.05),
                    "track_buffer": (5, 120, 5), "proximity_thresh": (0.1, 0.9, 0.05),
                    "appearance_thresh": (0.05, 0.6, 0.05), "init_iou_suppress": (0.3, 0.95, 0.05)},
}


def evaluate_rows(results: dict, seq_names: list) -> dict:
    """results: {seq: [mot lines]} -> metrics per seq + combined."""
    from reidbench.evaluate import evaluate

    work = Path(tempfile.mkdtemp(prefix="bench_", dir=ROOT / "cache"))
    try:
        seqs = [sequences()[s] for s in seq_names]
        seqmap = write_eval_gt(seqs, work / "gt")
        d = work / "trk" / "bench" / "data"
        d.mkdir(parents=True)
        for s, rows in results.items():
            (d / f"{s}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        return evaluate(work / "gt", seqmap, work / "trk", ["bench"], threads=1,
                        benchmark=CFG["dataset"].get("benchmark", "MOT17"))["bench"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def page_bench():
    from reidbench.runners import run_sequence

    page_title("Test bench")
    st.caption("Re-run any tracker × ReID combination with your own hyper-parameters on the cached "
               "detections/embeddings and score it against GT. Association-only, so a full sequence takes seconds.")
    if not have_sequences():
        return
    scored = [s for s in sequences() if has_gt(s)]
    c = st.container(border=True).columns([1, 1, 2])
    tracker = c[0].selectbox("Tracker", TRACKERS, format_func=TRACKER_NAMES.get, key="bt")
    opts = reid_options(tracker not in NEEDS_REID)
    ready = [r for r in opts if any(cached_ready(s, r) for s in scored)]
    if not ready:
        st.warning("No ReID setting has caches and ground truth ready for this tracker yet. "
                   + how_to_run())
        suggest_detectors(detectors_with_caches(scored, opts))
        return
    reid = c[1].selectbox("ReID", ready, key="br",
                          help="only settings whose detections/embeddings are cached are listed")
    avail = [s for s in scored if cached_ready(s, reid)]
    seq_sel = c[2].multiselect("Sequences", avail, default=avail[:2])
    base = CFG["trackers"][tracker]
    with st.expander("Hyper-parameters", expanded=True):
        cols = st.columns(4)
        params = dict(base)
        for i, (k, (lo, hi, step)) in enumerate(PARAM_SPECS[tracker].items()):
            v = base[k]
            if isinstance(step, int) and isinstance(v, int):
                params[k] = cols[i % 4].slider(k, lo, hi, v, step, key=f"{tracker}_{k}")
            else:
                params[k] = cols[i % 4].slider(k, float(lo), float(hi), float(v), float(step), key=f"{tracker}_{k}")
        changed = {k: v for k, v in params.items() if v != base[k]}
        st.caption("Changed from benchmark default: " + (", ".join(f"`{k}`={v}" for k, v in changed.items())
                                                         or "nothing"))
    if not seq_sel:
        st.warning("Pick at least one sequence with ready caches.")
        return
    if not st.button("Run & evaluate", type="primary", icon=":material/play_arrow:"):
        return

    def run(p):
        res, secs, frames = {}, 0.0, 0
        for sname in seq_sel:
            s = sequences()[sname]
            rows, t = run_sequence(tracker, p, s, load_dets_c(sname), load_emb_c(reid, sname),
                                   np.load(gmc_path(sname)), CFG["output_filter"])
            res[sname], secs, frames = rows, secs + t, frames + s.length
        return res, frames / max(secs, 1e-9)

    with st.spinner("Tracking + evaluation ..."):
        res_new, fps_new = run(params)
        m_new = evaluate_rows(res_new, seq_sel)
        if changed:
            res_def, _ = run(base)
            m_def = evaluate_rows(res_def, seq_sel)
        else:
            m_def = m_new
    keys = ["HOTA", "AssA", "IDF1", "IDP", "IDR", "IDSW", "DetA", "MOTA", "MOTP"]
    cols = st.columns(5) + st.columns(5)
    for col, k in zip(cols, keys):
        n, d = m_new["COMBINED_SEQ"][k], m_def["COMBINED_SEQ"][k]
        delta = n - d
        col.metric(k, f"{n:.2f}" if k != "IDSW" else int(n),
                   delta=(f"{delta:+.2f}" if k != "IDSW" else f"{int(delta):+d}") if changed else None,
                   delta_color="inverse" if k == "IDSW" else "normal")
    st.caption(f"Association speed {fps_new:.0f} FPS · deltas vs the benchmark default parameters on the same "
               "sequences")
    df = pd.DataFrame({s: {k: v[k] for k in keys} for s, v in m_new.items()}).T
    st.dataframe(df, column_config={k: st.column_config.NumberColumn(format="%.2f") for k in keys if k != "IDSW"})
    st.session_state["bench_last"] = {"tracker": tracker, "reid": reid, "params": params, "metrics": m_new}
    st.download_button("Download parameters (YAML)", yaml.safe_dump({"trackers": {tracker: params}}),
                       file_name=f"{tracker}_params.yaml")


# ----------------------------------------------------------------------------------- test videos
def weights_file(spec):
    """The weight file of a model entry, or None when the entry has none."""
    return ROOT / spec["weights"] if spec.get("weights") else None


def file_stamp(path):
    """Changes when the file is replaced, so that it is loaded again."""
    if path is None:
        return None
    info = path.stat()
    return info.st_mtime_ns, info.st_size


def missing_weights(label, spec):
    """True, with a message, when the model's file is not on this computer."""
    path = weights_file(spec)
    if path is None or path.is_file():
        return False
    st.warning(f"{label}: weights `{spec['weights']}` not found. Run `scripts/setup.sh` or upload a file on the "
               "**Models** page.")
    return True


@st.cache_resource(max_entries=2)
def get_detector(path, stamp):
    from reidbench.detect import load_detector

    return load_detector(path, trusted=True)  # configured detectors were accepted when they were added


@st.cache_resource(max_entries=2)  # few entries: each one may hold GPU memory
def get_embedder(reid, spec, threads, device, stamp):
    from reidbench.reid.backends import build_embedder

    return build_embedder(spec, threads=threads, name=reid, device=device)


GPU_NOTE = "whole GPU, so other processes are included"


def gpu_live(sample):
    if not sample:
        return ""
    parts = [f"**GPU** {sample['util']:.0f}%" if sample.get("util") is not None else None,
             f"**VRAM** {sample['vram_mb']:.0f} MB" if sample.get("vram_mb") is not None else None,
             f"**power** {sample['power_w']:.0f} W" if sample.get("power_w") is not None else None]
    return "".join(f" · {p}" for p in parts if p)


def gpu_report(g):
    if not g:
        st.caption("No GPU usage was sampled (`nvidia-smi` unavailable or the run was too short).")
        return
    st.subheader("GPU usage")
    c = st.columns(4)
    fmt = lambda v, f: "n/a" if v is None else f.format(v)  # noqa: E731
    c[0].metric("Utilisation mean / max", f"{fmt(g['util_mean'], '{:.0f}')} / {fmt(g['util_max'], '{:.0f}')} %")
    c[1].metric("Peak VRAM", fmt(g["vram_peak_mb"], "{:.0f} MB"),
                help=f"of {fmt(g['vram_total_mb'], '{:.0f}')} MB, {fmt(g['vram_start_mb'], '{:.0f}')} MB at the start")
    c[2].metric("Mean power", fmt(g["power_mean_w"], "{:.0f} W"))
    c[3].metric("Max temperature", fmt(g["temp_max_c"], "{:.0f} °C"))
    st.caption(f"{g['name']}, {g['samples']} samples; {GPU_NOTE}.")


def page_videos():
    from reidbench.online import LiveSource, OnlineTracker, VideoSequence
    from reidbench.viz import H264Writer

    page_title("Test videos")
    try:
        device = resolve_device(CFG["device"])
    except (RuntimeError, ValueError) as e:
        st.error(f"Config `device: {CFG['device']}`: {e}")
        return
    st.caption("Full live chain on a video: detector → ReID → camera-motion → tracker, every frame. "
               "Use a simulated test video (dataset sequences encoded as camera feeds, `scripts/make_videos.py --raw`) "
               f"or upload your own clip. Device: **{device}**.")
    vids = sorted((ROOT / "data" / "videos").glob("*.mp4"))
    settings = st.container(border=True)
    src = settings.radio("Source", ["Simulated test video", "Upload"], horizontal=True)
    path = None
    if src == "Simulated test video":
        if not vids:
            settings.info("No simulated test videos yet - run `python scripts/make_videos.py --raw`.")
        else:
            path = settings.selectbox("Video", vids, format_func=lambda p: p.name)
    else:
        up = settings.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv", "webm"])
        if up is not None:
            h = hashlib.sha1(up.getvalue()).hexdigest()[:12]
            path = ROOT / "cache" / "uploads" / f"{h}{Path(up.name).suffix.lower()}"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(up.getvalue())
    det = CFG["detector"]
    c = settings.columns(4)
    tracker = c[0].selectbox("Tracker", TRACKERS, format_func=TRACKER_NAMES.get, key="vt")
    reid = c[1].selectbox("ReID", reid_options(tracker not in NEEDS_REID), key="vr")
    # an ONNX file may have a fixed size, which would silently replace any other choice
    sizes = {det["imgsz"]} if str(det.get("weights")).lower().endswith(".onnx") else {320, 640, 960, 1280, det["imgsz"]}
    imgsz = c[2].selectbox("Detector size", sorted(sizes), index=sorted(sizes).index(det["imgsz"]), key=f"imgsz_{DET}")
    max_frames = c[3].number_input("Max frames", 10, 3000, 150, 10)
    settings.caption(f"Detector `{DET}` (change it in the sidebar)")
    if reid is None:
        st.warning(f"{TRACKER_NAMES[tracker]} needs a ReID model and none is registered.")
        return
    if not det.get("weights"):
        st.warning(f"Detector `{DET}` has no `weights` entry in the config.")
        return
    missing = missing_weights(f"Detector `{DET}`", det)
    if reid != NO_REID:
        missing = missing_weights(f"ReID `{reid}`", CFG["reid_models"][reid]) or missing
    if not st.button("Run tracking", type="primary", icon=":material/play_arrow:") or path is None or missing:
        return
    seq = VideoSequence.from_file(path, max_frames=int(max_frames))
    try:
        weights = weights_file(det)
        detector = get_detector(str(weights), file_stamp(weights))
        embedder = None
        if reid != NO_REID:
            spec = CFG["reid_models"][reid]
            embedder = get_embedder(reid, spec, CFG.get("threads"), device, file_stamp(weights_file(spec)))
    except Exception as e:  # missing package or weights, unsupported checkpoint, out of GPU memory
        st.error(f"Could not load the models: {type(e).__name__}: {e}")
        return
    live = LiveSource(detector,
                      dict(imgsz=imgsz, conf=det["conf"], iou=det["nms_loose"], classes=list(det.get("classes", [0])),
                           max_det=1000, agnostic_nms=True, device=device),
                      embedder, std_iou=det["nms_std"])
    reid_device = embedder.device if embedder else None
    st.caption(f"Detector on **{device}**" + (f" · ReID on **{reid_device}**" if embedder else " · no ReID"))
    trk = OnlineTracker(tracker, CFG["trackers"][tracker], seq, live, reid != NO_REID, CFG["output_filter"])
    of_object = "" if OBJECT == "person" else f"_{OBJECT}"
    out = ROOT / "cache" / "video_runs" / f"{path.stem}__{tracker}__{reid}__{DET}_{imgsz}{of_object}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    W, H = seq.width // 2 * 2, seq.height // 2 * 2
    wr = H264Writer(out, seq.fps, W, H)
    view, bar, stat = st.empty(), st.progress(0.0), st.empty()
    timings, hist, ids, all_rows = [], {}, set(), []
    monitor = GpuMonitor() if "cuda" in (device, reid_device) else None
    try:
        with monitor or contextlib.nullcontext():
            for f in range(1, seq.length + 1):
                img = seq.image(f)
                rows, std, t = trk.step(f, img)
                timings.append(t)
                all_rows.append(rows)
                for r in rows:
                    hist.setdefault(int(r[1]), []).append((r[2] + r[4] / 2, r[3] + r[5]))
                    hist[int(r[1])] = hist[int(r[1])][-30:]
                    ids.add(int(r[1]))
                alive = {int(r[1]) for r in rows}
                im = draw_frame(img, rows, trails={k: v for k, v in hist.items() if k in alive},
                                title=f"{seq.name} #{f}  {TRACKER_NAMES[tracker]} + {reid}")
                wr.write(cv2_resize(im, W, H))
                if f % 3 == 1 or f == seq.length:
                    view.image(im[:, :, ::-1], use_container_width=True)
                bar.progress(f / seq.length, text=f"frame {f}/{seq.length}")
                tm = pd.DataFrame(timings[-20:]).mean()
                stat.markdown(" · ".join(f"**{k.replace('_ms', '')}** {v:.0f} ms" for k, v in tm.items()) +
                              f" · **tracks** {len(rows)} · **ids** {len(ids)}" +
                              gpu_live(monitor.latest if monitor else None))
    finally:
        wr.close()
    bar.empty()
    tm = pd.DataFrame(timings).mean()
    st.success(f"Done: {seq.length} frames, {len(ids)} identities, "
               f"{1000 / tm.sum():.2f} FPS end-to-end (detector on {device}"
               + (f", ReID on {reid_device})." if embedder else ")."))
    if monitor:
        gpu_report(monitor.summary())
    st.video(str(out))
    rows = np.concatenate(all_rows) if all_rows else np.zeros((0, 7))
    mot = "\n".join(f"{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.3f},-1,-1,-1"
                    for r in rows)
    d1, d2 = st.columns(2)
    d1.download_button("Download annotated MP4", out.read_bytes(), file_name=out.name, mime="video/mp4")
    d2.download_button("Download tracks (MOT txt)", mot, file_name=f"{out.stem}.txt")


def cv2_resize(im, W, H):
    import cv2

    return im if (im.shape[1], im.shape[0]) == (W, H) else cv2.resize(im, (W, H))


# ---------------------------------------------------------------------------------------- models
REID_TYPES = {"Auto": None, "ONNX": "onnx", "TorchScript": "torchscript", "torchreid architecture": "torchreid"}


def model_table(models, folder):
    added = config_path().parent / folder
    rows = []
    for name, spec in models.items():
        path = weights_file(spec)
        rows.append({"Name": name, "Source": "added" if (added / f"{name}.yaml").is_file() else "built-in",
                     "Weights": "not needed" if path is None else "present" if path.is_file() else "missing"})
    st.dataframe(pd.DataFrame(rows, columns=["Name", "Source", "Weights"]), hide_index=True)


def upload_form(kind, types):
    """The fields both uploads share. Returns (name, file, replace, may the file run code, trusted)."""
    from reidbench import register

    name = st.text_input("Name", key=f"{kind}_name", help="letters, digits, '_' and '-'").strip()
    up = st.file_uploader("File", type=types, key=f"{kind}_file")
    st.caption("Only upload models from sources you trust.")
    # only the suffix of the browser's file name is used
    runs_code = up is not None and register.may_run_code(Path("upload" + Path(up.name).suffix))
    trusted = False
    if runs_code:
        # keyed on the content, so another file has to be trusted again
        digest = hashlib.sha256(up.getvalue()).hexdigest()[:12]
        trusted = st.checkbox("I trust this file: loading it can run code on this computer",
                              key=f"{kind}_trust_{digest}")
    replace = st.checkbox("Replace existing", key=f"{kind}_replace",
                          help="replace an added model of the same name; built-in names cannot be replaced")
    return name, up, replace, runs_code, trusted


def add_model(kind, name, up, refused, register_model):
    """Save the upload and register it; on failure the saved file is removed again."""
    from reidbench import register

    if not name or up is None:
        st.error("Give a name and choose a file.")
        return
    if refused:
        st.error("Tick the trust box to load this file, or upload an ONNX file.")
        return
    before = set((register.UPLOAD_DIR / kind).glob("*"))  # the same file may already be in use
    path = None
    try:
        with st.spinner("Loading and checking the model ..."):
            path = register.save_upload(name, up.name, up.getvalue(), kind)
            result = register_model(path)
    except Exception as e:  # any error from a user's file: show it, keep the page working
        used = [weights_file(spec) for spec in [*DETECTORS.values(), *CFG["reid_models"].values()]]
        if path is not None and path not in before and path not in used:
            path.unlink(missing_ok=True)
        st.error(f"Could not add the model: {type(e).__name__}: {e}")
        return
    st.cache_resource.clear()
    st.cache_data.clear()
    st.session_state["added"] = (kind, name, result)
    st.rerun()  # so that the sidebar and the tables list it


def added_report(kind):
    added = st.session_state.get("added")
    if added and added[0] == kind:
        del st.session_state["added"]
        st.success(f"Added `{added[1]}`.")
        if kind == "detector" and added[1] not in DETECTORS:
            st.info(f"It found no {OBJECT} class, so it is only listed for datasets of: "
                    f"{', '.join(added[2]['spec']['classes'])}.")
        st.json(json.dumps(added[2], default=str))


def detector_part():
    from reidbench import register

    st.subheader("Detector")
    model_table(DETECTORS, "detectors")
    added_report("detector")
    name, up, replace, runs_code, trusted = upload_form("detector", ["pt", "onnx"])
    c = st.columns(2)
    imgsz = c[0].number_input("Image size", 160, 1920, 640, 32, key="detector_imgsz")
    ids = c[1].text_input(f"{OBJECT.capitalize()} class number (optional)", key="detector_classes",
                          help=f"only needed when the model has no class called {OBJECT}, e.g. 0 or 0, 1")
    if st.button("Add detector", key="detector_add", type="primary", icon=":material/add:"):
        def run(path):
            classes = [int(x) for x in ids.replace(",", " ").split()] or None
            return register.register_detector(name, path, imgsz=int(imgsz), classes=classes, obj=OBJECT,
                                              device=CFG["device"], force=replace, trusted=trusted)

        add_model("detector", name, up, runs_code and not trusted, run)


def reid_part():
    from reidbench import register

    st.subheader("ReID")
    model_table(CFG["reid_models"], "checkpoints")
    added_report("reid")
    name, up, replace, runs_code, trusted = upload_form("reid", ["onnx", "pt", "pth", "torchscript"])
    c = st.columns(3)
    backend = REID_TYPES[c[0].selectbox("Type", list(REID_TYPES), key="reid_type")]
    normalise = c[1].selectbox("Normalisation", ["ImageNet", "none"], key="reid_norm")
    order = c[2].selectbox("Channel order", ["RGB", "BGR"], key="reid_order")
    arch = None
    if backend == "torchreid":
        arch = st.text_input("Architecture", key="reid_arch", placeholder="osnet_x1_0").strip() or None
    c = st.columns(2)
    h = c[0].number_input("Input height", 16, 1024, None, key="reid_h", placeholder="default")
    w = c[1].number_input("Input width", 16, 1024, None, key="reid_w", placeholder="default")
    if st.button("Add ReID model", key="reid_add", type="primary", icon=":material/add:"):
        def run(path):
            if (h is None) != (w is None):
                raise ValueError("give both input height and width, or neither")
            none = normalise == "none"
            return register.register_reid(name, path, backend=backend, arch=arch,
                                          input_hw=None if h is None else [int(h), int(w)],
                                          mean=[0.0] * 3 if none else None, std=[1.0] * 3 if none else None,
                                          rgb=order == "RGB", device=CFG["device"], force=replace)

        add_model("reid", name, up, runs_code and not trusted, run)


def page_models():
    page_title("Models")
    st.caption("Detectors and ReID checkpoints for the dataset chosen in the sidebar. People, cars and boats are found by the "
               "detector's class names. Preprocessing cannot be read from a ReID file: it must "
               "match training, or the features will be poor without any error.")
    tabs = st.tabs(["Detector", "ReID", "Benchmark"])
    with tabs[0]:
        detector_part()
    with tabs[1]:
        reid_part()
    with tabs[2]:
        benchmark_part()


def benchmark_part():
    st.subheader("Benchmark")
    chosen = st.multiselect("ReID models", reid_options(), key="bench_reids", placeholder="all")
    only = f" --reid {' '.join(chosen)}" if chosen else ""
    st.caption(f"Run these to benchmark detector `{DET}` (change it in the sidebar):")
    st.code(f"python scripts/run_detection.py {CLI}\n"
            f"python scripts/run_benchmark.py {CLI}{only}", language="bash")


# ------------------------------------------------------------------------------------------- main
PAGES = {"Leaderboard": page_leaderboard, "Video viewer": page_viewer, "Live replay": page_live,
         "Test bench": page_bench, "Test videos": page_videos, "Models": page_models}


def sidebar():
    """Page, data and status. Returns the chosen page."""
    st.header(":material/center_focus_strong: ReID Benchmark Lab")
    page = st.radio("Page", list(PAGES), key="page", label_visibility="collapsed",
                    format_func=lambda p: f"{PAGE_ICONS[p]} {p}")
    with st.container(border=True):
        st.markdown("**Benchmark data**", help="used by every page")
        if len(CFG["datasets"]) > 1:
            st.selectbox("Dataset", list(CFG["datasets"]), key="dataset",
                         format_func=lambda d: f"{d} ({CFG['datasets'][d].get('object', 'person')})")
        st.selectbox("Detector", list(DETECTORS), key="detector")
        if len(RESULT_SETS) > 1:
            st.selectbox("Results", list(RESULT_SETS), key=RESULTS_KEY, format_func=lambda x: x or "main",
                         help="results saved with --label are listed under that name; speeds may come from other "
                              "computers")
    sidebar_status()
    return page


def sidebar_status():
    seqs, hidden = sequences(), outdated_runs()
    if any(dets_outdated(s) for s in seqs):
        st.warning("The detections of this detector are outdated (its file or settings changed), and so may be "
                   "its results. Run `run_detection.py` and `run_benchmark.py` in `scripts/` with "
                   f"`{CLI}` again.")
    if hidden:
        label = f" --label {RESULTS}" if RESULTS else ""
        st.warning(f"Hidden outdated runs: {', '.join(f'`{t}`' for t in hidden)}. A model, its settings or "
                   f"the detections changed since. Run "
                   f"`python scripts/run_benchmark.py {CLI}{label}` again.")
    st.caption(f"Dataset `{DATASET}` · detector `{DET}`  \nEvaluated runs: {len(metrics())}")
    if not seqs:
        st.caption("Dataset not found on this machine.")
        return
    n_ready = {r: sum(cached_ready(s, r) for s in seqs) for r in REID_KEYS}
    complete = sum(n == len(seqs) for n in n_ready.values())
    with st.expander(f"Embedding caches: {complete} of {len(n_ready)} ready"):
        st.caption("Sequences with saved ReID features, per model")
        st.caption("  \n".join(f"`{r}` {n}/{len(seqs)}" for r, n in n_ready.items()))


page_style()
with st.sidebar:
    page = sidebar()
PAGES[page]()
