"""Convert SeaDronesSee, KITTI Tracking and TrafficMOT to the MOT layout that the benchmark reads.

``<out>/<sequence>/{seqinfo.ini, gt/gt.txt, img1/}``. The images are linked, not copied, so the source folder has to
stay where it is. Ground-truth classes: 1 the object to track, 2 neither rewarded nor punished, 3 an area to ignore.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2

TARGET, NEUTRAL, IGNORE_AREA = 1, 2, 3
EXTRA_ID = 1_000_000  # ids of boxes that belong to no track
MAX_MISSING = 10  # KITTI itself lacks four images of sequence 0001; more means an incomplete copy


def _write_sequence(out: Path, name: str, images: list, rows: list, fps: float, size: tuple | None = None) -> None:
    """``rows``: (frame from 1, id, x, y, w, h, class)."""
    img_dir, ext = out / name / "img1", images[0].suffix
    img_dir.mkdir(parents=True, exist_ok=True)
    # Written last: a folder without it is not a sequence, so an interrupted conversion is never used.
    ini = out / name / "seqinfo.ini"
    ini.unlink(missing_ok=True)
    (out / name / "gt").mkdir(exist_ok=True)
    for old in img_dir.iterdir():
        if not old.is_symlink():
            raise ValueError(f"{old} was not made by this script; choose another output folder")
        old.unlink()
    for i, image in enumerate(images, 1):
        (img_dir / f"{i:06d}{ext}").symlink_to(image.resolve())
    if size is None:
        first = cv2.imread(str(images[0]))
        if first is None:
            raise ValueError(f"{images[0]} cannot be read as an image")
        height, width = first.shape[:2]
    else:
        width, height = size
    (out / name / "gt" / "gt.txt").write_text("".join(
        f"{f},{i},{x:g},{y:g},{w:g},{h:g},{int(c == TARGET)},{c},1\n" for f, i, x, y, w, h, c in sorted(rows)))
    ini.write_text(
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate={fps:g}\nseqLength={len(images)}\nimWidth={width}\n"
        f"imHeight={height}\nimExt={ext}\n")


def _check_images(images: list) -> None:
    bad = [p for p in images if not p.is_file() or p.stat().st_size == 0]
    if bad:
        raise FileNotFoundError(f"{len(bad)} of {len(images)} images are missing or empty, e.g. {bad[0]}: "
                                "is the dataset still being copied?")


def convert_seadronessee(source, out, split: str = "val", category: str = "boat", fps: float = 30) -> list[str]:
    """``source`` holds ``annotations/instances_<split>_objects_in_water.json`` and ``Compressed/<split>/*.jpg``.
    Returns one line per sequence."""
    source, out = Path(source), Path(out)
    file = source / "annotations" / f"instances_{split}_objects_in_water.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    if not data.get("annotations"):
        raise ValueError(f"{file.name} has no annotations, so this split cannot be scored")
    wanted = [c["id"] for c in data["categories"] if c["name"] == category]
    if not wanted:
        raise ValueError(f"no class {category!r} in {file.name}: "
                         f"{', '.join(c['name'] for c in data['categories'])}")
    videos = defaultdict(list)
    for image in data["images"]:
        videos[image["video_id"]].append(image)
    # The annotations may still name the uncompressed .png files.
    folder = source / "Compressed" / split
    path = {i["id"]: folder / (Path(i["file_name"]).stem + ".jpg") for i in data["images"]}
    _check_images(list(path.values()))
    boxes = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in wanted:
            boxes[a["image_id"]].append(a)

    report = []
    for video, images in sorted(videos.items()):
        name = f"SDS-{video:02d}"
        images.sort(key=lambda i: i["frame_index"])
        rows, seen, extra = [], set(), 0
        for f, image in enumerate(images, 1):
            for a in sorted(boxes[image["id"]], key=lambda a: a["id"]):
                box = [float(v) for v in a["bbox"]]
                if (f, a["track_id"]) in seen:  # one id twice in a frame: only the first box can be scored
                    extra += 1
                    rows.append((f, EXTRA_ID + extra, *box, NEUTRAL))
                    continue
                seen.add((f, a["track_id"]))
                rows.append((f, a["track_id"] + 1, *box, TARGET))
        _write_sequence(out, name, [path[i["id"]] for i in images], rows, fps,
                        (images[0]["width"], images[0]["height"]))
        gaps = sum(b["frame_index"] - a["frame_index"] > 1 for a, b in zip(images, images[1:]))
        report.append(f"{name}: {len(images)} frames, {len(seen)} {category} boxes, "
                      f"{len({t for _, t in seen})} tracks"
                      + (f", {gaps} gaps in the video" if gaps else "")
                      + (f", {extra} boxes with a repeated id not scored" if extra else ""))
    return report


def convert_kitti(source, out, fps: float = 10) -> list[str]:
    """``source`` holds ``training/image_02/<sequence>/*.png`` and ``training/label_02/<sequence>.txt``. Cars are
    tracked; as in the official rules, vans and cars that are cut off or almost hidden are neutral, and DontCare
    boxes are areas to ignore. Returns one line per sequence."""
    source, out = Path(source), Path(out)
    labels = sorted((source / "training" / "label_02").glob("*.txt"))
    if not labels:
        raise FileNotFoundError(f"no label files in {source / 'training' / 'label_02'}")
    sequences = {p.stem: sorted((source / "training" / "image_02" / p.stem).glob("*.png")) for p in labels}
    without = [s for s, images in sequences.items() if not images]
    if without:
        raise FileNotFoundError(f"no images for {', '.join(without)} in {source / 'training' / 'image_02'}")
    _check_images([p for images in sequences.values() for p in images])

    report = []
    for file in labels:
        name, images = f"KITTI-{file.stem}", sequences[file.stem]
        number = {int(p.stem): i for i, p in enumerate(images, 1)}  # some frames have labels but no image
        rows, extra, dropped, count = [], 0, set(), Counter()
        for line in file.read_text().splitlines():
            v = line.split()
            if not v:
                continue
            frame, track, kind, cut, hidden = int(v[0]), int(v[1]), v[2], float(v[3]), float(v[4])
            if frame not in number:
                dropped.add(frame)
                continue
            x1, y1, x2, y2 = map(float, v[6:10])
            if kind == "Car":
                cls = TARGET if cut <= 0 and hidden <= 2 else NEUTRAL
            elif kind in ("Van", "DontCare"):
                cls = NEUTRAL if kind == "Van" else IGNORE_AREA
            else:
                continue
            if kind == "DontCare":  # these have no track
                extra += 1
                track = EXTRA_ID + extra
            count[cls] += 1
            rows.append((number[frame], track + 1, x1, y1, x2 - x1, y2 - y1, cls))
        if len(dropped) > MAX_MISSING:
            raise FileNotFoundError(f"{name}: {len(dropped)} labelled frames have no image: is the dataset complete?")
        _write_sequence(out, name, images, rows, fps)
        report.append(f"{name}: {len(images)} frames, {count[TARGET]} scored car boxes, {count[NEUTRAL]} neutral"
                      + (f", {len(dropped)} labelled frames without an image left out" if dropped else ""))
    return report


TRAFFIC_CLASSES = {1: "Motor_Bike", 2: "Bus", 3: "LMV", 4: "Auto", 5: "Bike", 6: "Pedestrian", 7: "LCV",
                   8: "E-rickshaw", 9: "Tractor", 10: "Truck"}


def convert_trafficmot(source, out, fps: float = 10) -> list[str]:
    """``source`` holds ``image/Fully_annotate/<video>/frame<n>.jpg`` and ``ground_truth/Fully_annotate/<video>/
    frame<n>.csv``. LMV (light motor vehicles, mainly cars) are tracked; other vehicles are neutral and pedestrians are
    left out. Only every second frame was published: 30 images for about 3 seconds, so 10 per second. Returns one line
    per sequence."""
    source, out = Path(source), Path(out)
    labels, pictures = (source / kind / "Fully_annotate" for kind in ("ground_truth", "image"))
    videos = sorted(p for p in labels.glob("*") if p.is_dir())
    if not videos:
        raise FileNotFoundError(f"no videos in {labels}")

    def by_number(folder: Path, ext: str) -> dict:  # frame10 comes after frame2
        return {int(p.stem.removeprefix("frame")): p for p in folder.glob(f"frame*{ext}")}

    todo = {}
    for video in videos:
        name = "TrafficMOT-" + video.name.split(".")[0]  # the rest is a fraction of a second
        if name in todo:
            raise ValueError(f"two videos would be called {name}")
        tables, images = by_number(video, ".csv"), by_number(pictures / video.name, ".jpg")
        if not images or set(tables) != set(images):
            raise FileNotFoundError(f"{video.name}: {len(tables)} label files but {len(images)} images, or other frame "
                                    "numbers: is the dataset complete?")
        _check_images(list(images.values()))
        rows, seen, count = [], set(), Counter()
        for f, number in enumerate(sorted(tables), 1):
            with tables[number].open(newline="", encoding="utf-8") as file:
                table = csv.DictReader(file)
                missing = {"classID", "x", "y", "w", "h", "trackID"} - set(table.fieldnames or ())
                if missing:
                    raise ValueError(f"{tables[number]}: no column {', '.join(sorted(missing))}")
                for r in table:
                    kind = TRAFFIC_CLASSES.get(int(r["classID"]))
                    if kind is None:
                        raise ValueError(f"{tables[number]}: unknown class {r['classID']}")
                    if kind == "Pedestrian":
                        continue
                    track = int(r["trackID"]) + 1
                    if (f, track) in seen:
                        raise ValueError(f"{tables[number]}: track {r['trackID']} appears twice")
                    seen.add((f, track))
                    cls = TARGET if kind == "LMV" else NEUTRAL
                    count[cls] += 1
                    rows.append((f, track, *(float(r[k]) for k in "xywh"), cls))
        todo[name] = [images[n] for n in sorted(images)], rows, count

    report = []
    for name, (images, rows, count) in todo.items():
        _write_sequence(out, name, images, rows, fps)
        report.append(f"{name}: {len(images)} frames, {count[TARGET]} scored car boxes, {count[NEUTRAL]} neutral")
    return report
