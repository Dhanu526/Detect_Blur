"""Blur license plates and faces in video (YOLOE + face/plate detectors + SAM 2 masks).

Install: pip install ultralytics imageio-ffmpeg uniface open-image-models onnxruntime rich

PowerShell:
  python Detect_Blur_Script.py --input 13020032_3840_2160_30fps.mp4 `
      --output blurred_fast_output.mp4 --blur "license plate" face --roi-cars
"""
import argparse
import logging
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM, YOLOE

VEHICLES = ["car", "auto rickshaw", "motorcycle", "scooter", "bus", "truck"]
CONTEXT_CLASSES = VEHICLES + ["person"]      # detected, never blurred
ROI_PARENT = {"license plate": "vehicle", "face": "person"}
MAX_FRAME_FRAC = {"license plate": 0.03, "face": 0.08}   # rejects huge false positives
ALIASES = {"plate": "license plate", "license plates": "license plate",
           "number plate": "license plate", "faces": "face"}
log = logging.getLogger("blur")


@dataclass
class Det:
    name: str
    conf: float
    box: np.ndarray            # x1, y1, x2, y2 (float)
    source: str = "full"


@dataclass
class Track:
    tid: int
    name: str
    box: np.ndarray            # box at the last live detection
    conf: float
    velocity: np.ndarray       # pixels per frame (dx, dy)
    missed: int = 0
    mask: np.ndarray = None    # uint8 crop, relative to the padded box
    source: str = "full"

    def predicted(self):
        return self.box + np.tile(self.velocity * self.missed, 2)


# ---------------------------------------------------------------- geometry
def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def iou(a, b):
    inter = intersection(a, b)
    return inter / (area(a) + area(b) - inter + 1e-9)


def pad_box(box, frac, w, h, min_px=2):
    px = max((box[2] - box[0]) * frac, min_px)
    py = max((box[3] - box[1]) * frac, min_px)
    return (max(0, int(box[0] - px)), max(0, int(box[1] - py)),
            min(w, int(np.ceil(box[2] + px))), min(h, int(np.ceil(box[3] + py))))


def merge_duplicates(dets):
    """Merge full-frame and crop hits on the same object (keeps the union box)."""
    kept = []
    for d in sorted(dets, key=lambda d: -d.conf):
        for k in kept:
            smaller = min(area(d.box), area(k.box)) + 1e-9
            if d.name == k.name and (iou(d.box, k.box) > 0.4
                                     or intersection(d.box, k.box) / smaller > 0.8):
                k.box = np.concatenate([np.minimum(k.box[:2], d.box[:2]),
                                        np.maximum(k.box[2:], d.box[2:])])
                break
        else:
            kept.append(d)
    return kept


# ---------------------------------------------------------------- detection
def run_yolo(model, images, args, imgsz):
    """Run a list of images; return one list of Det per image."""
    results = model.predict(images, conf=args.conf, iou=args.iou, imgsz=imgsz,
                            device=args.device, verbose=False)
    out = []
    for r in results:
        out.append([Det(r.names[int(c)], float(s), b.astype(float))
                    for b, c, s in zip(r.boxes.xyxy.cpu().numpy(),
                                       r.boxes.cls.cpu().numpy(),
                                       r.boxes.conf.cpu().numpy())])
    return out


class Specialists:
    """Dedicated detectors. YOLOE's text prompts are weak on faces and small plates."""

    def __init__(self, targets, args):
        self.face = self.plate = None
        import onnxruntime
        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()          # lets ONNX find the CUDA libraries
        log.info("ONNX providers: %s", onnxruntime.get_available_providers())
        if "face" in targets:
            from uniface import RetinaFace
            from uniface.constants import RetinaFaceWeights
            self.face = RetinaFace(model_name=RetinaFaceWeights.RESNET34,
                                   confidence_threshold=args.face_conf)
        if "license plate" in targets:
            from open_image_models import create_detector
            self.plate = create_detector(
                args.plate_model,
                conf_thresh=args.conf)

    def __call__(self, image, ox, oy, where):
        out = []
        if self.face:
            for f in self.face.detect(image):
                box = np.array(f.bbox, float) + [ox, oy, ox, oy]
                out.append(Det("face", float(f.confidence), box, "retinaface/" + where))
        if self.plate:
            for r in self.plate.predict(image):
                b = r.bounding_box
                box = np.array([b.x1, b.y1, b.x2, b.y2], float) + [ox, oy, ox, oy]
                out.append(Det("license plate", float(r.confidence), box, "plate-model/" + where))
        return out


def tiles(w, h, size, overlap=0.2):
    """Overlapping tiles covering the frame, so small objects keep their pixels."""
    if size <= 0 or (w <= size and h <= size):
        return []

    def starts(length):
        if length <= size:
            return [0]
        n = int(np.ceil((length - size) / (size * (1 - overlap)))) + 1
        return [round(i * (length - size) / (n - 1)) for i in range(n)]

    return [(x, y, min(w, x + size), min(h, y + size))
            for y in starts(h) for x in starts(w)]


def detect(model, special, frame, targets, args):
    h, w = frame.shape[:2]
    full = run_yolo(model, [frame], args, args.imgsz)[0]
    context = [d for d in full if d.name in CONTEXT_CLASSES]
    found = [d for d in full if d.name in targets]
    if special:
        found += special(frame, 0, 0, "full")
        for x1, y1, x2, y2 in tiles(w, h, args.tile):
            found += special(frame[y1:y2, x1:x2], x1, y1, "tile")

    if args.roi_cars:
        for parent in CONTEXT_CLASSES:
            wanted = [t for t in targets if ROI_PARENT.get(t) == parent]
            if not wanted:
                continue
            names = VEHICLES if parent == "vehicle" else [parent]
            parents = sorted((d for d in context if d.name in names),
                             key=lambda d: -area(d.box))[:args.max_rois]
            rois = [pad_box(d.box, 0.15, w, h, 16) for d in parents]
            rois = [r for r in rois if r[2] - r[0] >= 32 and r[3] - r[1] >= 32]
            if not rois:
                continue
            crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in rois]
            for (x1, y1, _, _), dets in zip(rois, run_yolo(model, crops, args, args.roi_imgsz)):
                for d in dets:
                    if d.name in wanted:
                        d.box += [x1, y1, x1, y1]
                        d.source = parent + "-crop"
                        found.append(d)
            if special:
                for (x1, y1, _, _), crop in zip(rois, crops):
                    found += [d for d in special(crop, x1, y1, parent + "-crop")
                              if d.name in wanted]

    cars = [d for d in context if d.name in VEHICLES]
    targets_ok = []
    for d in found:
        # stricter only for YOLOE; the dedicated plate model still uses --conf
        if (d.name == "license plate" and not d.source.startswith("plate-model")
                and d.conf < args.yolo_plate_conf):
            log.debug("rejected YOLOE plate %.2f (%s)", d.conf, d.source)
            continue
        too_big = area(d.box) > MAX_FRAME_FRAC.get(d.name, 0.10) * w * h
        is_car = any(iou(d.box, c.box) > 0.6 for c in cars)
        if too_big or is_car:
            log.debug("rejected %s %.2f (%s)", d.name, d.conf,
                      "too big" if too_big else "matches a car box")
        else:
            targets_ok.append(d)
    return context, merge_duplicates(targets_ok)


# ---------------------------------------------------------------- tracking
class Tracker:
    def __init__(self, hold_frames):
        self.hold = hold_frames
        self.tracks = []
        self.next_id = 1

    def update(self, dets, w, h):
        for t in self.tracks:
            t.missed += 1

        pairs = []
        for ti, t in enumerate(self.tracks):
            p = t.predicted()
            reach = max(p[2] - p[0], p[3] - p[1])
            for di, d in enumerate(dets):
                if d.name != t.name:
                    continue
                overlap = iou(p, d.box)
                dist = np.linalg.norm((p[:2] + p[2:]) / 2 - (d.box[:2] + d.box[2:]) / 2)
                ratio = area(d.box) / (area(p) + 1e-9)
                # small plates can move further than their own size, so allow near misses
                if overlap >= 0.2 or (dist < reach and 0.4 < ratio < 2.5):
                    pairs.append((overlap - dist / (reach + 1e-9) * 0.1, ti, di))

        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs, reverse=True):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = self.tracks[ti], dets[di]
            step = ((d.box[:2] + d.box[2:]) - (t.box[:2] + t.box[2:])) / 2 / t.missed
            t.velocity = 0.5 * t.velocity + 0.5 * step
            t.box, t.conf, t.source, t.missed = d.box.copy(), d.conf, d.source, 0

        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks.append(Track(self.next_id, d.name, d.box.copy(), d.conf,
                                         np.zeros(2), source=d.source))
                self.next_id += 1

        def alive(t):
            p = t.predicted()
            return t.missed <= self.hold and p[2] > 0 and p[3] > 0 and p[0] < w and p[1] < h

        self.tracks = [t for t in self.tracks if alive(t)]
        return self.tracks


# ---------------------------------------------------------------- masks + blur
def refresh_masks(sam, frame, tracks, args):
    """Run SAM 2 on live target boxes only. Held tracks keep their previous mask."""
    live = [t for t in tracks if t.missed == 0]
    if not live:
        return
    h, w = frame.shape[:2]
    res = sam.predict(frame, bboxes=[t.box.tolist() for t in live],
                      device=args.device, verbose=False)[0]
    masks = []
    if res.masks is not None:
        masks = [m > 0.5 for m in res.masks.data.cpu().numpy()]
    for t in live:
        x1, y1, x2, y2 = pad_box(t.box, args.box_pad, w, h)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            t.mask = None
            continue
        if t.name == "license plate":
            t.mask = np.full((bh, bw), 255, np.uint8)   # whole box, so no characters show
            continue
        # Pick the mask that fills most of this box (output order is not relied on).
        crops = [m[y1:y2, x1:x2] for m in masks]
        best = max(crops, key=np.count_nonzero, default=None)
        if best is None or np.count_nonzero(best) < 0.5 * area(t.box):
            t.mask = np.full((bh, bw), 255, np.uint8)   # weak mask: blur the whole box
        else:
            t.mask = best.astype(np.uint8) * 255


def build_mask(shape, tracks, args):
    h, w = shape[:2]
    combined = np.zeros((h, w), np.uint8)
    for t in tracks:
        if t.mask is None:
            continue
        # held boxes grow slightly, because the predicted position gets less certain
        box = pad_box(t.predicted(), args.box_pad + 0.03 * t.missed, 10**9, 10**9)
        bw = int(box[2] - box[0])
        bh = int(box[3] - box[1])
        if bw <= 0 or bh <= 0:
            continue
        m = cv2.resize(t.mask, (bw, bh), interpolation=cv2.INTER_NEAREST)
        x1, y1 = box[0], box[1]
        x2, y2 = min(w, x1 + bw), min(h, y1 + bh)
        if x2 > x1 and y2 > y1:
            roi = combined[y1:y2, x1:x2]
            np.maximum(roi, m[:y2 - y1, :x2 - x1], out=roi)
    if args.dilate > 0:
        k = 2 * args.dilate + 1
        combined = cv2.dilate(combined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return combined


def apply_blur(frame, mask, ksize):
    """Blur only the regions under the mask (much faster than blurring all of 4K)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    original = frame.copy()
    h, w = mask.shape
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        x1, y1 = max(0, x - ksize), max(0, y - ksize)
        x2, y2 = min(w, x + bw + ksize), min(h, y + bh + ksize)
        blurred = cv2.GaussianBlur(original[y1:y2, x1:x2], (ksize, ksize), 0)
        sel = mask[y1:y2, x1:x2] > 0
        frame[y1:y2, x1:x2][sel] = blurred[sel]
    return frame


def draw_boxes(frame, context, tracks):
    """Green = context (not blurred), red = blurred live, orange = blurred from memory."""
    h = frame.shape[0]
    scale, thick = h / 2160, max(2, h // 700)
    items = [(d.box, f"{d.name} {d.conf:.2f}", (0, 200, 0)) for d in context]
    for t in tracks:
        held = f" held {t.missed}" if t.missed else ""
        color = (0, 165, 255) if t.missed else (0, 0, 255)
        items.append((t.predicted(), f"{t.name} {t.conf:.2f} #{t.tid}{held}", color))
    for box, label, color in items:
        x1, y1, x2, y2 = box.astype(int).tolist()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        top = max(0, y1 - th - base)
        cv2.rectangle(frame, (x1, top), (x1 + tw, top + th + base), color, -1)
        cv2.putText(frame, label, (x1, top + th), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thick, cv2.LINE_AA)


# ---------------------------------------------------------------- video output
def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


class Writer:
    """H.264 through an ffmpeg pipe; OpenCV mp4v if ffmpeg or libx264 is unavailable."""

    def __init__(self, path, fps, w, h):
        self.proc = self.cv = None
        exe = find_ffmpeg()
        if exe and "libx264" in subprocess.run([exe, "-hide_banner", "-encoders"],
                                               capture_output=True, text=True).stdout:
            cmd = [exe, "-y", "-loglevel", "error",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{fps}", "-i", "-", "-an",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-g", str(max(1, round(fps))),
                   "-movflags", "+faststart", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            log.info("Writer: H.264 (libx264) via %s", exe)
        else:
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not self.cv.isOpened():
                raise RuntimeError(f"Cannot open output {path}")
            log.warning("Writer: mp4v fallback (browsers may not play it). "
                        "Fix with: pip install imageio-ffmpeg")

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("ffmpeg failed; see the message above")
        else:
            self.cv.release()


# ---------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="13020032_3840_2160_30fps.mp4")
    p.add_argument("--output", default="blurred_fast_output.mp4")
    p.add_argument("--blur", nargs="+", default=["license plate", "face"],
                   help='targets, e.g. --blur "license plate" face (commas also work)')
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--yolo-plate-conf", type=float, default=0.35,
                   help="stricter threshold for YOLOE's plate guesses")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--hold-frames", type=int, default=12)
    p.add_argument("--roi-cars", action="store_true",
                   help="extra pass on car crops (plates) and person crops (faces)")
    p.add_argument("--face-conf", type=float, default=0.4, help="RetinaFace threshold")
    p.add_argument("--plate-model", default="yolo-v9-s-608-license-plate-end2end")
    p.add_argument("--no-boxes", action="store_true", help="clean video without boxes/names")
    p.add_argument("--tile", type=int, default=640,
                   help="tile size for face/plate detectors; 0 = off (faster)")
    p.add_argument("--no-specialists", action="store_true", help="YOLOE only")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--roi-imgsz", type=int, default=640)
    p.add_argument("--max-rois", type=int, default=30, help="largest N vehicles/people per frame")
    p.add_argument("--box-pad", type=float, default=0.10)
    p.add_argument("--dilate", type=int, default=5, help="pixels")
    p.add_argument("--kernel", type=int, default=0, help="blur kernel; 0 = scale with height")
    p.add_argument("--device", default=None, help="e.g. 0 or cpu (default: auto)")
    p.add_argument("--log-every", type=int, default=30, help="frames; 1 = every frame")
    p.add_argument("--debug", action="store_true", help="also log rejected boxes")
    p.add_argument("--yolo-model", default="yoloe-26l-seg.pt")
    p.add_argument("--sam-model", default="sam2.1_b.pt")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(format="%(levelname)s %(message)s", stream=sys.stdout)
    log.setLevel(logging.DEBUG if args.debug else logging.INFO)

    targets = [t.strip().lower() for item in args.blur for t in item.split(",") if t.strip()]
    targets = [ALIASES.get(t, t) for t in targets]
    bad = [t for t in targets if t in CONTEXT_CLASSES]
    if bad:
        log.warning("%s are context classes and are never blurred; ignoring", bad)
    targets = list(dict.fromkeys(t for t in targets if t not in CONTEXT_CLASSES))
    if not targets:
        sys.exit("Nothing to blur. Use --blur \"license plate\" face")
    if Path(args.input).resolve() == Path(args.output).resolve():
        sys.exit("--output must differ from --input")

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        sys.exit(f"Cannot open input: {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    model = YOLOE(args.yolo_model)
    classes = CONTEXT_CLASSES + targets
    model.set_classes(classes, model.get_text_pe(classes))
    sam = SAM(args.sam_model)
    try:
        special = None if args.no_specialists else Specialists(targets, args)
    except ImportError as e:
        sys.exit(f"{e}. Run: pip install uniface open-image-models onnxruntime rich")

    tracker = Tracker(args.hold_frames)
    writer = None
    idx = 0
    zero_with_cars = []
    live_total = held_total = 0
    start = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            h, w = frame.shape[:2]
            if writer is None:
                writer = Writer(args.output, fps, w, h)
                ksize = args.kernel or max(31, h // 22)
                ksize |= 1

            context, dets = detect(model, special, frame, targets, args)
            tracks = tracker.update(dets, w, h)
            refresh_masks(sam, frame, tracks, args)
            mask = build_mask(frame.shape, tracks, args)
            pixels = int(np.count_nonzero(mask))
            if pixels:
                apply_blur(frame, mask, ksize)
            if not args.no_boxes:
                draw_boxes(frame, context, tracks)
            writer.write(frame)

            cars = sum(d.name in VEHICLES for d in context)     # all vehicle types
            people = sum(d.name == "person" for d in context)
            live = sum(t.missed == 0 for t in tracks)
            live_total += live
            held_total += len(tracks) - live
            if pixels == 0 and cars:
                zero_with_cars.append(idx)
                if len(zero_with_cars) == 1:
                    log.warning("frame %d: %d car(s) but blurred_pixels=0", idx, cars)

            if idx == 1 or idx % max(1, args.log_every) == 0:
                log.info("frame %d/%d cars=%d people=%d blurred=%d (live=%d held=%d) pixels=%d",
                         idx, total, cars, people, len(tracks), live, len(tracks) - live, pixels)
                for d in context:
                    log.info("    context %-13s conf=%.2f", d.name, d.conf)
                for t in tracks:
                    src = f"live/{t.source}" if t.missed == 0 else f"held {t.missed}/{args.hold_frames}"
                    log.info("    blur    %-13s conf=%.2f id=%d %s box=%s", t.name, t.conf,
                             t.tid, src, t.predicted().astype(int).tolist())
    finally:
        cap.release()
        if writer:
            writer.close()

    if not idx:
        sys.exit("No frames were read")
    log.info("Done: %d frames in %.1fs -> %s", idx, time.time() - start, args.output)
    log.info("Box-frames blurred: live=%d held=%d", live_total, held_total)
    if zero_with_cars:
        log.warning("%d frame(s) had cars but blurred_pixels=0, e.g. %s. "
                    "Check them by eye; try --roi-cars, --conf 0.10, --imgsz 1920.",
                    len(zero_with_cars), zero_with_cars[:20])


if __name__ == "__main__":
    main()