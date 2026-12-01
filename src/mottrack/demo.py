"""Démo : suivre les piétons d'une vidéo quelconque et écrire la vidéo annotée.

    mottrack demo --video rue.mp4 --out rue_suivi.mp4

Détecteur YOLO11-m COCO (aucun fine-tuning : c'est la variante la plus robuste
aux changements d'échelle, cf. rapport), tracker OC-BYTE complet avec la
configuration calibrée sur MOT17-11 pour ce détecteur.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .cmc import CameraMotionEstimator
from .tracker import OCByteTracker, TrackerConfig, preset
from .visualize import id_color

# configuration calibrée sur MOT17-11 pour le détecteur COCO (results/calibrated_config.json)
DEMO_CONFIG = dict(track_high_thresh=0.6, new_track_thresh=0.7, max_age=60, app_weight=1.0, reid_thresh=0.8)


def demo_config(use_app: bool = True) -> TrackerConfig:
    from dataclasses import replace
    return replace(preset("F_E+APP(DINOv2)"), use_app=use_app, **DEMO_CONFIG)


def _draw(img, tracks, history, f, trail=30):
    for x1, y1, x2, y2, tid, _ in tracks:
        c = id_color(tid)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, c, 2)
        cv2.putText(img, str(int(tid)), (p1[0], max(p1[1] - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        history.setdefault(int(tid), []).append((f, (p1[0] + p2[0]) // 2, p2[1]))
    for tid, pts in history.items():
        pts[:] = [q for q in pts if q[0] > f - trail]
        for (_, xa, ya), (_, xb, yb) in zip(pts[:-1], pts[1:]):
            cv2.line(img, (xa, ya), (xb, yb), id_color(tid), 2)


def run_demo(video: str | Path, out: str | Path, model: str = "yolo11m.pt", imgsz: int = 1280,
             device="0", use_app: bool = True, max_frames: int | None = None) -> Path:
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"vidéo illisible : {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    detector = YOLO(model)
    encoder = None
    if use_app:
        from .appearance import AppearanceEncoder
        try:
            encoder = AppearanceEncoder(device, allow_random=os.environ.get("MOTTRACK_ALLOW_RANDOM_APPEARANCE") == "1")
        except RuntimeError as e:
            print("apparence désactivée :", e)
    tracker = OCByteTracker(demo_config(use_app=encoder is not None))
    cmc = CameraMotionEstimator()
    history: dict = {}
    f, t0 = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and f >= max_frames):
            break
        f += 1
        r = detector.predict(frame, imgsz=imgsz, conf=0.05, iou=0.7, classes=[0], device=device, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        sc = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
        A = cmc.estimate(frame, xyxy[sc >= 0.5])
        embs = None
        keep = sc >= 0.3
        if encoder is not None and keep.any():
            e = encoder.embed(frame, xyxy[keep]).astype(np.float32)
            embs = np.zeros((len(sc), e.shape[1]), dtype=np.float32)
            embs[keep] = e
        tracks = tracker.update(np.c_[xyxy, sc], A, embs)
        _draw(frame, tracks, history, f)
        label = f"OC-BYTE | image {f} | {len(tracks)} pietons"
        cv2.rectangle(frame, (0, 0), (14 + 10 * len(label), 30), (28, 28, 50), -1)
        cv2.putText(frame, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        writer.write(frame)
    cap.release()
    writer.release()
    if shutil.which("ffmpeg"):  # H.264 : lisible partout (navigateur, GitHub, réseaux sociaux)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-preset",
                        "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out)], check=True)
        tmp.unlink()
    else:
        tmp.rename(out)
    dt = time.perf_counter() - t0
    print(f"{f} images en {dt:.0f} s ({f / max(dt, 1e-9):.1f} img/s) -> {out}")
    return out
