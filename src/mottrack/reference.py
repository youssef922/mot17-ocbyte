"""Référence externe : trackers intégrés à Ultralytics (ByteTrack, BoT-SORT).

Sert de point de comparaison pour valider notre implémentation : mêmes poids
de détecteur, mais code de suivi tiers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import frame_paths
from .pipeline import write_mot


def track_with_ultralytics(weights: str, seq_dir: str | Path, out_file: str | Path,
                           tracker_yaml: str = "bytetrack.yaml", imgsz: int = 1280,
                           conf: float = 0.1, device=None) -> Path:
    from ultralytics import YOLO

    model = YOLO(weights)  # nouvelle instance => état du tracker remis à zéro
    rows = []
    for f, p in enumerate(frame_paths(seq_dir), start=1):
        r = model.track(str(p), persist=True, tracker=tracker_yaml, imgsz=imgsz, conf=conf,
                        classes=[0], device=device, verbose=False)[0]
        if r.boxes.id is None:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy()
        sc = r.boxes.conf.cpu().numpy()
        rows.append(np.c_[np.full(len(ids), f), ids, xyxy, sc])
    tracks = np.concatenate(rows) if rows else np.zeros((0, 7))
    write_mot(tracks, out_file)
    return Path(out_file)
