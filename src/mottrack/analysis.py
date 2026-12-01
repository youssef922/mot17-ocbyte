"""Analyse d'erreurs : localiser les changements d'identité (ID switches).

TrackEval donne le nombre total d'IDSW mais pas OÙ ils se produisent. On
refait ici une correspondance simple image par image (Hongrois, IoU >= 0.5,
seulement les piétons considérés du gt) et on note chaque fois qu'une
identité réelle est associée à un identifiant prédit différent du précédent.
Cela permet de visualiser les cas d'échec dans le rapport.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .association import iou_matrix, linear_assignment
from .data import load_gt, frame_paths
from .visualize import id_color, load_mot


def _xywh_to_xyxy(a):
    return np.c_[a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]]


def find_id_switches(seq_dir: str | Path, mot_file: str | Path, iou_thr: float = 0.5) -> list[dict]:
    gt = load_gt(seq_dir)
    gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
    pr = load_mot(mot_file)
    last_match: dict[int, int] = {}
    last_seen: dict[int, int] = {}
    events = []
    for f in np.unique(gt[:, 0]).astype(int):
        g = gt[gt[:, 0] == f]
        p = pr[pr[:, 0] == f]
        if len(p) == 0:
            continue
        iou = iou_matrix(_xywh_to_xyxy(g[:, 2:6]), _xywh_to_xyxy(p[:, 2:6]))
        matches, _, _ = linear_assignment(iou, iou_thr)
        for gi, pi in matches:
            gid, pid = int(g[gi, 1]), int(p[pi, 1])
            if gid in last_match and last_match[gid] != pid:
                events.append({"frame": int(f), "gt_id": gid, "old_id": last_match[gid], "new_id": pid,
                               "gap": int(f - last_seen[gid]), "visibility": float(g[gi, 8]),
                               "box": g[gi, 2:6].tolist()})
            last_match[gid], last_seen[gid] = pid, f
    return events


def event_strip(seq_dir: str | Path, mot_file: str | Path, event: dict, out_png: str | Path,
                offsets=(-10, -1, 0, 10), pad: float = 1.5) -> Path:
    """Bandeau de 4 vignettes autour d'un changement d'identité (avant / pendant / après)."""
    paths = frame_paths(seq_dir)
    pr = load_mot(mot_file)
    x, y, w, h = event["box"]
    cx, cy = x + w / 2, y + h / 2
    side = int(max(w, h) * pad * 2)
    tiles = []
    for o in offsets:
        f = int(np.clip(event["frame"] + o, 1, len(paths)))
        img = cv2.imread(str(paths[f - 1]))
        for _, tid, bx, by, bw, bh, *_ in pr[pr[:, 0] == f]:
            c = id_color(tid)
            cv2.rectangle(img, (int(bx), int(by)), (int(bx + bw), int(by + bh)), c, 3)
            cv2.putText(img, str(int(tid)), (int(bx), int(by) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 3)
        H, W = img.shape[:2]
        x1, y1 = int(np.clip(cx - side / 2, 0, W - 1)), int(np.clip(cy - side / 2, 0, H - 1))
        crop = img[y1:min(y1 + side, H), x1:min(x1 + side, W)]
        crop = cv2.resize(crop, (360, 360))
        cv2.putText(crop, f"t{o:+d}" if o else "t (switch)", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
        tiles.append(crop)
    out = np.hstack(tiles)
    cv2.imwrite(str(out_png), out)
    return Path(out_png)
