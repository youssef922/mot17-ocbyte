"""Séquence synthétique au format MOT17, pour tester tout le pipeline sans GPU ni données.

Piétons (rectangles) qui marchent, se croisent et passent derrière un
obstacle (occlusion), filmés par une caméra qui fait un panoramique. Le
détecteur est simulé : bruit sur les boîtes, scores plus faibles quand un
piéton est partiellement caché, détections manquées et fausses alarmes.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def synthetic_embeddings(det_ids: np.ndarray, dim: int = 32, noise: float = 0.3, seed: int = 0) -> np.ndarray:
    """Descripteurs d'apparence simulés : un vecteur par identité + bruit."""
    rng = np.random.default_rng(seed)
    protos = rng.normal(size=(int(det_ids.max()) + 2, dim))
    e = protos[det_ids.astype(int)] + noise * rng.normal(size=(len(det_ids), dim))
    return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float16)


def make_sequence(root: str | Path, name: str = "SYNTH-01", n_frames: int = 150, n_people: int = 12,
                  W: int = 640, H: int = 360, pan: float = 2.0, seed: int = 0) -> tuple[Path, np.ndarray]:
    rng = np.random.default_rng(seed)
    seq = Path(root) / name
    (seq / "img1").mkdir(parents=True, exist_ok=True)
    (seq / "gt").mkdir(exist_ok=True)
    (seq / "seqinfo.ini").write_text(
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength={n_frames}\n"
        f"imWidth={W}\nimHeight={H}\nimExt=.jpg\n")

    # fond texturé plus large que l'image (pour le panoramique)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (H, W + int(pan * n_frames) + 50, 3), dtype=np.uint8), (0, 0), 3)
    bg = cv2.normalize(bg, None, 40, 220, cv2.NORM_MINMAX)

    # trajectoires dans les coordonnées « monde » (du fond)
    people = []
    for i in range(n_people):
        h = rng.uniform(60, 120)
        w = h * rng.uniform(0.35, 0.45)
        x0 = rng.uniform(0, W + pan * n_frames - w)
        y0 = rng.uniform(H * 0.3, H - h)
        vx = rng.choice([-1, 1]) * rng.uniform(0.8, 2.5)
        vy = rng.uniform(-0.3, 0.3)
        color = tuple(int(c) for c in rng.integers(30, 255, 3))
        people.append((x0, y0, w, h, vx, vy, color))
    occluder = (W * 0.45, W * 0.55)  # bande verticale en coordonnées image

    gt_rows, det_rows = [], []
    for f in range(1, n_frames + 1):
        off = pan * (f - 1)
        img = bg[:, int(off):int(off) + W].copy()
        boxes = []
        for pid, (x0, y0, w, h, vx, vy, color) in enumerate(people, start=1):
            x = x0 + vx * f - off
            y = y0 + vy * f
            if x + w < 0 or x > W or y < 0 or y + h > H:
                continue
            boxes.append((pid, x, y, w, h, color))
        boxes.sort(key=lambda b: b[2] + b[4])  # les plus proches dessinés en dernier
        for pid, x, y, w, h, color in boxes:
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, -1)
        cv2.rectangle(img, (int(occluder[0]), 0), (int(occluder[1]), H), (90, 90, 90), -1)
        cv2.imwrite(str(seq / "img1" / f"{f:06d}.jpg"), img)

        for pid, x, y, w, h, _ in boxes:
            # visibilité = part de la boîte hors de l'obstacle
            ov = max(0.0, min(x + w, occluder[1]) - max(x, occluder[0])) / w
            vis = 1 - ov
            gt_rows.append([f, pid, x, y, w, h, 1, 1, vis])
            if vis < 0.3 or rng.random() < 0.05:
                continue  # détection manquée
            n = rng.normal(0, 0.04, 4) * [w, h, w, h]
            score = np.clip(rng.normal(0.85, 0.07) * (0.4 + 0.6 * vis), 0.05, 0.99)
            det_rows.append([f, x + n[0], y + n[1], x + w + n[0] + n[2], y + h + n[1] + n[3], score, pid])
        for _ in range(rng.poisson(0.5)):  # fausses alarmes
            fw, fh = rng.uniform(20, 50), rng.uniform(50, 100)
            fx, fy = rng.uniform(0, W - fw), rng.uniform(0, H - fh)
            det_rows.append([f, fx, fy, fx + fw, fy + fh, rng.uniform(0.1, 0.55), -1])

    np.savetxt(seq / "gt" / "gt.txt", np.array(gt_rows), delimiter=",",
               fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%.3f"])
    return seq, np.array(det_rows)  # colonnes : frame, x1, y1, x2, y2, score, identité (-1 = fausse alarme)
