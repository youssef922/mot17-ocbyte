"""Détection image par image + estimation du mouvement de caméra, mises en cache.

On sépare volontairement détection (coûteuse, GPU) et suivi (rapide, CPU) :
les détections et les matrices de mouvement de caméra de chaque séquence
sont calculées UNE fois puis sauvegardées (.npz). Toutes les variantes de
tracker de l'étude d'ablation réutilisent exactement les mêmes détections, ce
qui garantit une comparaison équitable et permet de lancer des dizaines
d'expériences en quelques minutes.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .cmc import CameraMotionEstimator
from .data import frame_paths


def detect_sequence(model, seq_dir: str | Path, out_file: str | Path, imgsz: int = 1280,
                    conf: float = 0.05, iou: float = 0.7, batch: int = 8,
                    device=None, compute_cmc: bool = True, cmc_mask_thresh: float = 0.5) -> Path:
    """Détecte les piétons dans toutes les images d'une séquence.

    conf est volontairement bas (0.05) : ByteTrack exploite les détections de
    faible confiance ; c'est le tracker qui décide quoi garder.

    Sauvegarde un .npz contenant :
      dets    (K, 6) : frame, x1, y1, x2, y2, score
      affines (T, 2, 3) : transformation image t-1 -> t (identité à t=1)
      det_fps, cmc_ms   : vitesse du détecteur (images/s) et coût du CMC (ms/image)
    """
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    paths = frame_paths(seq_dir)
    cmc = CameraMotionEstimator() if compute_cmc else None
    all_dets, affines = [], []
    t_det = t_cmc = 0.0
    for start in range(0, len(paths), batch):
        chunk = [str(p) for p in paths[start:start + batch]]
        t0 = time.perf_counter()
        results = model.predict(chunk, imgsz=imgsz, conf=conf, iou=iou, classes=[0],
                                device=device, verbose=False)
        t_det += time.perf_counter() - t0
        for k, r in enumerate(results):
            f = start + k + 1
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
            sc = b.conf.cpu().numpy() if len(b) else np.zeros(0)
            if len(sc):
                all_dets.append(np.c_[np.full(len(sc), f), xyxy, sc])
            if cmc is not None:
                img = cv2.imread(chunk[k])
                t1 = time.perf_counter()
                affines.append(cmc.estimate(img, xyxy[sc >= cmc_mask_thresh]))
                t_cmc += time.perf_counter() - t1
            else:
                affines.append(np.eye(2, 3))
    dets = np.concatenate(all_dets) if all_dets else np.zeros((0, 6))
    np.savez_compressed(out_file, dets=dets, affines=np.stack(affines),
                        det_fps=len(paths) / max(t_det, 1e-9), cmc_ms=1000 * t_cmc / len(paths))
    return out_file


def load_cached(det_file: str | Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(det_file)
    return d["dets"], d["affines"]
