"""Fonctions d'association : IoU, coût de direction (OCM) et affectation hongroise."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre deux ensembles de boîtes xyxy. a: (N,4), b: (M,4) -> (N,M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def direction_consistency(track_dirs: np.ndarray, track_prev_obs: np.ndarray,
                          det_boxes: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Terme OCM (Observation-Centric Momentum, OC-SORT).

    Pour chaque piste on connaît sa direction de mouvement historique v_hist
    (vecteur unitaire calculé entre deux observations réelles espacées de
    delta_t images). Pour chaque détection candidate on calcule la direction
    v_cand entre l'ancienne observation de la piste et le centre de la
    détection. Le score vaut (pi/2 - |theta|)/pi, dans [-0.5, 0.5] :
    +0.5 si les directions sont identiques, -0.5 si elles sont opposées.

    Retourne une matrice (N_tracks, M_dets), nulle pour les pistes sans historique.
    """
    n, m = len(track_dirs), len(det_boxes)
    if n == 0 or m == 0:
        return np.zeros((n, m))
    det_c = np.stack([(det_boxes[:, 0] + det_boxes[:, 2]) / 2,
                      (det_boxes[:, 1] + det_boxes[:, 3]) / 2], axis=1)
    prev_c = np.stack([(track_prev_obs[:, 0] + track_prev_obs[:, 2]) / 2,
                       (track_prev_obs[:, 1] + track_prev_obs[:, 3]) / 2], axis=1)
    v_cand = det_c[None, :, :] - prev_c[:, None, :]                 # (N, M, 2)
    v_cand /= np.linalg.norm(v_cand, axis=2, keepdims=True) + 1e-6
    cos = np.clip((v_cand * track_dirs[:, None, :]).sum(axis=2), -1.0, 1.0)
    theta = np.arccos(cos)                                          # angle de moment
    score = (np.pi / 2 - np.abs(theta)) / np.pi
    return score * valid[:, None]


def linear_assignment(score: np.ndarray, thresh: float):
    """Affectation hongroise qui MAXIMISE `score`, en rejetant les paires < thresh.

    Retourne (matches [K,2], lignes_non_affectées, colonnes_non_affectées).
    """
    n, m = score.shape
    if n == 0 or m == 0:
        return np.empty((0, 2), dtype=int), np.arange(n), np.arange(m)
    rows, cols = linear_sum_assignment(-score)
    keep = score[rows, cols] >= thresh
    matches = np.stack([rows[keep], cols[keep]], axis=1).astype(int)
    um_rows = np.setdiff1d(np.arange(n), matches[:, 0])
    um_cols = np.setdiff1d(np.arange(m), matches[:, 1])
    return matches, um_rows, um_cols
