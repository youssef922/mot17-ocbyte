"""Compensation du mouvement de caméra (CMC, Camera Motion Compensation).

Sur les séquences filmées caméra en main ou depuis un véhicule (MOT17-05,
-10, -11, -13), le déplacement apparent d'un piéton = son propre mouvement +
celui de la caméra. Le filtre de Kalman (vitesse constante) ne modélise que
le premier : la prédiction dérive et l'IoU avec la bonne détection chute.

On estime une transformation affine partielle (rotation + échelle +
translation) entre deux images consécutives à partir de points d'intérêt du
fond (Shi-Tomasi + flux optique de Lucas-Kanade + RANSAC). Les boîtes
détectées sont masquées pour ne pas confondre le mouvement des piétons avec
celui de la caméra.
"""
from __future__ import annotations

import cv2
import numpy as np


class CameraMotionEstimator:
    def __init__(self, downscale: int = 2, max_corners: int = 1000) -> None:
        self.downscale = downscale
        self.max_corners = max_corners
        self.prev_gray: np.ndarray | None = None
        self.prev_pts: np.ndarray | None = None

    def _features(self, gray: np.ndarray, boxes: np.ndarray | None) -> np.ndarray | None:
        mask = np.zeros_like(gray)
        h, w = gray.shape
        # on ignore une bordure de 2 % (artefacts, logos)
        mask[int(0.02 * h):int(0.98 * h), int(0.02 * w):int(0.98 * w)] = 255
        if boxes is not None:
            for x1, y1, x2, y2 in (np.asarray(boxes) / self.downscale).astype(int):
                mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0
        return cv2.goodFeaturesToTrack(gray, maxCorners=self.max_corners, qualityLevel=0.01,
                                       minDistance=1, blockSize=3, mask=mask)

    def estimate(self, frame_bgr: np.ndarray, boxes: np.ndarray | None = None) -> np.ndarray:
        """Retourne la matrice affine 2x3 qui envoie l'image t-1 vers l'image t
        (en coordonnées pleine résolution). Identité si l'estimation échoue."""
        A = np.eye(2, 3, dtype=np.float64)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.downscale > 1:
            gray = cv2.resize(gray, (gray.shape[1] // self.downscale, gray.shape[0] // self.downscale))
        pts = self._features(gray, boxes)

        if self.prev_gray is not None and self.prev_pts is not None and len(self.prev_pts) > 10:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None)
            ok = status.reshape(-1) == 1
            if ok.sum() > 10:
                M, inliers = cv2.estimateAffinePartial2D(self.prev_pts[ok], nxt[ok], method=cv2.RANSAC)
                if M is not None:
                    A = M.astype(np.float64)
                    A[:, 2] *= self.downscale  # translation remise à l'échelle
        self.prev_gray, self.prev_pts = gray, pts
        return A


def warp_state(mean: np.ndarray, cov: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Applique la transformation affine A (2x3) à un état de Kalman 8D (BoT-SORT)."""
    M, t = A[:, :2], A[:, 2]
    R8 = np.kron(np.eye(4), M)
    mean = R8 @ mean
    mean[:2] += t
    cov = R8 @ cov @ R8.T
    return mean, cov


def warp_boxes(boxes: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Applique A au centre des boîtes xyxy (la taille est mise à l'échelle par |det M|^0.5)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes
    M, t = A[:, :2], A[:, 2]
    s = np.sqrt(abs(np.linalg.det(M)))
    c = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
    wh = np.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], axis=1) * s
    c = c @ M.T + t
    return np.concatenate([c - wh / 2, c + wh / 2], axis=1)
