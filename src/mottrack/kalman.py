"""Filtre de Kalman à vitesse constante pour boîtes englobantes.

État (8D) : x = [cx, cy, w, h, vcx, vcy, vw, vh]^T
Mesure (4D) : z = [cx, cy, w, h]^T

On modélise directement la largeur et la hauteur (et non l'aire + le ratio
comme dans SORT/OC-SORT) : cela donne des boîtes mieux ajustées quand la
largeur d'un piéton change (bras, jambes), comme proposé par BoT-SORT.
Les bruits de processus et de mesure sont proportionnels à la taille de la
boîte, ce qui rend le filtre invariant à l'échelle (un piéton lointain bouge
moins en pixels qu'un piéton proche).
"""
from __future__ import annotations

import numpy as np

# Poids des bruits (valeurs de ByteTrack/BoT-SORT, exprimées en fraction de la taille)
STD_WEIGHT_POSITION = 1.0 / 20
STD_WEIGHT_VELOCITY = 1.0 / 160


class KalmanFilterXYWH:
    """Filtre de Kalman linéaire, modèle à vitesse constante (dt = 1 image)."""

    ndim = 4

    def __init__(self) -> None:
        dt = 1.0
        # Matrice de transition F : position += vitesse * dt
        self._F = np.eye(2 * self.ndim)
        for i in range(self.ndim):
            self._F[i, self.ndim + i] = dt
        # Matrice d'observation H : on observe seulement [cx, cy, w, h]
        self._H = np.eye(self.ndim, 2 * self.ndim)

    # ------------------------------------------------------------------ init
    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Crée une piste à partir d'une première mesure (vitesse nulle, forte incertitude)."""
        mean = np.r_[z, np.zeros(self.ndim)]
        w, h = z[2], z[3]
        std = [
            2 * STD_WEIGHT_POSITION * w, 2 * STD_WEIGHT_POSITION * h,
            2 * STD_WEIGHT_POSITION * w, 2 * STD_WEIGHT_POSITION * h,
            10 * STD_WEIGHT_VELOCITY * w, 10 * STD_WEIGHT_VELOCITY * h,
            10 * STD_WEIGHT_VELOCITY * w, 10 * STD_WEIGHT_VELOCITY * h,
        ]
        cov = np.diag(np.square(std))
        return mean, cov

    # --------------------------------------------------------------- predict
    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x' = F x ;  P' = F P F^T + Q."""
        w, h = max(mean[2], 1.0), max(mean[3], 1.0)
        std = [
            STD_WEIGHT_POSITION * w, STD_WEIGHT_POSITION * h,
            STD_WEIGHT_POSITION * w, STD_WEIGHT_POSITION * h,
            STD_WEIGHT_VELOCITY * w, STD_WEIGHT_VELOCITY * h,
            STD_WEIGHT_VELOCITY * w, STD_WEIGHT_VELOCITY * h,
        ]
        Q = np.diag(np.square(std))
        mean = self._F @ mean
        cov = self._F @ cov @ self._F.T + Q
        return mean, cov

    # ---------------------------------------------------------------- update
    def project(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Projette l'état dans l'espace de mesure : (H x, H P H^T + R)."""
        w, h = max(mean[2], 1.0), max(mean[3], 1.0)
        std = [STD_WEIGHT_POSITION * w, STD_WEIGHT_POSITION * h,
               STD_WEIGHT_POSITION * w, STD_WEIGHT_POSITION * h]
        R = np.diag(np.square(std))
        return self._H @ mean, self._H @ cov @ self._H.T + R

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Correction : K = P H^T S^-1 ; x = x + K (z - Hx) ; P = (I - K H) P."""
        proj_mean, S = self.project(mean, cov)
        # Résolution par Cholesky (plus stable que l'inversion explicite)
        chol = np.linalg.cholesky(S)
        PHt = cov @ self._H.T
        K = np.linalg.solve(chol.T, np.linalg.solve(chol, PHt.T)).T
        innovation = z - proj_mean
        mean = mean + K @ innovation
        cov = cov - K @ S @ K.T
        return mean, cov


def xyxy_to_cxcywh(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, dtype=float)
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])


def cxcywh_to_xyxy(z: np.ndarray) -> np.ndarray:
    cx, cy, w, h = z[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
