"""Exécution du tracker sur des détections en cache + post-traitement + écriture MOT."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .appearance import load_embeddings
from .detect import load_cached
from .tracker import OCByteTracker, TrackerConfig


def track_sequence(dets: np.ndarray, affines: np.ndarray, n_frames: int,
                   config: TrackerConfig, embs: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Retourne (pistes (K, 7) = frame,id,x1,y1,x2,y2,score ; images/seconde)."""
    tracker = OCByteTracker(config)
    out = []
    t0 = time.perf_counter()
    for f in range(1, n_frames + 1):
        sel = dets[:, 0] == f
        d = dets[sel, 1:6]
        A = affines[f - 1] if affines is not None and len(affines) >= f else None
        res = tracker.update(d, A, embs[sel] if embs is not None else None)
        if len(res):
            out.append(np.c_[np.full(len(res), f), res[:, 4], res[:, :4], res[:, 5]])
    fps = n_frames / max(time.perf_counter() - t0, 1e-9)
    tracks = np.concatenate(out) if out else np.zeros((0, 7))
    return tracks, fps


def interpolate_tracks(tracks: np.ndarray, max_gap: int = 20) -> np.ndarray:
    """Post-traitement HORS LIGNE : comble par interpolation linéaire les trous
    de moins de `max_gap` images dans chaque trajectoire (comme ByteTrack/OC-SORT
    pour leurs soumissions). Réduit les faux négatifs pendant les occlusions
    courtes, mais utilise le futur : à rapporter séparément du suivi en ligne."""
    if len(tracks) == 0:
        return tracks
    out = [tracks]
    for tid in np.unique(tracks[:, 1]):
        t = tracks[tracks[:, 1] == tid]
        t = t[np.argsort(t[:, 0])]
        for a, b in zip(t[:-1], t[1:]):
            gap = int(b[0] - a[0])
            if 1 < gap <= max_gap:
                for k in range(1, gap):
                    alpha = k / gap
                    row = a + (b - a) * alpha
                    row[0], row[1] = a[0] + k, tid
                    out.append(row[None])
    res = np.concatenate(out)
    return res[np.lexsort((res[:, 1], res[:, 0]))]


def write_mot(tracks: np.ndarray, path: str | Path) -> None:
    """Format MOTChallenge : frame,id,x,y,w,h,score,-1,-1,-1 (coordonnées 1-indexées non requises)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for f, tid, x1, y1, x2, y2, s in tracks:
            fh.write(f"{int(f)},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.3f},-1,-1,-1\n")


def run_tracker_on_cache(det_dir: str | Path, seqs: dict[str, int], out_dir: str | Path,
                         config: TrackerConfig, interpolate: bool = False) -> dict[str, float]:
    """Lance le tracker sur chaque séquence {nom: nb_images} et écrit
    out_dir/data/<seq>.txt (structure attendue par TrackEval). Retourne les FPS."""
    fps = {}
    for seq, n in seqs.items():
        det_file = Path(det_dir) / f"{seq}.npz"
        dets, aff = load_cached(det_file)
        embs = load_embeddings(det_file) if config.use_app else None
        if config.use_app and embs is None:
            raise FileNotFoundError(f"descripteurs d'apparence absents pour {det_file}")
        tracks, fps[seq] = track_sequence(dets, aff, n, config, embs)
        if interpolate:
            tracks = interpolate_tracks(tracks)
        write_mot(tracks, Path(out_dir) / "data" / f"{seq}.txt")
    return fps
