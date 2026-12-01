"""Tests : `python -m pytest tests -q` (ou `python tests/test_pipeline.py`).

Vérifient le filtre de Kalman, l'IoU, le CMC, le tracker et l'évaluation
TrackEval de bout en bout sur une séquence synthétique.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mottrack.association import iou_matrix, linear_assignment  # noqa: E402
from mottrack.cmc import CameraMotionEstimator  # noqa: E402
from mottrack.kalman import KalmanFilterXYWH  # noqa: E402
from mottrack.pipeline import interpolate_tracks, run_tracker_on_cache  # noqa: E402
from mottrack.synthetic import make_sequence, synthetic_embeddings  # noqa: E402
from mottrack.tracker import ABLATION_PRESETS, OCByteTracker, TrackerConfig, preset  # noqa: E402


def test_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]], atol=1e-6)
    m, ua, ub = linear_assignment(iou_matrix(a, b), 0.5)
    assert m.tolist() == [[0, 0]] and len(ua) == 0 and ub.tolist() == [1, 2]


def test_kalman_constant_velocity():
    kf = KalmanFilterXYWH()
    mean, cov = kf.initiate(np.array([100, 100, 40, 100.0]))
    for t in range(1, 30):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, np.array([100 + 3 * t, 100, 40, 100.0]))
    assert abs(mean[4] - 3.0) < 0.2, mean  # la vitesse estimée converge vers 3 px/image


def test_cmc_recovers_translation():
    rng = np.random.default_rng(0)
    big = cv2.GaussianBlur(rng.integers(0, 255, (300, 500, 3), dtype=np.uint8), (0, 0), 2)
    est = CameraMotionEstimator(downscale=1)
    est.estimate(big[:, 0:400])
    A = est.estimate(big[:, 5:405])  # la caméra se déplace de 5 px vers la droite
    assert abs(A[0, 2] + 5) < 0.5 and abs(A[1, 2]) < 0.5, A


def test_identity_kept_through_occlusion():
    tr = OCByteTracker(TrackerConfig(use_ocm=True, use_ocr=True, use_oru=True))
    ids = []
    for f in range(1, 41):
        x = 10 + 4 * f
        dets = np.zeros((0, 5)) if 15 <= f <= 22 else np.array([[x, 50, x + 40, 150, 0.9]])
        out = tr.update(dets)
        if len(out):
            ids.append(int(out[0, 4]))
    assert len(set(ids)) == 1, ids  # une seule identité malgré 8 images d'occlusion


def test_reid_recovers_identity_after_jump():
    """Après 20 images d'occlusion, le piéton réapparaît décalé (IoU nulle avec la
    prédiction) : seule la ré-identification par l'apparence garde son identité."""
    rng = np.random.default_rng(0)
    e_a = rng.normal(size=16); e_a /= np.linalg.norm(e_a)
    e_b = rng.normal(size=16); e_b /= np.linalg.norm(e_b)
    for use_app, expected in ((False, 2), (True, 1)):
        tr = OCByteTracker(TrackerConfig(use_app=use_app, max_age=60, reid_thresh=0.8))
        ids = []
        for f in range(1, 61):
            if f <= 20:
                box = [100, 50, 140, 150]
            elif f <= 40:
                box = None
            else:
                box = [180, 50, 220, 150]   # réapparaît 80 px plus loin, immobile entre-temps
            dets = np.zeros((0, 5)) if box is None else np.array([[*box, 0.9]])
            embs = np.zeros((0, 16)) if box is None else (e_a + 0.05 * e_b)[None]
            out = tr.update(dets, None, embs)
            ids += [int(i) for i in out[:, 4]]
        assert len(set(ids)) == expected, (use_app, set(ids))


def test_interpolation():
    t = np.array([[1, 1, 0, 0, 10, 10, 0.9], [4, 1, 30, 0, 40, 10, 0.9]])
    r = interpolate_tracks(t)
    assert len(r) == 4 and np.allclose(r[1, 2], 10)


def test_end_to_end_trackeval(tmp_path=None):
    tmp = Path(tmp_path or "/tmp/mottrack_test")
    gt_root = tmp / "gt"
    seq_dir, dets = make_sequence(gt_root, "SYNTH-01", n_frames=150)
    ids = dets[:, 6].copy()
    ids[ids < 0] = ids.max() + 1          # toutes les fausses alarmes partagent un même « visage »
    embs = synthetic_embeddings(ids)
    dets = dets[:, :6]
    # CMC calculé sur les images synthétiques, comme pour MOT17
    est = CameraMotionEstimator()
    affines = []
    for f in range(1, 151):
        img = cv2.imread(str(seq_dir / "img1" / f"{f:06d}.jpg"))
        d = dets[dets[:, 0] == f]
        affines.append(est.estimate(img, d[d[:, 5] > 0.5, 1:5]))
    det_dir = tmp / "dets"
    det_dir.mkdir(parents=True, exist_ok=True)
    np.savez(det_dir / "SYNTH-01.npz", dets=dets, affines=np.stack(affines))
    np.save(det_dir / "SYNTH-01.emb.npy", embs)

    trk_root = tmp / "trackers"
    for name in ABLATION_PRESETS:
        run_tracker_on_cache(det_dir, {"SYNTH-01": 150}, trk_root / name, preset(name))
    from mottrack.evaluate import evaluate_trackers, summary_table
    df = evaluate_trackers(gt_root, trk_root, ABLATION_PRESETS, ["SYNTH-01"],
                           trackeval_root=os.environ.get("MOTTRACK_TRACKEVAL", ROOT.parent / "TrackEval"))
    tab = summary_table(df)
    print(tab.to_string())
    assert len(tab) == len(ABLATION_PRESETS) and (tab.HOTA > 30).all()
    return tab


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
