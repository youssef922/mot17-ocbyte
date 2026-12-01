"""Protocole expérimental : calibration sur la séquence de développement, ablation, sensibilité.

Découpage en trois :
  * entraînement du détecteur : MOT17-04, 05, 09
  * développement (calibration du tracker, choix du détecteur) : MOT17-11
  * validation (évaluation finale, jamais utilisée pour un choix) : MOT17-02, 10, 13

Toutes les expériences de suivi réutilisent les MÊMES détections en cache.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from .evaluate import evaluate_trackers
from .pipeline import run_tracker_on_cache
from .tracker import ABLATION_PRESETS, TrackerConfig, preset

FINAL = "G_F+calibration"
FINAL_INTERP = "H_G+interpolation"

# grille de la calibration (descente de coordonnées, un paramètre à la fois)
CALIB_GRID = {
    "track_high_thresh": [0.4, 0.5, 0.6],
    "max_age": [30, 60, 90],
    "app_weight": [0.25, 0.5, 1.0],
    "reid_thresh": [0.7, 0.8, 0.9],
}


def run_configs(configs: dict[str, tuple[TrackerConfig, bool]], det_dir, seq_lengths: dict[str, int],
                trackers_root, gt_folder, trackeval_root="TrackEval") -> pd.DataFrame:
    """configs = {nom: (TrackerConfig, interpolation?)}. Retourne métriques + FPS du tracker."""
    fps = {}
    for name, (cfg, interp) in configs.items():
        f = run_tracker_on_cache(det_dir, seq_lengths, Path(trackers_root) / name, cfg, interpolate=interp)
        fps[name] = sum(seq_lengths.values()) / sum(seq_lengths[s] / f[s] for s in f)
    df = evaluate_trackers(gt_folder, trackers_root, list(configs), list(seq_lengths), trackeval_root)
    df["FPS (tracker)"] = df.tracker.map(fps).round(0)
    return df


def _with(cfg: TrackerConfig, param: str, value) -> TrackerConfig:
    kw = {param: value}
    if param == "track_high_thresh":  # on garde l'écart ByteTrack : création = fiable + 0.1
        kw["new_track_thresh"] = round(value + 0.1, 2)
    return replace(cfg, **kw)


def calibrate(det_dir, dev_lengths: dict[str, int], trackers_root, gt_folder, base: TrackerConfig | None = None,
              grid: dict | None = None, trackeval_root="TrackEval", metric: str = "HOTA"):
    """Descente de coordonnées sur la séquence de DÉVELOPPEMENT : pour chaque
    hyperparamètre, on garde la valeur qui maximise `metric`, les autres fixés.
    Retourne (configuration calibrée, historique)."""
    cfg = base or preset("F_E+APP(DINOv2)")
    grid = grid or CALIB_GRID
    history = []
    for param, values in grid.items():
        configs = {f"{param}={v}": (_with(cfg, param, v), False) for v in values}
        df = run_configs(configs, det_dir, dev_lengths, Path(trackers_root) / f"calib_{param}", gt_folder,
                         trackeval_root)
        df = df[df.seq == "COMBINED"].reset_index(drop=True)
        df["param"], df["value"] = param, values
        best = values[int(df[metric].values.argmax())]
        cfg = _with(cfg, param, best)
        df["choisi"] = [v == best for v in values]
        history.append(df)
    return cfg, pd.concat(history, ignore_index=True)


def ablation_configs(final: TrackerConfig) -> dict[str, tuple[TrackerConfig, bool]]:
    cfgs = {name: (preset(name), False) for name in ABLATION_PRESETS}
    cfgs[FINAL] = (final, False)
    cfgs[FINAL_INTERP] = (final, True)
    return cfgs


def sensitivity(det_dir, seq_lengths, trackers_root, gt_folder, param: str, values,
                base: TrackerConfig | None = None, trackeval_root="TrackEval") -> pd.DataFrame:
    """Fait varier un seul hyperparamètre autour d'une configuration (analyse descriptive)."""
    base = base or preset("E_OC-BYTE+CMC")
    configs = {f"{param}={v}": (_with(base, param, v), False) for v in values}
    df = run_configs(configs, det_dir, seq_lengths, Path(trackers_root) / f"sens_{param}", gt_folder,
                     trackeval_root)
    df = df[df.seq == "COMBINED"].copy()
    df[param] = values
    return df
