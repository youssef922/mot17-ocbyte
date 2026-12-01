"""Évaluation avec TrackEval (implémentation officielle de HOTA, Luiten et al., IJCV 2021).

Métriques rapportées :
  HOTA  = sqrt(DetA * AssA), moyenne sur les seuils IoU 0.05..0.95 ;
          équilibre détection et association (métrique principale).
  DetA  : précision de détection ;  AssA : précision d'association.
  MOTA  = 1 - (FN + FP + IDSW) / GT   ; dominée par la détection.
  IDF1  : F1 des identités (préservation des identités sur la durée).
  IDSW  : nombre de changements d'identité.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

TRACKEVAL_URL = "https://github.com/JonathonLuiten/TrackEval.git"


def setup_trackeval(root: str | Path = "TrackEval"):
    """Clone TrackEval et corrige les alias NumPy supprimés (np.float, np.int, np.bool)
    qui font planter le dépôt avec NumPy >= 1.24. Retourne le module importé."""
    root = Path(root)
    if not root.exists():
        subprocess.run(["git", "clone", "--depth", "1", TRACKEVAL_URL, str(root)], check=True)
    for py in (root / "trackeval").rglob("*.py"):
        src = py.read_text()
        new = re.sub(r"np\.float\b", "float", src)
        new = re.sub(r"np\.int\b", "int", new)
        new = re.sub(r"np\.bool\b", "bool", new)
        if new != src:
            py.write_text(new)
    if str(root.resolve()) not in sys.path:
        sys.path.insert(0, str(root.resolve()))
    import trackeval  # noqa: E402
    return trackeval


def evaluate_trackers(gt_folder: str | Path, trackers_folder: str | Path, tracker_names: list[str],
                      seqs: list[str], trackeval_root: str | Path = "TrackEval", benchmark: str = "MOT17"):
    """Évalue plusieurs trackers sur une liste de séquences.

    gt_folder       : dossier contenant <seq>/gt/gt.txt et <seq>/seqinfo.ini (ex. MOT17/train)
    trackers_folder : dossier contenant <tracker>/data/<seq>.txt
    Retourne un DataFrame pandas (une ligne par tracker x séquence, + 'COMBINED').
    """
    import pandas as pd

    trackeval = setup_trackeval(trackeval_root)
    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                     "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                     "DISPLAY_LESS_PROGRESS": True, "USE_PARALLEL": False})
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({"GT_FOLDER": str(gt_folder), "TRACKERS_FOLDER": str(trackers_folder),
                   "TRACKERS_TO_EVAL": tracker_names, "BENCHMARK": benchmark,
                   "SKIP_SPLIT_FOL": True, "SEQ_INFO": {s: None for s in seqs},
                   "PRINT_CONFIG": False})
    evaluator = trackeval.Evaluator(eval_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    mcfg = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(mcfg), trackeval.metrics.Identity(mcfg)]
    res, _ = evaluator.evaluate([dataset], metrics)
    res = res["MotChallenge2DBox"]

    rows = []
    for trk in tracker_names:
        for seq, per_cls in res[trk].items():
            r = per_cls["pedestrian"]
            rows.append({
                "tracker": trk, "seq": "COMBINED" if seq == "COMBINED_SEQ" else seq,
                "HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])),
                "DetA": 100 * float(np.mean(r["HOTA"]["DetA"])),
                "AssA": 100 * float(np.mean(r["HOTA"]["AssA"])),
                "MOTA": 100 * float(r["CLEAR"]["MOTA"]),
                "IDF1": 100 * float(r["Identity"]["IDF1"]),
                "IDSW": int(r["CLEAR"]["IDSW"]),
                "FP": int(r["CLEAR"]["CLR_FP"]),
                "FN": int(r["CLEAR"]["CLR_FN"]),
                "Frag": int(r["CLEAR"]["Frag"]),
            })
    return pd.DataFrame(rows)


def summary_table(df, seq: str = "COMBINED", digits: int = 1):
    cols = ["tracker", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "FP", "FN"]
    return df[df.seq == seq][cols].round(digits).reset_index(drop=True)
