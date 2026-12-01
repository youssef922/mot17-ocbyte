"""Lecture de MOT17 et conversion au format YOLO (Ultralytics).

Structure attendue (archive officielle https://motchallenge.net/data/MOT17.zip) :

    MOT17/train/MOT17-02-FRCNN/
        img1/000001.jpg ...
        gt/gt.txt          frame,id,x,y,w,h,flag,classe,visibilité
        det/det.txt        détections publiques (non utilisées ici)
        seqinfo.ini

Chaque séquence existe en 3 copies (DPM, FRCNN, SDP) dont seules les
détections publiques diffèrent : images et vérité terrain sont identiques.
On n'utilise donc que les copies « -FRCNN » pour ne pas tripler les données.

Découpage SANS FUITE en trois, par séquence entière (jamais des images d'une
même vidéo dans deux ensembles) : entraînement du détecteur, développement
(réglage du tracker, choix du détecteur) et validation (mesure finale seule).
"""
from __future__ import annotations

import configparser
import os
from pathlib import Path

import numpy as np

TRAIN_SEQS = ["MOT17-04", "MOT17-05", "MOT17-09"]   # entraînement du détecteur
DEV_SEQS = ["MOT17-11"]                             # calibration du tracker / choix du détecteur
VAL_SEQS = ["MOT17-02", "MOT17-10", "MOT17-13"]
TEST_SEQS = ["MOT17-01", "MOT17-03", "MOT17-06", "MOT17-07", "MOT17-08", "MOT17-12", "MOT17-14"]
DETECTOR_SUFFIX = "-FRCNN"

# Caméra fixe / mobile (d'après la description officielle de MOTChallenge)
CAMERA_MOTION = {
    "MOT17-02": "fixe", "MOT17-04": "fixe", "MOT17-09": "fixe",
    "MOT17-05": "mobile", "MOT17-10": "mobile", "MOT17-11": "mobile", "MOT17-13": "mobile",
}

# Classes MOT17 : 1 piéton, 2 personne sur véhicule, 7 personne statique,
# 8 distracteur, 12 reflet ... On entraîne le détecteur sur « toute personne
# réelle » (1, 2, 7) : à l'évaluation les classes 2 et 7 sont ignorées, donc
# les détecter ne pénalise pas, et cela évite d'apprendre au modèle à rater
# des gens assis ou à vélo.
PERSON_CLASSES = (1, 2, 7)


def seq_name(seq: str) -> str:
    return seq if seq.endswith(("-FRCNN", "-DPM", "-SDP")) else seq + DETECTOR_SUFFIX


def read_seqinfo(seq_dir: str | Path) -> dict:
    cp = configparser.ConfigParser()
    cp.read(Path(seq_dir) / "seqinfo.ini")
    s = cp["Sequence"]
    return {
        "name": s["name"],
        "length": int(s["seqLength"]),
        "width": int(s["imWidth"]),
        "height": int(s["imHeight"]),
        "fps": float(s["frameRate"]),
        "img_dir": s.get("imDir", "img1"),
        "ext": s.get("imExt", ".jpg"),
    }


def frame_paths(seq_dir: str | Path) -> list[Path]:
    info = read_seqinfo(seq_dir)
    d = Path(seq_dir) / info["img_dir"]
    return [d / f"{i:06d}{info['ext']}" for i in range(1, info["length"] + 1)]


def load_gt(seq_dir: str | Path) -> np.ndarray:
    """Retourne le gt brut (N, 9) : frame,id,x,y,w,h,flag,classe,visibilité."""
    return np.loadtxt(Path(seq_dir) / "gt" / "gt.txt", delimiter=",", ndmin=2)


def mot17_to_yolo(mot_root: str | Path, out_root: str | Path,
                  train_seqs=TRAIN_SEQS, val_seqs=VAL_SEQS, min_visibility: float = 0.1,
                  frame_stride: int = 1, stride_overrides: dict | None = None,
                  names: list[str] | None = None) -> Path:
    """Crée un jeu de données YOLO (liens symboliques vers les images, pas de copie).

    frame_stride > 1 sous-échantillonne les images d'entraînement (images
    consécutives quasi identiques -> on peut réduire le temps d'entraînement).
    stride_overrides : pas propre à une séquence, pour rééquilibrer (ex. MOT17-04,
    45 piétons/image, dominerait sinon l'entraînement).
    names : liste des classes du modèle de départ (ex. les 80 classes COCO). Les
    piétons sont étiquetés en classe 0 (« person » dans COCO) : la tête de
    détection pré-entraînée est alors CONSERVÉE au lieu d'être réinitialisée.
    Retourne le chemin du fichier data.yaml.
    """
    stride_overrides = stride_overrides or {}
    mot_root, out_root = Path(mot_root), Path(out_root)
    stats = {}
    for split, seqs in (("train", train_seqs), ("val", val_seqs)):
        img_out = out_root / "images" / split
        lbl_out = out_root / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        n_img = n_box = 0
        for seq in seqs:
            sdir = mot_root / "train" / seq_name(seq)
            info = read_seqinfo(sdir)
            W, H = info["width"], info["height"]
            gt = load_gt(sdir)
            keep = np.isin(gt[:, 7], PERSON_CLASSES) & (gt[:, 8] >= min_visibility)
            gt = gt[keep]
            stride = stride_overrides.get(seq, frame_stride) if split == "train" else 1
            for f in range(1, info["length"] + 1, stride):
                src = sdir / info["img_dir"] / f"{f:06d}{info['ext']}"
                stem = f"{seq}_{f:06d}"
                dst = img_out / f"{stem}{info['ext']}"
                if not dst.exists():
                    os.symlink(src.resolve(), dst)
                rows = gt[gt[:, 0] == f]
                lines = []
                for _, _, x, y, w, h, *_ in rows:
                    # on rogne les boîtes qui sortent de l'image
                    x1, y1 = max(x, 0), max(y, 0)
                    x2, y2 = min(x + w, W), min(y + h, H)
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                    lines.append(f"0 {cx:.6f} {cy:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                (lbl_out / f"{stem}.txt").write_text("\n".join(lines))
                n_img += 1
                n_box += len(lines)
        stats[split] = (n_img, n_box)

    yaml_path = out_root / "data.yaml"
    names = list(names) if names else ["pedestrian"]
    names_yaml = "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    yaml_path.write_text(f"path: {out_root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names_yaml}")
    for k, (ni, nb) in stats.items():
        print(f"[{k}] {ni} images, {nb} boîtes")
    return yaml_path


def dataset_statistics(mot_root: str | Path, seqs) -> list[dict]:
    """Statistiques descriptives par séquence (pour le rapport)."""
    rows = []
    for seq in seqs:
        sdir = Path(mot_root) / "train" / seq_name(seq)
        info = read_seqinfo(sdir)
        gt = load_gt(sdir)
        ped = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
        rows.append({
            "séquence": seq,
            "caméra": CAMERA_MOTION.get(seq, "?"),
            "résolution": f"{info['width']}x{info['height']}",
            "fps": info["fps"],
            "images": info["length"],
            "identités": int(len(np.unique(ped[:, 1]))),
            "boîtes": int(len(ped)),
            "piétons/image": round(len(ped) / info["length"], 1),
            "visibilité moy.": round(float(ped[:, 8].mean()), 2),
        })
    return rows
