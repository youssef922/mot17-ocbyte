"""Interface en ligne de commande : tout le pipeline du notebook, sur une machine (ou un conteneur) avec GPU.

    mottrack demo --video rue.mp4 --out rue_suivi.mp4            # démo sur n'importe quelle vidéo
    mottrack all --mot-root /data/MOT17 --out /outputs          # tout, de bout en bout

ou étape par étape :

    mottrack prepare  --mot-root /data/MOT17 --out /outputs/yolo
    mottrack train    --data /outputs/yolo/data.yaml --project /outputs/runs
    mottrack detect   --mot-root /data/MOT17 --weights /outputs/runs/det/weights/last.pt --out /outputs/cache/ft
    mottrack embed    --mot-root /data/MOT17 --dets /outputs/cache/ft
    mottrack evaluate --mot-root /data/MOT17 --dets /outputs/cache/ft --out /outputs/eval_ft
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data import DEV_SEQS, VAL_SEQS, mot17_to_yolo, read_seqinfo, seq_name

DEFAULT_MODEL = os.environ.get("MOTTRACK_MODEL", "yolo11m.pt")  # chemin local dans l'image Docker


def _trackeval_root(out: Path) -> Path:
    return Path(os.environ.get("MOTTRACK_TRACKEVAL", out / "TrackEval"))


def _device(d: str):
    return int(d) if d.isdigit() else d


def _lengths(mot_root: Path, seqs) -> dict[str, int]:
    return {seq_name(s): read_seqinfo(mot_root / "train" / seq_name(s))["length"] for s in seqs}


def cmd_prepare(mot_root, out, frame_stride=3, model=DEFAULT_MODEL):
    from ultralytics import YOLO
    names = list(YOLO(model).names.values())  # piéton = classe 0 « person » : tête COCO conservée
    return mot17_to_yolo(mot_root, out, frame_stride=frame_stride, stride_overrides={"MOT17-04": 6}, names=names)


def cmd_train(data, model=DEFAULT_MODEL, imgsz=1280, epochs=15, batch=8, project="runs", device="0"):
    from ultralytics import YOLO
    run = Path(project) / "det"
    last = run / "weights" / "last.pt"
    if (run / "DONE").exists():
        print("entraînement déjà terminé :", last)
    elif last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(model).train(data=str(data), imgsz=imgsz, epochs=epochs, batch=batch, project=str(project), name="det",
                          exist_ok=True, device=_device(device), seed=0, deterministic=True, cos_lr=True,
                          close_mosaic=min(5, epochs), val=False, freeze=10, optimizer="AdamW", lr0=0.0005,
                          warmup_epochs=1, workers=2, plots=True)
    (run / "DONE").touch()
    return last


def cmd_detect(mot_root, weights, out, imgsz=1280, device="0"):
    from ultralytics import YOLO

    from .detect import detect_sequence
    model = YOLO(str(weights))
    for s in DEV_SEQS + VAL_SEQS:
        f = Path(out) / f"{seq_name(s)}.npz"
        if not f.exists():
            detect_sequence(model, Path(mot_root) / "train" / seq_name(s), f, imgsz=imgsz, device=_device(device))
            print("détections :", f)


def cmd_embed(mot_root, dets, device="0"):
    from .appearance import AppearanceEncoder, compute_embeddings
    enc = AppearanceEncoder(_device(device), allow_random=os.environ.get("MOTTRACK_ALLOW_RANDOM_APPEARANCE") == "1")
    for s in DEV_SEQS + VAL_SEQS:
        f = Path(dets) / f"{seq_name(s)}.npz"
        if not Path(str(f).replace(".npz", ".emb.npy")).exists():
            compute_embeddings(enc, Path(mot_root) / "train" / seq_name(s), f)
            print("descripteurs :", f)
    return enc.name


def cmd_evaluate(mot_root, dets, out):
    """Calibration sur la séquence de développement, puis ablation sur la validation."""
    from .evaluate import summary_table
    from .experiments import ablation_configs, calibrate, run_configs
    from .report import save_table
    mot_root, out = Path(mot_root), Path(out)
    te = _trackeval_root(out)
    gt = mot_root / "train"
    cfg, hist = calibrate(dets, _lengths(mot_root, DEV_SEQS), out / "trackers" / "calib", gt, trackeval_root=te)
    dev_hota = float(hist[hist.param == hist.param.iloc[-1]].HOTA.max())
    df = run_configs(ablation_configs(cfg), dets, _lengths(mot_root, VAL_SEQS), out / "trackers" / "ablation", gt, te)
    res = out / "results"
    tab = summary_table(df)
    save_table(tab, res, "ablation")
    save_table(hist[["param", "value", "HOTA", "AssA", "IDF1", "IDSW", "choisi"]], res, "calibration")
    df.to_csv(res / "ablation_all.csv", index=False)
    (res / "calibrated_config.json").write_text(json.dumps({"dev_HOTA": dev_hota, "config": cfg.to_dict()}, indent=2))
    print(tab.to_string())
    return dev_hota, tab


def cmd_all(mot_root, out, model=DEFAULT_MODEL, imgsz=1280, epochs=15, batch=8, device="0", skip_train=False):
    """Pipeline complet : entraînement, détection (fine-tuné et COCO), apparence, calibration sur MOT17-11,
    choix du détecteur sur MOT17-11, ablation sur la validation."""
    mot_root, out = Path(mot_root), Path(out)
    detectors = {"coco": model}
    if not skip_train:
        data = cmd_prepare(mot_root, out / "yolo", model=model)
        detectors["ft"] = str(cmd_train(data, model, imgsz, epochs, batch, out / "runs", device))
    scores = {}
    for tag, w in detectors.items():
        cache = out / "cache" / tag
        cmd_detect(mot_root, w, cache, imgsz, device)
        cmd_embed(mot_root, cache, device)
        scores[tag], _ = cmd_evaluate(mot_root, cache, out / f"eval_{tag}")
    best = max(scores, key=scores.get)
    summary = {"dev_HOTA": scores, "detecteur_retenu": best, "resultats": str(out / f"eval_{best}" / "results")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(prog="mottrack", description="Suivi multi-objets OC-BYTE sur MOT17")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, device=True):
        if device:
            p.add_argument("--device", default="0", help="GPU (0, 1...) ou cpu")

    p = sub.add_parser("all", help="pipeline complet, de l'entraînement aux tableaux de résultats")
    p.add_argument("--mot-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--skip-train", action="store_true", help="détecteur COCO seul, sans fine-tuning")
    common(p)

    p = sub.add_parser("demo", help="suit les piétons d'une vidéo et écrit la vidéo annotée")
    p.add_argument("--video", default=os.environ.get("MOTTRACK_DEMO_VIDEO"),
                   help="vidéo d'entrée (par défaut : la vidéo de test intégrée à l'image Docker)")
    p.add_argument("--out", default="demo_suivi.mp4")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--no-app", action="store_true", help="sans l'apparence DINOv2 (plus rapide)")
    p.add_argument("--max-frames", type=int, default=None)
    common(p)

    p = sub.add_parser("prepare", help="convertit MOT17 au format YOLO")
    p.add_argument("--mot-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frame-stride", type=int, default=3)

    p = sub.add_parser("train", help="fine-tune le détecteur (backbone gelé, tête COCO conservée)")
    p.add_argument("--data", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--project", default="runs")
    common(p)

    p = sub.add_parser("detect", help="détections + mouvement de caméra (développement + validation), en cache")
    p.add_argument("--mot-root", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--imgsz", type=int, default=1280)
    common(p)

    p = sub.add_parser("embed", help="descripteurs d'apparence DINOv2 des détections en cache")
    p.add_argument("--mot-root", required=True)
    p.add_argument("--dets", required=True)
    common(p)

    p = sub.add_parser("evaluate", help="calibration sur MOT17-11 puis ablation sur la validation (TrackEval)")
    p.add_argument("--mot-root", required=True)
    p.add_argument("--dets", required=True)
    p.add_argument("--out", default="outputs")

    a = ap.parse_args()
    if a.cmd == "demo":
        if not a.video:
            ap.error("--video est requis (aucune vidéo de test par défaut)")
        from .demo import run_demo
        run_demo(a.video, a.out, a.model, a.imgsz, _device(a.device), not a.no_app, a.max_frames)
    elif a.cmd == "all":
        cmd_all(a.mot_root, a.out, a.model, a.imgsz, a.epochs, a.batch, a.device, a.skip_train)
    elif a.cmd == "prepare":
        cmd_prepare(a.mot_root, a.out, a.frame_stride)
    elif a.cmd == "train":
        cmd_train(a.data, a.model, a.imgsz, a.epochs, a.batch, a.project, a.device)
    elif a.cmd == "detect":
        cmd_detect(a.mot_root, a.weights, a.out, a.imgsz, a.device)
    elif a.cmd == "embed":
        cmd_embed(a.mot_root, a.dets, a.device)
    elif a.cmd == "evaluate":
        cmd_evaluate(a.mot_root, a.dets, a.out)


if __name__ == "__main__":
    main()
