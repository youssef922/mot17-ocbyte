"""Apparence « zéro-shot » par un modèle de fondation (DINOv2), sans aucun entraînement.

Les trackers à ré-identification (BoT-SORT-ReID, Deep OC-SORT, StrongSORT)
entraînent un réseau dédié sur des bases de ré-identification de personnes
(Market-1501, MSMT17...). Ici on n'entraîne rien : on utilise tel quel
DINOv2 ViT-S/14 (Oquab et al., 2023), appris de façon auto-supervisée sur
142 M d'images. Ses descripteurs globaux (token CLS, 384 dimensions) sont
assez discriminants pour distinguer des piétons habillés différemment.

Chaîne de repli si le téléchargement échoue : ResNet-50 ImageNet
(torchvision), puis un ResNet-18 non entraîné (uniquement pour les tests).
Le nom du modèle réellement utilisé est affiché et sauvegardé.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .data import frame_paths

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class AppearanceEncoder:
    def __init__(self, device: str | int = "cuda", crop_hw: tuple[int, int] = (224, 112),
                 allow_random: bool = False) -> None:
        import torch

        self.torch = torch
        self.device = f"cuda:{device}" if isinstance(device, int) else device
        if self.device != "cpu" and not torch.cuda.is_available():
            self.device = "cpu"
        self.crop_hw = crop_hw
        self.model, self.name = None, None
        try:
            import timm
            self.model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                           num_classes=0, dynamic_img_size=True)
            self.name = "DINOv2 ViT-S/14 (timm)"
        except Exception as e:  # pas de réseau, timm absent...
            print("DINOv2 indisponible :", repr(e)[:150])
        if self.model is None:
            try:
                import torchvision
                self.model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
                self.model.fc = torch.nn.Identity()
                self.name = "ResNet-50 ImageNet (repli)"
            except Exception as e:
                print("ResNet-50 indisponible :", repr(e)[:150])
        if self.model is None:
            if not allow_random:
                raise RuntimeError("Aucun modèle d'apparence téléchargeable.")
            import torchvision
            self.model = torchvision.models.resnet18(weights=None)
            self.model.fc = torch.nn.Identity()
            self.name = "ResNet-18 NON entraîné (test uniquement)"
        self.model = self.model.eval().to(self.device)
        self.half = self.device != "cpu"
        if self.half:
            self.model = self.model.half()
        print("Modèle d'apparence :", self.name)

    def _crops(self, img: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        H, W = img.shape[:2]
        h, w = self.crop_hw
        out = np.zeros((len(boxes), h, w, 3), dtype=np.float32)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            x1, y1 = int(max(0, x1)), int(max(0, y1))
            x2, y2 = int(min(W, x2)), int(min(H, y2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            crop = cv2.resize(img[y1:y2, x1:x2], (w, h))[:, :, ::-1].astype(np.float32) / 255.0
            out[i] = (crop - MEAN) / STD
        return out

    def embed(self, img_bgr: np.ndarray, boxes: np.ndarray, batch: int = 256) -> np.ndarray:
        """Descripteurs L2-normalisés (N, D) en float16."""
        torch = self.torch
        if len(boxes) == 0:
            return np.zeros((0, 1), dtype=np.float16)
        crops = self._crops(img_bgr, np.asarray(boxes))
        feats = []
        with torch.no_grad():
            for s in range(0, len(crops), batch):
                x = torch.from_numpy(crops[s:s + batch]).permute(0, 3, 1, 2).to(self.device)
                x = x.half() if self.half else x
                f = self.model(x).float()
                f = torch.nn.functional.normalize(f, dim=1)
                feats.append(f.cpu().numpy())
        return np.concatenate(feats).astype(np.float16)


def compute_embeddings(encoder: AppearanceEncoder, seq_dir: str | Path, det_file: str | Path,
                       min_score: float = 0.3) -> Path:
    """Calcule un descripteur par détection de score >= min_score (les détections
    plus faibles ne servent qu'à l'association IoU de BYTE). Sauvegarde
    <det_file>.emb.npy, aligné ligne à ligne sur les détections (zéros sinon)."""
    d = np.load(det_file)
    dets = d["dets"]
    out = Path(str(det_file).replace(".npz", ".emb.npy"))
    embs = None
    paths = frame_paths(seq_dir)
    for f in np.unique(dets[:, 0]).astype(int):
        idx = np.where((dets[:, 0] == f) & (dets[:, 5] >= min_score))[0]
        if len(idx) == 0:
            continue
        e = encoder.embed(cv2.imread(str(paths[f - 1])), dets[idx, 1:5])
        if embs is None:
            embs = np.zeros((len(dets), e.shape[1]), dtype=np.float16)
        embs[idx] = e
    if embs is None:
        embs = np.zeros((len(dets), 1), dtype=np.float16)
    np.save(out, embs)
    return out


def load_embeddings(det_file: str | Path) -> np.ndarray | None:
    p = Path(str(det_file).replace(".npz", ".emb.npy"))
    return np.load(p).astype(np.float32) if p.exists() else None
