"""mottrack — suivi multi-objets de piétons par détection (MOT17).

Détecteur YOLO fine-tuné + tracker OC-BYTE (ByteTrack + OC-SORT + CMC) implémenté de zéro.
"""
from .tracker import ABLATION_PRESETS, OCByteTracker, TrackerConfig, preset

__all__ = ["OCByteTracker", "TrackerConfig", "preset", "ABLATION_PRESETS"]
__version__ = "1.0.0"
