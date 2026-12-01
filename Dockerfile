# OC-BYTE — image CPU légère, pour la démo (aucun GPU nécessaire)
#
#   docker run --rm -v "$(pwd):/outputs" ghcr.io/youssef922/mot17-ocbyte demo                 # vidéo de test intégrée
#   docker run --rm -v "$(pwd):/outputs" ghcr.io/youssef922/mot17-ocbyte demo --video /outputs/ma_rue.mp4 --out /outputs/ma_rue_suivi.mp4
#
# Pour le pipeline complet (entraînement du détecteur, évaluation MOT17), utiliser l'image GPU : Dockerfile.gpu.
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MOTTRACK_TRACKEVAL=/opt/TrackEval \
    MOTTRACK_MODEL=/opt/weights/yolo11m.pt \
    MOTTRACK_DEMO_VIDEO=/opt/demo/mot17-09_extrait.mp4 \
    HF_HOME=/opt/hf \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# OpenCV (libGL), git (TrackEval), ffmpeg (vidéos annotées)
RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# PyTorch CPU d'abord : environ 10 fois plus léger que la version CUDA
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -e .

# Ressources téléchargées une fois, à la construction
RUN python -c "from mottrack.evaluate import setup_trackeval; setup_trackeval('/opt/TrackEval')" \
 && mkdir -p /opt/weights && cd /opt/weights \
 && python -c "from ultralytics import YOLO; YOLO('yolo11m.pt')" \
 && python -c "import timm; timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0)"

# Tout est maintenant dans l'image : plus aucun accès réseau à l'exécution,
# pour que l'image fonctionne encore si une source de téléchargement disparaît.
ENV HF_HUB_OFFLINE=1

# Vidéo de test (extrait de MOT17, CC BY-NC-SA 3.0, voir assets/demo/LICENCE_EXTRAITS.md)
COPY assets/demo/mot17-09_extrait.mp4 assets/demo/LICENCE_EXTRAITS.md /opt/demo/

# Les tests (sans données ni GPU) et une démo courte valident l'image à la construction
COPY tests ./tests
RUN python tests/test_pipeline.py \
 && mottrack demo --device cpu --max-frames 5 --imgsz 640 --out /tmp/demo_test.mp4 \
 && rm /tmp/demo_test.mp4

WORKDIR /outputs
VOLUME ["/outputs"]
ENTRYPOINT ["mottrack"]
# Démo rapide par défaut (~3 s de vidéo, environ 1 min sur un vieux portable) : détecteur à 640 px et sans l'apparence
# DINOv2, qui coûtent cher sur CPU. Version complète : ... demo --device cpu --imgsz 1280 --out /outputs/demo_suivi.mp4
CMD ["demo", "--device", "cpu", "--imgsz", "640", "--no-app", "--max-frames", "75", "--out", "/outputs/demo_suivi.mp4"]
