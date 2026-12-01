# OC-BYTE — image prête à l'emploi (GPU NVIDIA)
#
#   docker build -t mottrack .
#   docker run --rm --gpus all -v $(pwd):/outputs mottrack demo     # démo sur la vidéo de test intégrée
#   docker run --rm --gpus all --shm-size=8g \
#       -v /chemin/vers/MOT17:/data/MOT17:ro -v $(pwd)/outputs:/outputs \
#       mottrack all --mot-root /data/MOT17 --out /outputs
#
# Les poids YOLO11-m (COCO), DINOv2, TrackEval et une vidéo de test sont intégrés à l'image :
# la démo fonctionne sans rien fournir ; le pipeline complet n'a besoin que des données MOT17.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MOTTRACK_TRACKEVAL=/opt/TrackEval \
    MOTTRACK_MODEL=/opt/weights/yolo11m.pt \
    MOTTRACK_DEMO_VIDEO=/opt/demo/mot17-09_extrait.mp4 \
    HF_HOME=/opt/hf \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# OpenCV (libGL), git (TrackEval), ffmpeg (vidéos annotées)
RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e .

# Ressources téléchargées une fois, à la construction
RUN python -c "from mottrack.evaluate import setup_trackeval; setup_trackeval('/opt/TrackEval')" \
 && mkdir -p /opt/weights && cd /opt/weights \
 && python -c "from ultralytics import YOLO; YOLO('yolo11m.pt')" \
 && python -c "import timm; timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0)"

# Vidéo de test (extrait de MOT17, CC BY-NC-SA 3.0, voir assets/demo/LICENCE_EXTRAITS.md)
COPY assets/demo/mot17-09_extrait.mp4 assets/demo/LICENCE_EXTRAITS.md /opt/demo/

# Les tests (sans données ni GPU) et une démo courte sur CPU valident l'image à la construction
COPY tests ./tests
RUN python tests/test_pipeline.py \
 && mottrack demo --device cpu --max-frames 5 --imgsz 640 --out /tmp/demo_test.mp4 \
 && rm /tmp/demo_test.mp4

WORKDIR /outputs
VOLUME ["/data", "/outputs"]
ENTRYPOINT ["mottrack"]
CMD ["--help"]
