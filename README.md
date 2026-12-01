# OC-BYTE — Suivi multi-objets de piétons sur MOT17

**Tracker implémenté de zéro (ByteTrack + OC-SORT + compensation du mouvement de caméra) avec apparence zéro-shot DINOv2 et calibration sans fuite**

[![Tests](https://github.com/youssef922/mot17-ocbyte/actions/workflows/tests.yml/badge.svg)](https://github.com/youssef922/mot17-ocbyte/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-1C1C32) ![PyTorch](https://img.shields.io/badge/PyTorch-Ultralytics%20YOLO11-734B67) ![Colab](https://img.shields.io/badge/Google%20Colab-T4-596781) ![Licence](https://img.shields.io/badge/licence-MIT-596781)

**Youssef Fanna** · Projet de session INFO6544 (Apprentissage profond), Université de Moncton, automne 2026 · sujet 5, suivi multi-objets.

> 🇬🇧 **In English.** Multi-object pedestrian tracker written from scratch in NumPy (ByteTrack + OC-SORT + camera motion compensation), with zero-shot appearance features from a frozen DINOv2 and a leak-free three-split protocol on MOT17. Final online system on validation: **HOTA 36.8 · MOTA 35.5 · IDF1 45.8**, +3.5 HOTA over SORT with identical detections. Camera motion compensation is the most useful module (+5.7 HOTA on a hand-held camera sequence). Includes an ablation study, a comparison with Ultralytics ByteTrack / BoT-SORT, a one-command Docker demo (CPU, pre-built image), tests and a full report (in French).

**En bref :** un tracker multi-objets écrit de zéro en NumPy, dont chaque module est mesuré séparément ; une apparence fournie par un modèle de fondation (DINOv2) **sans entraîner de réseau de ré-identification** ; un protocole en trois ensembles **sans fuite de données** ; et une analyse honnête de ce qui n'a pas marché.

<p align="center"><img src="assets/demo/comparaison.gif" width="800" alt="Démo : ByteTrack seul à gauche, OC-BYTE à droite, sur MOT17-13 filmée depuis un bus"></p>
<p align="center"><sub>MOT17-13, caméra embarquée dans un bus : ByteTrack seul (gauche) et OC-BYTE (droite), mêmes détections. <a href="assets/demo/comparaison.mp4">Vidéo en qualité normale</a>.</sub></p>

## Démo en une commande

```bash
docker run --rm -v "$(pwd):/outputs" ghcr.io/youssef922/mot17-ocbyte
```

Image prête à l'emploi (construite par la CI), **CPU seulement, aucun GPU nécessaire** : elle suit les piétons de la vidéo
de test intégrée et écrit `demo_suivi.mp4` dans le dossier courant, en environ une minute sur un portable.
Cette démo rapide (3 s de vidéo, détecteur à 640 px, sans l'apparence DINOv2) sert à vérifier que tout tourne ;
la version complète, plus lente sur CPU : `docker run --rm -v "$(pwd):/outputs" ghcr.io/youssef922/mot17-ocbyte demo --device cpu --imgsz 1280 --out /outputs/demo_suivi.mp4`.
Sous Windows PowerShell, remplacer `$(pwd)` par `${PWD}`.

Sur votre propre vidéo : `docker run --rm -v "$(pwd):/outputs" ghcr.io/youssef922/mot17-ocbyte demo --device cpu --video /outputs/ma_rue.mp4 --out /outputs/ma_rue_suivi.mp4`.

<p align="center"><img src="assets/demo/suivi.gif" width="560" alt="Démo : piétons suivis sur un trottoir commerçant"></p>
<p align="center"><sub>Résultat de <code>mottrack demo</code> sur la vidéo de test intégrée (MOT17-09). <a href="assets/demo/mot17-09_suivi.mp4">Vidéo</a>.</sub></p>

Sans Docker : `pip install -e .` puis `mottrack demo --video ma_rue.mp4`. La démo utilise YOLO11-m (COCO), la compensation du mouvement de caméra et l'apparence DINOv2, avec les réglages calibrés décrits plus bas.

<p align="center"><img src="results/figures/ablation.png" width="720" alt="Étude d'ablation"></p>

## Résultats (validation MOT17-02 / 10 / 13)

**Système final, en ligne : HOTA 36,8 · MOTA 35,5 · IDF1 45,8** (38,6 · 37,8 · 47,8 avec interpolation hors ligne).

- +3,5 HOTA, +6,2 MOTA et +6,9 IDF1 par rapport à SORT, à détections identiques ;
- au-dessus de ByteTrack d'Ultralytics (35,4 HOTA) ; BoT-SORT d'Ultralytics reste devant en HOTA (38,2) mais fait plus de changements d'identité (150 contre 112) ;
- module le plus utile : la compensation du mouvement de caméra (+5,7 HOTA, −30 changements d'identité sur MOT17-10, caméra portée).

**Ce que le projet m'a appris :**
- **Le fine-tuning peut être contre-productif.** Entraîné sur 3 séquences, le détecteur s'est spécialisé sur de grands piétons (130 à 260 px), alors que la validation en contient surtout de petits : il fait moins bien que le YOLO COCO d'origine (mAP50 62,5 contre 73,0), et le même tracker obtient 38,7 HOTA avec le détecteur COCO.
- **Une seule séquence de développement ne suffit pas pour choisir un modèle.** Sur MOT17-11, le détecteur fine-tuné gagnait (58,2 contre 55,7 HOTA) ; sur la validation, c'est l'inverse. Je rapporte quand même le système choisi par le protocole (36,8), et non le meilleur a posteriori.
- **La détection est le facteur limitant** : toutes les variantes de tracker plafonnent vers 31 de DetA.

Étude d'ablation (détecteur fine-tuné ; l'analyse complète est dans [`REPORT.md`](REPORT.md)) :

<!-- AUTO:ablation -->
| tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN | FPS tracker |
|---|---|---|---|---|---|---|---|---|---|
| A_SORT | 33.3 | 25.4 | 43.8 | 29.3 | 38.9 | 117 | 707 | 29637 | 619.0 |
| B_BYTE | 34.5 | 28.1 | 42.5 | 32.4 | 41.8 | 92 | 1060 | 27979 | 439.0 |
| C_BYTE+OCM+OCR | 34.1 | 27.9 | 41.9 | 32.4 | 41.4 | 99 | 1127 | 27904 | 349.0 |
| D_BYTE+OC(ORU) | 34.1 | 27.9 | 41.9 | 32.3 | 41.4 | 99 | 1128 | 27909 | 398.0 |
| E_OC-BYTE+CMC | 36.1 | 28.2 | 46.4 | 32.4 | 43.7 | 67 | 1121 | 27936 | 183.0 |
| F_E+APP(DINOv2) | 35.9 | 28.3 | 45.9 | 32.4 | 43.2 | 68 | 1130 | 27929 | 168.0 |
| G_F+calibration | 36.8 | 31.4 | 43.6 | 35.5 | 45.8 | 112 | 1809 | 25834 | 132.0 |
| H_G+interpolation | 38.6 | 33.7 | 44.6 | 37.8 | 47.8 | 108 | 2503 | 24194 | 132.0 |
<!-- /AUTO:ablation -->

## Méthode en bref

```
image ─► YOLO11-m fine-tuné ─► détections (score ≥ 0.05)
                                   │
   CMC : flux optique + RANSAC ────┤   Kalman [cx, cy, w, h, vitesses]
                                   ▼
   1. confirmées ↔ détections fiables     IoU + OCM (cohérence de direction)
   2. BYTE : restantes ↔ détections faibles   (piétons partiellement cachés)
   3. OCR : dernière observation réelle ↔ détections restantes
   4. ORU : ré-estimation de Kalman après une occlusion
   4b. APP : apparence DINOv2 gelée (aucun entraînement) dans le coût + ré-identification des pistes perdues
   5. naissance / perte / suppression des pistes
```

| module | référence | rôle |
|---|---|---|
| BYTE | Zhang *et al.*, ECCV 2022 | réutilise les détections de faible confiance |
| OCM / OCR / ORU | Cao *et al.*, CVPR 2023 | robustesse aux occlusions et aux croisements |
| CMC | Aharon *et al.*, 2022 | compense le mouvement de la caméra |
| APP (innovation) | DINOv2, Oquab *et al.*, 2024 | apparence sans entraîner de réseau de ré-identification |

## Démarrage rapide (Google Colab)

1. Ouvrir [`notebooks/MOT17_OCByte_Colab.ipynb`](notebooks/MOT17_OCByte_Colab.ipynb) dans Colab. La version exécutée, avec toutes les sorties, est [`notebooks/MOT17_OCByte_Colab_execute.ipynb`](notebooks/MOT17_OCByte_Colab_execute.ipynb).
2. `Exécution ▸ Modifier le type d'exécution ▸ GPU T4`.
3. `Exécution ▸ Tout exécuter`. Le notebook télécharge MOT17 (≈ 5,5 Go), entraîne le détecteur (≈ 15-20 min), lance toutes les expériences et sauvegarde tout dans `Drive/INFO6544_MOT17/`. Si la session coupe, relancer : l'entraînement reprend au dernier checkpoint et les étapes déjà faites sont sautées.

`QUICK = True` dans la première cellule donne une version rapide (≈ 35 min) pour valider le pipeline.

Le notebook est **autonome** : il écrit lui-même le code du package (il est généré depuis `src/` par `tools/build_notebook.py`, donc identique au dépôt).

## Docker GPU (pipeline complet)

L'image de démo ci-dessus est CPU. Pour reproduire tout le pipeline (entraînement du détecteur, évaluation sur MOT17), utiliser l'image GPU (`Dockerfile.gpu`). Prérequis : Docker, un GPU NVIDIA et le [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). Les poids YOLO11-m, DINOv2 et TrackEval sont intégrés à l'image, et les tests s'exécutent pendant sa construction.

```bash
# 1. placer MOT17 dans ./data/MOT17 (archive officielle décompressée)
# 2. tout lancer : entraînement, détection, apparence, calibration, ablation
docker compose up --build
```

ou, sans Compose :

```bash
docker build -f Dockerfile.gpu -t mottrack-gpu .
docker run --rm --gpus all --shm-size=8g \
    -v $(pwd)/data/MOT17:/data/MOT17:ro -v $(pwd)/outputs:/outputs \
    mottrack-gpu all --mot-root /data/MOT17 --out /outputs
```

Les tableaux sont écrits dans `outputs/eval_*/results/` et la synthèse dans `outputs/summary.json`. `--skip-train` saute le fine-tuning (détecteur COCO seul) ; `mottrack --help` liste les étapes.

## Utilisation locale (GPU)

```bash
pip install -e .
python tests/test_pipeline.py          # 7 tests, sans données ni GPU (TrackEval est cloné automatiquement)

mottrack all --mot-root data/MOT17 --out outputs
```

Les étapes peuvent aussi être lancées une à une : `prepare`, `train`, `detect`, `embed`, `evaluate`.

Utiliser le tracker seul :

```python
from mottrack import OCByteTracker, preset
tracker = OCByteTracker(preset("E_OC-BYTE+CMC"))
for frame_dets, affine in stream:          # dets : (N, 5) = x1, y1, x2, y2, score
    tracks = tracker.update(frame_dets, affine)   # (K, 6) = x1, y1, x2, y2, id, score
```

## Organisation du dépôt

```
├── notebooks/MOT17_OCByte_Colab.ipynb   pipeline complet, prêt pour Colab
├── src/mottrack/
│   ├── kalman.py        filtre de Kalman (état 8D, bruits proportionnels à la taille)
│   ├── association.py   IoU, terme OCM, algorithme hongrois
│   ├── cmc.py           compensation du mouvement de caméra
│   ├── tracker.py       tracker OC-BYTE + configurations d'ablation
│   ├── data.py          MOT17 : découpage par séquence, conversion YOLO, statistiques
│   ├── detect.py        détection + CMC mis en cache
│   ├── appearance.py    descripteurs d'apparence DINOv2 (zéro-shot)
│   ├── pipeline.py      exécution du suivi, interpolation, format MOTChallenge
│   ├── evaluate.py      TrackEval (HOTA, MOTA, IDF1)
│   ├── experiments.py   calibration (dév.), ablation
│   ├── reference.py     ByteTrack / BoT-SORT d'Ultralytics (comparaison)
│   ├── analysis.py      localisation des changements d'identité
│   ├── visualize.py     vidéos annotées et graphiques
│   ├── report.py        remplissage automatique du rapport
│   ├── synthetic.py     séquence synthétique pour les tests
│   ├── demo.py          démo sur n'importe quelle vidéo
│   └── cli.py           ligne de commande (mottrack demo | all | prepare | train | detect | embed | evaluate)
├── tests/test_pipeline.py
├── tools/build_notebook.py
├── results/             tableaux et figures produits par le notebook
├── assets/demo/         vidéos et GIF de démonstration (extraits MOT17, CC BY-NC-SA 3.0)
├── docs/figures/        figures du premier essai (fine-tuning raté), citées dans le rapport
├── REPORT.md            rapport complet
├── pyproject.toml       installation du package (pip install -e .)
├── Dockerfile           image CPU de démo (publiée sur ghcr.io)
├── Dockerfile.gpu       image GPU pour le pipeline complet
├── docker-compose.yml   lancement en une commande
└── LICENSE
```

## Protocole

- **Découpage sans fuite en trois** : entraînement du détecteur MOT17-04/05/09, développement MOT17-11 (calibration du tracker, choix du détecteur), validation MOT17-02/10/13 (mesure finale uniquement).
- **Comparaison équitable** : détections et mouvement de caméra calculés une fois ; toutes les variantes de tracker reçoivent les mêmes entrées.
- **Pas de réglage sur la validation** : tout réglage se fait sur MOT17-11.
- **Reproductibilité** : graine 0, entraînement déterministe, `results/requirements-lock.txt`, `results/config.json`.

## Données

| | |
|---|---|
| Jeu de données | MOT17 (Milan *et al.*, *MOT16: A Benchmark for Multi-Object Tracking*, arXiv:1603.00831) |
| Source | https://motchallenge.net/data/MOT17/ — archive `MOT17.zip` |
| Licence | Creative Commons BY-NC-SA 3.0 (usage non commercial) |
| Date de téléchargement | 29 novembre 2026 |

Les données ne sont pas incluses dans ce dépôt, à l'exception de courts extraits de démonstration dans [`assets/demo/`](assets/demo/LICENCE_EXTRAITS.md), redistribués sous la même licence CC BY-NC-SA 3.0.

## Références

Zhang *et al.*, ByteTrack, ECCV 2022 · Cao *et al.*, OC-SORT, CVPR 2023 · Aharon *et al.*, BoT-SORT, arXiv 2022 · Oquab *et al.*, DINOv2, TMLR 2024 · Zeng *et al.*, MOTR, ECCV 2022 · Sun *et al.*, DanceTrack, CVPR 2022 · Luiten *et al.*, HOTA, IJCV 2021 · Ultralytics YOLO11.

## Licence

Code sous licence MIT (voir [`LICENSE`](LICENSE)). Les extraits vidéo de MOT17 dans `assets/demo/` restent sous licence CC BY-NC-SA 3.0.
