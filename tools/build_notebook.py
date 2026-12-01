"""Génère notebooks/MOT17_OCByte_Colab.ipynb à partir des sources du dépôt.

Le notebook est AUTONOME : il réécrit le package `mottrack` avec %%writefile,
de sorte qu'il suffit de l'ouvrir dans Colab (aucun clone requis). Comme il est
généré depuis src/, le code du notebook et celui du dépôt sont identiques.

    python tools/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


def writefile(rel, intro):
    md(intro)
    code(f"%%writefile {rel}\n" + (ROOT / rel).read_text())


# =====================================================================
md(r"""
# Suivi multi-objets de piétons sur MOT17
### Détecteur YOLO + tracker **OC-BYTE** implémenté de zéro, avec apparence *zéro-shot* par un modèle de fondation (DINOv2) et calibration sans fuite

**INFO6544 – Apprentissage profond · Projet de session (sujet 5 : suivi multi-objets)**

---

**Problème.** Le suivi multi-objets (MOT) consiste à détecter tous les piétons de chaque image *et* à leur attribuer une identité stable dans le temps, malgré les occlusions, les croisements et le mouvement de la caméra.

**Approche (paradigme *tracking-by-detection*).**

```
image t ──► YOLO fine-tuné ──► détections (boîte, score)
                                     │
            CMC (flux optique) ──────┤      Kalman (prédiction)
                                     ▼            │
              association en cascade : BYTE (haute puis basse confiance)
                                     + OCM (cohérence de direction)
                                     + OCR (récupération par dernière observation)
                                     + ORU (ré-estimation après occlusion)
   DINOv2 (gelé) ──► apparence ──────┤ + APP : similarité d'apparence + ré-identification
                                     │
                                     ▼
                     pistes avec identités ──► TrackEval (HOTA, MOTA, IDF1)
```

**Contributions de ce notebook**
1. Un tracker **implémenté de zéro** (NumPy/SciPy) dont chaque module peut être activé/désactivé.
2. **Innovation : apparence sans aucun entraînement.** Au lieu d'entraîner un réseau de ré-identification (comme BoT-SORT-ReID ou StrongSORT), on utilise tel quel **DINOv2**, un modèle de fondation auto-supervisé : ses descripteurs servent dans le coût d'association et pour **ré-identifier** une piste perdue, même loin de sa prédiction.
3. **Calibration sans fuite** : découpage en trois (entraînement / développement / validation, par séquences entières). Les hyperparamètres du tracker et le choix du détecteur sont réglés sur la séquence de développement ; la validation ne sert qu'à la mesure finale.
4. Un fine-tuning **léger** du détecteur (backbone gelé, tête COCO conservée), comparé honnêtement au détecteur COCO de départ.
5. Une **étude d'ablation** (mêmes détections pour toutes les variantes), une comparaison avec ByteTrack et BoT-SORT d'Ultralytics, une analyse par type de caméra et une analyse des échecs.

**Avant de commencer :** `Exécution ▸ Modifier le type d'exécution ▸ GPU (T4)`, puis `Exécution ▸ Tout exécuter`.
Durée indicative sur T4 : ~1 h en mode complet (dont ~15-20 min d'entraînement), ~40 min avec `QUICK = True`. Tout ce qui est coûteux (archive MOT17, poids, détections, résultats) est sauvegardé sur Google Drive : si la session coupe, relancez tout, les étapes déjà faites sont sautées et l'entraînement **reprend** au dernier checkpoint.
""")

md("## 0. Configuration")
code(r'''
import os, sys, json, time, random, shutil, platform
from pathlib import Path
import numpy as np

QUICK = False   # True : version rapide (YOLO11s, 960 px, 8 époques) pour valider le pipeline
MAKE_SUBMISSION = False  # True : génère aussi les fichiers de soumission du jeu de test MOTChallenge
LOCAL_TEST = os.environ.get("MOTTRACK_LOCAL_TEST") == "1"  # test automatique hors Colab : ne pas modifier

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

WORK = Path("/content/work") if IN_COLAB else Path(os.environ.get("MOTTRACK_WORK", "work")).resolve()
REPO = WORK / "mottrack"          # le code du package est écrit ici
TRACKEVAL = WORK / "TrackEval"    # outil d'évaluation officiel
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    PERSIST = Path("/content/drive/MyDrive/INFO6544_MOT17")   # tout ce qui doit survivre à la session
else:
    PERSIST = WORK / "persist"
RESULTS, FIGS = PERSIST / "results", PERSIST / "results" / "figures"
for d in (REPO / "src" / "mottrack", REPO / "tests", FIGS):
    d.mkdir(parents=True, exist_ok=True)

CFG = {
    "detector": "yolo11s.pt" if QUICK else "yolo11m.pt",  # poids COCO de départ
    "imgsz": 960 if QUICK else 1280,   # piétons souvent < 80 px : haute résolution nécessaire
    "epochs": 8 if QUICK else 15,      # fine-tuning léger depuis COCO (backbone gelé)
    "freeze": 10,                      # couches 0-9 = backbone de YOLO11, gelées
    "lr0": 0.0005,                     # LR faible : on adapte, on ne réapprend pas
    "batch": 16 if QUICK else 8,
    "frame_stride": 4 if QUICK else 3, # images consécutives quasi identiques : on sous-échantillonne
    "stride_overrides": {"MOT17-04": 6},  # MOT17-04 (45 piétons/image) dominait l'entraînement
    "det_conf": 0.05,                  # seuil bas : BYTE exploite les détections peu confiantes
    "seed": 0,
}
if LOCAL_TEST:
    CFG.update(detector="yolo11n.pt", imgsz=320, epochs=1, batch=4)
random.seed(CFG["seed"]); np.random.seed(CFG["seed"])
os.chdir(REPO)
(RESULTS / "config.json").write_text(json.dumps(CFG, indent=2))
print(json.dumps(CFG, indent=2), "\nRésultats persistants ->", PERSIST)
''')

md("## 1. Installation et environnement")
code(r'''
!pip -q install ultralytics lap timm
import torch, ultralytics, cv2, scipy, pandas as pd
import matplotlib.pyplot as plt
DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"Python {platform.python_version()} | torch {torch.__version__} | ultralytics {ultralytics.__version__} | "
      f"OpenCV {cv2.__version__} | NumPy {np.__version__} | SciPy {scipy.__version__}")
print("GPU :", torch.cuda.get_device_name(0) if DEVICE == 0 else "aucun")
if DEVICE == "cpu" and not LOCAL_TEST:
    print("⚠️  Pas de GPU : Exécution ▸ Modifier le type d'exécution ▸ GPU T4")
!pip freeze > {RESULTS}/requirements-lock.txt
''')

md(r"""
## 2. Code source du package `mottrack`

Chaque cellule ci-dessous écrit un module Python (identique au dépôt GitHub). Vous pouvez replier cette section.

| module | rôle |
|---|---|
| `kalman.py` | filtre de Kalman à vitesse constante (état 8D) |
| `association.py` | IoU, terme de direction OCM, algorithme hongrois |
| `cmc.py` | compensation du mouvement de caméra |
| `tracker.py` | **le tracker OC-BYTE** et les configurations d'ablation |
| `data.py` | lecture MOT17, découpage, conversion YOLO |
| `detect.py` | détection + CMC, mis en cache |
| `appearance.py` | descripteurs d'apparence DINOv2 (aucun entraînement) |
| `pipeline.py` | exécution du tracker, interpolation, format MOT |
| `evaluate.py` | évaluation TrackEval (HOTA, MOTA, IDF1) |
| `experiments.py` | protocole : calibration sur la séquence de dév., ablation |
| `reference.py` | trackers de référence d'Ultralytics |
| `analysis.py` | localisation des changements d'identité |
| `visualize.py`, `report.py` | vidéos, graphiques, remplissage du rapport |
""")
writefile("src/mottrack/__init__.py", "### `__init__.py`")
writefile("src/mottrack/kalman.py", r"""
### Filtre de Kalman
Prédiction $\hat x_{t|t-1} = F x_{t-1}$, $P_{t|t-1} = F P F^\top + Q$ ; correction $K = P H^\top (H P H^\top + R)^{-1}$, $x = \hat x + K(z - H\hat x)$.
On estime directement largeur et hauteur (et non aire + ratio comme SORT), avec des bruits proportionnels à la taille de la boîte.
""")
writefile("src/mottrack/association.py", r"""
### Association
Le terme OCM d'OC-SORT pénalise les paires dont la direction est incohérente :
$\theta = \arccos\frac{\vec v_{hist}\cdot\vec v_{cand}}{\|\vec v_{hist}\|\|\vec v_{cand}\|}$, score $=(\pi/2-|\theta|)/\pi$.
""")
writefile("src/mottrack/cmc.py", "### Compensation du mouvement de caméra (CMC)")
writefile("src/mottrack/tracker.py", r"""
### Le tracker OC-BYTE
Cascade d'association par image : (1) pistes confirmées ↔ détections fiables (IoU + OCM) ; (2) **BYTE** : pistes restantes ↔ détections faibles ;
(3) **OCR** : dernière observation réelle ↔ détections fiables restantes ; (4) pistes naissantes ; (5) création / suppression.
**ORU** corrige l'état de Kalman quand une piste est retrouvée après une occlusion.
**APP** (option) ajoute la similarité d'apparence DINOv2 au coût, et une étape de **ré-identification** rattache une piste perdue à une détection très ressemblante dans un rayon plausible.
""")
writefile("src/mottrack/data.py", "### Données MOT17")
writefile("src/mottrack/detect.py", "### Détection mise en cache")
writefile("src/mottrack/appearance.py", "### Apparence zéro-shot (DINOv2)")
writefile("src/mottrack/pipeline.py", "### Exécution du suivi")
writefile("src/mottrack/evaluate.py", "### Évaluation")
writefile("src/mottrack/experiments.py", "### Protocole expérimental")
writefile("src/mottrack/reference.py", "### Référence Ultralytics")
writefile("src/mottrack/analysis.py", "### Analyse des changements d'identité")
writefile("src/mottrack/visualize.py", "### Visualisation")
writefile("src/mottrack/report.py", "### Remplissage du rapport")
writefile("src/mottrack/synthetic.py", "### Séquence synthétique (tests)")
writefile("src/mottrack/cli.py", "### Ligne de commande")
writefile("tests/test_pipeline.py", "### Tests")

md("### Import du package et installation de TrackEval")
code(r'''
sys.path.insert(0, str(REPO / "src"))
for m in [m for m in sys.modules if m.startswith("mottrack")]:
    del sys.modules[m]   # permet de ré-exécuter après modification du code
from mottrack import data as D, tracker as T
from mottrack.detect import detect_sequence
from mottrack.evaluate import setup_trackeval, evaluate_trackers, summary_table
from mottrack.experiments import run_configs, ablation_configs, calibrate, FINAL, FINAL_INTERP
from mottrack.appearance import AppearanceEncoder, compute_embeddings
from mottrack.reference import track_with_ultralytics
from mottrack.analysis import find_id_switches, event_strip
from mottrack.visualize import render_video, bar_chart
from mottrack.report import save_table, fill_report
setup_trackeval(TRACKEVAL)
PALETTE = ["#2F6DB5", "#E07B39", "#3A9E6F", "#8E5BB5"]
print("mottrack prêt")
''')

md(r"""
## 3. Test de fumée (sans données, ~30 s)
On vérifie tout le pipeline (Kalman, CMC, tracker, TrackEval) sur une séquence synthétique avant de lancer les calculs coûteux.
""")
code(r'''
!cd {REPO} && python tests/test_pipeline.py 2>&1 | grep -v -E "^$|Evaluating|BURST" | tail -15
''')

md(r"""
## 4. Données MOT17

*MOT17 (Milan et al., 2016)* : 14 séquences de rue (7 entraînement avec vérité terrain, 7 test sans), caméra fixe ou mobile, foules denses.
Licence : usage non commercial ([CC BY-NC-SA 3.0](https://motchallenge.net/)). **Les données ne sont jamais versionnées dans le dépôt.**

Découpage utilisé (par séquence entière, pour éviter toute fuite entre images voisines d'une même vidéo) :

| | séquences | caméra |
|---|---|---|
| entraînement du détecteur | MOT17-04, 05, 09 | 2 fixes, 1 mobile |
| développement (calibration du tracker, choix du détecteur) | MOT17-11 | mobile |
| validation (mesure finale uniquement) | MOT17-02, 10, 13 | 1 fixe, 2 mobiles |

On ne garde que les copies `-FRCNN` (les copies DPM/SDP ont les mêmes images et la même vérité terrain).
""")
code(r'''
DATA = WORK / "data"
local_zip = WORK / "MOT17.zip"
if LOCAL_TEST:   # données synthétiques au format MOT17 (test automatique uniquement)
    from mottrack.synthetic import make_sequence
    for i, s in enumerate(D.TRAIN_SEQS + D.DEV_SEQS + D.VAL_SEQS):
        make_sequence(DATA / "MOT17" / "train", D.seq_name(s), n_frames=40, seed=i)
elif not any(DATA.rglob("MOT17-02-FRCNN")):
    drive_zip = PERSIST / "MOT17.zip"
    if drive_zip.exists():
        print("Archive trouvée sur Drive, copie locale…")
        shutil.copy(drive_zip, local_zip)
    else:
        !wget -c -q --show-progress https://motchallenge.net/data/MOT17.zip -O {local_zip}
        print("Sauvegarde de l'archive sur Drive (une seule fois)…")
        shutil.copy(local_zip, drive_zip)
    print(f"Taille de l'archive : {local_zip.stat().st_size / 1e9:.2f} Go (attendu ≈ 5.5 Go)")
    !unzip -q -n {local_zip} "*FRCNN*" -d {DATA}

MOT_ROOT = next(DATA.rglob("MOT17-02-FRCNN")).parent.parent
GT_FOLDER = MOT_ROOT / "train"
VAL = [D.seq_name(s) for s in D.VAL_SEQS]
DEV = [D.seq_name(s) for s in D.DEV_SEQS]
VAL_LEN = {s: D.read_seqinfo(GT_FOLDER / s)["length"] for s in VAL}
DEV_LEN = {s: D.read_seqinfo(GT_FOLDER / s)["length"] for s in DEV}

# contrôle d'intégrité : nombre d'images = longueur annoncée dans seqinfo.ini
for s in D.TRAIN_SEQS + D.DEV_SEQS + D.VAL_SEQS:
    sd = GT_FOLDER / D.seq_name(s)
    n_img, n_exp = len(list((sd / "img1").glob("*.jpg"))), D.read_seqinfo(sd)["length"]
    assert n_img == n_exp, f"{s}: {n_img} images au lieu de {n_exp}"
print("Intégrité OK —", MOT_ROOT)
''')

md("### 4.1 Exploration")
code(r'''
stats = pd.DataFrame(D.dataset_statistics(MOT_ROOT, D.TRAIN_SEQS + D.DEV_SEQS + D.VAL_SEQS))
stats.insert(1, "split", ["train"] * len(D.TRAIN_SEQS) + ["dev"] * len(D.DEV_SEQS) + ["val"] * len(D.VAL_SEQS))
save_table(stats, RESULTS, "dataset")
display(stats)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for (split, seqs), c in zip((("train", D.TRAIN_SEQS), ("dev", D.DEV_SEQS), ("val", D.VAL_SEQS)), PALETTE):
    g = np.concatenate([D.load_gt(GT_FOLDER / D.seq_name(s)) for s in seqs])
    g = g[(g[:, 6] == 1) & (g[:, 7] == 1)]
    axes[0].hist(g[:, 5], bins=60, range=(0, 600), alpha=.6, label=split, color=c, density=True)
    axes[1].hist(g[:, 8], bins=20, range=(0, 1), alpha=.6, label=split, color=c, density=True)
axes[0].set(xlabel="hauteur de boîte (px)", ylabel="densité", title="Taille des piétons")
axes[1].set(xlabel="visibilité (1 = entièrement visible)", title="Occlusions")
for a in axes:
    a.legend(frameon=False); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIGS / "dataset_distributions.png", dpi=160); plt.show()
''')
code(r'''
# Exemple d'image annotée : vert = piéton évalué, gris = ignoré (statique, véhicule, distracteur…)
sd = GT_FOLDER / D.seq_name("MOT17-02")
f = min(150, D.read_seqinfo(sd)["length"])
img = cv2.imread(str(D.frame_paths(sd)[f - 1]))
g = D.load_gt(sd); g = g[g[:, 0] == f]
for _, tid, x, y, w, h, flag, cls, vis in g:
    c = (60, 200, 60) if (flag == 1 and cls == 1) else (160, 160, 160)
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), c, 3)
plt.figure(figsize=(12, 6.5)); plt.imshow(img[..., ::-1]); plt.axis("off")
plt.title(f"MOT17-02, image {f} : {int(((g[:,6]==1)&(g[:,7]==1)).sum())} piétons annotés")
plt.savefig(FIGS / "gt_example.jpg", dpi=110, bbox_inches="tight"); plt.show()
''')

md("### 4.2 Conversion au format YOLO")
code(r'''
YOLO_DIR = WORK / "yolo_mot17"
from ultralytics import YOLO
COCO_NAMES = list(YOLO(CFG["detector"]).names.values())   # piéton = classe 0 « person » de COCO
data_yaml = D.mot17_to_yolo(MOT_ROOT, YOLO_DIR, frame_stride=CFG["frame_stride"],
                            stride_overrides=CFG["stride_overrides"], names=COCO_NAMES)
print(data_yaml.read_text())
''')

md(r"""
## 5. Fine-tuning du détecteur

**Choix de l'architecture.** YOLO11-m (≈20 M paramètres) pré-entraîné sur COCO : bon compromis précision/vitesse sur un GPU T4 gratuit, et détecteur à NMS classique qui fournit naturellement des boîtes de faible confiance (indispensables à BYTE).
La résolution 1280 px est cruciale : une grande partie des piétons fait moins de 100 px de haut (voir histogramme).

**Recette de fine-tuning (version 2).** Une première version (réseau entier ré-entraîné, nouvelle tête à 1 classe, 20 époques) a **dégradé** le détecteur : mAP50 41,7 contre 73,0 pour COCO, rappel 36 % contre 66 %. Avec seulement 4 séquences, dont MOT17-04 (vue plongeante, petits piétons) qui portait 70 % des boîtes, le réseau avait sur-appris ces décors et oublié la diversité de COCO (*oubli catastrophique*). Corrections :
- **tête COCO conservée** : les piétons sont étiquetés en classe 0 = « person » de COCO, la tête pré-entraînée n'est donc pas réinitialisée ;
- **backbone gelé** (couches 0-9) : seules les couches hautes s'adaptent à MOT17 ; c'est aussi plus rapide et moins gourmand en mémoire ;
- **LR faible** (AdamW, 5·10⁻⁴, cosinus), 15 époques ;
- **séquences rééquilibrées** : une image sur 6 pour MOT17-04, une sur 3 pour les autres ;
- MOT17-11 est désormais **réservée au développement** (calibration du tracker), le détecteur s'entraîne sur MOT17-04, 05 et 09.
**Pas de validation à chaque époque** (`val=False`) : elle coûtait autant que l'entraînement lui-même. La validation est faite une fois à la fin (§5.1). Avec un nombre d'époques fixé et un LR cosinus qui décroît jusqu'à la fin, le dernier checkpoint est le bon : on ne sélectionne pas de « meilleure époque » sur la validation, ce qui évite aussi de régler sur l'ensemble d'évaluation.
L'entraînement écrit ses checkpoints sur Drive et **reprend automatiquement** s'il est interrompu.
En cas d'erreur « CUDA out of memory », passez `CFG["batch"]` à 4 dans la cellule de configuration.
""")
code(r'''
from ultralytics import YOLO
RUNS = PERSIST / "runs"
RUN_NAME = f"{Path(CFG['detector']).stem}_{CFG['imgsz']}_v3_e{CFG['epochs']}" + ("_localtest" if LOCAL_TEST else "")
run_dir = RUNS / RUN_NAME
done_flag = run_dir / "DONE"
t0 = time.time()
if done_flag.exists():
    print("Entraînement déjà terminé :", run_dir)
elif (run_dir / "weights" / "last.pt").exists():
    print("Reprise de l'entraînement interrompu…")
    YOLO(str(run_dir / "weights" / "last.pt")).train(resume=True)
    done_flag.touch()
else:
    YOLO(CFG["detector"]).train(
        data=str(data_yaml), imgsz=CFG["imgsz"], epochs=CFG["epochs"], batch=CFG["batch"],
        project=str(RUNS), name=RUN_NAME, exist_ok=True, device=DEVICE, seed=CFG["seed"],
        freeze=CFG["freeze"], optimizer="AdamW", lr0=CFG["lr0"], warmup_epochs=1,
        deterministic=True, cos_lr=True, close_mosaic=min(5, CFG["epochs"]), val=False,
        cache=False, workers=2, plots=True, verbose=False)
    done_flag.touch()
print(f"durée : {(time.time() - t0) / 60:.1f} min")
FT_WEIGHTS = run_dir / "weights" / "last.pt"   # dernier checkpoint (pas de sélection sur la validation)
for png in run_dir.glob("*.png"):
    shutil.copy(png, FIGS / f"train_{png.name}")
if (run_dir / "results.png").exists():
    from IPython.display import Image, display as _d; _d(Image(str(run_dir / "results.png"), width=900))
''')

md(r"""
### 5.1 Évaluation du détecteur (validation)
On compare le détecteur COCO *zéro-shot* (classe « person ») et le détecteur fine-tuné, sur les séquences de validation jamais vues.
""")
code(r'''
rows = []
for label, w in (("YOLO COCO (pré-entraîné)", CFG["detector"]), ("YOLO fine-tuné MOT17", FT_WEIGHTS)):
    m = YOLO(str(w)).val(data=str(data_yaml), imgsz=CFG["imgsz"], batch=CFG["batch"], device=DEVICE,
                         classes=[0], verbose=False, plots=False, project=str(WORK / "val_runs"))
    rows.append({"détecteur": label, "mAP50": 100 * m.box.map50, "mAP50-95": 100 * m.box.map,
                 "précision": 100 * m.box.mp, "rappel": 100 * m.box.mr})
det_df = pd.DataFrame(rows)
save_table(det_df, RESULTS, "detector")
display(det_df.round(1))
''')

md(r"""
## 6. Détection, mouvement de caméra et apparence (mis en cache)
Les détections (seuil 0.05), les matrices de mouvement de caméra et les descripteurs d'apparence sont calculés **une seule fois** par séquence (développement + validation, pour les deux détecteurs).
Toutes les variantes du tracker utilisent ensuite exactement les mêmes entrées : la comparaison est équitable et chaque variante ne prend que quelques secondes.
""")
code(r'''
CACHE = PERSIST / "det_cache" / RUN_NAME
old_coco = PERSIST / "det_cache" / f"{Path(CFG['detector']).stem}_{CFG['imgsz']}_e20" / "coco"
if old_coco.exists() and not (CACHE / "coco").exists():   # détections COCO d'un essai précédent : identiques
    shutil.copytree(old_coco, CACHE / "coco")
DETECTORS = {"ft": str(FT_WEIGHTS), "coco": CFG["detector"]}
speed = []
for tag, w in DETECTORS.items():
    model = YOLO(w)
    for s in DEV + VAL:
        out = CACHE / tag / f"{s}.npz"
        if not out.exists():
            detect_sequence(model, GT_FOLDER / s, out, imgsz=CFG["imgsz"], conf=CFG["det_conf"], device=DEVICE)
        d = np.load(out)
        speed.append({"détecteur": tag, "séquence": s, "détections": len(d["dets"]),
                      "détecteur (img/s)": float(d["det_fps"]), "CMC (ms/img)": float(d["cmc_ms"])})
speed_df = pd.DataFrame(speed)
save_table(speed_df, RESULTS, "speed_detection")
display(speed_df.round(1))
''')

md(r"""
### 6.1 Apparence zéro-shot avec DINOv2
**Idée.** Les trackers à ré-identification entraînent un réseau dédié sur des bases de personnes (Market-1501, MSMT17). Ici, **aucun entraînement** : DINOv2 ViT-S/14 (Oquab et al., 2023), appris sans étiquettes sur 142 M d'images, fournit pour chaque détection un descripteur global (384 dimensions) qui distingue des piétons habillés différemment.
Chaque piste garde une moyenne mobile de ses descripteurs, mise à jour seulement par les détections fiables (une détection peu confiante est souvent un piéton à moitié caché, dont l'apparence est polluée).
""")
code(r'''
encoder = AppearanceEncoder(DEVICE if DEVICE != "cpu" else "cpu", allow_random=LOCAL_TEST)
(RESULTS / "appearance_model.txt").write_text(encoder.name)
t0 = time.time()
for tag in DETECTORS:
    for s in DEV + VAL:
        det_file = CACHE / tag / f"{s}.npz"
        if not Path(str(det_file).replace(".npz", ".emb.npy")).exists():
            compute_embeddings(encoder, GT_FOLDER / s, det_file)
print(f"descripteurs calculés en {(time.time() - t0) / 60:.1f} min")
del encoder
''')

md(r"""
## 7. Calibration du tracker sur la séquence de développement (MOT17-11)
Descente de coordonnées : pour chaque hyperparamètre (seuil de confiance, durée de vie d'une piste perdue, poids de l'apparence, seuil de ré-identification), on garde la valeur qui maximise HOTA **sur MOT17-11**, les autres étant fixés. On calibre séparément pour chaque détecteur, puis on retient comme **détecteur principal** celui qui obtient le meilleur HOTA sur MOT17-11. La validation n'intervient dans aucun de ces choix.
""")
code(r'''
TRK = WORK / "trackers"
calibrated, calib_hist, dev_score = {}, [], {}
for tag in DETECTORS:
    cfg, hist = calibrate(CACHE / tag, DEV_LEN, TRK / f"calib_{tag}", GT_FOLDER, trackeval_root=TRACKEVAL)
    calibrated[tag] = cfg
    hist.insert(0, "détecteur", tag)
    calib_hist.append(hist)
    dev_score[tag] = float(hist[hist.param == hist.param.iloc[-1]].HOTA.max())
calib = pd.concat(calib_hist, ignore_index=True)
save_table(calib[["détecteur", "param", "value", "HOTA", "AssA", "IDF1", "IDSW", "choisi"]], RESULTS, "calibration")
PRIMARY = max(dev_score, key=dev_score.get)
PRIMARY_WEIGHTS = DETECTORS[PRIMARY]
chosen = {k: getattr(calibrated[PRIMARY], k) for k in ["track_high_thresh", "new_track_thresh", "max_age", "app_weight", "reid_thresh"]}
(RESULTS / "calibrated_config.json").write_text(json.dumps({"primary": PRIMARY, "dev_HOTA": dev_score,
                                                            "config": {t: c.to_dict() for t, c in calibrated.items()}}, indent=2))
print("HOTA sur MOT17-11 après calibration :", {k: round(v, 1) for k, v in dev_score.items()})
print("Détecteur principal :", "fine-tuné" if PRIMARY == "ft" else "COCO", "| réglages retenus :", chosen)

fig, axes = plt.subplots(1, len(calib.param.unique()), figsize=(16, 3.6))
for ax, p in zip(axes, calib.param.unique()):
    for tag, c in zip(DETECTORS, PALETTE):
        h = calib[(calib.param == p) & (calib["détecteur"] == tag)]
        ax.plot(h.value, h.HOTA, marker="o", color=c, lw=2, label=tag)
    ax.set(xlabel=p, ylabel="HOTA (MOT17-11)"); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.3)
axes[0].legend(frameon=False, title="détecteur")
fig.suptitle("Calibration sur la séquence de développement (un paramètre à la fois)")
fig.tight_layout(); fig.savefig(FIGS / "calibration.png", dpi=160); plt.show()
''')

md(r"""
## 8. Étude d'ablation sur la validation

Chaque ligne ajoute **un** élément à la précédente (détections identiques) :

| config | modules |
|---|---|
| A | SORT : Kalman + IoU + hongrois, détections fiables seulement |
| B | + BYTE (2e association avec les détections faibles) |
| C | + OCM (direction) + OCR (récupération) |
| D | + ORU (ré-estimation après occlusion) |
| E | + CMC (compensation du mouvement de caméra) |
| F | + APP : apparence DINOv2 zéro-shot (coût d'association + ré-identification) |
| **G** | **+ hyperparamètres calibrés sur MOT17-11 → tracker final, en ligne** |
| H | G + interpolation linéaire des trous ≤ 20 images (**hors ligne**) |

A à F utilisent les hyperparamètres des articles. L'ablation est faite avec les deux détecteurs ; le tableau principal utilise le détecteur choisi au §7.
""")
code(r'''
abl_by, tabs = {}, {}
for tag in DETECTORS:
    a = run_configs(ablation_configs(calibrated[tag]), CACHE / tag, VAL_LEN, TRK / f"ablation_{tag}", GT_FOLDER, TRACKEVAL)
    t = summary_table(a)
    t["FPS tracker"] = a[a.seq == "COMBINED"]["FPS (tracker)"].values
    a.to_csv(RESULTS / f"ablation_all_{tag}.csv", index=False)
    save_table(t, RESULTS, f"ablation_{tag}")
    abl_by[tag], tabs[tag] = a, t
ABL = TRK / f"ablation_{PRIMARY}"
abl, tab = abl_by[PRIMARY], tabs[PRIMARY]
abl.to_csv(RESULTS / "ablation_all.csv", index=False)
save_table(tab, RESULTS, "ablation")
display(tab)
bar_chart(tab, out_png=FIGS / "ablation.png",
          title=f"Étude d'ablation (validation MOT17, détecteur {'fine-tuné' if PRIMARY == 'ft' else 'COCO'})"); plt.show()
''')

md(r"""
### 8.1 Comparaison avec les implémentations de référence
Mêmes poids de détecteur (le principal), trackers ByteTrack et BoT-SORT d'Ultralytics (configurations par défaut).
""")
code(r'''
REF = TRK / "reference"
for yaml_name, label in (("bytetrack.yaml", "Ultralytics-ByteTrack"), ("botsort.yaml", "Ultralytics-BoT-SORT")):
    for s in VAL:
        out = REF / label / "data" / f"{s}.txt"
        if not out.exists():
            track_with_ultralytics(PRIMARY_WEIGHTS, GT_FOLDER / s, out, yaml_name, imgsz=CFG["imgsz"], device=DEVICE)
shutil.copytree(ABL / FINAL, REF / "Nous_OC-BYTE+APP", dirs_exist_ok=True)
ref = evaluate_trackers(GT_FOLDER, REF, ["Ultralytics-ByteTrack", "Ultralytics-BoT-SORT", "Nous_OC-BYTE+APP"],
                        VAL, TRACKEVAL)
ref_tab = summary_table(ref)
save_table(ref_tab, RESULTS, "reference")
display(ref_tab)
''')

md("### 8.2 Impact du détecteur : même tracker final, détections COCO vs fine-tunées")
code(r'''
pick = lambda tag, label: tabs[tag][tabs[tag].tracker == FINAL].drop(columns="FPS tracker").assign(tracker=label)
impact = pd.concat([pick("coco", "G avec YOLO COCO"), pick("ft", "G avec YOLO fine-tuné")], ignore_index=True)
save_table(impact, RESULTS, "detector_impact")
display(impact)
''')

md(r"""
### 8.3 Analyse par séquence : d'où viennent les gains ?
Hypothèses : le CMC (D → E) aide surtout sur les caméras mobiles (MOT17-10, 13) ; l'apparence (E → F) aide là où les occlusions sont longues et les piétons nombreux.
""")
code(r'''
cols = ["seq", "tracker", "HOTA", "AssA", "MOTA", "IDF1", "IDSW"]
keep = ["B_BYTE", "D_BYTE+OC(ORU)", "E_OC-BYTE+CMC", "F_E+APP(DINOv2)", FINAL]
per = abl[abl.tracker.isin(keep) & (abl.seq != "COMBINED")][cols].copy()
per.insert(1, "caméra", per.seq.str[:8].map(D.CAMERA_MOTION))
per = per.sort_values(["seq", "tracker"]).reset_index(drop=True)
save_table(per, RESULTS, "per_sequence")
display(per.round(1))

def gain(a, b, name):
    x, y = per[per.tracker == a].set_index("seq"), per[per.tracker == b].set_index("seq")
    g = pd.DataFrame({"caméra": y["caméra"], "Δ HOTA": y.HOTA - x.HOTA, "Δ AssA": y.AssA - x.AssA,
                      "Δ IDF1": y.IDF1 - x.IDF1, "Δ IDSW": y.IDSW - x.IDSW}).reset_index()
    save_table(g, RESULTS, name); return g
display(gain("D_BYTE+OC(ORU)", "E_OC-BYTE+CMC", "cmc_gain").round(2))
display(gain("E_OC-BYTE+CMC", "F_E+APP(DINOv2)", "app_gain").round(2))
''')

md(r"""
## 9. Analyse qualitative et cas d'échec
### 9.1 Où se produisent les changements d'identité ?
""")
code(r'''
rows, all_ev = [], {}
for name in ["A_SORT", "E_OC-BYTE+CMC", FINAL]:
    ev = []
    for s in VAL:
        for e in find_id_switches(GT_FOLDER / s, ABL / name / "data" / f"{s}.txt"):
            ev.append({**e, "seq": s})
    all_ev[name] = ev
    vis = np.array([e["visibility"] for e in ev]) if ev else np.zeros(0)
    gap = np.array([e["gap"] for e in ev]) if ev else np.zeros(0)
    rows.append({"tracker": name, "changements d'ID": len(ev),
                 "% visibilité < 0.5": 100 * float((vis < 0.5).mean()) if len(ev) else 0.0,
                 "% après une interruption (>1 image)": 100 * float((gap > 1).mean()) if len(ev) else 0.0})
idsw = pd.DataFrame(rows)
save_table(idsw, RESULTS, "idsw_analysis")
display(idsw.round(1))

for k, e in enumerate(all_ev[FINAL][:3]):
    p = event_strip(GT_FOLDER / e["seq"], ABL / FINAL / "data" / f"{e['seq']}.txt", e, FIGS / f"failure_{k}.jpg")
    print(f"{e['seq']} image {e['frame']} : ID {e['old_id']} → {e['new_id']} (visibilité {e['visibility']:.2f})")
    plt.figure(figsize=(14, 3.6)); plt.imshow(cv2.imread(str(p))[..., ::-1]); plt.axis("off"); plt.show()
''')

md("### 9.2 Vidéos annotées (pour la présentation)")
code(r'''
from IPython.display import Video, display as _show
VID = PERSIST / "videos" / RUN_NAME; VID.mkdir(parents=True, exist_ok=True)
for s, name in (("MOT17-13", FINAL), ("MOT17-13", "B_BYTE"), ("MOT17-02", FINAL), ("MOT17-10", FINAL)):
    sq = D.seq_name(s)
    out = VID / f"{s}_{name.split('_')[0]}.mp4"
    if not out.exists():
        render_video(GT_FOLDER / sq, ABL / name / "data" / f"{sq}.txt", out, title=f"{s} | {name}")
    print("vidéo :", out)
preview = VID / "preview.mp4"
render_video(GT_FOLDER / D.seq_name("MOT17-13"), ABL / FINAL / "data" / "MOT17-13-FRCNN.txt",
             preview, max_frames=150, title="MOT17-13 | tracker final")
_show(Video(str(preview), embed=True, width=800))
''')

md(r"""
## 10. Synthèse, rapport et export

Les tableaux sont dans `results/*.md|csv` et les figures dans `results/figures/`.
Pour remplir automatiquement le rapport : déposez `REPORT.md` et `README.md` (du dépôt) dans le dossier Drive `INFO6544_MOT17/`, puis exécutez la cellule ; `REPORT_filled.md` et `README_filled.md` sont créés à côté.
En local : `python -m mottrack.report REPORT.md results REPORT.md`.
""")
code(r'''
final = tab[tab.tracker == FINAL].iloc[0]
base = tab[tab.tracker == "A_SORT"].iloc[0]
summary = {
    "config": CFG, "run": RUN_NAME, "primary_detector": PRIMARY, "dev_HOTA": dev_score,
    "calibrated": chosen, "appearance_model": (RESULTS / "appearance_model.txt").read_text(),
    "detector_mAP50_ft": float(det_df.iloc[1]["mAP50"]), "detector_mAP50_coco": float(det_df.iloc[0]["mAP50"]),
    "final_online": {k: float(final[k]) for k in ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "FP", "FN"]},
    "gain_vs_SORT": {k: float(final[k] - base[k]) for k in ["HOTA", "MOTA", "IDF1", "IDSW"]},
    "offline_interpolation": {k: float(tab[tab.tracker == FINAL_INTERP].iloc[0][k]) for k in ["HOTA", "MOTA", "IDF1"]},
}
(RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(json.dumps(summary, indent=2, ensure_ascii=False))

for doc in ("REPORT.md", "README.md"):
    template = PERSIST / doc
    if template.exists():
        print(doc, "-> blocs remplis :", fill_report(template, RESULTS, PERSIST / doc.replace(".md", "_filled.md")))
archive = shutil.make_archive(str(PERSIST / "results_export"), "zip", RESULTS)
print("Archive des résultats :", archive)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
''')

md(r"""
## 11. (Optionnel) Soumission au serveur MOTChallenge
Le jeu de test MOT17 n'a pas de vérité terrain publique : il faut soumettre sur [motchallenge.net](https://motchallenge.net) (compte requis, nombre de soumissions limité).
Pour une soumission rigoureuse, ré-entraînez d'abord le détecteur sur les **7** séquences d'entraînement. Le serveur exige un fichier par copie (DPM, FRCNN, SDP) de chaque séquence.
""")
code(r'''
if MAKE_SUBMISSION and not LOCAL_TEST:
    from mottrack.pipeline import track_sequence, interpolate_tracks, write_mot
    from mottrack.detect import load_cached
    from mottrack.appearance import load_embeddings
    SUB = WORK / "submission"; model = YOLO(PRIMARY_WEIGHTS); encoder = AppearanceEncoder(DEVICE)
    for s in D.TEST_SEQS:
        sd = MOT_ROOT / "test" / D.seq_name(s)
        cache = CACHE / "test" / f"{s}.npz"
        if not cache.exists():
            detect_sequence(model, sd, cache, imgsz=CFG["imgsz"], conf=CFG["det_conf"], device=DEVICE)
            compute_embeddings(encoder, sd, cache)
        dets, aff = load_cached(cache)
        tracks, _ = track_sequence(dets, aff, D.read_seqinfo(sd)["length"], calibrated[PRIMARY], load_embeddings(cache))
        for suffix in ("DPM", "FRCNN", "SDP"):
            write_mot(interpolate_tracks(tracks), SUB / f"{s}-{suffix}.txt")
    print(shutil.make_archive(str(PERSIST / "mot17_submission"), "zip", SUB))
else:
    print("Soumission désactivée (MAKE_SUBMISSION = False)")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
}
out = ROOT / "notebooks" / "MOT17_OCByte_Colab.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("écrit :", out, f"({len(cells)} cellules)")
