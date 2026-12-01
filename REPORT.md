# Suivi multi-objets de piétons sur MOT17 : tracker OC-BYTE avec apparence zéro-shot (DINOv2)

**INFO6544 – Apprentissage profond · Projet de session · Sujet 5 (suivi multi-objets)**
**Youssef Fanna**
Décembre 2026

---

## Résumé

Nous abordons le suivi multi-objets (MOT) de piétons dans des vidéos de rue selon le paradigme *tracking-by-detection*. Le suivi est assuré par **OC-BYTE**, un tracker implémenté de zéro en NumPy qui combine l'association en deux temps de ByteTrack, les mécanismes d'OC-SORT (OCM, OCR, ORU), une compensation du mouvement de caméra (CMC) et, comme contribution originale, une **apparence zéro-shot** fournie par un modèle de fondation gelé (DINOv2), sans entraîner de réseau de ré-identification. Le protocole sépare par séquence entière l'entraînement du détecteur, une séquence de **développement** servant à tout réglage, et la **validation**, réservée à la mesure finale.

**Résultats (validation MOT17-02/10/13).** Le système retenu par le protocole (détecteur fine-tuné, tracker calibré, en ligne) atteint **HOTA 36,8, MOTA 35,5, IDF1 45,8**, soit +3,5 HOTA, +6,2 MOTA et +6,9 IDF1 par rapport à SORT à détections identiques, et 38,6 / 37,8 / 47,8 avec une interpolation hors ligne. Il dépasse ByteTrack d'Ultralytics (35,4 HOTA) et fait moins de changements d'identité que BoT-SORT d'Ultralytics (112 contre 150), qui garde l'avantage en HOTA (38,2). Le module le plus utile est la compensation du mouvement de caméra (+5,7 HOTA et −30 changements d'identité sur la séquence filmée en marchant). Avec le détecteur COCO sans fine-tuning, le même tracker obtient 38,7 HOTA, ce qui révèle les deux enseignements principaux du projet : un **décalage d'échelle** entre séquences rend le fine-tuning sur 3 séquences contre-productif, et une seule séquence de développement ne suffit pas à choisir de façon fiable entre deux détecteurs.

---

## 1. Introduction

Le suivi multi-objets consiste à localiser, dans chaque image d'une vidéo, tous les objets d'une catégorie donnée et à leur attribuer une identité qui reste la même tout au long de leur présence. En vidéosurveillance, c'est la brique de base du comptage de flux, de l'analyse de trajectoires et de la détection de comportements anormaux. La difficulté vient de trois sources : **les occlusions** (un piéton disparaît derrière un autre puis réapparaît), **les croisements** (deux personnes proches et semblables échangent facilement leurs identités) et **le mouvement de la caméra** (caméra portée ou embarquée, qui fausse les modèles de mouvement).

Ce travail relève de l'approche *tracking-by-detection*, qui associe image par image des détections indépendantes. Il porte sur le tracker lui-même (modules d'association, compensation du mouvement de caméra, apparence par modèle de fondation) et sur un protocole d'évaluation sans fuite.

## 2. État de l'art

**Tracking-by-detection.** SORT [5] associe les détections aux prédictions d'un filtre de Kalman par IoU et algorithme hongrois. ByteTrack [1] observe qu'écarter les détections de faible confiance fait perdre les piétons partiellement cachés : il sépare les détections en $\mathcal D_{high}$ et $\mathcal D_{low}=\{d\in\mathcal D \mid \mathrm{score}(d)<\epsilon\}$ et les associe hiérarchiquement, les premières à toutes les pistes, les secondes aux seules pistes restées sans correspondance. OC-SORT [2] corrige la dérive du filtre de Kalman pendant les occlusions : à la ré-association, il ré-estime l'état à partir d'observations virtuelles (*Observation-centric Re-Update*, ORU) et ajoute au coût d'association un terme de cohérence de direction (*Observation-Centric Momentum*, OCM) fondé sur l'angle

$$\theta_{momentum}=\arccos\left(\frac{\vec v_{hist}\cdot\vec v_{cand}}{\|\vec v_{hist}\|\,\|\vec v_{cand}\|}\right),$$

ce qui évite d'associer deux piétons superposés mais de directions opposées. BoT-SORT [6] ajoute une compensation du mouvement de caméra et un filtre de Kalman qui estime directement largeur et hauteur.

**Suivi end-to-end.** MOTR [3] étend DETR avec des *track queries* propagées d'une image à l'autre, ce qui lie détection et suivi et apprend les relations temporelles au lieu de reposer sur l'IoU et un modèle de mouvement linéaire.

**Évaluation.** MOTA [7] est dominée par la détection ; IDF1 [8] mesure la conservation des identités ; HOTA [9] combine explicitement précision de détection (DetA) et d'association (AssA), $\mathrm{HOTA}=\sqrt{\mathrm{DetA}\cdot\mathrm{AssA}}$, moyennée sur des seuils d'IoU de 0,05 à 0,95. DanceTrack [4] montre que lorsque l'apparence ne suffit plus, l'association temporelle et géométrique devient décisive.

## 3. Données et prétraitement

**MOT17** [7] contient 14 séquences de rue en 1920×1080 (sauf MOT17-05, 640×480), 7 annotées (entraînement) et 7 sans annotation publique (test, évaluées sur le serveur MOTChallenge). Chaque séquence est fournie en trois copies (DPM, FRCNN, SDP) qui ne diffèrent que par les détections publiques : nous n'utilisons que les copies FRCNN et nos propres détections. Licence CC BY-NC-SA 3.0 ; les données ne sont jamais placées dans le dépôt.

**Découpage sans fuite, en trois.** Les images consécutives d'une même vidéo sont presque identiques : les répartir entre deux ensembles gonflerait artificiellement les scores. Nous séparons donc par **séquence entière** : entraînement du détecteur (MOT17-04, 05, 09), **développement** (MOT17-11, pour calibrer le tracker et choisir le détecteur) et **validation** (MOT17-02, 10, 13, uniquement pour la mesure finale).

<!-- AUTO:dataset -->
| séquence | split | caméra | résolution | fps | images | identités | boîtes | piétons/image | visibilité moy. |
|---|---|---|---|---|---|---|---|---|---|
| MOT17-04 | train | fixe | 1920x1080 | 30.0 | 1050 | 83 | 47557 | 45.3 | 0.6 |
| MOT17-05 | train | mobile | 640x480 | 14.0 | 837 | 133 | 6917 | 8.3 | 0.5 |
| MOT17-09 | train | fixe | 1920x1080 | 30.0 | 525 | 26 | 5325 | 10.1 | 0.6 |
| MOT17-11 | dev | mobile | 1920x1080 | 30.0 | 900 | 75 | 9436 | 10.5 | 0.6 |
| MOT17-02 | val | fixe | 1920x1080 | 30.0 | 600 | 62 | 18581 | 31.0 | 0.4 |
| MOT17-10 | val | mobile | 1920x1080 | 30.0 | 654 | 57 | 12839 | 19.6 | 0.7 |
| MOT17-13 | val | mobile | 1920x1080 | 25.0 | 750 | 110 | 11642 | 15.5 | 0.7 |
<!-- /AUTO:dataset -->

**Conversion YOLO.** Boîtes des classes « piéton », « personne sur véhicule » et « personne statique » (visibilité ≥ 0,1), rognées aux bords de l'image. Les deux dernières classes sont ignorées par l'évaluation : les détecter ne pénalise pas, et ne pas les inclure apprendrait au détecteur à ignorer des personnes réelles. Une image sur trois est gardée pour l'entraînement (redondance temporelle).

![distributions](results/figures/dataset_distributions.png)

*Figure 1 – Distribution des hauteurs de boîtes et de la visibilité. Les trois ensembles ont des échelles très différentes : la plupart des piétons de validation mesurent 40 à 130 px, ceux d'entraînement 130 à 260 px, ceux de développement (MOT17-11) 200 à 600 px. La validation contient aussi beaucoup de piétons entièrement masqués (visibilité ≈ 0), annotés mais indétectables. Ces deux constats expliquent une grande partie des résultats (§7).*

---

## 4. Méthode

### 4.1 Détecteur

**Architecture.** YOLO11-m (≈ 20 M paramètres, ≈ 68 GFLOPs) pré-entraîné sur COCO. Justification :
- *précision/coût* : la variante *m* est la plus grande qui s'entraîne en moins de 30 min à 1280 px sur un GPU T4 gratuit ;
- *compatibilité avec BYTE* : un détecteur à NMS classique produit naturellement des boîtes de faible confiance, que BYTE exploite (nous gardons toutes les détections ≥ 0,05) ;
- *transfert* : la classe « person » de COCO fournit une excellente initialisation ; le fine-tuning adapte le modèle aux foules denses, aux petites tailles et au style d'annotation de MOT17 (boîte entière même pour un piéton partiellement caché).

**Entraînement (recette retenue).** 15 époques, 1280 px, lot de 8, AdamW avec un taux d'apprentissage faible (5·10⁻⁴, décroissance cosinus, 1 époque d'échauffement), augmentations par défaut (mosaïque désactivée sur les 5 dernières époques, retournement horizontal, HSV, échelle), graine 0. Trois choix visent à **adapter** le modèle COCO sans lui faire oublier ce qu'il sait :
- **tête COCO conservée** : les piétons sont étiquetés dans la classe 0 (« person ») du modèle COCO à 80 classes, si bien que tous les poids pré-entraînés sont transférés, tête de détection comprise ;
- **backbone gelé** (couches 0 à 9) : seuls le *neck* et la tête s'adaptent à MOT17 ;
- **séquences rééquilibrées** : une image sur six pour MOT17-04 (45 piétons par image), une sur trois pour les autres.

On garde le **dernier** checkpoint, sans validation par époque : aucune sélection n'est faite sur l'ensemble de validation.

**Un premier essai qui a échoué.** La première recette ré-entraînait le réseau entier, avec une nouvelle tête à une classe, pendant 20 époques (AdamW, LR 2·10⁻³ choisi automatiquement). Le résultat était **pire que le modèle COCO de départ** sur la validation :

| détecteur (essai 1) | mAP50 | mAP50-95 | précision | rappel |
|---|---|---|---|---|
| YOLO11-m COCO, sans fine-tuning | 73,0 | 39,3 | 79,2 | 65,6 |
| YOLO11-m ré-entraîné en entier (essai 1) | 41,7 | 23,4 | 82,1 | 35,8 |

La perte d'entraînement décroissait normalement : le modèle apprenait bien les séquences d'entraînement, mais ne généralisait plus. La précision reste élevée tandis que le rappel s'effondre : le modèle ne détecte plus qu'un tiers des piétons, y compris de grands piétons au premier plan (figure ci-dessous). C'est un cas d'**oubli catastrophique** : avec 4 scènes seulement, dont MOT17-04 (caméra en hauteur, petits piétons) qui portait 70 % des boîtes, le réseau s'est spécialisé sur ces décors et a perdu la diversité apprise sur COCO. La recette retenue en découle point par point. Cet essai montre aussi pourquoi les travaux de référence [1, 2, 6] ajoutent CrowdHuman, Cityperson et ETHZ aux données d'entraînement.

![essai 1](docs/figures/essai1_detections.jpg)

*Figure – Essai 1, MOT17-02 : dans une scène dense, seuls quelques piétons sont détectés et suivis ; les passants au premier plan sont manqués.*

### 4.2 Tracker OC-BYTE

État de Kalman $x=[c_x,c_y,w,h,\dot c_x,\dot c_y,\dot w,\dot h]^\top$, modèle à vitesse constante, bruits de processus et de mesure proportionnels à la taille de la boîte (invariance d'échelle). À chaque image $t$ :

1. **Prédiction** de toutes les pistes ; si le CMC est actif, la transformation affine $A_t=[M\,|\,\mathbf t]$ estimée entre $t-1$ et $t$ est appliquée à l'état, $\mu\leftarrow (I_4\otimes M)\mu+\mathbf t$, $\Sigma\leftarrow (I_4\otimes M)\Sigma(I_4\otimes M)^\top$.
2. **1re association** (pistes confirmées, suivies ou perdues ↔ détections de score ≥ 0,6) : algorithme hongrois maximisant $\mathrm{IoU}+\lambda\cdot\mathrm{OCM}\cdot s_{det}$ avec $\lambda=0{,}2$, $\mathrm{OCM}=(\pi/2-|\theta|)/\pi$, puis rejet des paires d'IoU < 0,2.
3. **2e association BYTE** (pistes encore suivies ↔ détections de score dans $[0{,}1 ; 0{,}6[$), IoU ≥ 0,5. Une détection peu confiante ne crée jamais de piste : elle sert uniquement à prolonger une piste existante (piéton partiellement caché).
4. **OCR** : la *dernière observation réelle* des pistes restantes (et non leur prédiction, qui a pu dériver) est comparée aux détections fiables restantes.
5. **Pistes naissantes** : confirmées si elles retrouvent une détection à l'image suivante, sinon supprimées (filtre les faux positifs isolés).
6. **Cycle de vie** : une piste sans correspondance passe à l'état perdu et est supprimée après 30 images ; une détection non associée de score ≥ 0,7 crée une piste.
7. **ORU** : quand une piste perdue depuis $\Delta t>1$ images est retrouvée, on revient à l'état gelé au dernier update et on rejoue l'occlusion avec des observations virtuelles $\tilde z_k=z_{last}+\frac{k}{\Delta t}(z_{new}-z_{last})$, ce qui supprime la vitesse erronée accumulée pendant l'occlusion.

**CMC.** Points de Shi-Tomasi sur l'image réduite de moitié, en masquant les boîtes détectées (sinon le mouvement des piétons serait pris pour celui de la caméra), flux optique de Lucas-Kanade, puis transformation affine partielle estimée par RANSAC.

### 4.3 Apparence zéro-shot par un modèle de fondation *(innovation)*

Sans information d'apparence, deux piétons qui se croisent ou une occlusion longue suffisent à faire changer une identité. Les trackers qui utilisent l'apparence (BoT-SORT-ReID, StrongSORT, Deep OC-SORT) **entraînent un réseau de ré-identification** sur des bases dédiées (Market-1501, MSMT17), ce qui coûte du temps de calcul et des données étiquetées.

Nous n'entraînons **rien** : chaque détection de score ≥ 0,3 est recadrée (224×112 px) et décrite par le token CLS de **DINOv2 ViT-S/14** [11], un modèle de fondation appris sans étiquettes sur 142 M d'images, utilisé gelé. Le descripteur (384 dimensions, normalisé) sert à deux endroits :

1. **Dans le coût de la 1re association** : $\mathrm{score}=\mathrm{IoU}+\mathrm{OCM}+w_{app}\cdot\cos(\mathbf e_{piste},\mathbf e_{det})$. La porte d'acceptation reste l'IoU : l'apparence départage des candidats proches sans autoriser d'association lointaine.
2. **Dans une étape de ré-identification** (après OCR) : une piste perdue est rattachée à une détection restante si $\cos\ge\tau_{reid}$ **et** si la détection est à moins de 3 hauteurs de boîte de la dernière observation. Cela retrouve un piéton réapparu loin de sa prédiction, là où l'IoU est nulle.

L'apparence d'une piste est une moyenne mobile exponentielle ($\alpha=0{,}9$) mise à jour **uniquement par les détections fiables** : une détection peu confiante correspond souvent à un piéton à moitié caché, dont le recadrage contient surtout son voisin.

### 4.4 Calibration sans fuite

Les hyperparamètres des articles (seuil 0,6, durée de vie 30 images) ont été réglés pour un détecteur YOLOX entraîné sur MOT17 et CrowdHuman ; les scores de nos détecteurs sont distribués différemment. Nous les recalibrons par **descente de coordonnées** sur la séquence de développement MOT17-11 (un hyperparamètre à la fois, les autres fixés, critère HOTA) : seuil de confiance {0,4 ; 0,5 ; 0,6}, durée de vie {30 ; 60 ; 90}, poids de l'apparence {0,25 ; 0,5 ; 1}, seuil de ré-identification {0,7 ; 0,8 ; 0,9}. La calibration est faite pour chaque détecteur, et le **détecteur principal** est celui qui obtient le meilleur HOTA sur MOT17-11. Aucun de ces choix ne regarde la validation.

**Post-traitement hors ligne (H).** Interpolation linéaire des trous ≤ 20 images dans chaque trajectoire. Rapportée séparément car elle utilise des images futures.

**Choix d'implémentation.** Tout le tracker (≈ 300 lignes, `src/mottrack/tracker.py`) est écrit de zéro, sans bibliothèque de suivi, pour maîtriser chaque étape et pouvoir activer chaque module indépendamment. Il est validé par des tests unitaires (convergence de la vitesse du filtre, conservation d'identité sur 8 images d'occlusion, estimation de translation du CMC) et un test de bout en bout avec TrackEval.

## 5. Protocole expérimental

- **Métriques** : HOTA (principale), DetA, AssA, MOTA, IDF1, IDSW, FP, FN, calculées par TrackEval [9] (implémentation officielle MOTChallenge) sur les 3 séquences de validation.
- **Équité** : les détections et les matrices de CMC sont calculées une fois et mises en cache ; toutes les variantes de tracker reçoivent exactement les mêmes entrées.
- **Pas de réglage sur la validation** : les configurations A à F utilisent les hyperparamètres des articles ; la configuration finale G est calibrée sur la séquence de développement MOT17-11, qui sert aussi à choisir le détecteur principal.
- **Reproductibilité** : graine 0, entraînement déterministe, versions figées (`results/requirements-lock.txt`), configuration sauvegardée (`results/config.json`).
- **Matériel** : Google Colab, GPU NVIDIA T4 (16 Go).

## 6. Résultats

### 6.1 Détecteur

<!-- AUTO:detector -->
| détecteur | mAP50 | mAP50-95 | précision | rappel |
|---|---|---|---|---|
| YOLO COCO (pré-entraîné) | 73.0 | 39.3 | 79.2 | 65.6 |
| YOLO fine-tuné MOT17 | 62.5 | 33.6 | 78.9 | 55.6 |
<!-- /AUTO:detector -->

![courbes](results/figures/train_results.png)

La recette corrigée améliore nettement l'essai 1 (mAP50 de 41,7 à 62,5, rappel de 35,8 % à 55,6 %) mais reste **en dessous du détecteur COCO** sans fine-tuning (73,0 et 65,6 %). La cause la plus probable est le décalage d'échelle de la figure 1 : le détecteur s'est spécialisé sur des piétons de 130 à 260 px, alors que la validation est dominée par des piétons de 40 à 130 px, que le modèle COCO, entraîné sur des échelles très variées, détecte mieux. Le fine-tuning garde un avantage : avec le même tracker, il donne un DetA légèrement supérieur (31,4 contre 31,1) et moins de faux négatifs, car ses boîtes suivent la convention MOT17 (boîte entière même pour un piéton partiellement caché).

### 6.2 Étude d'ablation du tracker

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

![ablation](results/figures/ablation.png)

*FPS tracker : vitesse du seul suivi (CPU), hors détection. Le coût du CMC est mesuré séparément (§6.6).*

L'ablation a été faite avec les deux détecteurs ; le tableau ci-dessus utilise le détecteur principal, choisi sur la séquence de développement (§6.5).

Détecteur fine-tuné :

<!-- AUTO:ablation_ft -->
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
<!-- /AUTO:ablation_ft -->

Détecteur COCO :

<!-- AUTO:ablation_coco -->
| tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN | FPS tracker |
|---|---|---|---|---|---|---|---|---|---|
| A_SORT | 32.4 | 26.8 | 39.4 | 31.0 | 38.2 | 151 | 683 | 28878 | 580.0 |
| B_BYTE | 34.1 | 29.6 | 39.5 | 34.3 | 41.1 | 138 | 1050 | 27103 | 346.0 |
| C_BYTE+OCM+OCR | 34.7 | 30.1 | 40.4 | 34.7 | 41.8 | 136 | 1141 | 26837 | 390.0 |
| D_BYTE+OC(ORU) | 34.7 | 30.1 | 40.4 | 34.7 | 41.8 | 136 | 1144 | 26837 | 364.0 |
| E_OC-BYTE+CMC | 37.3 | 30.8 | 45.4 | 35.4 | 45.6 | 76 | 1179 | 26549 | 179.0 |
| F_E+APP(DINOv2) | 37.9 | 30.8 | 46.9 | 35.5 | 45.9 | 70 | 1194 | 26520 | 161.0 |
| G_F+calibration | 38.7 | 31.1 | 48.4 | 35.9 | 47.2 | 61 | 1229 | 26318 | 150.0 |
| H_G+interpolation | 39.4 | 32.0 | 48.9 | 36.7 | 48.1 | 61 | 1435 | 25741 | 150.0 |
<!-- /AUTO:ablation_coco -->

### 6.3 Comparaison avec les implémentations de référence (mêmes détections)

Les trois trackers utilisent le détecteur principal (fine-tuné), avec les réglages par défaut d'Ultralytics pour ByteTrack et BoT-SORT.

<!-- AUTO:reference -->
| tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Ultralytics-ByteTrack | 35.4 | 31.2 | 40.4 | 34.7 | 43.8 | 244 | 2006 | 25882 |
| Ultralytics-BoT-SORT | 38.2 | 32.2 | 45.7 | 36.2 | 47.6 | 150 | 1965 | 25371 |
| Nous_OC-BYTE+APP | 36.8 | 31.4 | 43.6 | 35.5 | 45.8 | 112 | 1809 | 25834 |
<!-- /AUTO:reference -->

### 6.4 Effet du détecteur et du type de caméra

Même tracker final (G, calibré séparément pour chaque détecteur sur MOT17-11) :

<!-- AUTO:detector_impact -->
| tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN |
|---|---|---|---|---|---|---|---|---|
| G avec YOLO COCO | 38.7 | 31.1 | 48.4 | 35.9 | 47.2 | 61 | 1229 | 26318 |
| G avec YOLO fine-tuné | 36.8 | 31.4 | 43.6 | 35.5 | 45.8 | 112 | 1809 | 25834 |
<!-- /AUTO:detector_impact -->

Résultats par séquence (détecteur fine-tuné) :

<!-- AUTO:per_sequence -->
| seq | caméra | tracker | HOTA | AssA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|---|
| MOT17-02-FRCNN | fixe | B_BYTE | 32.5 | 42.0 | 28.1 | 38.1 | 26 |
| MOT17-02-FRCNN | fixe | D_BYTE+OC(ORU) | 32.4 | 41.7 | 28.0 | 38.1 | 28 |
| MOT17-02-FRCNN | fixe | E_OC-BYTE+CMC | 32.2 | 42.2 | 27.3 | 37.3 | 26 |
| MOT17-02-FRCNN | fixe | F_E+APP(DINOv2) | 32.5 | 43.0 | 27.5 | 37.5 | 26 |
| MOT17-02-FRCNN | fixe | G_F+calibration | 34.8 | 43.6 | 29.9 | 41.2 | 56 |
| MOT17-10-FRCNN | mobile | B_BYTE | 36.3 | 37.2 | 42.7 | 45.4 | 50 |
| MOT17-10-FRCNN | mobile | D_BYTE+OC(ORU) | 35.5 | 36.1 | 42.5 | 44.8 | 55 |
| MOT17-10-FRCNN | mobile | E_OC-BYTE+CMC | 41.2 | 46.7 | 43.3 | 52.1 | 25 |
| MOT17-10-FRCNN | mobile | F_E+APP(DINOv2) | 40.9 | 45.9 | 43.2 | 51.1 | 26 |
| MOT17-10-FRCNN | mobile | G_F+calibration | 39.1 | 39.7 | 46.6 | 51.4 | 30 |
| MOT17-13-FRCNN | mobile | B_BYTE | 35.1 | 51.2 | 27.7 | 43.2 | 16 |
| MOT17-13-FRCNN | mobile | D_BYTE+OC(ORU) | 35.1 | 50.5 | 28.1 | 42.5 | 16 |
| MOT17-13-FRCNN | mobile | E_OC-BYTE+CMC | 35.6 | 51.4 | 28.4 | 43.5 | 16 |
| MOT17-13-FRCNN | mobile | F_E+APP(DINOv2) | 35.0 | 49.6 | 28.2 | 42.5 | 16 |
| MOT17-13-FRCNN | mobile | G_F+calibration | 37.1 | 48.4 | 32.3 | 46.5 | 26 |
<!-- /AUTO:per_sequence -->

Gain du CMC (E − D) par séquence :

<!-- AUTO:cmc_gain -->
| seq | caméra | Δ HOTA | Δ AssA | Δ IDF1 | Δ IDSW |
|---|---|---|---|---|---|
| MOT17-02-FRCNN | fixe | -0.2 | 0.4 | -0.8 | -2 |
| MOT17-10-FRCNN | mobile | 5.7 | 10.6 | 7.2 | -30 |
| MOT17-13-FRCNN | mobile | 0.6 | 0.9 | 1.0 | 0 |
<!-- /AUTO:cmc_gain -->

Gain de l'apparence DINOv2 (F − E) par séquence :

<!-- AUTO:app_gain -->
| seq | caméra | Δ HOTA | Δ AssA | Δ IDF1 | Δ IDSW |
|---|---|---|---|---|---|
| MOT17-02-FRCNN | fixe | 0.3 | 0.8 | 0.2 | 0 |
| MOT17-10-FRCNN | mobile | -0.3 | -0.8 | -0.9 | 1 |
| MOT17-13-FRCNN | mobile | -0.7 | -1.8 | -0.9 | 0 |
<!-- /AUTO:app_gain -->

### 6.5 Calibration sur la séquence de développement (MOT17-11)

![calibration](results/figures/calibration.png)

<!-- AUTO:calibration -->
| détecteur | param | value | HOTA | AssA | IDF1 | IDSW | choisi |
|---|---|---|---|---|---|---|---|
| ft | track_high_thresh | 0.4 | 57.0 | 59.5 | 64.2 | 18 | True |
| ft | track_high_thresh | 0.5 | 56.4 | 59.0 | 63.3 | 21 | False |
| ft | track_high_thresh | 0.6 | 56.0 | 58.5 | 62.2 | 15 | False |
| ft | max_age | 30.0 | 57.0 | 59.5 | 64.2 | 18 | False |
| ft | max_age | 60.0 | 57.8 | 61.3 | 66.4 | 15 | True |
| ft | max_age | 90.0 | 57.3 | 60.1 | 65.4 | 15 | False |
| ft | app_weight | 0.2 | 57.8 | 61.3 | 66.4 | 15 | False |
| ft | app_weight | 0.5 | 57.8 | 61.3 | 66.4 | 15 | False |
| ft | app_weight | 1.0 | 57.9 | 61.5 | 66.7 | 14 | True |
| ft | reid_thresh | 0.7 | 55.4 | 56.5 | 61.7 | 18 | False |
| ft | reid_thresh | 0.8 | 57.9 | 61.5 | 66.7 | 14 | False |
| ft | reid_thresh | 0.9 | 58.2 | 62.1 | 67.2 | 12 | True |
| coco | track_high_thresh | 0.4 | 51.9 | 53.9 | 57.2 | 15 | False |
| coco | track_high_thresh | 0.5 | 52.8 | 54.1 | 58.8 | 14 | False |
| coco | track_high_thresh | 0.6 | 55.3 | 57.9 | 63.6 | 14 | True |
| coco | max_age | 30.0 | 55.3 | 57.9 | 63.6 | 14 | False |
| coco | max_age | 60.0 | 55.7 | 59.1 | 64.9 | 13 | True |
| coco | max_age | 90.0 | 55.6 | 58.9 | 64.9 | 13 | False |
| coco | app_weight | 0.2 | 55.7 | 59.1 | 64.9 | 13 | False |
| coco | app_weight | 0.5 | 55.7 | 59.1 | 64.9 | 13 | False |
| coco | app_weight | 1.0 | 55.7 | 59.1 | 64.9 | 13 | True |
| coco | reid_thresh | 0.7 | 54.9 | 57.4 | 64.3 | 15 | False |
| coco | reid_thresh | 0.8 | 55.7 | 59.1 | 64.9 | 13 | True |
| coco | reid_thresh | 0.9 | 55.7 | 59.1 | 64.9 | 13 | False |
<!-- /AUTO:calibration -->

### 6.6 Coût de calcul

<!-- AUTO:speed_detection -->
| détecteur | séquence | détections | détecteur (img/s) | CMC (ms/img) |
|---|---|---|---|---|
| ft | MOT17-11-FRCNN | 9735 | 13.3 | 30.8 |
| ft | MOT17-02-FRCNN | 13207 | 13.6 | 27.2 |
| ft | MOT17-10-FRCNN | 9810 | 13.8 | 31.2 |
| ft | MOT17-13-FRCNN | 8359 | 13.5 | 32.3 |
| coco | MOT17-11-FRCNN | 17896 | 13.6 | 31.1 |
| coco | MOT17-02-FRCNN | 25815 | 12.2 | 29.3 |
| coco | MOT17-10-FRCNN | 18611 | 12.3 | 34.0 |
| coco | MOT17-13-FRCNN | 16178 | 12.2 | 34.8 |
<!-- /AUTO:speed_detection -->

### 6.7 Analyse des changements d'identité

<!-- AUTO:idsw_analysis -->
| tracker | changements d'ID | % visibilité < 0.5 | % après une interruption (>1 image) |
|---|---|---|---|
| A_SORT | 130 | 38.5 | 86.9 |
| E_OC-BYTE+CMC | 86 | 47.7 | 86.0 |
| G_F+calibration | 157 | 57.3 | 74.5 |
<!-- /AUTO:idsw_analysis -->

Ce décompte (correspondance image par image à IoU ≥ 0,5) diffère légèrement de l'IDSW de TrackEval, mais permet de localiser chaque changement d'identité.

![échec](results/figures/failure_0.jpg)

*Figure – Changement d'identité du tracker final sur MOT17-02 (vignettes à t−10, t−1, t, t+10). Le piéton 10 passe derrière une personne du premier plan : sa boîte change brusquement de taille, l'IoU avec la prédiction chute, et une nouvelle piste (20) naît à sa place. Le cas est typique : 57 % des changements d'identité du tracker final touchent un piéton visible à moins de 50 %.*

## 7. Discussion

**BYTE (A → B) : un gain de détection.** Réutiliser les détections peu confiantes réduit les faux négatifs de 1 658 au prix de 353 faux positifs, et fait passer MOTA de 29,3 à 32,4 et IDF1 de 38,9 à 41,8 (+1,2 HOTA). Les changements d'identité baissent aussi (117 → 92) : un piéton à moitié caché garde sa piste au lieu d'en recevoir une nouvelle.

**OCM, OCR et ORU (B → D) : pas d'effet mesurable sur MOT17.** Le résultat est mitigé (−0,4 HOTA avec le détecteur fine-tuné, +0,6 avec le détecteur COCO) et ORU ne change presque rien. Ce n'est pas surprenant : ces mécanismes ont été conçus pour DanceTrack [2, 4], où les danseurs changent sans cesse de direction. Dans MOT17, les piétons marchent surtout en ligne droite, et le filtre de Kalman suffit.

**CMC (D → E) : le module le plus utile, et l'hypothèse confirmée.** Sur l'ensemble de la validation, il apporte +2,0 HOTA et −32 changements d'identité. L'analyse par séquence confirme le mécanisme : **+5,7 HOTA, +10,6 AssA et −30 changements d'identité sur MOT17-10** (caméra portée), effet nul sur MOT17-02 (caméra fixe, −0,2), où la transformation estimée est presque l'identité. Sur MOT17-13 (caméra embarquée), le gain est faible (+0,6) : le véhicule avance, ce qui produit surtout un zoom et une parallaxe que la transformation affine globale modélise mal. Le même effet sur MOT17-10 apparaît dans nos deux exécutions indépendantes, ce qui le rend robuste.

**Apparence DINOv2 (E → F) : un gain modeste, qui dépend du détecteur.** Avec le détecteur COCO, l'apparence améliore l'association (+1,5 AssA, +0,6 HOTA, 76 → 70 changements d'identité). Avec le détecteur fine-tuné, l'effet est nul (−0,2 HOTA). La calibration éclaire cette limite : un seuil de ré-identification permissif (0,7) **dégrade** le score sur MOT17-11 (55,4 contre 58,2 HOTA à 0,9), et le poids de l'apparence dans le coût n'a presque aucun effet. Les descripteurs DINOv2, appris pour reconnaître des **catégories** d'objets, donnent des similarités élevées entre deux piétons différents vus de loin ; seul un seuil très strict évite les fausses ré-identifications, et il laisse alors passer peu de vraies. Avec des piétons de 40 à 130 px, un recadrage de 224×112 contient peu de détails distinctifs. Un réseau de ré-identification entraîné spécifiquement sur des personnes (OSNet) ferait sans doute mieux, au prix de l'entraînement que nous voulions éviter.

**Calibration (F → G) : un compromis, pas un gain net en association.** Sur le détecteur fine-tuné, le seuil de confiance choisi sur MOT17-11 (0,4 au lieu de 0,6) fait gagner +3,1 DetA et +3,1 MOTA, mais coûte 2,3 points d'AssA et fait monter les changements d'identité de 68 à 112 : plus de détections douteuses entrent dans les pistes, et certaines provoquent des échanges. Le bilan reste positif (+0,9 HOTA, +2,6 IDF1). Avec le détecteur COCO, la calibration garde le seuil de 0,6, allonge la durée de vie des pistes perdues (60 images) et réduit les changements d'identité (70 → 61).

**Détection et association.** Toutes les variantes plafonnent vers 31 de DetA : la détection est le facteur limitant. La validation contient beaucoup de piétons entièrement masqués (figure 1), annotés mais invisibles, qui comptent comme faux négatifs quel que soit le tracker. L'association, elle, progresse surtout grâce au CMC (AssA de 41,9 à 46,4 avec le détecteur fine-tuné) et atteint 48,4 avec le détecteur COCO et le tracker calibré.

**Le choix du détecteur sur la séquence de développement s'est révélé trompeur.** Sur MOT17-11, le détecteur fine-tuné l'emporte (58,2 contre 55,7 HOTA) ; sur la validation, c'est l'inverse (36,8 contre 38,7). Le décalage d'échelle explique cette inversion : MOT17-11 contient de grands piétons (200 à 600 px), proches de ceux de l'entraînement, alors que la validation en contient de petits. Nous rapportons le système **choisi par le protocole** (36,8 HOTA) comme résultat officiel, et non la variante COCO, qui ne l'emporte qu'au vu de la validation. La leçon est méthodologique : pour sélectionner un modèle, l'ensemble de développement doit couvrir les conditions de l'ensemble d'évaluation, ici l'échelle des piétons.

**Comparaison aux références (mêmes détections).** OC-BYTE dépasse ByteTrack d'Ultralytics (+1,4 HOTA, +2,0 IDF1, 112 contre 244 changements d'identité), ce qui valide l'implémentation. BoT-SORT d'Ultralytics garde un avantage de 1,4 HOTA mais fait 34 % de changements d'identité en plus (150) ; l'écart vient surtout de la détection (DetA 32,2 contre 31,4), BoT-SORT acceptant plus de détections (FP 1 965 contre 1 809).

**Coût de calcul.** Le tracker tourne entre 130 et 620 images/s sur CPU selon les modules ; la détection à 1280 px (environ 13 images/s sur T4) et le CMC (environ 30 ms par image) dominent le temps total, d'environ 9 images/s pour le pipeline complet.

**Ordre de grandeur.** Les articles rapportent sur le jeu de **test** MOT17 : ByteTrack HOTA 63,1 / MOTA 80,3 / IDF1 77,3 ; OC-SORT 63,2 / 78,0 / 77,5 ; BoT-SORT 64,6 / 80,6 / 79,5 (65,0 / 80,5 / 80,2 avec ré-identification). Ces scores ne sont **pas comparables** aux nôtres : ces travaux entraînent un YOLOX-X sur CrowdHuman, Cityperson et ETHZ en plus de MOT17, ce qui donne une détection bien meilleure, et évaluent sur d'autres séquences. L'écart confirme surtout que la détection est le levier principal.

**Limites.**
- Validation sur 3 séquences et développement sur une seule : les écarts de moins d'un point HOTA ne sont pas significatifs, et la sélection sur MOT17-11 s'est révélée trompeuse.
- Détecteur entraîné sur 3 séquences, d'une échelle différente de la validation ; CrowdHuman ou une augmentation d'échelle plus forte seraient nécessaires.
- Apparence générique (DINOv2), peu discriminante entre piétons lointains.
- Modèle de mouvement linéaire, et CMC affine inadaptée à la parallaxe d'une caméra embarquée.

## 8. Éthique et usage

Les données représentent des personnes réelles filmées dans l'espace public. Elles sont utilisées uniquement dans le cadre du cours, sans tentative d'identification et sans redistribution. Le descripteur d'apparence ne sert qu'à relier les apparitions d'une même personne **à l'intérieur d'une vidéo** ; il n'est ni conservé ni comparé à une base de personnes, et le système n'identifie personne. Un tracker de piétons reste néanmoins une technologie de surveillance : un déploiement réel exigerait un cadre légal (Loi 25 au Québec, RGPD en Europe), une minimisation des données conservées et une évaluation des biais (performance selon la densité, l'éclairage et la taille des personnes).

## 9. Conclusion

Nous avons construit un pipeline complet de suivi multi-objets autour d'un tracker en ligne écrit de zéro, testé et évalué avec un protocole sans fuite en trois ensembles. Le système retenu atteint 36,8 HOTA, 35,5 MOTA et 45,8 IDF1 sur la validation, au-dessus de SORT (+3,5 HOTA) et de ByteTrack d'Ultralytics à détections identiques. Trois enseignements ressortent de l'étude d'ablation :

1. la **compensation du mouvement de caméra** est le module le plus rentable : elle fait gagner +5,7 HOTA et supprime 30 changements d'identité sur une séquence filmée en marchant, sans effet sur la caméra fixe ;
2. une **apparence zéro-shot** par un modèle de fondation est utilisable sans aucun entraînement, mais son gain reste modeste (+0,6 HOTA, −6 changements d'identité avec le détecteur COCO) : des descripteurs génériques distinguent mal deux piétons lointains ;
3. la **détection** reste le facteur limitant, et le **décalage d'échelle** entre séquences explique à la fois l'échec du fine-tuning sur 3 séquences et le choix trompeur fait sur la séquence de développement.

**Travaux futurs** : comparer DINOv2 zéro-shot à un réseau de ré-identification entraîné (OSNet) ; entraîner le détecteur avec CrowdHuman ; évaluer sur DanceTrack, où l'association prime ; soumettre au serveur MOTChallenge ; comparer à une approche de bout en bout de type MOTR.

## Références

[1] Y. Zhang *et al.* ByteTrack: Multi-Object Tracking by Associating Every Detection Box. *ECCV*, 2022.
[2] J. Cao *et al.* Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking. *CVPR*, 2023.
[3] F. Zeng *et al.* MOTR: End-to-End Multiple-Object Tracking with Transformer. *ECCV*, 2022.
[4] P. Sun *et al.* DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion. *CVPR*, 2022.
[5] A. Bewley *et al.* Simple Online and Realtime Tracking. *ICIP*, 2016.
[6] N. Aharon, R. Orfaig, B.-Z. Bobrovsky. BoT-SORT: Robust Associations Multi-Pedestrian Tracking. *arXiv:2206.14651*, 2022.
[7] A. Milan *et al.* MOT16: A Benchmark for Multi-Object Tracking. *arXiv:1603.00831*, 2016.
[8] E. Ristani *et al.* Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking. *ECCV Workshops*, 2016.
[9] J. Luiten *et al.* HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking. *IJCV*, 2021.
[10] G. Jocher, J. Qiu. Ultralytics YOLO11. https://github.com/ultralytics/ultralytics, 2024.
[11] M. Oquab *et al.* DINOv2: Learning Robust Visual Features without Supervision. *TMLR*, 2024.
