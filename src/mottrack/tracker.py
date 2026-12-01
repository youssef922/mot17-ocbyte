"""OC-BYTE : tracker multi-objets « tracking-by-detection » implémenté de zéro.

Il combine, sous forme de modules activables (pour l'étude d'ablation) :

* SORT        : filtre de Kalman + association IoU par algorithme hongrois ;
* BYTE        : 2e association avec les détections de faible confiance
                (ByteTrack, Zhang et al., ECCV 2022) ;
* OCM         : terme de cohérence de direction dans le coût (OC-SORT) ;
* OCR         : récupération par la dernière observation réelle (OC-SORT) ;
* ORU         : ré-estimation du filtre après occlusion par observations
                virtuelles interpolées (OC-SORT, CVPR 2023) ;
* CMC         : compensation du mouvement de caméra (BoT-SORT) ;
* APP         : apparence zéro-shot par DINOv2 (aucun entraînement), utilisée
                dans le coût d'association et pour ré-identifier les pistes perdues.

Format des détections en entrée : tableau (N, 5) = [x1, y1, x2, y2, score].
Sortie de `update` : tableau (K, 6) = [x1, y1, x2, y2, track_id, score].
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum

import numpy as np

from .association import direction_consistency, iou_matrix, linear_assignment
from .cmc import warp_boxes, warp_state
from .kalman import KalmanFilterXYWH, cxcywh_to_xyxy, xyxy_to_cxcywh


@dataclass
class TrackerConfig:
    # --- seuils de confiance (ByteTrack)
    track_high_thresh: float = 0.6   # au-dessus : détection « fiable »
    track_low_thresh: float = 0.1    # en dessous : détection ignorée
    new_track_thresh: float = 0.7    # score minimal pour créer une piste
    # --- seuils d'association (IoU minimale acceptée)
    match_iou_high: float = 0.2      # 1re association (ByteTrack : 1 - 0.8)
    match_iou_low: float = 0.5       # 2e association, détections faibles
    match_iou_unconfirmed: float = 0.3
    # --- cycle de vie
    max_age: int = 30                # images avant suppression d'une piste perdue
    # --- modules (ablation)
    use_byte: bool = True
    use_ocm: bool = False
    ocm_weight: float = 0.2
    ocm_delta_t: int = 3
    use_ocr: bool = False
    use_oru: bool = False
    use_cmc: bool = False
    fuse_score: bool = False         # IoU * score de détection dans le coût
    # --- apparence zéro-shot (DINOv2, aucun entraînement) : association + ré-identification
    use_app: bool = False
    app_weight: float = 0.5          # poids de la similarité cosinus dans la 1re association
    reid_thresh: float = 0.8         # similarité minimale pour ré-identifier une piste perdue
    reid_radius: float = 3.0         # distance max (en hauteurs de boîte) pour une ré-identification
    app_ema: float = 0.9             # mémoire de l'apparence de la piste (moyenne mobile)
    # --- filtrage de sortie (spécifique piétons MOT17)
    min_box_area: float = 10.0
    max_aspect_ratio: float = 1.6    # w/h : un piéton est plus haut que large

    def to_dict(self) -> dict:
        return asdict(self)


class TrackState(IntEnum):
    TRACKED = 1
    LOST = 2
    REMOVED = 3


class Track:
    _next_id = 1
    HISTORY = 6  # nombre d'observations réelles conservées

    def __init__(self, box: np.ndarray, score: float, frame_id: int, kf: KalmanFilterXYWH,
                 confirmed: bool) -> None:
        self.kf = kf
        self.mean, self.cov = kf.initiate(xyxy_to_cxcywh(box))
        self.score = score
        self.state = TrackState.TRACKED
        self.confirmed = confirmed
        self.start_frame = frame_id
        self.last_frame = frame_id
        self.hits = 1
        self.observations: dict[int, np.ndarray] = {frame_id: np.asarray(box, float)}
        self.frozen = (self.mean.copy(), self.cov.copy())  # état au dernier update (ORU)
        self.track_id = 0
        self.emb: np.ndarray | None = None  # descripteur d'apparence (moyenne mobile normalisée)
        if confirmed:
            self.activate_id()

    def update_emb(self, e: np.ndarray, alpha: float) -> None:
        """Met à jour l'apparence par moyenne mobile exponentielle (Deep OC-SORT, StrongSORT)."""
        n = np.linalg.norm(e)
        if n < 0.5:  # pas de descripteur pour cette détection
            return
        e = e / n
        self.emb = e if self.emb is None else alpha * self.emb + (1 - alpha) * e
        self.emb /= np.linalg.norm(self.emb) + 1e-9

    def activate_id(self) -> None:
        if self.track_id == 0:
            self.track_id = Track._next_id
            Track._next_id += 1

    # -------------------------------------------------------------- utilitaires
    @property
    def box(self) -> np.ndarray:
        return cxcywh_to_xyxy(self.mean)

    @property
    def last_obs(self) -> np.ndarray:
        return self.observations[self.last_frame]

    def previous_obs(self, frame_id: int, delta_t: int, exclude_last: bool = False) -> np.ndarray | None:
        """Observation réelle environ delta_t images avant `frame_id` (OC-SORT)."""
        for dt in range(delta_t, 0, -1):
            f = frame_id - dt
            if f in self.observations and not (exclude_last and f == self.last_frame):
                return self.observations[f]
        if not exclude_last:
            return self.last_obs
        # sinon : la plus ancienne observation récente distincte de la dernière
        older = [f for f in self.observations if f < self.last_frame]
        return self.observations[max(older)] if older else None

    def direction(self, delta_t: int) -> np.ndarray | None:
        """Direction unitaire de mouvement entre deux observations réelles."""
        prev = self.previous_obs(self.last_frame, delta_t, exclude_last=True)
        if prev is None:
            return None
        c1 = (prev[:2] + prev[2:]) / 2
        c2 = (self.last_obs[:2] + self.last_obs[2:]) / 2
        v = c2 - c1
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else None

    # -------------------------------------------------------------- dynamique
    def predict(self) -> None:
        if self.state != TrackState.TRACKED:
            self.mean[7] = 0.0  # on gèle la variation de hauteur des pistes perdues (ByteTrack)
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)

    def apply_affine(self, A: np.ndarray) -> None:
        self.mean, self.cov = warp_state(self.mean, self.cov, A)
        self.frozen = warp_state(self.frozen[0].copy(), self.frozen[1], A)
        frames = list(self.observations)
        warped = warp_boxes(np.array([self.observations[f] for f in frames]), A)
        self.observations = dict(zip(frames, warped))

    def update(self, box: np.ndarray, score: float, frame_id: int, use_oru: bool) -> None:
        z = xyxy_to_cxcywh(box)
        gap = frame_id - self.last_frame
        if use_oru and gap > 1:
            # ORU : on repart de l'état gelé au dernier update et on « rejoue »
            # l'occlusion avec des observations virtuelles interpolées entre la
            # dernière observation réelle et la nouvelle. On corrige ainsi la
            # vitesse accumulée à tort pendant l'occlusion.
            mean, cov = self.frozen[0].copy(), self.frozen[1].copy()
            z0 = xyxy_to_cxcywh(self.last_obs)
            for i in range(1, gap):
                mean, cov = self.kf.predict(mean, cov)
                z_virtual = z0 + (z - z0) * i / gap
                mean, cov = self.kf.update(mean, cov, z_virtual)
            mean, cov = self.kf.predict(mean, cov)
            self.mean, self.cov = self.kf.update(mean, cov, z)
        else:
            self.mean, self.cov = self.kf.update(self.mean, self.cov, z)
        self.frozen = (self.mean.copy(), self.cov.copy())
        self.observations[frame_id] = np.asarray(box, float)
        # historique court : OCM n'a besoin que des ~delta_t dernières observations
        if len(self.observations) > self.HISTORY:
            for f in sorted(self.observations)[:-self.HISTORY]:
                del self.observations[f]
        self.last_frame = frame_id
        self.score = score
        self.hits += 1
        self.state = TrackState.TRACKED


class OCByteTracker:
    """Tracker en ligne : appeler `update` une fois par image, dans l'ordre."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.cfg = config or TrackerConfig()
        self.kf = KalmanFilterXYWH()
        self.tracks: list[Track] = []
        self.frame_id = 0
        self._E: np.ndarray | None = None  # descripteurs des détections de l'image courante
        Track._next_id = 1

    def _det_embs(self, rows: np.ndarray) -> np.ndarray | None:
        if self._E is None or len(rows) == 0:
            return None
        return self._E[rows[:, 5].astype(int)]

    def _upd(self, t: Track, row: np.ndarray) -> None:
        """Met à jour une piste avec une détection (état de Kalman + apparence)."""
        t.update(row[:4], row[4], self.frame_id, self.cfg.use_oru)
        if self.cfg.use_app and self._E is not None and row[4] >= self.cfg.track_high_thresh:
            t.update_emb(self._E[int(row[5])], self.cfg.app_ema)

    # ------------------------------------------------------------------ coûts
    def _score_matrix(self, tracks: list[Track], dets: np.ndarray, use_ocm: bool, use_app: bool = False):
        """Retourne (score à maximiser, IoU brute servant de porte d'acceptation)."""
        boxes = np.array([t.box for t in tracks]).reshape(-1, 4)
        iou = iou_matrix(boxes, dets[:, :4])
        score = iou * dets[None, :, 4] if self.cfg.fuse_score else iou.copy()
        if use_ocm and len(tracks) and len(dets):
            dirs, prevs, valid = [], [], []
            for t in tracks:
                d = t.direction(self.cfg.ocm_delta_t)
                p = t.previous_obs(self.frame_id, self.cfg.ocm_delta_t)
                valid.append(d is not None and p is not None)
                dirs.append(d if d is not None else np.zeros(2))
                prevs.append(p if p is not None else t.last_obs)
            ocm = direction_consistency(np.array(dirs), np.array(prevs), dets[:, :4], np.array(valid, float))
            score = score + self.cfg.ocm_weight * ocm * dets[None, :, 4]
        if use_app and len(tracks) and len(dets):
            DE = self._det_embs(dets)
            if DE is not None:
                TE = np.array([t.emb if t.emb is not None else np.zeros(DE.shape[1]) for t in tracks])
                score = score + self.cfg.app_weight * (TE @ DE.T)
        return score, iou

    def _match(self, tracks, dets, thresh, use_ocm=False, use_app=False):
        score, gate = self._score_matrix(tracks, dets, use_ocm, use_app)
        matches, um_t, um_d = linear_assignment(score, -np.inf)
        ok = gate[matches[:, 0], matches[:, 1]] >= thresh if len(matches) else np.zeros(0, bool)
        bad = matches[~ok]
        matches = matches[ok]
        um_t = np.sort(np.r_[um_t, bad[:, 0]]).astype(int)
        um_d = np.sort(np.r_[um_d, bad[:, 1]]).astype(int)
        return matches, um_t, um_d

    # ---------------------------------------------------------------- update
    def update(self, dets: np.ndarray, affine: np.ndarray | None = None,
               embs: np.ndarray | None = None) -> np.ndarray:
        """dets (N, 5) ; embs (N, D) optionnel, aligné sur dets (lignes nulles = pas de descripteur)."""
        cfg = self.cfg
        self.frame_id += 1
        fid = self.frame_id
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        self._E = np.asarray(embs, dtype=np.float32) if (cfg.use_app and embs is not None and len(embs)) else None
        dets = np.c_[dets, np.arange(len(dets))]  # 6e colonne : indice de la détection (-> descripteur)
        dets = dets[dets[:, 4] >= cfg.track_low_thresh]
        high = dets[dets[:, 4] >= cfg.track_high_thresh]
        low = dets[dets[:, 4] < cfg.track_high_thresh]

        # 1) prédiction de Kalman (+ compensation du mouvement de caméra)
        for t in self.tracks:
            t.predict()
            if cfg.use_cmc and affine is not None:
                t.apply_affine(affine)

        confirmed = [t for t in self.tracks if t.confirmed]
        unconfirmed = [t for t in self.tracks if not t.confirmed]

        # 2) 1re association : pistes confirmées (suivies + perdues) <-> détections fiables
        pool = confirmed
        m1, um_t, um_d = self._match(pool, high, cfg.match_iou_high, use_ocm=cfg.use_ocm, use_app=cfg.use_app)
        for ti, di in m1:
            self._upd(pool[ti], high[di])
        rest_tracks = [pool[i] for i in um_t]
        rest_high = high[um_d]

        # 3) 2e association (BYTE) : pistes encore suivies <-> détections faibles
        if cfg.use_byte and len(low):
            tracked = [t for t in rest_tracks if t.state == TrackState.TRACKED]
            m2, um_t2, _ = self._match(tracked, low, cfg.match_iou_low)
            for ti, di in m2:
                self._upd(tracked[ti], low[di])
            matched_ids = {id(tracked[ti]) for ti, _ in m2}
            rest_tracks = [t for t in rest_tracks if id(t) not in matched_ids]

        # 4) OCR : dernière observation réelle des pistes restantes <-> détections fiables restantes
        if cfg.use_ocr and len(rest_tracks) and len(rest_high):
            last = np.array([t.last_obs for t in rest_tracks])
            iou = iou_matrix(last, rest_high[:, :4])
            m3, um_t3, um_d3 = linear_assignment(iou, cfg.match_iou_high)
            for ti, di in m3:
                self._upd(rest_tracks[ti], rest_high[di])
            rest_tracks = [rest_tracks[i] for i in um_t3]
            rest_high = rest_high[um_d3]

        # 4 bis) RÉ-IDENTIFICATION par l'apparence : une piste perdue (même longtemps, même
        # loin de sa prédiction) est rattachée à une détection qui lui ressemble fortement
        # et qui se trouve dans un rayon plausible autour de sa dernière observation.
        if cfg.use_app and self._E is not None and len(rest_tracks) and len(rest_high):
            cand = [t for t in rest_tracks if t.emb is not None]
            DE = self._det_embs(rest_high)
            if cand and DE is not None:
                sim = np.array([t.emb for t in cand]) @ DE.T
                lo = np.array([t.last_obs for t in cand])
                lc, lh = (lo[:, :2] + lo[:, 2:]) / 2, lo[:, 3] - lo[:, 1]
                dc = (rest_high[:, :2] + rest_high[:, 2:4]) / 2
                dist = np.linalg.norm(lc[:, None] - dc[None], axis=2)
                gate = (sim >= cfg.reid_thresh) & (dist <= cfg.reid_radius * lh[:, None])
                gate &= (np.linalg.norm(DE, axis=1) > 0.5)[None]
                m5, _, _ = linear_assignment(np.where(gate, sim, -1.0), cfg.reid_thresh)
                for ti, di in m5:
                    self._upd(cand[ti], rest_high[di])
                done = {id(cand[ti]) for ti, _ in m5}
                rest_tracks = [t for t in rest_tracks if id(t) not in done]
                rest_high = np.delete(rest_high, m5[:, 1], axis=0)

        # 5) pistes non confirmées (nées à l'image précédente) <-> détections fiables restantes
        m4, um_u, um_d4 = self._match(unconfirmed, rest_high, cfg.match_iou_unconfirmed)
        for ti, di in m4:
            t = unconfirmed[ti]
            self._upd(t, rest_high[di])
            t.confirmed = True
            t.activate_id()
        for i in um_u:
            unconfirmed[i].state = TrackState.REMOVED
        rest_high = rest_high[um_d4]

        # 6) pistes non associées : perdues, puis supprimées après max_age images
        for t in rest_tracks:
            if t.state == TrackState.TRACKED:
                t.state = TrackState.LOST
            if fid - t.last_frame > cfg.max_age:
                t.state = TrackState.REMOVED

        # 7) création de nouvelles pistes
        for d in rest_high:
            if d[4] >= cfg.new_track_thresh:
                t = Track(d[:4], d[4], fid, self.kf, confirmed=(fid == 1))
                if cfg.use_app and self._E is not None:
                    t.update_emb(self._E[int(d[5])], cfg.app_ema)
                self.tracks.append(t)

        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]

        # 8) sortie : pistes confirmées mises à jour à cette image
        out = []
        for t in self.tracks:
            if t.confirmed and t.state == TrackState.TRACKED and t.last_frame == fid:
                b = t.box
                w, h = b[2] - b[0], b[3] - b[1]
                if w * h < cfg.min_box_area or (h > 0 and w / h > cfg.max_aspect_ratio):
                    continue
                out.append([*b, t.track_id, t.score])
        return np.array(out, dtype=float).reshape(-1, 6)


# ------------------------------------------------------------------ presets
def preset(name: str) -> TrackerConfig:
    """Configurations de l'étude d'ablation (chaque étape ajoute un module)."""
    presets = {
        "A_SORT": dict(use_byte=False),
        "B_BYTE": dict(use_byte=True),
        "C_BYTE+OCM+OCR": dict(use_byte=True, use_ocm=True, use_ocr=True),
        "D_BYTE+OC(ORU)": dict(use_byte=True, use_ocm=True, use_ocr=True, use_oru=True),
        "E_OC-BYTE+CMC": dict(use_byte=True, use_ocm=True, use_ocr=True, use_oru=True, use_cmc=True),
        "F_E+APP(DINOv2)": dict(use_byte=True, use_ocm=True, use_ocr=True, use_oru=True, use_cmc=True,
                                use_app=True),
    }
    if name not in presets:
        raise KeyError(f"preset inconnu : {name}. Choix : {list(presets)}")
    return TrackerConfig(**presets[name])


ABLATION_PRESETS = ["A_SORT", "B_BYTE", "C_BYTE+OCM+OCR", "D_BYTE+OC(ORU)", "E_OC-BYTE+CMC", "F_E+APP(DINOv2)"]
