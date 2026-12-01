"""Visualisations : vidéo annotée des pistes et graphiques de résultats."""
from __future__ import annotations

import colorsys
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .data import frame_paths, read_seqinfo


def id_color(tid: int) -> tuple[int, int, int]:
    """Couleur stable et bien distincte par identité (nombre d'or sur la teinte)."""
    h = (int(tid) * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def load_mot(path: str | Path) -> np.ndarray:
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    return a if a.size else np.zeros((0, 10))


def render_video(seq_dir: str | Path, mot_file: str | Path, out_mp4: str | Path,
                 max_frames: int | None = None, trail: int = 30, scale: float = 0.5,
                 title: str = "") -> Path:
    """Dessine les boîtes, identifiants et traînées de trajectoire, puis encode en H.264
    (lisible dans Colab, YouTube et les navigateurs)."""
    info = read_seqinfo(seq_dir)
    paths = frame_paths(seq_dir)[:max_frames]
    tracks = load_mot(mot_file)
    W, H = int(info["width"] * scale), int(info["height"] * scale)
    tmp = Path(out_mp4).with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), info["fps"], (W, H))
    history: dict[int, list] = {}
    for f, p in enumerate(paths, start=1):
        img = cv2.resize(cv2.imread(str(p)), (W, H))
        for _, tid, x, y, w, h, *_ in tracks[tracks[:, 0] == f]:
            c = id_color(tid)
            x1, y1, x2, y2 = (np.array([x, y, x + w, y + h]) * scale).astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            cv2.putText(img, str(int(tid)), (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
            history.setdefault(int(tid), []).append((f, (x1 + x2) // 2, y2))
        for tid, pts in history.items():
            pts[:] = [q for q in pts if q[0] > f - trail]
            for (_, xa, ya), (_, xb, yb) in zip(pts[:-1], pts[1:]):
                cv2.line(img, (xa, ya), (xb, yb), id_color(tid), 2)
        label = f"{title}  frame {f}/{len(paths)}"
        cv2.rectangle(img, (0, 0), (12 + 9 * len(label), 26), (0, 0, 0), -1)
        cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        vw.write(img)
    vw.release()
    out_mp4 = Path(out_mp4)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out_mp4)], check=True)
        tmp.unlink()
    else:
        tmp.rename(out_mp4)
    return out_mp4


def bar_chart(df, metrics=("HOTA", "MOTA", "IDF1"), out_png: str | Path | None = None,
              title: str = "Étude d'ablation (validation MOT17)"):
    """Diagramme en barres groupées : une couleur par métrique, un groupe par tracker."""
    import matplotlib.pyplot as plt

    palette = ["#2F6DB5", "#E07B39", "#3A9E6F", "#8E5BB5"]
    x = np.arange(len(df))
    wbar = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, m in enumerate(metrics):
        bars = ax.bar(x + (i - (len(metrics) - 1) / 2) * wbar, df[m], wbar, label=m, color=palette[i])
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x, df["tracker"], rotation=15, ha="right")
    ax.set_ylabel("score (%)")
    lo = max(0, float(df[list(metrics)].min().min()) - 10)
    ax.set_ylim(lo, min(100, float(df[list(metrics)].max().max()) + 6))
    ax.set_title(title)
    ax.legend(frameon=False, ncol=len(metrics), loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=160)
    return fig


def line_chart(df, x: str, metrics=("HOTA", "MOTA", "IDF1"), out_png: str | Path | None = None,
               title: str = ""):
    import matplotlib.pyplot as plt

    palette = ["#2F6DB5", "#E07B39", "#3A9E6F"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, m in enumerate(metrics):
        ax.plot(df[x], df[m], marker="o", label=m, color=palette[i], lw=2)
    ax.set_xlabel(x)
    ax.set_ylabel("score (%)")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=160)
    return fig
