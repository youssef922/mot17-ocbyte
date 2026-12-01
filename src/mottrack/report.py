"""Remplissage automatique du rapport avec les résultats générés.

REPORT.md contient des blocs :

    <!-- AUTO:ablation -->
    (tableau provisoire)
    <!-- /AUTO:ablation -->

`fill_report` remplace le contenu de chaque bloc par results/<nom>.md s'il existe.
"""
from __future__ import annotations

import re
from pathlib import Path


def df_to_markdown(df, digits: int = 1) -> str:
    """Conversion DataFrame -> tableau Markdown, sans dépendre de `tabulate`."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.{digits}f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(df, results_dir: str | Path, name: str, digits: int = 1) -> str:
    md = df_to_markdown(df, digits)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    (Path(results_dir) / f"{name}.md").write_text(md + "\n")
    df.to_csv(Path(results_dir) / f"{name}.csv", index=False)
    return md


def fill_report(template: str | Path, results_dir: str | Path, out: str | Path) -> list[str]:
    text = Path(template).read_text()
    filled = []

    def repl(m):
        name = m.group(1)
        f = Path(results_dir) / f"{name}.md"
        if f.exists():
            filled.append(name)
            return f"<!-- AUTO:{name} -->\n{f.read_text().strip()}\n<!-- /AUTO:{name} -->"
        return m.group(0)

    text = re.sub(r"<!-- AUTO:([\w\-]+) -->.*?<!-- /AUTO:\1 -->", repl, text, flags=re.S)
    Path(out).write_text(text)
    return filled


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4:
        sys.exit("usage : python -m mottrack.report REPORT.md results/ REPORT_filled.md")
    print("blocs remplis :", fill_report(*sys.argv[1:]))
