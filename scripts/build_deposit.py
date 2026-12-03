"""Build the deposit zip for Parts 1 to 3 (exploration, visual and text descriptors).

Copies the code, the three executed notebooks, their metrics and figures into
dist/depot_chanel_parties_1_a_3/, uses docs/depot_descripteurs.md as its README,
and zips it. Only files tracked by git are taken, so no data, embeddings,
models or local settings end up in the archive.

    python scripts/build_deposit.py
"""
from __future__ import annotations

import fnmatch
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "depot_chanel_parties_1_a_3"
OUT = ROOT / "dist"

PATTERNS = [
    "config.yaml", "pytest.ini",
    "src/__init__.py", "src/config.py",
    "src/data/__init__.py", "src/data/download.py", "src/data/preprocess.py", "src/data/images.py",
    "src/data/eda_plots.py", "src/data/quality.py",
    "src/vision/*.py", "src/nlp/*.py",
    "src/modern/__init__.py", "src/modern/encoders.py", "src/modern/extract.py",
    "src/evaluation/__init__.py", "src/evaluation/split.py", "src/evaluation/retrieval.py",
    "src/evaluation/visual_benchmark.py", "src/evaluation/text_benchmark.py", "src/evaluation/plots.py",
    "src/evaluation/cv.py", "src/evaluation/cv_benchmark.py", "src/evaluation/cv_fusion.py",
    "src/evaluation/cv_plots.py",
    "scripts/notebook_utils.py", "scripts/build_eda_notebook.py", "scripts/eda_quality_cells.py",
    "scripts/cv_cells.py", "scripts/build_fusion_notebook.py", "scripts/fusion_readings.py",
    "scripts/visual_readings.py", "scripts/text_readings.py", "scripts/build_visual_notebook.py", "scripts/build_text_notebook.py",
    "notebooks/01_eda.ipynb", "notebooks/02_visual_descriptors.ipynb", "notebooks/03_text_descriptors.ipynb",
    "notebooks/03b_fusion_multimodale.ipynb",
    "artifacts/metrics/visual.json", "artifacts/metrics/text.json", "artifacts/metrics/models.json",
    "artifacts/metrics/cv.json", "artifacts/metrics/cv_fusion.json",
    "artifacts/vision/*", "artifacts/nlp/*/*.json", "artifacts/modern/*.json",
    "data/queries/text_queries.csv",
    "reports/figures/vis_*", "reports/figures/txt_*", "reports/figures/cv_*", "reports/figures/quality_*",
    *(f"reports/figures/{f}.png" for f in (                        # Part 1 (EDA)
        "augmentations", "cat1_counts", "cat2_counts", "coherence_sample", "dominant_colors_by_category1_code",
        "examples_cat1", "examples_cat2", "image_availability", "near_duplicates", "price_by_category1_code",
        "shared_photos", "title_words", "white_ratio")),
    "tests/test_data.py", "tests/test_vision.py", "tests/test_text.py", "tests/test_cv.py",
    "docs/references.md",
]
# Sections of requirements.txt that belong to the platform or the PDF report
DROP_SECTIONS = ("# Part 4", "# Rapport PDF")


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [f for f in out.decode().split("\0") if f]


def selected(files: list[str]) -> list[str]:
    keep = sorted({f for f in files for p in PATTERNS if fnmatch.fnmatchcase(f, p)})
    missing = [p for p in PATTERNS if not any(fnmatch.fnmatchcase(f, p) for f in keep)]
    if missing:
        raise SystemExit(f"no tracked file matches: {missing}")
    return keep


def requirements() -> str:
    lines, skip = [], False
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if line.startswith("#"):
            skip = line.startswith(DROP_SECTIONS)
        if not skip:
            lines.append(line)
    return "\n".join(lines) + "\n"


def main() -> None:
    stage = OUT / NAME
    if stage.exists():
        shutil.rmtree(stage)
    files = selected(tracked())
    for f in files:
        dst = stage / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dst)
    (stage / "README.md").write_text((ROOT / "docs/depot_descripteurs.md").read_text())
    (stage / "requirements.txt").write_text(requirements())
    (stage / ".gitignore").write_text("data/raw/\ndata/processed/\n*.npy\n__pycache__/\n.venv/\n.pytest_cache/\n")

    archive = OUT / f"{NAME}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, Path(NAME) / p.relative_to(stage))
    print(f"{archive} : {len(files) + 3} fichiers, {archive.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()
