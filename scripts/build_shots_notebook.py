"""Generate and execute notebooks/03c_zero_few_shot.ipynb.

Zero-shot, one-shot and few-shot recognition, contrastive fine-tuning of
SigLIP 2, and text proxies for the products without a photo
(src/evaluation/shots.py, proxies.py, cv_benchmark.py, cv_fusion.py).

Usage:
    python scripts/build_shots_notebook.py
"""
from __future__ import annotations

from pathlib import Path

from notebook_utils import SETUP, write_and_execute
from shots_readings import INTRO, READ_FT, READ_PROXY, READ_SHOTS, SYNTHESIS, claims_cell

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03c_zero_few_shot.ipynb"

CELLS: list[tuple[str, str]] = [
("md", INTRO),
("code", SETUP + """
import json
import numpy as np
import pandas as pd
from IPython.display import display
from src.data.eda_plots import apply_style
from src.evaluation import cv_plots as cvp

apply_style()
M = Path("artifacts/metrics")
sh = json.loads((M / "shots.json").read_text())
px = json.loads((M / "proxies.json").read_text())
cv = json.loads((M / "cv.json").read_text())
fu = json.loads((M / "cv_fusion.json").read_text())
print(sh["protocol"])"""),
("md", """## 1. Reconnaître une classe avec 0, 1, 2, 5 ou toutes les photos

Classification des photos en 53 classes (univers / sous-catégorie). Exactitude, exactitude
équilibrée (moyenne des rappels par classe, insensible à la taille des classes) et exactitude sur
les classes rares (10 photos ou moins)."""),
("code", """rows = []
for model, r in sh["image"].items():
    for method in cvp.SHOT_ORDER:
        if method in r:
            x = r[method]
            rows.append({"modèle": model, "méthode": method, "exactitude": x["accuracy"],
                         "exactitude équilibrée": x["balanced_accuracy"],
                         "classes rares": x["bins"].get("rare"), "classes moyennes": x["bins"].get("moyenne"),
                         "classes fréquentes": x["bins"].get("fréquente")})
tab = pd.DataFrame(rows).set_index(["modèle", "méthode"])
display(tab.round(3))
tz = pd.DataFrame({m: {"exactitude": v["accuracy"], "exactitude équilibrée": v["balanced_accuracy"],
                       "classes rares": v["bins"].get("rare")} for m, v in sh["text_zero_shot"].items()}).T
print("Zero-shot sur le texte du produit (1 382 produits) :")
display(tz.round(3))"""),
("code", """cvp.shots_chart(sh["image"], "SigLIP 2", "SigLIP 2 : zéro, quelques ou toutes les photos", "shots_siglip2");
cvp.shots_curve(sh["image"], "Exactitude équilibrée selon le nombre de photos par classe", "shots_curve");"""),
("md", READ_SHOTS),
("md", """## 2. SigLIP 2 fine-tuné sur les paires photo ↔ texte du catalogue

Un modèle par pli, entraîné sur les paires des autres plis (`src/modern/finetune_siglip.py`).
Comparaison avant / après en recherche (validation croisée, mêmes exclusions qu'aux parties 2 et 3)."""),
("code", """V, T = cv["visual"]["methods"], cv["text"]["variants"]["text_enriched"]
def row(r, lab="category2_code"):
    x = r[lab]
    return {"P@10 univers": r["category1_code"]["precision@k"], "P@10 sous-cat.": x["precision@k"],
            "± plis": x["precision@k_std"], "précision normalisée": x["p_norm"], "macro": x["macro_precision@k"],
            "rares (normalisée)": x["bins"]["rare"]["p_norm"]}
ft = pd.DataFrame({"image, SigLIP 2": row(V["siglip2_image"]), "image, SigLIP 2 fine-tuné": row(V["siglip2ft_image"]),
                   "texte, SigLIP 2": row(T["siglip2_text"]), "texte, SigLIP 2 fine-tuné": row(T["siglip2ft_text"]),
                   "texte, Qwen3-VL": row(T["qwen3vl_text"])}).T
display(ft.round(3))
for name in ("siglip2_image", "siglip2ft_image"):
    print(name, "P@10 par pli :", V[name]["category2_code"]["precision@k_folds"])
P = fu["pairs"]
fz = pd.DataFrame({p: {"image seule": r["single"]["image"]["category2_code"]["precision@k"],
                       "texte seul": r["single"]["texte"]["category2_code"]["precision@k"],
                       "fusion z-score": r["fusion"]["z-score"]["category2_code"]["precision@k"],
                       "gain": r["fusion"]["z-score"]["vs_best_single"]["category2_code"]["gain"]}
                   for p, r in P.items() if p.startswith("siglip2")}).T
display(fz.round(3))"""),
("md", READ_FT),
("md", """## 3. Les produits sans photo dans la recherche par image

Un produit sans photo est représenté par son vecteur texte, déplacé dans la zone des images
(correction de l'écart de modalité) et recalé sur l'échelle des scores photo (`src/evaluation/proxies.py`).
D'abord une simulation où la vérité est connue (les photos d'un pli sont cachées), puis l'usage réel
sur les 524 produits sans photo."""),
("code", """sim = pd.DataFrame({(m, v): {"R-précision": r[v]["r_prec"], "P@10": r[v]["precision@k"],
                              "part des cachés dans le top 10": r[v]["share_top10_hidden"],
                              "écart comblé": r[v]["gap_closed"]}
                    for m, r in px["simulation"].items() for v in r if isinstance(r[v], dict)}).T
display(sim.round(3))
print("part des produits cachés dans la galerie :", round(px["simulation"]["SigLIP 2"]["share_gallery_hidden"], 3))
cvp.proxies_chart(px["simulation"], "Ce que vaut un substitut texte par rapport à une vraie photo", "proxies_gap");
cat = pd.DataFrame({(m, n): {"R-précision (catalogue)": v["r_prec"], "P@10": v["precision@k"],
                             "part du top 10 sans photo": v["share_top10_without_photo"],
                             **{f"R-préc. {c}": x for c, x in v["by_category1_r_prec"].items()}}
                    for m, r in px["catalogue"].items() for n, v in r.items() if isinstance(v, dict)}).T
display(cat.round(3))"""),
("md", READ_PROXY),
("md", SYNTHESIS),
("code", claims_cell()),
]


def main() -> None:
    write_and_execute(CELLS, OUT)


if __name__ == "__main__":
    main()
