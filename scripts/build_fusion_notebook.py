"""Generate and execute notebooks/03b_fusion_multimodale.ipynb.

What fusing image and text brings, measured with the grouped 5-fold
cross-validation (src/evaluation/cv_fusion.py -> artifacts/metrics/cv_fusion.json).

Usage:
    python scripts/build_fusion_notebook.py
"""
from __future__ import annotations

from pathlib import Path

from fusion_readings import (READ_COMPLEMENT, READ_JOINT, READ_LEARNED, READ_MAIN, READ_MISSING, READ_WHERE,
                             SYNTHESIS, claims_cell)
from notebook_utils import SETUP, write_and_execute

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03b_fusion_multimodale.ipynb"

CELLS: list[tuple[str, str]] = [
("md", """# Partie 3 bis — Fusion multimodale image + texte : ce qu'elle apporte

Les parties 2 et 3 évaluent chaque modalité seule. Ce notebook mesure ce que leur combinaison
apporte, avec le même protocole de validation croisée groupée en 5 plis (partie 1, section 1.4).

**Tâche.** Recommandation produit → produit : la requête est un produit du catalogue, avec sa photo
et son texte enrichi ; la galerie est l'ensemble des 904 produits avec photo. Une requête ne
retrouve ni elle-même, ni un produit qui partage sa photo, ni un produit au texte identique.

**Stratégies comparées** (Snoek et al., 2005 ; Baltrušaitis et al., 2019) :
- **image seule** et **texte seul** ;
- **somme brute pondérée** `α · cos_image + (1 − α) · cos_texte`. Pour des vecteurs normalisés L2,
  c'est exactement la **fusion précoce** : le cosinus entre les vecteurs concaténés
  `[√α · v_image, √(1 − α) · v_texte]`. Les deux ne sont donc pas testées séparément ;
- **somme pondérée de scores standardisés** (z-score par requête), fusion **tardive** : chaque
  modèle a son échelle de cosinus (CLIP entre 0,6 et 0,9, TF-IDF entre 0 et 1), la standardisation
  les rend comparables (CombSUM, Fox et Shaw, 1994) ;
- **fusion par rang** (RRF, Cormack et al., 2009) : n'utilise que les rangs, sans poids à régler ;
- **un seul vecteur appris** : Qwen3-VL-Embedding encode la photo et le nom ensemble.

**Réglage sans fuite.** Le poids α est choisi pour chaque pli sur les requêtes des quatre autres
plis (grille 0 ; 0,1 ; … ; 1 ; objectif : P@10 moyenne univers et sous-catégorie), puis appliqué au
pli tenu à l'écart. Le ResNet50 fine-tuné est celui qui n'a pas vu le pli. Les gains sont donnés
avec un intervalle de confiance à 95 % par bootstrap apparié (Sakai, 2006 ; Smucker et al., 2007) qui
ré-échantillonne des groupes entiers de quasi-doublons plutôt que des requêtes isolées : deux
coloris d'un même produit ne comptent pas comme deux preuves indépendantes.

**Pertinence.** Même univers, même sous-catégorie, et une pertinence plus fine : même **ligne de
produit** (deux premiers mots du nom, par exemple « coco crush »)."""),
("code", SETUP + """
import json
import numpy as np
import pandas as pd
from IPython.display import display
from src.data.eda_plots import apply_style
from src.evaluation import cv_plots as cvp

apply_style()
fu = json.loads(Path("artifacts/metrics/cv_fusion.json").read_text())
lf = json.loads(Path("artifacts/metrics/learned_fusion.json").read_text())
P = fu["pairs"]
LAB = {"category1_code": "univers", "category2_code": "sous-cat.", "line": "ligne de produit"}
print(fu["protocol"])"""),
("code", """rows = []
for pair, r in P.items():
    for name, s in {**r["single"], **r["fusion"]}.items():
        row = {"paire": pair, "méthode": name}
        for lab, short in LAB.items():
            row[f"P@10 {short}"] = s[lab]["precision@k"]
        row["P@10 sous-cat. macro"] = s["category2_code"]["macro_precision@k"]
        row["α par pli"] = ", ".join(f"{a:.1f}" for a in s.get("alpha_per_fold", {}).values()) or "—"
        rows.append(row)
tab = pd.DataFrame(rows).set_index(["paire", "méthode"])
display(tab.round(3))
cvp.fusion_bars(P, "category2_code", "Fusion image + texte : P@10 sous-catégorie", "cv_fusion_bars_cat2");"""),
("code", """gains = []
for pair, r in P.items():
    for name in ("somme brute (= concaténation)", "z-score", "RRF"):
        for lab, short in LAB.items():
            g = r["fusion"][name]["vs_best_single"][lab]
            gains.append({"paire": pair, "fusion": name, "pertinence": short,
                          "meilleure seule": r["complementarity"][lab]["best_single"],
                          "gain": g["gain"], "IC 95 %": f"[{g['ci95'][0]:+.3f} ; {g['ci95'][1]:+.3f}]",
                          "significatif": g["significant"]})
gains = pd.DataFrame(gains)
display(gains[gains.fusion == "z-score"].set_index(["paire", "pertinence"]).drop(columns="fusion").round(3))"""),
("md", READ_MAIN),
("md", """## Pourquoi la fusion aide : complémentarité des modalités

Pour chaque requête, on compare le nombre de bons résultats de l'image seule et du texte seul.
L'**oracle** prend, requête par requête, la meilleure des deux : c'est le plafond d'une fusion qui
saurait toujours quelle modalité croire."""),
("code", """comp = pd.DataFrame({(pair, LAB[lab]): {"image meilleure": c["image_better"], "texte meilleur": c["text_better"],
                                         "égalité": c["tie"], "oracle P@10": c["oracle"],
                                         "fusion z-score P@10": r["fusion"]["z-score"][lab]["precision@k"],
                                         "part de l'écart à l'oracle comblée":
                                             r["fusion"]["z-score"]["vs_best_single"][lab]["share_of_oracle_gap"]}
                     for pair, r in P.items() for lab, c in r["complementarity"].items()}).T
display(comp.round(3))
cvp.alpha_curves(P, "category2_code", "P@10 sous-catégorie selon le poids de l'image (z-score)", "cv_fusion_alpha");"""),
("md", READ_COMPLEMENT),
("md", """## Où la fusion aide-t-elle ? Classes sous-représentées et univers

Gain de la fusion z-score sur la meilleure modalité seule, en P@10 sous-catégorie, par taille de
classe puis par univers (intervalle à 95 %)."""),
("code", """best_pair = "clip_vit_b32 + clip_text"
cvp.gain_ci(P[best_pair]["gain_by_bin"], f"{best_pair} : gain par taille de classe", "cv_fusion_gain_bins");
cvp.gain_ci(P[best_pair]["gain_by_category1"], f"{best_pair} : gain par univers", "cv_fusion_gain_cat1");
bins = pd.DataFrame({pair: {b: f"{g['gain']:+.3f} [{g['ci95'][0]:+.3f} ; {g['ci95'][1]:+.3f}]"
                            for b, g in r["gain_by_bin"].items()} for pair, r in P.items()}).T
display(bins)"""),
("md", READ_WHERE),
("md", """## Un seul vecteur appris : Qwen3-VL-Embedding

Qwen3-VL encode la photo et le nom du produit ensemble, en un seul vecteur : la fusion est faite
par le modèle, sans poids à régler. Comparaison avec ses propres vecteurs image seule et texte seul."""),
("code", """jq = pd.DataFrame({name: {LAB[lab]: s[lab]["precision@k"] for lab in LAB}
                   for name, s in fu["joint_qwen3vl"].items()}).T
display(jq.round(3))
g = fu["joint_qwen3vl"]["photo + texte (un vecteur)"]["vs_best_single"]
print({LAB[l]: f"{v['gain']:+.3f} [{v['ci95'][0]:+.3f} ; {v['ci95'][1]:+.3f}]" for l, v in g.items()})"""),
("md", READ_JOINT),
("md", """## Fusion apprise : porte (gated fusion) et autoencodeur multimodal

Le cours « Fusion multimodale » présente deux familles au-delà des règles fixes : la **fusion à
porte**, où un petit modèle décide pour chaque requête combien croire chaque modalité
(g = σ(W·[z₁ ; z₂] + b)), et l'**autoencodeur multimodal** entraîné en masquant une modalité au
hasard, pour qu'il apprenne à la reconstruire depuis l'autre (`src/evaluation/learned_fusion.py`).
Ici, la porte est une régression logistique sur 8 statistiques des scores de la requête (sans
étiquette), entraînée sur les autres plis ; l'autoencodeur encode la photo (SigLIP 2) et le texte
(Qwen3-VL) en un code commun de 256 dimensions, et les produits sans photo servent d'exemples
« texte seul »."""),
("code", """g = pd.DataFrame({p: {k: v for k, v in r["category2_code"].items() if isinstance(v, float)} for p, r in lf["gated"].items()}).T
g["porte - α fixe [IC 95 %]"] = [f"{r['category2_code']['gated_vs_fixed']['gain']:+.3f} "
                                 f"[{r['category2_code']['gated_vs_fixed']['ci95'][0]:+.3f} ; {r['category2_code']['gated_vs_fixed']['ci95'][1]:+.3f}]"
                                 for r in lf["gated"].values()]
display(g)
ae = pd.DataFrame({n: {"P@10 sous-cat.": v["precision@k"], "R-précision (catalogue)": v["r_prec"],
                       "part du top 10 sans photo": v["share_top10_without_photo"]} for n, v in lf["autoencoder"].items()}).T
display(ae.round(3))"""),
("md", READ_LEARNED),
("md", """## Fusion et données manquantes

524 produits n'ont pas de photo (partie 1, section 1.4 : surtout des bijoux et des montres). La
recherche par image ne peut pas les recommander. Ici la galerie est le catalogue entier (1 428
produits) et la fusion remplace le score image manquant d'un produit par son score texte. La
R-précision compte tous les produits pertinents du catalogue, avec ou sans photo."""),
("code", """mm = fu["missing_modality"]
print(f"Paire {mm['pair']}, α par pli {mm['alpha_per_fold']}, {mm['n_queries']} requêtes, galerie {mm['n_gallery']}, "
      f"dont {mm['n_without_photo']} sans photo ({mm['share_gallery_without_photo']:.0%})")
mt = pd.DataFrame({n: {"P@10 sous-cat.": v["precision@k"], "R-précision (catalogue)": v["r_prec"],
                       "R-précision (galerie avec photo)": v["r_prec_photo_gallery"],
                       "part du top 10 sans photo": v["share_top10_without_photo"]}
                   for n, v in mm["variants"].items()}).T
display(mt.round(3))
display(pd.DataFrame({n: v["by_category1_r_prec"] for n, v in mm["variants"].items()}).round(2))"""),
("md", READ_MISSING),
("md", SYNTHESIS),
("code", claims_cell()),
]


def main() -> None:
    write_and_execute(CELLS, OUT)


if __name__ == "__main__":
    main()
