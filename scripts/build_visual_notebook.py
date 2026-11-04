"""Generate and execute notebooks/02_visual_descriptors.ipynb (Part 2).

Prerequisites:
    python -m src.vision.extract
    python -m src.vision.finetune
    python -m src.evaluation.visual_benchmark
"""
from __future__ import annotations

from pathlib import Path

from notebook_utils import SETUP, write_and_execute

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "02_visual_descriptors.ipynb"

CELLS: list[tuple[str, str]] = [
("md", """# Partie 2 — Descripteurs visuels : extraction et comparaison

Sujet : S p.2–3, D p.5–7. Au moins une méthode classique (couleur, texture ou forme) et au moins
deux méthodes deep learning ; tester davantage est valorisé. Huit descripteurs sont comparés :

| Famille | Méthode | Ce qu'elle capte | Dimension |
|---|---|---|---|
| classique, couleur | `color_hsv` : histogramme HSV 8×4×4 des pixels du produit (fond blanc exclu) | palette de couleurs | 128 |
| classique, texture | `lbp` : LBP uniformes (P=8, R=1) sur une grille 2×2 | micro-textures locales | 40 |
| classique, texture | `gabor` : énergie d'un banc de Gabor (3 fréquences × 4 orientations) | textures orientées | 24 |
| classique, forme | `hog` : histogramme des gradients orientés, cellules 16 px | silhouette, contours | 1 764 |
| deep, extraction directe | `resnet50` (ImageNet) | objets, formes, matières | 2 048 |
| deep, extraction directe | `efficientnet_b0` (ImageNet) | idem, réseau plus léger | 1 280 |
| deep, extraction directe | `clip_vit_b32` (OpenAI CLIP, image) | concepts visuels alignés sur le texte | 512 |
| deep, fine-tuning | `resnet50_ft` : ResNet50 ré-entraîné (layer4 + tête) sur `category2_code` | catégories Chanel | 2 048 |

Tous les vecteurs sont normalisés L2 : la similarité cosinus (D p.12) est un produit scalaire.

**Protocole d'évaluation.** Requêtes : produits du split `test` (30 %, stratifié sur
`category1_code`) qui ont une image et dont la photo n'est pas partagée avec un autre produit.
Galerie : les 904 produits avec image. Une requête ne peut retrouver ni elle-même ni un produit
qui a la même photo. Un résultat est jugé pertinent s'il a la même étiquette que la requête,
`category1_code` ou `category2_code` (décision D1). C'est une approximation : deux produits de la
même catégorie ne sont pas forcément similaires, et aucune annotation humaine n'existe."""),
("code", SETUP + """
import json
import numpy as np
import pandas as pd
from IPython.display import display
from src.config import load_config
from src.data import eda_plots as ep
from src.data.images import load_rgb
from src.evaluation import plots as pl
from src.evaluation.retrieval import masked_similarities, per_class_intra, top_k
from src.evaluation.visual_benchmark import to_frame, visual_meta
from src.vision.extract import load_embeddings

ep.apply_style()
pd.set_option("display.width", 160, "display.precision", 3)
cfg = load_config()
report = json.loads(Path("artifacts/metrics/visual.json").read_text())
meta = visual_meta()
methods = list(report["methods"])
emb = {m: load_embeddings(m) for m in methods}
print("commit des métriques :", report["git_sha"][:10], "| modifié :", report["git_dirty"])
print(report["protocol"])"""),
("md", """## Comparaison globale"""),
("code", """f1 = to_frame(report, "category1_code")
f2 = to_frame(report, "category2_code")
print("Pertinence = même category1_code (7 classes)")
display(f1.round(3))
print("Pertinence = même category2_code (51 classes)")
display(f2.round(3))"""),
("code", """pl.metric_bars(f1, "P@10", "hasard P@10", "Precision@10, pertinence = même category1_code", "vis_p10_cat1");
pl.metric_bars(f2, "P@10", "hasard P@10", "Precision@10, pertinence = même category2_code", "vis_p10_cat2");"""),
("md", """## Cohérence intra-classe et séparation inter-classe (S p.3, D p.7)

Pour chaque méthode : similarité cosinus moyenne entre produits de la même `category1_code`
(intra) et entre produits de catégories différentes (inter). L'écart et le coefficient de
silhouette mesurent la séparation. Les valeurs absolues ne se comparent pas d'une méthode à
l'autre (un histogramme a des cosinus naturellement élevés) ; l'écart et la silhouette, si."""),
("code", """pl.intra_inter(f1, "Cosinus intra- vs inter-classe (category1_code)", "vis_intra_inter_cat1");
display(f1[["cos intra", "cos inter", "écart", "silhouette"]].sort_values("silhouette", ascending=False).round(3))"""),
("code", """per_cat = pd.DataFrame({m: per_class_intra(emb[m], meta.category1_code.to_numpy()) for m in methods}).T
per_cat = per_cat[[c for c in pl.CAT1_ORDER if c in per_cat.columns]]
# centrer par méthode : cohérence de la catégorie par rapport à la moyenne de la méthode
centered = per_cat.sub(per_cat.mean(axis=1), axis=0)
pl.heatmap(centered, "Cohérence intra-classe par catégorie (cosinus, écart à la moyenne de la méthode)",
           "vis_intra_by_cat", fmt="{:+.2f}");"""),
("md", """## Fine-tuning : avant / après (S p.3, D p.2)

ResNet50 pré-entraîné sur ImageNet, ré-entraîné sur les 631 images du split `train` pour
classer `category2_code` (classes de moins de 8 images regroupées en `OTHER_<category1_code>`).
Seuls le dernier bloc (`layer4`) et la tête sont entraînés. Les produits `test` ne sont jamais vus :
ce sont eux qui servent de requêtes."""),
("code", """hist = json.loads(Path("artifacts/vision/resnet50_ft_history.json").read_text())
print(f"{len(hist['classes'])} classes, {hist['n_train']} images d'entraînement, {hist['n_test']} images de test")
pl.training_curves(hist["history"], "vis_finetune_curves");
ba = pd.concat({"category1_code": f1.loc[["resnet50", "resnet50_ft"], ["P@10", "mAP@10", "écart", "silhouette"]],
                "category2_code": f2.loc[["resnet50", "resnet50_ft"], ["P@10", "mAP@10", "écart", "silhouette"]]}, axis=1)
display(ba.round(3))"""),
("code", """seed = cfg["seed"]
sub = np.random.default_rng(seed).choice(len(meta), size=min(900, len(meta)), replace=False)
pts = {m: pl.tsne_2d(emb[m][sub], seed, cfg["evaluation"]["tsne_perplexity"]) for m in ["resnet50", "resnet50_ft"]}
pl.tsne_grid(pts, meta.category1_code.to_numpy()[sub], "t-SNE avant / après fine-tuning", "vis_tsne_finetune", ncols=2);"""),
("md", """## Visualisation des embeddings (t-SNE)"""),
("code", """pts_all = {m: pl.tsne_2d(emb[m][sub], seed, cfg["evaluation"]["tsne_perplexity"]) for m in methods}
pl.tsne_grid(pts_all, meta.category1_code.to_numpy()[sub], "t-SNE de chaque descripteur, couleur = category1_code",
             "vis_tsne_all", ncols=4);"""),
("md", """## Études de cas : un sac, un parfum, un produit cosmétique (S p.3, D p.7)

Une requête de test par type. Pour chaque méthode : les 5 plus proches voisins, puis la similarité
cosinus entre les trois produits eux-mêmes."""),
("code", """def pick(cat2, cat1=None):
    sel = meta.is_query & meta.category2_code.eq(cat2)
    if cat1:
        sel &= meta.category1_code.eq(cat1)
    return int(np.flatnonzero(sel)[0])

cases = {"sac": pick("HANDBAGS"), "parfum": pick("WOMEN", "FRAGRANCE"), "cosmétique": pick("LIPS", "MAKEUP")}
display(meta.loc[list(cases.values()), ["category1_code", "category2_code", "url_name", "price"]].set_index(pd.Index(cases)))
sims = {m: masked_similarities(emb[m], meta.img_photo_group.to_numpy()) for m in methods}"""),
("code", """for case, q in cases.items():
    files, caps = [], []
    for m in methods:
        nn_ = top_k(sims[m][[q]], 5)[0]
        files += [meta.image_path[q]] + [meta.image_path[j] for j in nn_]
        caps += [f"{m}\\nrequête"] + [f"{meta.category2_code[j][:16]}\\ncos {sims[m][q, j]:.2f}" for j in nn_]
    ep.image_grid(files, caps, f"Étude de cas « {case} » : requête puis 5 plus proches voisins, une ligne par méthode",
                  f"vis_case_{case}", ncols=6, thumb=120)"""),
("code", """ids = list(cases.values())
names = list(cases)
rows = []
for m in methods:
    e = emb[m][ids]
    s = e @ e.T
    rows.append({"méthode": m, "sac–parfum": s[0, 1], "sac–cosmétique": s[0, 2], "parfum–cosmétique": s[1, 2]})
pair = pd.DataFrame(rows).set_index("méthode")
# même échelle pour toutes les méthodes : rang centile de chaque similarité parmi toutes les paires
def pct(m, v):
    e = emb[m]; s = (e @ e.T)[np.triu_indices(len(e), 1)]
    return (s < v).mean()
pair_pct = pd.DataFrame({c: [pct(m, pair.loc[m, c]) for m in methods] for c in pair.columns}, index=methods)
print("Similarité cosinus brute entre les trois produits")
display(pair.round(3))
print("Même chose en centile parmi toutes les paires de la galerie (1 = paire la plus proche)")
display(pair_pct.round(2))"""),
("md", """## Coût"""),
("code", """display(f1[["famille", "dim", "ms/image", "ms/requête"]].sort_values("ms/image"))
print("ms/image : extraction sur 904 images (CPU pour les méthodes classiques, MPS pour le deep,"
      " chargement du modèle compris). ms/requête : score contre la galerie + top 10, en numpy.")"""),
("md", """## Synthèse

Les chiffres ci-dessous viennent de `artifacts/metrics/visual.json` (commit indiqué en tête du
notebook). Rappel : « pertinent » veut dire « même catégorie », pas « jugé similaire par un humain ».

**Toutes les méthodes battent nettement le hasard** (P@10 aléatoire : 0,27 en `category1_code`,
0,07 en `category2_code`).

**Deep learning > classique, mais HOG tient la comparaison sur les grandes catégories.**
- En `category1_code`, CLIP ViT-B/32 est en tête (P@10 0,916, mAP@10 0,898), devant ResNet50
  fine-tuné (0,904) et EfficientNet-B0 (0,895). HOG atteint 0,858, presque au niveau de ResNet50
  pré-entraîné (0,881) : la silhouette suffit à distinguer lunettes, montres, flacons et vêtements.
- En `category2_code` (51 classes), l'écart se creuse : 0,66 à 0,71 pour le deep, 0,41 à 0,50 pour le
  classique. Couleur et texture seules ne séparent pas un sac d'une chaussure noire.
- Parmi les classiques, HOG est le seul à avoir une silhouette positive ; couleur, LBP et Gabor ont
  une silhouette négative (classes mêlées). Gabor est aussi le plus lent (238 ms/image contre ~2 ms).

**Les cosinus absolus ne se comparent pas entre méthodes.** CLIP a des similarités élevées partout
(intra 0,73, inter 0,63) mais le meilleur classement : seul l'ordre des voisins compte pour la
recommandation, d'où le choix de P@10 / mAP@10 comme critère principal, complété par la silhouette.

**Fine-tuning : gain réel mais ciblé.** Après 8 époques (111 s sur MPS), ResNet50 classe les images
de test parmi 23 classes avec 90 % d'exactitude (97 % en entraînement, léger sur-apprentissage). En recherche :
P@10 `category2_code` 0,669 → 0,713, mAP@10 0,630 → 0,680, silhouette 0,220 → 0,238. En revanche
la silhouette `category1_code` baisse (0,220 → 0,178) : le modèle sépare mieux les sous-catégories
qu'il a apprises, au prix d'une structure globale un peu moins nette.

**Cohérence par catégorie.** EYEWEAR est la catégorie la plus cohérente pour HOG, ResNet et
EfficientNet (mêmes photos produit, et 68 quasi-doublons de coloris). FASHION est la moins
cohérente pour toutes les méthodes : photos de défilé, mannequins, objets très variés.

**Étude de cas « sac ».** Les quatre modèles deep renvoient des sacs ; la couleur renvoie des
chaussures noires, LBP une bague, HOG une botte et un foulard. Dans le tableau des centiles,
EfficientNet place la paire sac–cosmétique au 19e centile (loin l'une de l'autre), tandis que la
couleur place parfum–cosmétique au 95e centile (très proches). Trois paires ne suffisent pas à
conclure : ces cas illustrent les chiffres globaux, ils ne les remplacent pas.

**Choix pour la plateforme (partie 4).** CLIP ViT-B/32 pour la recherche par image : meilleur en
`category1_code`, deuxième en `category2_code`, le plus compact des modèles deep (512 dimensions),
et dans le même espace que l'encodeur texte CLIP, ce qui servira la recherche combinée. ResNet50
fine-tuné reste l'alternative quand la sous-catégorie prime."""),
]


def main() -> None:
    write_and_execute(CELLS, OUT)


if __name__ == "__main__":
    main()
