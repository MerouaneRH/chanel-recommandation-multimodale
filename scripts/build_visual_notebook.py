"""Generate and execute notebooks/02_visual_descriptors.ipynb (Part 2).

Prerequisites:
    python -m src.vision.extract
    python -m src.vision.finetune
    python -m src.evaluation.visual_benchmark
"""
from __future__ import annotations

from pathlib import Path

from notebook_utils import SETUP, write_and_execute
from cv_cells import visual_cells
from visual_readings import READ_CV, READ_RARE, SYNTHESIS, cv_claims_cell

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "02_visual_descriptors.ipynb"

CELLS: list[tuple[str, str]] = [
("md", """# Partie 2 — Descripteurs visuels : extraction et comparaison

Sujet : S p.2–3, D p.5–7. Au moins une méthode classique (couleur, texture ou forme) et au moins
deux méthodes deep learning ; tester davantage est valorisé. Neuf descripteurs sont comparés :

| Famille | Méthode | Ce qu'elle capte | Dimension |
|---|---|---|---|
| classique, couleur | `color_hsv` : histogramme HSV 8×4×4 des pixels du produit (fond blanc exclu) | palette de couleurs | 128 |
| classique, texture | `lbp` : LBP uniformes (P=8, R=1) sur une grille 2×2, image entière | micro-textures + part de fond blanc | 40 |
| classique, texture | `lbp_fg` : idem, pixels du produit seulement | micro-textures du produit | 40 |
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
même catégorie ne sont pas forcément similaires, et aucune annotation humaine n'existe.

**Variante stricte (« P@10 strict »).** 100 images sont des quasi-doublons d'une autre (même forme,
autre coloris, voir partie 1). Une requête dont le jumeau est dans la galerie le retrouve facilement,
et un modèle fine-tuné a pu voir ce jumeau pendant l'entraînement. La variante stricte retire ces
requêtes pour vérifier que les écarts entre méthodes ne viennent pas de là.

**Structure des classes (intra/inter, silhouette, t-SNE).** Calculée sur les images du split `test`
seulement, pour la même raison : le modèle fine-tuné a vu les images `train` avec leur étiquette."""),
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
("code", """test = meta.split.eq("test").to_numpy()
per_cat = pd.DataFrame({m: per_class_intra(emb[m][test], meta.category1_code.to_numpy()[test]) for m in methods}).T
per_cat = per_cat[[c for c in pl.CAT1_ORDER if c in per_cat.columns]]
# centrer par méthode : cohérence de la catégorie par rapport à la moyenne de la méthode
centered = per_cat.sub(per_cat.mean(axis=1), axis=0)
pl.heatmap(centered, "Cohérence intra-classe par catégorie, images test (cosinus, écart à la moyenne de la méthode)",
           "vis_intra_by_cat", fmt="{:+.2f}");"""),
("md", """## Fine-tuning : avant / après (S p.3, D p.2)

ResNet50 pré-entraîné sur ImageNet, ré-entraîné sur les 631 images du split `train` pour
classer `category2_code` (classes de moins de 8 images regroupées en `OTHER_<category1_code>`).
Seuls le dernier bloc (`layer4`) et la tête sont entraînés ; les couches gelées restent en mode
évaluation, y compris leurs statistiques de BatchNorm. Les produits `test` ne sont jamais vus :
ce sont eux qui servent de requêtes. 8 époques fixées à l'avance ; l'exactitude de test est
affichée à chaque époque mais ne sert pas à choisir le modèle."""),
("code", """hist = json.loads(Path("artifacts/vision/resnet50_ft_history.json").read_text())
print(f"{len(hist['classes'])} classes, {hist['n_train']} images d'entraînement, {hist['n_test']} images de test")
pl.training_curves(hist["history"], "vis_finetune_curves");
cols = ["P@10", "P@10 strict", "mAP@10", "écart", "silhouette"]
ba = pd.concat({"category1_code": f1.loc[["resnet50", "resnet50_ft"], cols],
                "category2_code": f2.loc[["resnet50", "resnet50_ft"], cols]}, axis=1)
display(ba.round(3))"""),
("code", """seed = cfg["seed"]
sub = np.flatnonzero(meta.split.eq("test").to_numpy())  # images jamais vues par le modèle fine-tuné
pts = {m: pl.tsne_2d(emb[m][sub], seed, cfg["evaluation"]["tsne_perplexity"]) for m in ["resnet50", "resnet50_ft"]}
pl.tsne_grid(pts, meta.category1_code.to_numpy()[sub], "t-SNE avant / après fine-tuning (images test)", "vis_tsne_finetune", ncols=2);"""),
("md", """## Visualisation des embeddings (t-SNE)"""),
("code", """pts_all = {m: pl.tsne_2d(emb[m][sub], seed, cfg["evaluation"]["tsne_perplexity"]) for m in methods}
pl.tsne_grid(pts_all, meta.category1_code.to_numpy()[sub], "t-SNE de chaque descripteur (images test), couleur = category1_code",
             "vis_tsne_all", ncols=5);"""),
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
print("ms/image : calcul du descripteur sur 904 images déjà décodées (CPU pour les méthodes classiques,"
      " MPS pour le deep, hors chargement du modèle). ms/requête : score contre la galerie + top 10, en numpy.")"""),
("md", """## Synthèse de la première analyse (split unique)

Les chiffres ci-dessous viennent de `artifacts/metrics/visual.json` ; la cellule suivante vérifie
chacun d'eux contre ce fichier. « Pertinent » veut dire « même catégorie », pas « jugé similaire
par un humain ».

**Toutes les méthodes battent nettement le hasard** (P@10 aléatoire : 0,265 en `category1_code`,
0,071 en `category2_code`).

**Deep learning > classique ; HOG tient la comparaison sur les grandes catégories.**
- En `category1_code`, ResNet50 fine-tuné est en tête (P@10 0,922), suivi de près par CLIP ViT-B/32
  (0,916) et EfficientNet-B0 (0,895). HOG atteint 0,858, près de ResNet50 pré-entraîné (0,881) : la
  silhouette suffit à distinguer lunettes, montres, flacons et vêtements.
- En `category2_code` (51 classes), l'écart se creuse : 0,656 à 0,738 pour le deep, 0,406 à 0,501
  pour le classique. Couleur et texture seules ne séparent pas un sac d'une chaussure noire.
- Parmi les classiques, HOG est le seul à avoir une silhouette positive sur les deux étiquettes.
  Gabor est aussi de loin le plus lent (236 ms/image contre moins de 2 ms pour les autres classiques).

**LBP mesure en partie la taille de l'objet.** Restreint aux pixels du produit (`lbp_fg`), LBP perd
0,074 de P@10 en `category1_code` (0,764 → 0,690) et 0,088 en `category2_code`. Sur l'image entière,
le fond blanc forme un grand bin « uniforme » dont la taille dépend de la place occupée par le
produit : c'est une information de forme, pas de texture.

**Les cosinus absolus ne se comparent pas entre méthodes.** CLIP a des similarités élevées partout
(intra 0,728, inter 0,632) mais un des meilleurs classements : seul l'ordre des voisins compte pour
la recommandation, d'où P@10 et mAP@10 comme critères principaux, complétés par la silhouette.

**Fine-tuning : gain net sur les sous-catégories, qui résiste au contrôle strict.** Après 8 époques
(100 s sur MPS), ResNet50 classe les images de test parmi 23 classes avec 88 % d'exactitude (98 % en
entraînement : léger sur-apprentissage). En recherche, `category2_code` : P@10 0,669 → 0,738,
mAP@10 0,630 → 0,707, silhouette 0,220 → 0,265. Sans les requêtes qui ont un quasi-doublon dans la
galerie (P@10 strict), le gain reste de 0,621 → 0,701 : il ne vient pas des coloris vus à
l'entraînement. En revanche la silhouette `category1_code` baisse (0,220 → 0,190) : le modèle
sépare mieux les sous-catégories apprises, au prix d'une structure globale un peu moins nette.

**Cohérence par catégorie (images test).** EYEWEAR est la catégorie la plus cohérente pour HOG,
ResNet, EfficientNet, CLIP et le modèle fine-tuné ; FASHION la moins cohérente pour ces mêmes
modèles deep (photos de défilé, mannequins, objets très variés). Pour HOG, la moins cohérente est
JEWELRY : les bijoux fins occupent peu de pixels et leurs contours varient beaucoup.

**Étude de cas « sac ».** Les quatre modèles deep renvoient surtout des sacs ; la couleur renvoie
des chaussures noires, LBP une bague, Gabor des colliers, HOG une botte et un foulard. Dans le tableau
des centiles, EfficientNet place la paire sac–cosmétique au 19e centile (loin l'une de l'autre),
tandis que la couleur place parfum–cosmétique au 95e centile (très proches : teintes dorées et
beiges). Trois paires ne suffisent pas à conclure : ces cas illustrent les chiffres globaux.

**Choix pour la plateforme (partie 4).** Le ResNet50 fine-tuné est le meilleur sur les deux
étiquettes. CLIP ViT-B/32 le suit à 0,006 près en `category1_code` (0,008 en P@10 strict), sans
entraînement, avec 4 fois moins de dimensions (512), et dans le même espace que l'encodeur texte
CLIP, ce qui permet la recherche combinée. La plateforme proposera les deux ; CLIP par défaut."""),
("code", """# Vérification : chaque chiffre cité dans la synthèse doit correspondre à visual.json (arrondi à 3 décimales)
M = report["methods"]
def v(m, lab, key): return round(M[m][lab][key], 3)
claims = {
    "hasard cat1": (v("hog", "category1_code", "random_precision"), 0.265),
    "hasard cat2": (v("hog", "category2_code", "random_precision"), 0.071),
    "ft P@10 cat1": (v("resnet50_ft", "category1_code", "precision@k"), 0.922),
    "clip P@10 cat1": (v("clip_vit_b32", "category1_code", "precision@k"), 0.916),
    "effnet P@10 cat1": (v("efficientnet_b0", "category1_code", "precision@k"), 0.895),
    "hog P@10 cat1": (v("hog", "category1_code", "precision@k"), 0.858),
    "resnet P@10 cat1": (v("resnet50", "category1_code", "precision@k"), 0.881),
    "deep min P@10 cat2": (min(v(m, "category2_code", "precision@k") for m in M if M[m]["family"] == "deep"), 0.656),
    "deep max P@10 cat2": (max(v(m, "category2_code", "precision@k") for m in M if M[m]["family"] == "deep"), 0.738),
    "classic min P@10 cat2": (min(v(m, "category2_code", "precision@k") for m in M if M[m]["family"] == "classic"), 0.406),
    "classic max P@10 cat2": (max(v(m, "category2_code", "precision@k") for m in M if M[m]["family"] == "classic"), 0.501),
    "lbp cat1": (v("lbp", "category1_code", "precision@k"), 0.764),
    "lbp_fg cat1": (v("lbp_fg", "category1_code", "precision@k"), 0.690),
    "lbp - lbp_fg cat2": (round(v("lbp", "category2_code", "precision@k") - v("lbp_fg", "category2_code", "precision@k"), 3), 0.088),
    "clip intra cat1": (v("clip_vit_b32", "category1_code", "intra_cos"), 0.728),
    "clip inter cat1": (v("clip_vit_b32", "category1_code", "inter_cos"), 0.632),
    "resnet P@10 cat2": (v("resnet50", "category2_code", "precision@k"), 0.669),
    "resnet mAP cat2": (v("resnet50", "category2_code", "map@k"), 0.630),
    "resnet sil cat2": (v("resnet50", "category2_code", "silhouette"), 0.220),
    "ft mAP cat2": (v("resnet50_ft", "category2_code", "map@k"), 0.707),
    "ft sil cat2": (v("resnet50_ft", "category2_code", "silhouette"), 0.265),
    "resnet strict cat2": (v("resnet50", "category2_code", "strict_precision@k"), 0.621),
    "ft strict cat2": (v("resnet50_ft", "category2_code", "strict_precision@k"), 0.701),
    "resnet sil cat1": (v("resnet50", "category1_code", "silhouette"), 0.220),
    "ft sil cat1": (v("resnet50_ft", "category1_code", "silhouette"), 0.190),
    "ft - clip strict cat1": (round(v("resnet50_ft", "category1_code", "strict_precision@k") - v("clip_vit_b32", "category1_code", "strict_precision@k"), 3), 0.008),
    "hog sil cat2 > 0": (v("hog", "category2_code", "silhouette") > 0, True),
    "seuls HOG + deep ont silhouette > 0": (sorted(m for m in M if M[m]["category1_code"]["silhouette"] > 0 and M[m]["category2_code"]["silhouette"] > 0 and M[m]["family"] == "classic"), ["hog"]),
    "ft test acc": (round(hist["history"][-1]["test_acc"], 2), 0.88),
    "ft train acc": (round(hist["history"][-1]["train_acc"], 2), 0.98),
    "ft secondes": (round(hist["history"][-1]["seconds"]), 100),
    "gabor ms": (round(M["gabor"]["ms_per_image"]), 236),
    "efficientnet sac–cosmétique centile": (round(pair_pct.loc["efficientnet_b0", "sac–cosmétique"], 2), 0.19),
    "couleur parfum–cosmétique centile": (round(pair_pct.loc["color_hsv", "parfum–cosmétique"], 2), 0.95),
    "eyewear max (deep + hog)": (sorted({centered.loc[m].idxmax() for m in ["hog", "resnet50", "efficientnet_b0", "clip_vit_b32", "resnet50_ft"]}), ["EYEWEAR"]),
    "fashion min (deep)": (sorted({centered.loc[m].idxmin() for m in ["resnet50", "efficientnet_b0", "clip_vit_b32", "resnet50_ft"]}), ["FASHION"]),
    "jewelry min (hog)": (centered.loc["hog"].idxmin(), "JEWELRY"),
}
bad = {k: (got, want) for k, (got, want) in claims.items() if got != want}
print(f"{len(claims) - len(bad)} / {len(claims)} chiffres vérifiés")
assert not bad, bad"""),
*visual_cells(READ_CV, READ_RARE),
("md", SYNTHESIS),
("code", cv_claims_cell()),
]


def main() -> None:
    write_and_execute(CELLS, OUT)


if __name__ == "__main__":
    main()
