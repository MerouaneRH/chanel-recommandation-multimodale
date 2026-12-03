"""Generate notebooks/01_eda.ipynb from the cells below, then execute it.

Usage:
    python scripts/build_eda_notebook.py
Keeping the notebook as generated code makes it reviewable in git and
re-runnable from scratch after `python -m src.data.download` and
`python -m src.data.preprocess`.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

from eda_quality_cells import CELLS as QUALITY_CELLS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_eda.ipynb"

CELLS: list[tuple[str, str]] = [
("md", """# Partie 1 — Analyse exploratoire du dataset Chanel

Jeu de données : `DBQ/Chanel.Product.prices.Germany` (Hugging Face), relevé du 2023-11-17.

Ce notebook couvre la partie 1 du sujet (S p.1, D p.4) : exploration initiale, qualité des images,
biais, préparation et nettoyage, cohérence image / description / catégorie, visualisations.

Pré-requis, depuis la racine du projet :
```bash
python -m src.data.download     # dataset + cache des images
python -m src.data.preprocess   # data/processed/products.parquet
```
Les figures sont aussi enregistrées dans `reports/figures/`."""),
("code", """import os, sys
from pathlib import Path
if Path.cwd().name == "notebooks":
    os.chdir(Path.cwd().parent)
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
from IPython.display import display
from src.config import path
from src.data import eda_plots as ep
from src.data.images import load_rgb, resize, normalize, augment

ep.apply_style()
pd.set_option("display.max_colwidth", 80, "display.width", 160)
raw = pd.read_parquet(path("raw_parquet"))
df = pd.read_parquet(path("products"))
manifest = pd.read_csv(path("image_manifest"))
print(f"brut : {raw.shape[0]} lignes x {raw.shape[1]} colonnes ; traité : {df.shape[0]} x {df.shape[1]}")"""),
("md", """## 1.1 Exploration initiale

### Colonnes"""),
("code", """cols = pd.DataFrame({
    "type": raw.dtypes.astype(str),
    "valeurs uniques": raw.nunique(),
    "manquants": raw.isna().sum(),
    "exemple": raw.iloc[0].astype(str).str.slice(0, 60),
})
display(cols)
constant = [c for c in raw.columns if raw[c].nunique() == 1]
print("Colonnes constantes (aucune information) :", constant)
print("full_price == price partout :", bool((raw.full_price == raw.price).all()),
      "| price == price_eur partout :", bool((raw.price == raw.price_eur).all()),
      "| price == full_price_eur partout :", bool((raw.price == raw.full_price_eur).all()))"""),
("md", """Sept colonnes portent de l'information : `product_code`, `category1_code` (7 univers),
`category2_code` (sous-catégorie), `title`, `itemurl`, `imageurl` et `price`. Sept autres sont
constantes (un seul site, un seul pays, une seule date, aucune remise, `category3_code` toujours
`N.A.`) et `full_price`, `full_price_eur`, `price_eur` répètent `price`."""),
("code", """display(raw[["category1_code", "category2_code", "title", "price"]].sample(8, random_state=0))"""),
("md", """### Distribution des catégories"""),
("code", """ep.hbar(df.category1_code.value_counts(), "Produits par category1_code", "produits", "cat1_counts");"""),
("code", """c2 = df.category2_code.value_counts()
top = c2.head(25)
rest = c2.iloc[25:]
shown = pd.concat([top, pd.Series({f"autres ({len(rest)} classes)": rest.sum()})])
ep.hbar(shown, "Produits par category2_code (25 plus grandes)", "produits", "cat2_counts");
print(f"{len(c2)} classes ; la plus grande = {c2.iloc[0]} produits, la plus petite = {c2.iloc[-1]}")
print(f"ratio max/min : {c2.iloc[0] / c2.iloc[-1]:.0f} ; classes < 5 produits : {(c2 < 5).sum()} ; classes à 1 produit : {(c2 == 1).sum()}")
print("classes à 1 produit :", list(c2[c2 == 1].index))"""),
("code", """# category2_code mélange types de produits et collections : croisement avec category1_code
cross = pd.crosstab(df.category2_code, df.category1_code)
multi = cross[(cross > 0).sum(axis=1) > 1]
print("category2_code présentes dans plusieurs category1_code :", len(multi))
display(multi.loc[:, (multi > 0).any()])"""),
("md", """### Distribution des prix"""),
("code", """ep.price_distribution(df);
display(df.groupby("category1_code").price.describe().round(0).sort_values("50%"))"""),
("md", """### Longueur et qualité des descriptions (`title`)"""),
("code", """ep.hist(df.title_n_words, "Mots par titre nettoyé", "mots", "title_words", bins=np.arange(0, 21) - 0.5);
print(f"titres manquants ('n.a.') : {df.title_missing.sum()}")
print(f"titres uniques : {df.title_clean.nunique()} / {len(df)} ; doublons : {df.title_is_dup.sum()}")
print("titres les plus répétés :")
display(df[~df.title_missing].title_clean.value_counts().head(8))"""),
("code", """# Le titre décrit surtout la matière et la couleur, en allemand ; le nom du produit est dans l'URL.
display(df[["category1_code", "title_raw", "title_clean", "url_name"]].sample(10, random_state=4))
print("mots moyens : titre", round(df.title_n_words.mean(), 1),
      "| texte enrichi (nom URL + titre)", round(df.text_enriched.str.split().str.len().mean(), 1))"""),
("md", """## Qualité et diversité des images"""),
("code", """print(manifest.status.value_counts().to_string())
avail = df.groupby("category1_code").has_image.mean() * 100
ep.hbar(avail, "Images téléchargeables par category1_code", "% des produits", "image_availability",
        fmt="{:.0f} %", xmax=115);
print(f"produits avec image : {df.has_image.sum()} / {len(df)} ({df.has_image.mean():.1%})")"""),
("code", """img = df[df.has_image]
display(img.img_format.value_counts().rename("format").to_frame())
display(img.img_mode.value_counts().rename("mode PIL").to_frame())
print(f"images avec transparence : {img.img_transparent.sum()} (aplaties sur fond blanc au chargement)")
display(img[["img_width", "img_height", "img_white_ratio", "img_brightness"]].describe().round(2))"""),
("code", """ep.hist(img.img_white_ratio * 100, "Part du fond blanc par image", "% de pixels quasi blancs",
        "white_ratio", bins=20);
display(img.groupby("category1_code").img_white_ratio.median().mul(100).round(0).rename("fond blanc médian %"))"""),
("code", """ep.color_swatches(df);"""),
("md", """## Biais potentiels"""),
("code", """# Doublons visuels mesurés par dHash (distance de Hamming entre empreintes de 64 bits) :
# - photo partagée : empreinte identique, la même photo sert à plusieurs produits (cellule suivante)
# - quasi-doublon : distance 1 à 4, image très proche mais pas identique (souvent un autre coloris)
print(f"produits à photo partagée : {df.img_shared_photo.sum()} ; quasi-doublons : {df.img_near_dup.sum()} "
      f"(sur {df.has_image.sum()} produits avec image)")
dup = df[df.img_near_dup]
display(dup.category1_code.value_counts().rename("quasi-doublons").to_frame())
same_cat = (df.loc[dup.img_dup_of.astype(int), "category2_code"].to_numpy() == dup.category2_code.to_numpy()).mean()
print(f"part des paires dans la même category2_code : {same_cat:.0%}")
pairs = dup.sample(6, random_state=1)
files, caps = [], []
for i, r in pairs.iterrows():
    o = df.loc[int(r.img_dup_of)]
    files += [o.image_path, r.image_path]
    caps += [f"{o.category2_code}\\n{o.price:,.0f} €".replace(",", " "),
             f"{r.category2_code}\\n{r.price:,.0f} €".replace(",", " ")]
ep.image_grid(files, caps, "Quasi-doublons (distance 1 à 4) : colonnes 1-2, 3-4 et 5-6 forment chacune une paire",
              "near_duplicates", ncols=6);"""),
("code", """# Photo identique partagée par plusieurs produits (même dHash)
sh = df[df.img_shared_photo]
print(f"produits dont la photo est partagée avec un autre produit : {len(sh)} / {df.has_image.sum()} "
      f"({sh.img_photo_group.nunique()} photos distinctes)")
display(sh.category2_code.value_counts().head(6).rename("produits").to_frame())
rtw = df[df.has_image & (df.category2_code == "READY-TO-WEAR")]
print(f"READY-TO-WEAR : {rtw.img_shared_photo.sum()} / {len(rtw)} produits partagent une photo ; "
      f"{(rtw.img_white_ratio < 0.2).sum()} photos sur fond non blanc (défilé, mannequin)")
groups = sh.groupby("img_photo_group").size().sort_values(ascending=False).index[:2]
big = pd.concat([sh[sh.img_photo_group == g].head(3) for g in groups])
ep.image_grid(list(big.image_path),
              [f"{r.category2_code}\\n{(r.url_name or '')[:24]}" for r in big.itertuples()],
              "Photos partagées : colonnes 1-3 = une photo, colonnes 4-6 = une autre (noms tirés de l'URL)",
              "shared_photos", ncols=6);"""),
("code", """bias = pd.DataFrame({
    "produits": df.category1_code.value_counts(),
    "part %": (df.category1_code.value_counts(normalize=True) * 100).round(1),
    "avec image": df[df.has_image].category1_code.value_counts(),
})
bias["part des images %"] = (bias["avec image"] / bias["avec image"].sum() * 100).round(1)
display(bias.sort_values("produits", ascending=False))"""),
("md", """## 1.2 Préparation et nettoyage

**Texte** (`src/data/preprocess.py`) : décodage HTML, `<br>` et doubles espaces remplacés par des
virgules, casse uniformisée en minuscules, `n.a.` traité comme manquant. Le nom du produit est
extrait de `itemurl` (`url_name`) pour la variante enrichie (décision D2).

**Doublons.** Aucun produit n'est réellement dupliqué : les 1 428 `product_code` et les 1 428 codes
article des URL sont uniques. Les doublons portent sur le texte : 562 titres répètent un autre titre
(« 18 karat weißgold, diamanten » décrit 68 bijoux différents) et 18 produits partagent nom, titre et
prix avec un autre (variantes de taille ou de coloris, codes article distincts). Supprimer ces lignes
retirerait de vrais produits du catalogue. La suppression des doublons se fait donc au niveau du
corpus : `dedup_corpus` ne garde que les textes uniques pour entraîner les modèles textuels (IDF,
word2vec), puis chaque produit reçoit le vecteur de son texte.

**Images** (`src/data/images.py`) : transparence aplatie sur blanc, remplissage en carré blanc,
redimensionnement en 224 x 224, normalisation par les statistiques ImageNet, augmentations
(rotation ±15°, miroir horizontal, jitter de luminosité, contraste et saturation)."""),
("code", """from src.data.preprocess import dedup_corpus
for col in ["title_clean", "text_enriched"]:
    uniq, idx = dedup_corpus(df[col])
    print(f"{col} : {len(uniq)} textes uniques pour {len(df)} produits ({int((idx < 0).sum())} vides)")
print("produits jumeaux (même nom, titre et prix, code article différent) :", int(df.text_twin.sum()))
display(df[df.text_twin].sort_values(["url_name", "price"])[["product_code", "category2_code", "url_name", "price"]].head(6))"""),
("code", """ex = df[df.has_image & df.img_transparent].iloc[0]
im = load_rgb(ex.image_path)
x = normalize(resize(im))
print(f"original {im.size} -> tenseur {x.shape}, moyenne {x.mean():.2f}, écart-type {x.std():.2f}")
rng = np.random.default_rng(42)
r224 = resize(im)
aug = [augment(r224, rng) for _ in range(5)]
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 6, figsize=(12, 2.4))
for ax, (pic, cap) in zip(axes, [(r224, "redimensionnée")] + [(a, f"augmentation {i+1}") for i, a in enumerate(aug)]):
    ax.imshow(pic); ax.set_title(cap, fontsize=8, loc="center", fontweight="normal"); ax.axis("off")
fig.suptitle("Prétraitement et augmentations", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.9)); ep.save(fig, "augmentations")"""),
("md", """## Cohérence image / description / catégorie

Deux contrôles automatiques et un contrôle visuel :
- image ↔ produit : le code article de `itemurl` (`/p/<code>/`) doit apparaître dans le nom du fichier image ;
- catégorie ↔ produit : la rubrique du site dans `itemurl` (`uhren`, `schmuck`, `parfum`…) doit
  correspondre à `category1_code` ;
- un échantillon aléatoire affiché avec catégorie et titre."""),
("code", """print(df.img_matches_item.map({True: "correspond", False: "ne correspond pas", None: "imageurl n.a."})
      .value_counts(dropna=False).to_string())
print("lignes 'n.a.' : titre et image manquants en même temps :",
      int((df.imageurl_missing & df.title_missing).sum()), "/", int(df.imageurl_missing.sum()))
mm = df[df.img_matches_item == False]
display(pd.DataFrame({"code article": mm.itemurl.str.extract(r"/p/([^/]+)/")[0],
                      "nom de l'URL": mm.url_name,
                      "fichier image": mm.imageurl.str.rsplit("/", n=1).str[-1].str.slice(0, 70)}))"""),
("code", """print("rubrique du site = category1_code :", df.section_matches_category.value_counts().to_dict())
display(pd.crosstab(df.url_section, df.category1_code))
display(df[~df.section_matches_category][["url_section", "category1_code", "category2_code", "url_name"]])"""),
("code", """s = df[df.has_image].sample(12, random_state=7)
ep.image_grid(list(s.image_path),
              [f"{r.category2_code}\\n{(r.title_clean or '—')[:26]}" for r in s.itertuples()],
              "Échantillon aléatoire : image, catégorie, titre", "coherence_sample", ncols=6);"""),
("md", """## 1.3 Exemples représentatifs par catégorie"""),
("code", """rows = []
for cat, g in df[df.has_image].groupby("category1_code"):
    rows += list(g.sample(min(6, len(g)), random_state=0).itertuples())
ep.image_grid([r.image_path for r in rows], [f"{r.category1_code}\\n{r.category2_code}" for r in rows],
              "Exemples par category1_code (6 par univers)", "examples_cat1", ncols=6);"""),
("code", """top2 = df[df.has_image].category2_code.value_counts().head(18).index
rows = [df[df.has_image & (df.category2_code == c)].iloc[0] for c in top2]
ep.image_grid([r.image_path for r in rows], [r.category2_code for r in rows],
              "Un exemple par category2_code (18 plus grandes avec image)", "examples_cat2", ncols=6);"""),
("code", """# Chiffres clés repris dans la synthèse ci-dessous
key = {
    "produits": len(df),
    "produits avec image": int(df.has_image.sum()),
    "% avec image": round(df.has_image.mean() * 100, 1),
    "classes category1_code": df.category1_code.nunique(),
    "classes category2_code": df.category2_code.nunique(),
    "titres manquants": int(df.title_missing.sum()),
    "titres en double": int(df.title_is_dup.sum()),
    "produits jumeaux (texte et prix)": int(df.text_twin.sum()),
    "produits à photo partagée": int(df.img_shared_photo.sum()),
    "quasi-doublons visuels (distance 1-4)": int(df.img_near_dup.sum()),
    "images transparentes": int(df.img_transparent.fillna(False).sum()),
    "image ne correspond pas au produit": int((df.img_matches_item == False).sum()),
    "rubrique du site ≠ category1_code": int((~df.section_matches_category).sum()),
    "prix médian EUR": float(df.price.median()),
}
display(pd.Series(key, name="valeur").to_frame())"""),
*QUALITY_CELLS,
("md", """## Synthèse et conséquences pour la suite

**Données.** 1 428 produits et 7 colonnes informatives sur 17 : 7 colonnes sont constantes et 3
répètent `price`. Les prix s'étalent de 23 € à 142 000 €, avec
des univers nettement séparés (maquillage autour de 45 €, montres et bijoux autour de 9 600 €).

**Catégories.** `category1_code` (7 classes) est équilibrée à un facteur 5,6 près. `category2_code`
(51 classes) est très déséquilibrée (243 à 1 produit, 14 classes de moins de 5 produits) et mélange
types de produits et collections (COCO CRUSH, N°5, WOMEN, MEN). `FACE` et `LIPS` existent à la fois
en MAKEUP et en SKINCARE. D'où la décision D1 : évaluer avec les deux étiquettes.

**Texte.** Le `title` est en allemand, court (5 mots en moyenne) et décrit la matière et la couleur
plutôt que le produit : « 18 karat weißgold, diamanten » revient 68 fois. 46 titres valent `n.a.` et
562 répètent un autre titre ; ce sont pourtant des produits distincts, donc les doublons sont retirés
du corpus d'entraînement des modèles textuels, pas du catalogue. Le nom extrait de l'URL double la
longueur moyenne (10 mots) et apporte le type de produit. D'où la décision D2 : comparer `title`
seul et texte enrichi.

**Images.** 904 produits sur 1 428 (63 %) ont une image ; la couverture va de 89 % (EYEWEAR) à 22 %
(JEWELRY). FASHION représente 39 % des produits mais 53 % des images. 278 PNG transparents sont
aplatis sur fond blanc (sinon fond noir). Deux biais visuels majeurs :
- 174 des 236 produits READY-TO-WEAR avec image partagent une photo de défilé ou de silhouette
  avec d'autres produits. Pour ces produits, la recherche par image ne peut pas distinguer la veste
  du pantalon de la même silhouette.
- 100 autres images sont des quasi-doublons d'une image voisine (même forme, souvent un autre
  coloris), dont 68 lunettes. 78 % de ces paires restent dans la même `category2_code`, ce qui gonfle
  mécaniquement la cohérence intra-classe des descripteurs de forme.

**Cohérence.** Le code article de l'URL produit se retrouve dans le nom de l'image pour 1 377
produits. Les 46 lignes `n.a.` n'ont ni titre ni image (mais ont un nom dans l'URL). 5 lunettes
pointent vers l'image d'un autre coloris du même modèle. La rubrique du site correspond à
`category1_code` pour 1 424 produits ; les 4 exceptions (N°1 DE CHANEL, LE CONCENTRÉ LUMIÈRE) sont
rangées en SKINCARE mais vendues dans la rubrique maquillage.

**Limites mesurées (section 1.4).** Le déséquilibre est fort en sous-catégorie (Gini 0,63 ; 26
classes de 10 produits ou moins) et les images manquantes l'aggravent en univers (rapport 5,6 sur le
catalogue, 19 sur les produits avec photo). Le manque d'image n'est pas aléatoire : il dépend de
l'univers (χ², V de Cramér 0,55) et du prix ; il n'est donc pas MCAR, et un score mesuré sur la
galerie image ne vaut pas pour tout le catalogue.

**Pour les parties 2 à 4.** Descripteurs visuels sur les 904 produits avec image (décision D3) ;
signaler les photos partagées dans l'évaluation et les exclure des requêtes ; relevance mesurée avec
les deux niveaux de catégorie ; augmentations utiles au fine-tuning, pas à l'extraction. Mesures
adaptées au déséquilibre : précision normalisée, R-précision, moyenne macro et résultats par taille
de classe (D4). Validation croisée groupée en 5 plis, sans fuite entre quasi-doublons (D5). Le texte,
seule modalité presque complète, justifie de tester la fusion image + texte."""),
]


def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                for kind, src in CELLS]
    nb.metadata["kernelspec"] = {"name": "chanel-idm", "display_name": "Python (chanel-idm)", "language": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                    "--inplace", "--ExecutePreprocessor.timeout=600",
                    "--ExecutePreprocessor.kernel_name=chanel-idm", str(OUT)], check=True)
    print(f"executed -> {OUT}")


if __name__ == "__main__":
    build()
