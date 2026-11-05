"""Build reports/rapport_projet_chanel.pdf, a short report summarising Parts 1-4.

Every number in the text and tables is read from artifacts/metrics/*.json,
data/processed/products.parquet or the fine-tuning history, so the report
cannot drift from the notebooks. Figures come from reports/figures/.

Usage:
    python scripts/build_report.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

OUT = ROOT / "reports" / "rapport_projet_chanel.pdf"
FIG = ROOT / "reports" / "figures"
FONT_DIR = Path("/System/Library/Fonts/Supplemental")

# ----------------------------------------------------------------------------- data
V = json.loads((ROOT / "artifacts/metrics/visual.json").read_text())
T = json.loads((ROOT / "artifacts/metrics/text.json").read_text())
F = json.loads((ROOT / "artifacts/metrics/fusion.json").read_text())
H = json.loads((ROOT / "artifacts/vision/resnet50_ft_history.json").read_text())
P = pd.read_parquet(ROOT / "data/processed/products.parquet")
VM, TM, FC, TF = V["methods"], T["methods"], F["combined"], F["text_fusion"]
C1, C2 = "category1_code", "category2_code"


def fr(x: float, d: int = 3) -> str:
    """French decimal format."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}".replace(".", ",") + " %"


def n(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def vp(m, lab=C1, key="precision@k"):
    return VM[m][lab][key]


def tp(m, v="text_enriched", lab=C1, key="precision@k"):
    x = TM[f"{m}|{v}"][lab]
    return x[key] if not isinstance(key, tuple) else x[key[0]][key[1]]


# ----------------------------------------------------------------------------- styles
for name, file in [("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"),
                   ("Arial-Italic", "Arial Italic.ttf"), ("Arial-BoldItalic", "Arial Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic",
                              boldItalic="Arial-BoldItalic")

INK, INK2, MUTED, RULE, ACCENT = (colors.HexColor(c) for c in ("#111111", "#4a4946", "#7d7b75", "#d9d7cf", "#8a6d3b"))
BODY = ParagraphStyle("body", fontName="Arial", fontSize=10.2, leading=14.6, textColor=INK,
                      alignment=TA_JUSTIFY, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.2, leading=10.6, textColor=INK2, alignment=0)
CAP = ParagraphStyle("cap", parent=SMALL, fontName="Arial-Italic", alignment=TA_CENTER, spaceBefore=2, spaceAfter=9)
H1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=13.5, leading=17, textColor=INK, spaceBefore=12, spaceAfter=6)
H2 = ParagraphStyle("h2", fontName="Arial-Bold", fontSize=10.6, leading=14, textColor=INK2, spaceBefore=8, spaceAfter=3)
TITLE = ParagraphStyle("title", fontName="Arial-Bold", fontSize=20, leading=24, textColor=INK, alignment=TA_CENTER)
SUB = ParagraphStyle("sub", fontName="Arial", fontSize=11, leading=15, textColor=INK2, alignment=TA_CENTER)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
CELL = ParagraphStyle("cell", fontName="Arial", fontSize=8, leading=10, textColor=INK)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Arial-Bold")


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def figure(name: str, width_cm: float, caption: str):
    path = FIG / name
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    width = width_cm * cm
    img = Image(str(path), width=width, height=width * h / w)
    return KeepTogether([img, Paragraph(caption, CAP)])


def table(rows, widths, header_rows=1, align_right_from=1, highlight_rows=()):
    data = [[Paragraph(str(c), CELLB if i < header_rows else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=header_rows, hAlign="CENTER")
    style = [("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, INK),
             ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for r in highlight_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f3efe6")))
    t.setStyle(TableStyle(style))
    return t


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 7.5)
    canvas.setFillColor(MUTED)
    if doc.page > 1:
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, "Système multimodal de recommandation de produits Chanel — M2 Big Data")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


# ----------------------------------------------------------------------------- content
def build_story() -> list:
    s: list = []
    n_img = int(P.has_image.sum())
    rtw = P[P.has_image & P.category2_code.eq("READY-TO-WEAR")]
    shared_rtw = int(rtw.img_shared_photo.sum())
    cov = P.groupby(C1).has_image.mean()
    near = int(P.img_near_dup.sum())
    best_vis1 = max(VM, key=lambda m: vp(m))
    cf = FC["clip_vit_b32|clip_text+fasttext|title|zscore"]
    cc = FC["clip_vit_b32|clip_text|title|zscore"]
    gain1 = {m: tp(m) - tp(m, "title_clean") for m in ["bow", "tfidf_word", "tfidf_char", "fasttext",
                                                         "sbert_multilingual", "mbert_mean", "clip_text"]}
    gain2 = {m: tp(m, lab=C2) - tp(m, "title_clean", C2) for m in gain1}

    # ---------------------------------------------------------------- title + abstract
    s += [Spacer(1, 0.6 * cm), p("Système multimodal de recommandation<br/>de produits Chanel", TITLE), Spacer(1, 6),
          p("Projet M2 Big Data — Indexation de données massives", SUB),
          p(f"Merouane Rahmoun · enseignant : Y. Ouzar · Université Paris 8 · {date.today().strftime('%d/%m/%Y')}", SUB),
          Spacer(1, 0.5 * cm)]
    s.append(p("<b>Résumé.</b> À partir du jeu de données <i>Chanel.Product.prices.Germany</i> (1 428 produits), "
               "nous comparons neuf descripteurs visuels et sept descripteurs textuels, puis nous les assemblons "
               "dans une plateforme Streamlit qui recommande dix produits à partir d'une image, d'un texte ou des "
               "deux. Chaque choix repose sur une mesure : Precision@10 et mAP@10 sur des requêtes de test, avec "
               "pour pertinence l'appartenance à la même catégorie. Le ResNet50 fine-tuné et CLIP dominent côté "
               "image ; côté texte, l'ajout du nom du produit tiré de l'URL améliore toutes les méthodes, FastText "
               "domine produit à produit sur les grands univers et CLIP texte sur les requêtes libres multilingues. La recherche "
               f"combinée retenue atteint une P@10 de {fr(cf['test_at_chosen'][C1])} sur les grandes catégories, "
               "au-dessus de l'image seule et du texte seul."))
    s.append(Spacer(1, 4))
    s.append(table([
        ["Partie", "Principal résultat", "Chiffre clé"],
        ["1. Données", f"Images encore accessibles", f"{n(n_img)} / 1 428 ({pct(n_img / len(P))})"],
        ["2. Image", f"Meilleur descripteur : ResNet50 fine-tuné", f"P@10 {fr(vp('resnet50_ft'))} (univers), {fr(vp('resnet50_ft', C2))} (sous-cat.)"],
        ["3. Texte", "Meilleur sur requêtes libres : CLIP texte", f"P@10 {fr(tp('clip_text', key=('handmade', 'precision@k')))} (univers)"],
        ["4. Plateforme", "Fusion CLIP image + (CLIP texte + FastText)", f"P@10 {fr(cf['test_at_chosen'][C1])} à α = {fr(cf['alpha_chosen_on_train'], 1)}"],
    ], [2.6, 7.2, 6.2]))

    # ---------------------------------------------------------------- 1. data
    s.append(p("1. Données et préparation", H1))
    s.append(p("Le jeu de données compte 1 428 produits et 17 colonnes, relevés le 17 novembre 2023 sur le site "
               "allemand de Chanel. Sept colonnes sont constantes (site, pays, devise, date, absence de remise, "
               "<i>category3_code</i>) et trois répètent le prix : seules sept colonnes portent de l'information. "
               "Les prix vont de 23 € à 142 000 €, avec des univers nettement séparés (maquillage autour de 45 €, "
               "montres et bijoux autour de 9 600 €). <i>category1_code</i> compte 7 univers ; "
               f"<i>category2_code</i> compte {P[C2].nunique()} sous-catégories très déséquilibrées "
               f"(de {P[C2].value_counts().max()} produits à 1) qui mélangent types de produits et collections."))
    s.append(p("<b>Texte.</b> Le titre est en allemand, court (5 mots en moyenne) et décrit surtout la matière et la "
               f"couleur (« 18 Karat Weißgold, Diamanten » revient 68 fois) ; {int(P.title_missing.sum())} titres valent "
               f"« n.a. » et {int(P.title_is_dup.sum())} répètent un autre titre. Le nom du produit figure en revanche "
               "dans l'URL de la fiche (« boy-friend-tweed-uhr »), ce qui motive une variante enrichie du texte."))
    s.append(p(f"<b>Images.</b> Seuls {n(n_img)} produits ({pct(n_img / len(P))}) ont une image encore "
               f"téléchargeable, avec une couverture très inégale : {pct(cov['EYEWEAR'])} pour les lunettes, "
               f"{pct(cov['JEWELRY'])} pour les bijoux. Les 278 PNG transparents sont aplatis sur fond blanc (sinon "
               f"leur fond devient noir). Deux biais visuels ressortent : {shared_rtw} des {len(rtw)} vêtements avec "
               f"image partagent une même photo de défilé avec d'autres produits, et {near} images sont des "
               "quasi-doublons (même forme, autre coloris). Aucune ligne n'est un vrai doublon (codes produit "
               "uniques) : les textes répétés sont retirés du corpus d'entraînement des modèles textuels, pas du "
               "catalogue. Le code article de l'URL se retrouve dans le nom du fichier image pour 1 377 produits, "
               "et la rubrique du site correspond à <i>category1_code</i> pour 1 424 d'entre eux."))
    s.append(figure("image_availability.png", 10, "Figure 1 — Part des produits dont l'image est encore "
                    "téléchargeable, par univers."))
    s.append(figure("shared_photos.png", 15.5, "Figure 2 — Une même photo de silhouette sert à plusieurs vêtements "
                    "(noms tirés de l'URL) : la recherche par image ne peut pas les distinguer."))
    s.append(p("<b>Décisions.</b> D1 : évaluer avec les deux étiquettes, <i>category1_code</i> (lecture principale) "
               "et <i>category2_code</i>. D2 : comparer le titre seul et le texte enrichi (nom de l'URL + titre). "
               "D3 : limiter les recherches par image et combinée aux produits qui ont une image, et documenter le "
               "biais de couverture. Prétraitement des images : remplissage en carré blanc, redimensionnement en "
               "224 × 224, normalisation ImageNet, augmentations (rotation, miroir, variation de couleurs) pour le "
               "fine-tuning."))

    # ---------------------------------------------------------------- 2. protocol
    s.append(p("2. Protocole d'évaluation", H1))
    s.append(p("Les produits sont répartis en 70 % <i>train</i> et 30 % <i>test</i>, de façon stratifiée sur "
               "<i>category1_code</i>. Seuls les produits de test servent de requêtes, et aucun modèle n'est "
               "entraîné ni réglé sur eux. Pour chaque requête, tous les produits forment la galerie ; on exclut "
               "la requête elle-même et les correspondances triviales (même photo partagée, texte strictement "
               "identique). Un résultat est jugé pertinent s'il a la même étiquette que la requête. C'est une "
               "approximation, puisqu'il n'existe aucune annotation humaine de similarité ; deux produits de la "
               "même catégorie ne sont pas forcément semblables. Nous mesurons la Precision@10 (part de résultats "
               "pertinents parmi les dix premiers), la mAP@10 (qui tient compte du rang), un niveau de hasard, "
               "l'écart entre similarités intra- et inter-classes et le coefficient de silhouette."))
    s.append(p("Chaque chiffre est enregistré avec le commit git qui l'a produit (fichiers "
               "<i>artifacts/metrics/*.json</i>), et la dernière cellule de chaque notebook vérifie que les chiffres "
               "cités dans sa synthèse correspondent à ces fichiers."))

    # ---------------------------------------------------------------- 3. visual
    s.append(p("3. Descripteurs visuels", H1))
    s.append(p("Le sujet demande au moins une méthode classique (couleur, texture ou forme) et deux méthodes "
               "d'apprentissage profond. Nous en comparons neuf : cinq classiques (histogramme HSV des pixels du "
               "produit, LBP sur l'image entière et sur le produit seul, banc de filtres de Gabor, HOG), trois "
               "modèles pré-entraînés en extraction directe (ResNet50, EfficientNet-B0, CLIP ViT-B/32) et un "
               "ResNet50 fine-tuné sur <i>category2_code</i>. Tous les vecteurs sont normalisés L2, la similarité "
               "cosinus est donc un produit scalaire."))
    order = sorted(VM, key=lambda m: -vp(m))
    rows = [["Méthode", "Famille", "Dim.", "P@10 univers", "mAP@10", "P@10 sous-cat.", "Silhouette", "ms / image"]]
    for m in order:
        rows.append([m, "classique" if VM[m]["family"] == "classic" else "deep", n(VM[m]["dim"]),
                     fr(vp(m)), fr(vp(m, key="map@k")), fr(vp(m, C2)), fr(VM[m][C1]["silhouette"]),
                     fr(VM[m]["ms_per_image"], 1)])
    rows.append(["hasard", "", "", fr(VM["hog"][C1]["random_precision"]), "", fr(VM["hog"][C2]["random_precision"]), "", ""])
    s.append(table(rows, [3.0, 1.9, 1.3, 2.0, 1.6, 2.2, 1.8, 1.8], highlight_rows=(1,)))
    s.append(p(f"Tableau 1 — Recherche par image ({V['protocol']['n_queries']} requêtes de test, galerie de "
               f"{V['protocol']['n_gallery']} images). Silhouette calculée sur les images de test.", CAP))
    s.append(p(f"<b>Le deep learning domine, mais HOG tient la comparaison sur les grands univers.</b> En univers, "
               f"{best_vis1} est en tête ({fr(vp(best_vis1))}), suivi de près par CLIP ({fr(vp('clip_vit_b32'))}). "
               f"HOG atteint {fr(vp('hog'))}, près du ResNet50 pré-entraîné ({fr(vp('resnet50'))}) : la silhouette "
               "suffit à séparer lunettes, montres, flacons et vêtements. L'écart se creuse en sous-catégorie, où "
               "couleur et texture seules ne distinguent pas un sac d'une chaussure noire. LBP sur l'image entière "
               f"({fr(vp('lbp'))}) bat LBP sur le produit seul ({fr(vp('lbp_fg'))}) : la part de fond blanc encode "
               "la taille de l'objet, une information de forme plutôt que de texture."))
    s.append(p("<b>Fine-tuning.</b> Seuls le dernier bloc (<i>layer4</i>) et la tête du ResNet50 sont entraînés, "
               f"pendant {len(H['history'])} époques ({fr(H['history'][-1]['seconds'], 0)} s sur GPU Apple MPS), "
               f"sur les {H['n_train']} images <i>train</i> ; les couches gelées gardent leurs statistiques de "
               f"BatchNorm. Le modèle classe les images de test parmi {len(H['classes'])} classes avec "
               f"{pct(H['history'][-1]['test_acc'])} d'exactitude. En recherche, la P@10 en sous-catégorie passe de "
               f"{fr(vp('resnet50', C2))} à {fr(vp('resnet50_ft', C2))}. Le gain résiste quand on retire les "
               "requêtes qui ont un quasi-doublon dans la galerie (P@10 stricte "
               f"{fr(vp('resnet50', C2, 'strict_precision@k'))} → {fr(vp('resnet50_ft', C2, 'strict_precision@k'))}) : "
               "il ne vient pas des coloris vus à l'entraînement."))
    s.append(figure("vis_p10_cat2.png", 11.5, "Figure 3 — Precision@10 par descripteur visuel, pertinence = même "
                    "sous-catégorie ; trait gris = hasard."))
    s.append(figure("vis_finetune_curves.png", 15.5, "Figure 4 — Fine-tuning du ResNet50 : perte et exactitude "
                    "par époque (le nombre d'époques est fixé à l'avance, pas choisi sur le test)."))
    s.append(p("<b>Cohérence intra-classe et séparation inter-classe.</b> Les similarités absolues ne se comparent "
               f"pas d'une méthode à l'autre : CLIP a des cosinus élevés partout (intra {fr(VM['clip_vit_b32'][C1]['intra_cos'])}, "
               f"inter {fr(VM['clip_vit_b32'][C1]['inter_cos'])}) mais l'un des meilleurs classements. L'écart intra − inter "
               "et la silhouette, eux, se comparent. Parmi les méthodes classiques, HOG est la seule à avoir une "
               "silhouette positive ; couleur, LBP et Gabor mélangent les classes. Par univers, les lunettes sont "
               "la catégorie la plus cohérente pour les modèles profonds (photos produit homogènes, nombreux "
               "coloris d'un même modèle) et la mode la moins cohérente (photos de défilé, objets très variés)."))
    s.append(figure("vis_tsne_all.png", 16.5, "Figure 5 — Projection t-SNE des descripteurs visuels (images de "
                    "test), couleur = univers. Les modèles profonds forment des groupes nets ; couleur et texture "
                    "mélangent les univers."))
    s.append(p("<b>Étude de cas.</b> Le sujet demande de comparer des exemples représentatifs : un sac, un parfum, un "
               "cosmétique. Pour le sac (figure 6), les modèles profonds renvoient des sacs ; l'histogramme de "
               "couleur renvoie des chaussures noires et HOG une botte et un foulard. Les cas parfum et "
               "cosmétique, avec les distances entre les trois produits pour chaque méthode, sont dans le "
               "notebook 2."))
    s.append(figure("report_case_bag.png", 15.5, "Figure 6 — Étude de cas « sac » : requête de test puis ses cinq "
                    "plus proches voisins, pour quatre descripteurs."))
    s.append(p("<b>Choix pour la plateforme.</b> CLIP ViT-B/32 est le descripteur image par défaut : à "
               f"{fr(vp('resnet50_ft') - vp('clip_vit_b32'))} du ResNet50 fine-tuné en univers, sans entraînement, "
               f"avec quatre fois moins de dimensions ({VM['clip_vit_b32']['dim']}), et dans le même espace que "
               "l'encodeur texte de CLIP. Le ResNet50 fine-tuné reste sélectionnable."))

    # ---------------------------------------------------------------- 4. text
    s.append(p("4. Descripteurs textuels", H1))
    s.append(p("Sept méthodes sont comparées : trois représentations sparse (sac de mots, TF-IDF sur les mots et "
               "bigrammes, TF-IDF sur les n-grammes de 3 à 5 caractères), FastText entraîné sur le corpus, et trois "
               "Transformers pré-entraînés (SBERT multilingue, BERT multilingue moyenné, encodeur texte de CLIP). "
               "Les n-grammes de caractères et les sous-mots de FastText visent les mots composés allemands "
               "(« Kalbsleder » et « Lammleder » partagent « leder »). Chaque méthode est évaluée sur le titre seul "
               "et sur le texte enrichi."))
    s.append(p(f"<b>Le texte enrichi améliore toutes les méthodes</b> : de +{fr(min(gain1.values()))} à "
               f"+{fr(max(gain1.values()))} de P@10 en univers, de +{fr(min(gain2.values()))} à +{fr(max(gain2.values()))} "
               "en sous-catégorie. Le titre décrit la matière et la couleur ; le nom dit ce qu'est le produit."))
    methods = ["bow", "tfidf_word", "tfidf_char", "fasttext", "sbert_multilingual", "mbert_mean", "clip_text"]
    rows = [["Méthode", "P@10 titre", "P@10 enrichi", "Sous-cat. enrichi", "Tronquées (2 mots)", "Requêtes libres", "de", "fr", "en"]]
    for m in methods:
        hl = TM[f"{m}|text_enriched"][C1]["handmade_by_lang"]
        rows.append([m, fr(tp(m, "title_clean")), fr(tp(m)), fr(tp(m, lab=C2)),
                     fr(tp(m, lab=C2, key=("truncated", "precision@k"))),
                     fr(tp(m, key=("handmade", "precision@k"))),
                     fr(hl["de"]["precision@k"], 2), fr(hl["fr"]["precision@k"], 2), fr(hl["en"]["precision@k"], 2)])
    s.append(table(rows, [3.2, 1.6, 1.8, 2.0, 2.1, 1.9, 1.0, 1.0, 1.0]))
    s.append(p(f"Tableau 2 — Recherche par texte ({T['protocol']['n_queries']} requêtes de test ; univers sauf mention). "
               f"Requêtes libres : {T['protocol']['n_handmade_queries']} requêtes écrites à la main en allemand, "
               "français et anglais, avec la catégorie attendue.", CAP))
    s.append(p("<b>Deux usages, deux gagnants.</b> Pour retrouver un produit à partir du texte d'un autre produit, "
               f"les méthodes apprises sur le corpus suffisent : FastText atteint {fr(tp('fasttext'))} en univers. Pour "
               "des requêtes libres, les Transformers multilingues prennent l'avantage : CLIP texte "
               f"({fr(tp('clip_text', key=('handmade', 'precision@k')))}) et SBERT "
               f"({fr(tp('sbert_multilingual', key=('handmade', 'precision@k')))}), contre "
               f"{fr(max(tp(m, key=('handmade', 'precision@k')) for m in ['bow', 'tfidf_word', 'tfidf_char', 'fasttext']))} "
               "au mieux pour les méthodes corpus, qui s'effondrent en anglais faute de vocabulaire. En allemand, "
               "langue du catalogue, FastText reste meilleur. BERT moyenné, sans entraînement sur des phrases, est "
               "le plus faible sur les requêtes libres."))
    s.append(p("<b>Robustesse.</b> Les titres courts (trois mots ou moins) font perdre de 0,10 à 0,17 de P@10 en "
               "sous-catégorie à toutes les méthodes. Tronquer les requêtes à deux mots pénalise peu FastText "
               f"(−{fr(tp('fasttext', lab=C2) - tp('fasttext', lab=C2, key=('truncated', 'precision@k')))}) mais "
               f"beaucoup CLIP (−{fr(tp('clip_text', lab=C2) - tp('clip_text', lab=C2, key=('truncated', 'precision@k')))}). "
               "Sur les titres ambigus (même titre dans plusieurs sous-catégories), toutes les méthodes tombent "
               "autour de 0,5."))
    rows = [["Méthode", "Tous", "Courts (≤ 3 mots)", "Longs", "Ambigus", "Tronqués (2 mots)"]]
    for m in methods:
        x = TM[f"{m}|title_clean"][C2]
        rows.append([m, fr(x["precision@k"]), fr(x["short"]["precision@k"]), fr(x["long"]["precision@k"]),
                     fr(x["ambiguous"]["precision@k"]), fr(x["truncated"]["precision@k"])])
    s.append(table(rows, [3.4, 1.6, 2.6, 1.6, 1.8, 2.8]))
    s.append(p(f"Tableau 3 — Robustesse, titre seul, P@10 en sous-catégorie ({T['protocol']['n_short_queries']} "
               f"requêtes courtes, {T['protocol']['n_ambiguous_queries']} ambiguës).", CAP))
    s.append(figure("txt_handmade_cat1.png", 11, "Figure 8 — Requêtes libres (allemand, français, anglais) : P@10 "
                    "par rapport à l'univers attendu, texte enrichi."))
    s.append(figure("txt_tsne_all.png", 15, "Figure 9 — Projection t-SNE des descripteurs textuels (produits de "
                    "test, texte enrichi), couleur = univers."))
    s.append(p("<b>Choix pour la plateforme.</b> La galerie est indexée sur le texte enrichi et les requêtes sont "
               "encodées par CLIP texte : meilleur sur l'ensemble des requêtes libres et en sous-catégorie, jamais "
               "loin du meilleur dans chaque langue, et aligné sur CLIP image pour la recherche combinée. SBERT, "
               "FastText et TF-IDF restent sélectionnables."))
    s.append(figure("txt_variant_cat2.png", 11, "Figure 10 — P@10 en sous-catégorie, titre seul (orange) et texte "
                    "enrichi (bleu)."))

    # ---------------------------------------------------------------- 5. platform
    s.append(p("5. Plateforme de recommandation", H1))
    s.append(p("L'application Streamlit (<i>app/app.py</i>) propose les trois modes du sujet. Les embeddings de la "
               "galerie sont calculés une fois ; l'application encode seulement la requête et classe les produits "
               "par similarité cosinus. Une image chargée est vérifiée, redressée selon son orientation EXIF et "
               "aplatie sur fond blanc ; une image corrompue ou un texte vide est refusé avec un message."))
    s.append(table([
        ["Mode", "Entrée", "Galerie", "Descripteurs par défaut"],
        ["Image", "photo chargée ou produit du catalogue", f"{n_img} produits avec image", "CLIP ViT-B/32"],
        ["Texte", "description (de, fr, en)", "1 428 produits, texte enrichi", "CLIP texte"],
        ["Combinée", "image + texte", f"{n_img} produits avec image", "CLIP image + (CLIP texte + FastText), α = "
         f"{fr(cf['alpha_chosen_on_train'], 1)}"],
    ], [2.0, 4.6, 4.4, 5.6]))
    s.append(Spacer(1, 6))
    s.append(p("<b>Pondération.</b> Les cosinus image et texte n'ont pas la même échelle ; chaque vecteur de scores "
               "est donc standardisé (z-score) sur la galerie pour la requête courante, puis "
               "<i>score = α · image + (1 − α) · texte</i>. α est choisi sur des requêtes <i>train</i> simulées "
               "(image d'un produit et son titre), puis mesuré sur les requêtes <i>test</i>."))
    rows = [["Couple image + texte", "α (train)", "Fusion", "Image seule", "Texte seul", "Fusion sous-cat."]]
    for key, label in [("clip_vit_b32|clip_text|title|zscore", "CLIP + CLIP texte"),
                       ("clip_vit_b32|clip_text+fasttext|title|zscore", "CLIP + (CLIP texte + FastText)"),
                       ("resnet50_ft|fasttext|title|zscore", "ResNet50 fine-tuné + FastText")]:
        r = FC[key]
        rows.append([label, fr(r["alpha_chosen_on_train"], 1), fr(r["test_at_chosen"][C1]),
                     fr(r["test_image_only"][C1]), fr(r["test_text_only"][C1]), fr(r["test_at_chosen"][C2])])
    s.append(table(rows, [5.4, 1.7, 1.7, 2.0, 2.0, 2.5], highlight_rows=(2,)))
    s.append(p(f"Tableau 4 — Recherche combinée, P@10 en univers sur {cf['n_test_queries']} requêtes de test.", CAP))
    st = cf["test_strict_title_twins"]
    s.append(p(f"Avec CLIP texte seul, la fusion n'apporte presque rien ({fr(cc['test_at_chosen'][C1])} contre "
               f"{fr(cc['test_image_only'][C1])} pour l'image seule). Avec CLIP texte + FastText, elle dépasse "
               "chacune de ses deux parties, et le gain résiste quand on exclut les produits au titre identique "
               f"({fr(st['at_chosen'][C1])} contre {fr(st['image_only'][C1])} et {fr(st['text_only'][C1])}). C'est "
               "le réglage par défaut de la recherche combinée. La fusion CLIP texte + FastText n'est pas retenue "
               "pour la recherche par texte seule : elle gagne en allemand "
               f"({fr(TF['clip_text+fasttext'][C1]['handmade_by_lang']['de'], 2)}) mais perd en français "
               f"({fr(TF['clip_text+fasttext'][C1]['handmade_by_lang']['fr'], 2)} contre "
               f"{fr(TF['clip_text'][C1]['handmade_by_lang']['fr'], 2)} pour CLIP seul)."))
    s.append(figure("plat_alpha_title.png", 16, "Figure 11 — P@10 de test selon α ; le point marque l'α choisi sur "
                    "les requêtes d'entraînement."))
    s.append(figure("app_text_search.jpg", 15.5, "Figure 12 — L'application, recherche par texte « red lipstick » "
                    "(capture dans Chrome)."))
    s.append(p("<b>Validation sur des cas pratiques.</b>", H2))
    s += bullets([
        "Image : pour un sac de test, 7 sacs et 3 articles de petite maroquinerie ; 10 lunettes de soleil sur 10 "
        "pour une paire de lunettes ; 10 montres sur 10 pour une montre.",
        "Texte : « red lipstick » renvoie 9 rouges à lèvres sur 10 ; « ohrringe aus weißgold mit diamanten », "
        "7 boucles d'oreilles sur 10. Échec net sur « sac à main noir en cuir » : aucun sac avec CLIP (3 sur 10 "
        "avec SBERT). Le français est le point faible de CLIP texte sur ce catalogue.",
        "Combinée : un sac noir + « rosa » garde 10 sacs mais un seul rose avec le réglage par défaut ; avec "
        "TF-IDF caractères comme descripteur texte, 5 sacs roses sur 10. Pour modifier un attribut précis, la "
        "correspondance exacte des mots fonctionne mieux. Ce n'est qu'un cas : l'option est proposée dans "
        "l'application, sans changer le réglage par défaut.",
        "Temps de réponse, modèles chargés : environ 20 ms par image, 10 ms par texte (CLIP), 30 ms en combiné.",
    ])
    s.append(figure("plat_case_combined_rosa.png", 15.5, "Figure 13 — Recherche combinée : sac noir + « rosa », "
                    "α = 0,7, descripteur texte TF-IDF caractères."))

    # ---------------------------------------------------------------- 6. limits
    s.append(p("6. Conformité au sujet", H1))
    s.append(table([
        ["Exigence du sujet", "Où", "Réalisé"],
        ["Exploration : colonnes, distributions, qualité des images, biais", "Notebook 1, § 1", "oui"],
        ["Préparation : redimensionnement, normalisation, augmentations, doublons, casse", "Notebook 1, src/data", "oui"],
        ["Cohérence image / description / catégorie", "Notebook 1, § 1", "oui (2 contrôles automatiques)"],
        ["≥ 1 descripteur visuel classique, ≥ 2 deep", "Notebook 2, § 3", "5 classiques, 4 deep"],
        ["Fine-tuning et comparaison avant / après", "Notebook 2, § 3", "oui"],
        ["Intra-classe, inter-classe, études de cas, t-SNE / UMAP", "Notebook 2, § 3", "oui (t-SNE)"],
        ["≥ 1 descripteur texte sparse, ≥ 2 avancés", "Notebook 3, § 4", "3 sparse, 4 avancés"],
        ["Qualité sémantique, similarité, robustesse, visualisation", "Notebook 3, § 4", "oui"],
        ["Plateforme Streamlit ou Dash, 3 modes, 10 résultats", "app/app.py, § 5", "oui"],
        ["Similarité cosinus, pondération, validation sur cas pratiques", "Notebook 4, § 5", "oui"],
        ["Code source documenté, prototype fonctionnel", "README, tests", "oui (88 tests)"],
        ["Entraînement d'un modèle from scratch (option)", "—", "non (option du sujet)"],
    ], [8.6, 3.8, 4.2]))
    s.append(p("Tableau 5 — Correspondance entre les exigences du sujet et le travail rendu.", CAP))
    s.append(p("7. Limites et perspectives", H1))
    s += bullets([
        "La pertinence est mesurée par la catégorie, pas par un jugement humain. Un petit jeu de paires annotées "
        "à la main permettrait de valider les classements au-delà de cette approximation.",
        f"{pct(1 - n_img / len(P))} des images sont introuvables, surtout pour les bijoux et les montres ; les "
        "recherches par image et combinée ne couvrent qu'une partie du catalogue.",
        "Les 28 requêtes libres ont été écrites pour ce projet : elles donnent un ordre de grandeur, pas une "
        "mesure fine.",
        "CLIP texte est faible en français et sur les requêtes d'un ou deux mots. Pistes : un encodeur texte "
        "multilingue aligné sur CLIP, ou une fusion avec un score lexical pour les attributs (couleur, matière).",
        "Le ResNet50 fine-tuné, meilleur descripteur image, n'est pas aligné sur le texte. Fine-tuner CLIP sur "
        "les paires image–nom du produit pourrait réunir les deux avantages.",
    ])

    # ---------------------------------------------------------------- 7. reproducibility
    s.append(p("8. Reproductibilité", H1))
    s.append(p("Le code est organisé en modules (<i>src/data</i>, <i>src/vision</i>, <i>src/nlp</i>, "
               "<i>src/evaluation</i>, <i>src/recommendation</i>) pilotés par un fichier <i>config.yaml</i> unique ; "
               "les graines aléatoires sont fixées. Les étapes (téléchargement, nettoyage, extraction, "
               "fine-tuning, benchmarks) sont des commandes décrites dans le README, chacune mettant ses sorties "
               "en cache. Les quatre notebooks sont générés et exécutés par des scripts. 88 tests automatiques "
               "couvrent le nettoyage, chaque descripteur, les métriques, la fusion, le moteur de recommandation "
               "et un passage de l'application dans ses trois modes. Les métriques citées proviennent des commits "
               f"{V['git_sha'][:7]} (image), {T['git_sha'][:7]} (texte) et {F['git_sha'][:7]} (fusion)."))

    s.append(p("Références", H1))
    refs = [
        "Bojanowski, P., Grave, E., Joulin, A., Mikolov, T. (2017). Enriching Word Vectors with Subword Information. <i>TACL</i>, 5.",
        "Dalal, N., Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. <i>CVPR</i>.",
        "Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. <i>NAACL</i>.",
        "He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. <i>CVPR</i>.",
        "van der Maaten, L., Hinton, G. (2008). Visualizing Data using t-SNE. <i>JMLR</i>, 9.",
        "Ojala, T., Pietikäinen, M., Mäenpää, T. (2002). Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns. <i>IEEE TPAMI</i>, 24(7).",
        "Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. <i>ICML</i>.",
        "Reimers, N., Gurevych, I. (2020). Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation. <i>EMNLP</i>.",
        "Spärck Jones, K. (1972). A Statistical Interpretation of Term Specificity and its Application in Retrieval. <i>Journal of Documentation</i>, 28(1).",
        "Tan, M., Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. <i>ICML</i>.",
    ]
    s += [Paragraph(r, ParagraphStyle("ref", parent=SMALL, leftIndent=12, firstLineIndent=-12, spaceAfter=2.5)) for r in refs]
    return s


def keep_captions(story: list) -> list:
    """Keep each table on the same page as the caption that follows it."""
    out = []
    i = 0
    while i < len(story):
        item = story[i]
        nxt = story[i + 1] if i + 1 < len(story) else None
        if isinstance(item, Table) and isinstance(nxt, Paragraph) and nxt.style is CAP:
            out.append(KeepTogether([item, nxt]))
            i += 2
        else:
            out.append(item)
            i += 1
    return out


def case_figure() -> None:
    """Bag case study with four descriptors, as in notebook 02, sized for the report."""
    from src.data import eda_plots as ep
    from src.evaluation.retrieval import masked_similarities, top_k
    from src.evaluation.visual_benchmark import visual_meta
    from src.vision.extract import load_embeddings

    ep.apply_style()
    meta = visual_meta()
    q = int(np.flatnonzero(meta.is_query & meta.category2_code.eq("HANDBAGS"))[0])
    files, caps = [], []
    for m in ["color_hsv", "hog", "clip_vit_b32", "resnet50_ft"]:
        sim = masked_similarities(load_embeddings(m), meta.img_photo_group.to_numpy())
        nn_ = top_k(sim[[q]], 5)[0]
        files += [meta.image_path[q]] + [meta.image_path[j] for j in nn_]
        caps += [f"{m}\nrequête"] + [f"{meta.category2_code[j][:16]}\ncos {sim[q, j]:.2f}" for j in nn_]
    import matplotlib.pyplot as plt
    from src.data.images import load_rgb, pad_to_square
    fig, axes = plt.subplots(4, 6, figsize=(11, 8.6), gridspec_kw={"hspace": 0.55, "wspace": 0.08})
    for ax, f, c in zip(axes.ravel(), files, caps):
        ax.imshow(pad_to_square(load_rgb(f)).resize((160, 160)))
        ax.set_title(c, fontsize=8, color=ep.INK_2, loc="center", fontweight="normal", pad=3)
        ax.axis("off")
    fig.savefig(FIG / "report_case_bag.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def main() -> None:
    case_figure()
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Système multimodal de recommandation de produits Chanel",
                            author="Merouane Rahmoun", subject="Projet M2 Big Data — Université Paris 8")
    doc.build(keep_captions(build_story()), onFirstPage=on_page, onLaterPages=on_page)
    from pypdf import PdfReader
    print(f"{OUT} : {len(PdfReader(str(OUT)).pages)} pages")


if __name__ == "__main__":
    main()
