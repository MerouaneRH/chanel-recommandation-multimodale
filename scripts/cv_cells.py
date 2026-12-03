"""Cross-validation sections shared by notebooks 2 (image) and 3 (text).

Each function returns notebook cells (kind, source). The interpretation
cells are passed in by the notebook builders, which own their wording.
"""

LOAD = """import json
from src.evaluation import cv_plots as cvp
cvr = json.loads(Path("artifacts/metrics/cv.json").read_text())
print(cvr["protocol"]["scheme"])
print({k: v for k, v in cvr["folds"].items() if k != "category1_share"})"""


def visual_cells(reading: str, rare_reading: str) -> list[tuple[str, str]]:
    return [
("md", """## Validation croisée en 5 plis (décisions D4 et D5)

Les résultats ci-dessus reposent sur un seul découpage : 202 requêtes de test. Cette section refait
toute la mesure en **validation croisée groupée** (`src/evaluation/cv.py`) : les 904 images sont
réparties en 5 plis, sans qu'un groupe de quasi-doublons (photo partagée, même forme dans un autre
coloris, même texte) soit coupé entre deux plis. Chaque produit sert de requête une fois, dans son
pli ; la galerie reste le catalogue entier. Le ResNet50 est **ré-entraîné 5 fois**, chaque fois sans
le pli qu'il sert à interroger. Les descripteurs pré-entraînés n'apprennent rien sur ces données :
pour eux, les plis mesurent la dispersion du score d'un échantillon de requêtes à l'autre.

Mesures ajoutées (partie 1, section 1.4) : précision normalisée et R-précision, qui n'ont pas de
plafond pour les petites classes, moyenne macro (chaque classe pèse autant) et résultats par taille
de classe. Les modèles récents de la vague 3 (SigLIP 2, DINOv2, Qwen3-VL) sont inclus."""),
("code", LOAD + """
VNAMES = {"resnet50_ft": "resnet50_ft (5 modèles)", "siglip2_image": "SigLIP 2", "dinov2_image": "DINOv2",
          "qwen3vl_image": "Qwen3-VL (image)", "siglip2ft_image": "SigLIP 2 fine-tuné (5 modèles)"}
vm = cvr["visual"]["methods"]
print(f"{cvr['visual']['n_queries']} requêtes (toutes les images dont la photo n'est pas partagée), "
      f"galerie {cvr['visual']['n_gallery']}")
cv2 = cvp.cv_frame(vm, "category2_code", VNAMES)
cv1 = cvp.cv_frame(vm, "category1_code", VNAMES)
single = {VNAMES.get(m, m): report["methods"][m]["category2_code"]["precision@k"] for m in report["methods"]}
cv2.insert(1, "split unique (202 req.)", pd.Series(single))
display(cv1[["P@10", "écart-type plis", "min pli", "max pli", "mAP@10", "P@10 macro"]].round(3))
display(cv2[["P@10", "split unique (202 req.)", "écart-type plis", "min pli", "max pli", "P@10 normalisée",
             "R-précision", "P@10 macro"]].round(3))"""),
("code", """cvp.fold_dots(vm, "category2_code", "P@10 sous-catégorie : dispersion entre les 5 plis",
              "cv_vis_folds_cat2", VNAMES);"""),
("md", reading),
("md", """### Classes sous-représentées

Résultats par taille de sous-catégorie dans la galerie image : rare (≤ 10 images), moyenne (11 à
50), fréquente (> 50). La précision normalisée retire le plafond mécanique de P@10."""),
("code", """display(cv2[[c for c in cv2.columns if c.startswith(("P@10 rare", "P@10 moyenne", "P@10 fréquente",
                                                      "norm."))]].round(3))
cvp.bins_chart(vm, "Sous-catégorie : performance par taille de classe", "cv_vis_bins", VNAMES);"""),
("code", """cvp.class_scatter(vm, ["resnet50_ft", "siglip2_image", "hog"],
                  "P@10 par sous-catégorie selon sa taille", "cv_vis_class_scatter", VNAMES);
by1 = pd.DataFrame({VNAMES.get(m, m): {c: v["precision@k"] for c, v in r["category2_code"]["by_category1"].items()}
                    for m, r in vm.items()}).T
display(by1.round(2).style.background_gradient(axis=None, cmap="Blues"))"""),
("md", rare_reading),
    ]


def text_cells(reading: str, rare_reading: str, inductive_reading: str) -> list[tuple[str, str]]:
    return [
("md", """## Validation croisée en 5 plis (décisions D4 et D5)

Même schéma que pour les images (`src/evaluation/cv.py`) : 1 428 produits en 5 plis groupés ; chaque
produit dont le titre existe sert de requête une fois, dans son pli ; la galerie est le catalogue
entier. Les modèles récents de la vague 3 (Qwen3-Embedding, SigLIP 2 texte, Qwen3-VL texte) sont
inclus. Mesures adaptées au déséquilibre : précision normalisée, R-précision, macro, taille de classe."""),
("code", LOAD + """
TNAMES = {"qwen3_text": "Qwen3-Embedding", "siglip2_text": "SigLIP 2 (texte)", "qwen3vl_text": "Qwen3-VL (texte)",
          "siglip2ft_text": "SigLIP 2 fine-tuné (texte, 5 modèles)"}
tv = cvr["text"]["variants"]
enr = {m: r for m, r in tv["text_enriched"].items() if not m.endswith("_inductive")}
print(f"{cvr['text']['n_queries']} requêtes, galerie {cvr['text']['n_gallery']}")
t1 = cvp.cv_frame(enr, "category1_code", TNAMES)
t2 = cvp.cv_frame(enr, "category2_code", TNAMES)
title2 = cvp.cv_frame(tv["title_clean"], "category2_code")
t2.insert(1, "titre seul", title2["P@10"])
display(t1[["P@10", "écart-type plis", "min pli", "max pli", "mAP@10", "P@10 macro"]].round(3))
display(t2[["P@10", "titre seul", "écart-type plis", "P@10 normalisée", "R-précision", "P@10 macro"]].round(3))"""),
("code", """cvp.fold_dots(enr, "category2_code", "Texte enrichi, P@10 sous-catégorie : dispersion entre les plis",
              "cv_txt_folds_cat2", TNAMES);"""),
("md", reading),
("md", """### Classes sous-représentées"""),
("code", """display(t2[[c for c in t2.columns if c.startswith(("P@10 rare", "P@10 moyenne", "P@10 fréquente", "norm."))]].round(3))
cvp.bins_chart(enr, "Texte enrichi, sous-catégorie : performance par taille de classe", "cv_txt_bins", TNAMES);
cvp.class_scatter(enr, ["fasttext", "qwen3vl_text", "tfidf_char"], "P@10 par sous-catégorie selon sa taille",
                  "cv_txt_class_scatter", TNAMES);"""),
("md", rare_reading),
("md", """### Ajustement sur le catalogue entier : une fuite ?

BoW, TF-IDF et FastText sont ajustés sans étiquette sur les textes de tout le catalogue, requêtes
comprises (apprentissage *transductif* : le catalogue est connu d'avance). Pour vérifier que cela
ne les avantage pas, chaque modèle est ré-ajusté 5 fois sans les textes du pli interrogé
(*inductif*)."""),
("code", """rows = {}
for m in ("bow", "tfidf_word", "tfidf_char", "fasttext"):
    a, b = tv["text_enriched"][m], tv["text_enriched"][f"{m}_inductive"]
    rows[m] = {"transductif P@10 univers": a["category1_code"]["precision@k"],
               "inductif P@10 univers": b["category1_code"]["precision@k"],
               "transductif P@10 sous-cat.": a["category2_code"]["precision@k"],
               "inductif P@10 sous-cat.": b["category2_code"]["precision@k"]}
ind = pd.DataFrame(rows).T
ind["écart sous-cat."] = ind["transductif P@10 sous-cat."] - ind["inductif P@10 sous-cat."]
display(ind.round(3))"""),
("md", inductive_reading),
    ]
