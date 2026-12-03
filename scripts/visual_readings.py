"""Wording of the cross-validation section and of the final synthesis of
notebook 2. The numbers are checked against cv.json by CV_CLAIMS."""

JUSTIFICATION = """### Justification des choix méthodologiques

- **Familles de descripteurs.** Le sujet demande au moins un descripteur classique ; les trois
  familles (couleur, texture, forme) sont testées, car un produit Chanel se reconnaît d'abord à sa
  silhouette (lunettes, flacon), parfois à sa matière (tweed, cuir matelassé), rarement à sa seule
  couleur (beaucoup de noir). Côté deep, chaque modèle représente une façon d'apprendre : CNN
  supervisé sur ImageNet (ResNet50 ; EfficientNet-B0 pour une capacité plus faible), contrastif
  image-texte (CLIP, SigLIP 2), auto-supervisé sans texte (DINOv2), adapté au domaine par
  fine-tuning (ResNet50 ré-entraîné). Comparer ces familles dit *quel type d'apprentissage* convient
  à des photos de catalogue, pas seulement quel modèle gagne.
- **Prétraitement.** Image centrée sur un carré blanc puis redimensionnée : pas de déformation, et
  le fond blanc ajouté se confond avec celui des photos produit. L'histogramme HSV ignore les
  pixels de fond (46 % de l'image en moyenne, partie 1) : sinon il mesurerait surtout
  la taille du produit. HSV plutôt que RVB, car la teinte y est séparée de la luminosité.
- **Similarité.** Tous les vecteurs sont normalisés L2 et comparés par cosinus : la mesure ne
  dépend pas de la norme (qui varie avec la quantité de contours ou de texture) et le calcul se
  réduit à un produit scalaire, identique pour tous les descripteurs.
- **Fine-tuning partiel.** Seuls le dernier bloc (`layer4`) et la tête sont entraînés, avec des
  statistiques de BatchNorm figées : avec environ 720 images d'entraînement par pli, ré-entraîner
  les 25 millions de paramètres sur-apprendrait. Les sous-catégories de moins de 8 images
  d'entraînement sont regroupées en `OTHER_<univers>` : on ne peut pas apprendre une classe vue 3 fois.
- **Mesures.** P@10, car la plateforme montre 10 résultats ; mAP@10 pour l'ordre dans ces 10 ;
  silhouette et cosinus intra / inter pour la structure de l'espace ; précision normalisée,
  R-précision et macro pour neutraliser le déséquilibre (partie 1, D4) ; validation croisée groupée
  pour la robustesse et l'absence de fuite (D5)."""

READ_CV = """**Lecture.**

- **Le classement des familles est stable ; les petits écarts ne le sont pas.** Sur 706 requêtes
  (toutes les images dont la photo n'est pas partagée, au lieu de 202), les méthodes déjà testées
  gardent leur ordre : ResNet50 fine-tuné (0,694), CLIP (0,667), ResNet50, EfficientNet, et loin
  derrière les classiques (0,39 à 0,47). Les modèles récents passent devant (SigLIP 2 0,708, Qwen3-VL
  0,702 ; SigLIP 2 fine-tuné sur les paires photo-texte, 0,713, voir le notebook 3c) ; DINOv2 (0,650)
  se place entre CLIP et ResNet50.
  Mais d'un pli à l'autre, la P@10 sous-catégorie d'une même méthode varie de 0,07 à 0,12 (CLIP :
  de 0,626 à 0,699, écart-type 0,028). Un écart de moins de 0,03 entre deux méthodes ne se lit donc
  pas sur un seul découpage.
- **Le split unique surestimait le fine-tuning.** Avec des plis groupés, le ResNet50 fine-tuné passe
  de 0,738 à 0,694 en sous-catégorie (de 0,701 à 0,667 en P@10 strict) et son exactitude de
  classification de 0,88 à 0,81–0,85 selon le pli. Une partie de l'ancien gain venait de
  quasi-doublons placés des deux côtés d'un découpage aléatoire : c'est la fuite que les groupes
  empêchent. Le gain sur le même réseau non entraîné reste réel (0,637 → 0,694), mais SigLIP 2 fait
  mieux sans aucun entraînement.
- **Micro et macro ne racontent pas la même histoire.** En sous-catégorie, SigLIP 2 obtient 0,708 en
  moyenne sur les requêtes mais 0,397 en moyenne sur les classes : 3 grandes classes (269 requêtes)
  dépassent 0,95 et tirent la moyenne micro vers le haut."""

READ_RARE = """**Lecture.**

- **Les petites classes restent le point faible de toutes les méthodes.** Sur les 21 sous-catégories
  de 10 images ou moins (90 requêtes), la meilleure P@10 est 0,25 (SigLIP 2 fine-tuné) ; la précision
  normalisée, qui retire le plafond, ne dépasse pas 0,49 : même en tenant compte de leur taille, moins
  de la moitié des produits pertinents atteignables arrivent dans le top 10. Les classiques y sont
  proches du hasard (couleur : 0,06).
- **Le fine-tuning profite surtout aux classes déjà bien représentées.** Par rapport au même ResNet50
  non entraîné, il gagne 0,053 de P@10 sur les classes fréquentes (0,977, le meilleur score) et 0,071
  sur les moyennes, mais seulement 0,034 de précision normalisée sur les rares (0,344 → 0,379), où il
  reste derrière CLIP (0,403) et SigLIP 2 (0,463). C'est la conséquence du protocole : les classes de
  moins de 8 images d'entraînement sont fusionnées en `OTHER_<univers>`, le réseau n'apprend donc pas
  à les séparer. Pour les produits sous-représentés, un grand modèle pré-entraîné vaut mieux.
- **DINOv2, moyen en micro, tient bien sur les classes rares** (0,469 normalisée, au niveau de
  SigLIP 2) : appris sans étiquette, il ne favorise aucune classe.
- **Par univers, SKINCARE et JEWELRY sont les plus difficiles** (P@10 sous-catégorie de 0,22 et 0,57
  au mieux). Les pots et flacons de soin se ressemblent d'une sous-catégorie à l'autre, et FACE ou LIPS
  existent aussi en MAKEUP (partie 1) ; les bijoux occupent peu de pixels et seuls 22 % ont une photo.
  WATCHES, aux formes très typées, dépasse 0,85 pour tous les modèles deep."""

SYNTHESIS = """## Synthèse finale : résultats robustes, choix et limites

""" + JUSTIFICATION + """

### Ce que montrent les résultats

- **Deep learning ≫ classique, et l'écart grandit avec la finesse de la tâche.** En univers, HOG
  (0,845) n'est qu'à 0,11 du meilleur modèle : la silhouette suffit à reconnaître des lunettes, une
  montre ou un flacon. En sous-catégorie, l'écart passe à 0,25 (0,461 contre 0,708) : couleur, texture
  et contours ne distinguent pas deux sacs noirs de lignes différentes.
- **Le meilleur descripteur n'est pas le plus spécialisé.** SigLIP 2, pré-entraîné sur des paires
  image-texte et jamais adapté à Chanel, bat le ResNet50 fine-tuné en univers (0,952 contre 0,906) et
  en sous-catégorie (0,708 contre 0,694), et sur les classes rares. L'apprentissage contrastif sur
  des milliards d'images produit des concepts (« sac matelassé », « flacon carré ») plus utiles ici
  que 720 images étiquetées.
- **Le déséquilibre change la lecture.** La moyenne macro en sous-catégorie (0,17 à 0,40) est
  environ deux fois plus basse que la moyenne micro (0,39 à 0,71) : les bons scores viennent des
  grandes classes. Sur les classes de 10 images ou moins, aucune méthode n'atteint 0,5 en précision
  normalisée.
- **Un seul découpage aurait induit en erreur** sur l'ampleur du fine-tuning (0,738 annoncé, 0,694 en
  validation croisée) et sur les écarts de moins de 0,03.

### Limites

- **Pertinence approchée** par la catégorie : deux produits de la même sous-catégorie ne sont pas
  forcément similaires (un sac du soir et un cabas). La « ligne de produit » (partie 3 bis) affine
  la mesure, sans remplacer un jugement humain.
- **Galerie non représentative** : 37 % des produits n'ont pas de photo, surtout les bijoux et
  montres, et le manque n'est pas aléatoire (partie 1, section 1.4). Les scores valent pour la
  galerie image, dominée par FASHION (53 %).
- **Peu de requêtes par petite classe** : 90 requêtes pour 21 classes rares ; les moyennes par classe
  y restent bruitées.
- **Photos de défilé** : 174 vêtements partagent une photo ; ils ne servent pas de requête, et la
  recherche par image ne peut pas les distinguer.

### Choix pour la suite

SigLIP 2 devient le descripteur image par défaut : meilleur partout, sans entraînement, et dans un
espace partagé avec un encodeur texte. Le ResNet50 fine-tuné reste utile pour les grandes classes.
Pour les classes rares et les produits sans photo, l'image seule ne suffit pas : la partie 3 bis
mesure ce qu'apporte la fusion avec le texte."""


def cv_claims_cell() -> str:
    return '''# Vérification : chaque chiffre de la section validation croisée et de la synthèse finale
cv_vis = json.loads(Path("artifacts/metrics/cv.json").read_text())["visual"]
V = cv_vis["methods"]
r2 = lambda x: round(x, 2)
r3 = lambda x: round(x, 3)
p = lambda m, lab="category2_code", key="precision@k": r3(V[m][lab][key])
b = lambda m, bin_, key="p_norm": V[m]["category2_code"]["bins"][bin_][key]
classic = ["color_hsv", "lbp", "lbp_fg", "gabor", "hog"]
rng = [max(V[m]["category2_code"]["precision@k_folds"]) - min(V[m]["category2_code"]["precision@k_folds"]) for m in V]
cv_claims = {
    "n requêtes": (cv_vis["n_queries"], 706),
    "siglip2 cat2": (p("siglip2_image"), 0.708), "qwen3vl cat2": (p("qwen3vl_image"), 0.702),
    "ft cat2": (p("resnet50_ft"), 0.694), "clip cat2": (p("clip_vit_b32"), 0.667),
    "resnet50 cat2": (p("resnet50"), 0.637), "dinov2 cat2": (p("dinov2_image"), 0.650),
    "siglip2 fine-tuné cat2": (p("siglip2ft_image"), 0.713),
    "ordre ft > clip > resnet50 > effnet": (sorted(["resnet50_ft", "clip_vit_b32", "resnet50", "efficientnet_b0"],
                                                  key=lambda m: -V[m]["category2_code"]["precision@k"]),
                                           ["resnet50_ft", "clip_vit_b32", "resnet50", "efficientnet_b0"]),
    "classiques cat2 min/max": ((r2(min(V[m]["category2_code"]["precision@k"] for m in classic)),
                                 r2(max(V[m]["category2_code"]["precision@k"] for m in classic))), (0.39, 0.47)),
    "amplitude entre plis min/max": ((r2(min(rng)), r2(max(rng))), (0.07, 0.12)),
    "clip plis min/max/std": ((r3(min(V["clip_vit_b32"]["category2_code"]["precision@k_folds"])),
                               r3(max(V["clip_vit_b32"]["category2_code"]["precision@k_folds"])),
                               r3(V["clip_vit_b32"]["category2_code"]["precision@k_std"])), (0.626, 0.699, 0.028)),
    "ft split unique cat2 / strict": ((r3(report["methods"]["resnet50_ft"]["category2_code"]["precision@k"]),
                                      r3(report["methods"]["resnet50_ft"]["category2_code"]["strict_precision@k"])), (0.738, 0.701)),
    "ft cv strict": (r3(V["resnet50_ft"]["strict"]), 0.667),
    "ft exactitude plis min/max": ((r2(min(V["resnet50_ft"]["fold_test_acc"])), r2(max(V["resnet50_ft"]["fold_test_acc"]))), (0.81, 0.85)),
    "siglip2 macro cat2": (p("siglip2_image", key="macro_precision@k"), 0.397),
    "fréquentes : classes, requêtes": ((b("siglip2_image", "fréquente", "n_classes"), b("siglip2_image", "fréquente", "n_queries")), (3, 269)),
    "rares : classes, requêtes": ((b("siglip2_image", "rare", "n_classes"), b("siglip2_image", "rare", "n_queries")), (21, 90)),
    "meilleure P@10 rare": ((max(V, key=lambda m: b(m, "rare", "precision@k")), r2(max(b(m, "rare", "precision@k") for m in V))), ("siglip2ft_image", 0.25)),
    "max normalisée rare": (r2(max(b(m, "rare") for m in V)), 0.49),
    "couleur P@10 rare": (r2(b("color_hsv", "rare", "precision@k")), 0.06),
    "ft fréquente": (r3(b("resnet50_ft", "fréquente", "precision@k")), 0.977),
    "normalisée rare ft / clip / siglip2 / dinov2": ((r3(b("resnet50_ft", "rare")), r3(b("clip_vit_b32", "rare")),
                                                    r3(b("siglip2_image", "rare")), r3(b("dinov2_image", "rare"))), (0.379, 0.403, 0.463, 0.469)),
    "gain ft vs resnet50 : fréquente, moyenne (P@10), rare (normalisée)":
        ((r3(b("resnet50_ft", "fréquente", "precision@k") - b("resnet50", "fréquente", "precision@k")),
          r3(b("resnet50_ft", "moyenne", "precision@k") - b("resnet50", "moyenne", "precision@k")),
          r3(b("resnet50_ft", "rare") - b("resnet50", "rare"))), (0.053, 0.071, 0.034)),
    "resnet50 normalisée rare": (r3(b("resnet50", "rare")), 0.344),
    "SKINCARE / JEWELRY max": ((r2(max(V[m]["category2_code"]["by_category1"]["SKINCARE"]["precision@k"] for m in V)),
                                r2(max(V[m]["category2_code"]["by_category1"]["JEWELRY"]["precision@k"] for m in V))), (0.22, 0.57)),
    "WATCHES deep min > 0.85": (min(V[m]["category2_code"]["by_category1"]["WATCHES"]["precision@k"]
                                    for m in V if m not in classic) > 0.85, True),
    "hog cat1 / siglip2 cat1 / ft cat1": ((p("hog", "category1_code"), p("siglip2_image", "category1_code"),
                                          p("resnet50_ft", "category1_code")), (0.845, 0.952, 0.906)),
    "hog cat2": (p("hog"), 0.461),
    "écart hog-meilleur cat1 / cat2": ((r2(V["siglip2_image"]["category1_code"]["precision@k"] - V["hog"]["category1_code"]["precision@k"]),
                                       r2(V["siglip2_image"]["category2_code"]["precision@k"] - V["hog"]["category2_code"]["precision@k"])), (0.11, 0.25)),
    "macro cat2 min/max": ((r2(min(V[m]["category2_code"]["macro_precision@k"] for m in V)),
                            r2(max(V[m]["category2_code"]["macro_precision@k"] for m in V))), (0.17, 0.40)),
    "micro cat2 min/max": ((r2(min(V[m]["category2_code"]["precision@k"] for m in V)),
                            r2(max(V[m]["category2_code"]["precision@k"] for m in V))), (0.39, 0.71)),
    "siglip2 meilleure normalisée rare que ft": (b("siglip2_image", "rare") > b("resnet50_ft", "rare"), True),
}
bad = {k: (got, want) for k, (got, want) in cv_claims.items() if got != want}
print(f"{len(cv_claims) - len(bad)} / {len(cv_claims)} chiffres vérifiés")
assert not bad, bad'''
