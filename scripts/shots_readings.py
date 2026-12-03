"""Wording of notebook 3c (zero / few-shot, fine-tuned SigLIP 2, photo proxies).
Every number is checked against the metrics files by claims_cell()."""

INTRO = """# Partie 3 ter — Zero-shot, few-shot, CLIP fine-tuné : les classes rares et les produits sans photo

Les parties 1 à 3 ont montré deux faiblesses qui ne viennent pas des méthodes mais des données :
les **classes rares** (26 sous-catégories de 10 produits ou moins) et les **524 produits sans photo**.
Ce notebook teste trois réponses, toutes avec la validation croisée groupée en 5 plis (aucune
information du pli évalué n'est utilisée) :

1. **Zero-shot, one-shot, few-shot** : reconnaître la classe d'un produit (53 classes univers /
   sous-catégorie) avec 0 photo étiquetée (la classe est seulement décrite en mots, Radford et al.,
   2021), 1, 2 ou 5 photos par classe (prototypes, Snell et al., 2017), mots + photos (dans l'esprit
   de Tip-Adapter, Zhang et al., 2022), ou toutes les photos des autres plis (classifieur linéaire).
   Les descriptions des classes ont été écrites une fois, avant toute mesure, à partir des seuls
   noms de classes (`src/evaluation/prompts.py`).
2. **SigLIP 2 fine-tuné** sur les paires (photo, texte du produit) du catalogue, un modèle par pli,
   avec la perte sigmoïde de SigLIP (Zhai et al., 2023). Aucune colonne d'étiquette n'est utilisée :
   le modèle apprend seulement à associer une photo à sa description.
3. **Un substitut pour la photo manquante** : le vecteur texte du produit, placé dans la zone des
   images de l'espace partagé (correction de l'écart de modalité, Liang et al., 2022) puis recalé sur
   l'échelle des scores photo."""

READ_SHOTS = """**Lecture.**

- **Sans aucune photo étiquetée, les mots suffisent à reconnaître beaucoup de produits.** SigLIP 2
  classe 58 % des photos dans la bonne classe sur 53 (CLIP : 52 %) à partir de la seule description
  des classes. Surtout, son exactitude équilibrée (0,574) dépasse celle d'un classifieur entraîné
  sur toutes les photos (0,482) : une description ne dépend pas du nombre d'exemples, donc elle ne
  souffre pas du déséquilibre. Sur les classes rares, 0,606 en zero-shot contre 0,340.
- **Apprendre sur toutes les photos favorise les grandes classes** : le classifieur linéaire atteint
  1,000 sur les classes fréquentes mais 0,340 sur les rares ; pondérer les classes aide (0,489).
- **Peu de photos seules ne suffisent pas.** Avec 5 photos par classe, les prototypes atteignent 0,718
  d'exactitude mais seulement 0,503 d'exactitude équilibrée, sous le zero-shot (0,574).
- **Les mots et quelques photos se complètent.** L'hybride (score zero-shot + score prototype)
  dépasse le zero-shot dès 1 photo (exactitude 0,672) ; avec 2 photos par classe, il obtient 0,653
  sur les classes rares.
- **Le meilleur compromis combine le classifieur et les mots** : linéaire + zero-shot, exactitude
  0,857 (la meilleure) et 0,585 sur les classes rares, contre 0,340 pour le classifieur seul.
- **Sur le texte du produit**, le zero-shot de SigLIP 2 classe 66,5 % des produits (CLIP 45,1 %)."""

READ_FT = """**Lecture.**

- **Entraînement.** 714 à 737 paires par pli, 36 millions de paramètres entraînés sur 375, 6 époques,
  environ 2 minutes par pli ; la perte passe d'environ 2,0 à 0,6.
- **Ce que le fine-tuning améliore : le lien entre photo et texte.** Zero-shot sur les photos :
  exactitude équilibrée 0,574 → 0,624 et classes rares 0,606 → 0,660, les meilleurs scores de ce
  notebook sur ces deux mesures. Zero-shot sur le texte : 0,665 → 0,701.
- **Ce qu'il n'améliore pas : la recherche photo → photo.** P@10 sous-catégorie 0,708 → 0,713, un
  écart très inférieur à la variation entre plis (0,035), et l'univers baisse un peu (0,952 →
  0,942). La fusion avec le texte Qwen3-VL ne progresse pas non plus (0,785 contre 0,789 pour SigLIP 2
  non fine-tuné, notebook 3 bis). L'entraînement apprend la correspondance photo ↔ description, pas
  une similarité visuelle plus fine : il sert les usages qui traversent les modalités (zero-shot,
  substituts de photo), pas la recherche par image pure.
- C'est la comparaison avant / après demandée par le sujet : un gain réel mais ciblé, mesuré sans
  fuite, et non un gain général."""

READ_PROXY = """**Lecture.**

- **Le texte brut ne remplace pas une photo** (0 % de l'écart comblé) : dans l'espace de SigLIP 2, un
  vecteur texte reste loin de tous les vecteurs image (l'écart de modalité), il n'arrive jamais en tête.
- **Corriger l'écart en comble la moitié (49 %)** ; ajouter le recalage des scores, **72 %** : la P@10
  avec substituts (0,702) est presque celle des vraies photos (0,704), et les produits cachés occupent
  24 % des top 10 (ils sont 19 % de la galerie).
- **CLIP ne comble que 28 %** : ses espaces texte et image sont moins bien alignés.
- **Usage réel**, recherche par image sur les 1 428 produits : R-précision 0,504 → 0,534 avec SigLIP 2
  (0,540 avec le modèle fine-tuné) ; les produits sans photo occupent 33 % des top 10 (37 % du
  catalogue) ; montres 0,25 → 0,57, bijoux 0,33 → 0,41. La fusion du notebook 3 bis fait mieux (0,657)
  parce qu'elle utilise aussi le texte de la requête ; le substitut sert quand l'utilisateur n'a qu'une
  photo."""

SYNTHESIS = """## Synthèse

**Ce qui marche.**
- **Le zero-shot est la meilleure réponse au déséquilibre** : décrire une classe en mots ne demande
  aucun exemple, donc les classes rares ne sont pas désavantagées (0,66 d'exactitude sur les classes
  rares avec SigLIP 2 fine-tuné, contre 0,34 pour un classifieur entraîné sur toutes les photos).
- **Mots + photos** : 1 ou 2 photos par classe suffisent, combinées aux mots, pour dépasser le
  zero-shot ; avec toutes les photos, classifieur + zero-shot donne la meilleure exactitude (0,857).
- **Fine-tuner SigLIP 2 sur les paires photo-texte**, sans étiquette, renforce le lien entre les
  modalités : meilleur zero-shot, meilleurs substituts de photo.
- **Les produits sans photo entrent dans la recherche par image** grâce au substitut texte corrigé et
  recalé (72 % de la valeur d'une vraie photo dans la simulation).

**Ce qui ne marche pas, mesuré.** Le fine-tuning n'améliore ni la recherche photo → photo ni la
fusion ; le substitut texte de CLIP reste faible ; le texte brut, sans correction de l'écart de
modalité, est inutilisable.

**Limites.** Les descriptions de classes sont écrites à la main (une fois, avant de mesurer) ; 41 des
53 classes ont des requêtes photo, et les classes rares en ont peu, donc les moyennes par classe sont
bruitées ; la configuration du fine-tuning est fixée a priori, sans recherche d'hyperparamètres ; la
pertinence reste la catégorie."""


def claims_cell() -> str:
    return '''# Vérification : chaque chiffre cité dans ce notebook doit correspondre aux fichiers de métriques
r2 = lambda x: round(x, 2)
r3 = lambda x: round(x, 3)
I = sh["image"]
S, F, C = I["SigLIP 2"], I["SigLIP 2 fine-tuné"], I["CLIP ViT-B/32"]
acc = lambda r, k: r3(r[k]["accuracy"])
bal = lambda r, k: r3(r[k]["balanced_accuracy"])
bin_ = lambda r, k, b: r3(r[k]["bins"][b])
V, T = cv["visual"]["methods"], cv["text"]["variants"]["text_enriched"]
ftj = [json.loads(p.read_text()) for p in sorted(Path("artifacts/modern/cv").glob("siglip2ft_fold*.json"))]
sim, cat = px["simulation"], px["catalogue"]
cv2 = lambda r: r3(r["category2_code"]["precision@k"])
claims = {
    "zero-shot exactitude SigLIP 2 / CLIP": ((r2(S["zero-shot"]["accuracy"]), r2(C["zero-shot"]["accuracy"])), (0.58, 0.52)),
    "équilibrée zero-shot / linéaire": ((bal(S, "zero-shot"), bal(S, "linear")), (0.574, 0.482)),
    "rares zero-shot / linéaire / pondéré": ((bin_(S, "zero-shot", "rare"), bin_(S, "linear", "rare"),
                                             bin_(S, "linear (classes pondérées)", "rare")), (0.606, 0.340, 0.489)),
    "linéaire fréquentes": (bin_(S, "linear", "fréquente"), 1.0),
    "5-shot prototype exactitude / équilibrée": ((acc(S, "5-shot prototype"), bal(S, "5-shot prototype")), (0.718, 0.503)),
    "1-shot hybride exactitude": (acc(S, "1-shot hybride"), 0.672),
    "hybride > zero-shot dès 1 photo": (S["1-shot hybride"]["accuracy"] > S["zero-shot"]["accuracy"], True),
    "2-shot hybride rares": (bin_(S, "2-shot hybride", "rare"), 0.653),
    "linéaire + zero-shot exactitude / rares": ((acc(S, "linear + zero-shot"), bin_(S, "linear + zero-shot", "rare")), (0.857, 0.585)),
    "meilleure exactitude": (r3(max(r[k]["accuracy"] for r in I.values() for k in r)), 0.857),
    "texte zero-shot SigLIP 2 / CLIP / fine-tuné": ((r3(sh["text_zero_shot"]["SigLIP 2"]["accuracy"]),
                                                    r3(sh["text_zero_shot"]["CLIP ViT-B/32"]["accuracy"]),
                                                    r3(sh["text_zero_shot"]["SigLIP 2 fine-tuné"]["accuracy"])), (0.665, 0.451, 0.701)),
    "paires par pli min / max": ((min(j["n_train_pairs"] for j in ftj), max(j["n_train_pairs"] for j in ftj)), (714, 737)),
    "paramètres entraînés": ({j["trainable_millions"] for j in ftj}, {36.0}),
    "époques / minutes par pli": ((ftj[0]["config"]["epochs"], round(np.mean([j["train_seconds"] for j in ftj]) / 60)), (6, 2)),
    "perte début / fin (moyennes)": ((r2(np.mean([j["history"][0]["loss"] for j in ftj])), r2(np.mean([j["history"][-1]["loss"] for j in ftj]))), (2.0, 0.61)),
    "fine-tuné zero-shot équilibrée / rares": ((bal(F, "zero-shot"), bin_(F, "zero-shot", "rare")), (0.624, 0.660)),
    "meilleure équilibrée et rares = fine-tuné zero-shot": ((max(((m, k) for m, r in I.items() for k in r), key=lambda t: I[t[0]][t[1]]["balanced_accuracy"]),
                                                            r3(max(r[k]["bins"]["rare"] for r in I.values() for k in r))),
                                                           (("SigLIP 2 fine-tuné", "zero-shot"), 0.660)),
    "recherche image sous-cat. / univers avant-après": ((cv2(V["siglip2_image"]), cv2(V["siglip2ft_image"]),
                                                        r3(V["siglip2_image"]["category1_code"]["precision@k"]),
                                                        r3(V["siglip2ft_image"]["category1_code"]["precision@k"])), (0.708, 0.713, 0.952, 0.942)),
    "écart-type plis SigLIP 2": (r3(V["siglip2_image"]["category2_code"]["precision@k_std"]), 0.035),
    "fusion fine-tuné / non fine-tuné": ((r3(fu["pairs"]["siglip2ft_image + qwen3vl_text"]["fusion"]["z-score"]["category2_code"]["precision@k"]),
                                          r3(fu["pairs"]["siglip2_image + qwen3vl_text"]["fusion"]["z-score"]["category2_code"]["precision@k"])), (0.785, 0.789)),
    "substitut : écart comblé brut / corrigé / calibré": ((r2(sim["SigLIP 2"]["texte brut"]["gap_closed"]),
                                                          r2(sim["SigLIP 2"]["texte, écart corrigé"]["gap_closed"]),
                                                          r2(sim["SigLIP 2"]["texte, écart corrigé + calibré"]["gap_closed"])), (0.0, 0.49, 0.72)),
    "substitut : P@10 calibré / vraie photo": ((r3(sim["SigLIP 2"]["texte, écart corrigé + calibré"]["precision@k"]),
                                               r3(sim["SigLIP 2"]["vraie photo"]["precision@k"])), (0.702, 0.704)),
    "substitut : part top 10 / galerie": ((r2(sim["SigLIP 2"]["texte, écart corrigé + calibré"]["share_top10_hidden"]),
                                          r2(sim["SigLIP 2"]["share_gallery_hidden"])), (0.24, 0.20)),
    "CLIP écart comblé": (r2(sim["CLIP ViT-B/32"]["texte, écart corrigé + calibré"]["gap_closed"]), 0.28),
    "catalogue R-précision sans / avec / fine-tuné": ((r3(cat["SigLIP 2"]["sans substitut"]["r_prec"]), r3(cat["SigLIP 2"]["avec substitut"]["r_prec"]),
                                                       r3(cat["SigLIP 2 fine-tuné"]["avec substitut"]["r_prec"])), (0.504, 0.534, 0.540)),
    "catalogue part top 10 sans photo": (r2(cat["SigLIP 2"]["avec substitut"]["share_top10_without_photo"]), 0.33),
    "catalogue montres / bijoux": ((r2(cat["SigLIP 2"]["sans substitut"]["by_category1_r_prec"]["WATCHES"]),
                                    r2(cat["SigLIP 2"]["avec substitut"]["by_category1_r_prec"]["WATCHES"]),
                                    r2(cat["SigLIP 2"]["sans substitut"]["by_category1_r_prec"]["JEWELRY"]),
                                    r2(cat["SigLIP 2"]["avec substitut"]["by_category1_r_prec"]["JEWELRY"])), (0.25, 0.57, 0.33, 0.41)),
    "fusion 3 bis (catalogue)": (r3(fu["missing_modality"]["variants"]["fusion, image manquante remplacée par le texte"]["r_prec"]), 0.657),
    "classes avec requêtes photo": (S["zero-shot"]["n_classes"], 41),
}
bad = {k: (got, want) for k, (got, want) in claims.items() if got != want}
print(f"{len(claims) - len(bad)} / {len(claims)} chiffres vérifiés")
assert not bad, bad'''
