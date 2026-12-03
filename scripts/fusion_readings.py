"""Wording of notebook 3b (multimodal fusion); every number is checked
against cv_fusion.json by claims_cell()."""

READ_MAIN = """**Lecture.**

- **La fusion améliore la sous-catégorie pour les six paires, et le gain est significatif.** Gain de
  la fusion z-score sur la meilleure modalité seule, en P@10 sous-catégorie : +0,013 pour HOG +
  TF-IDF, +0,077 pour CLIP image + CLIP texte, +0,065 pour ResNet50 fine-tuné + FastText, +0,033 pour
  SigLIP 2 + FastText, +0,019 pour SigLIP 2 + Qwen3-VL texte et +0,015 avec SigLIP 2 fine-tuné
  (notebook 3c) ; aucun intervalle ne contient 0. Le
  meilleur système produit → produit est SigLIP 2 + Qwen3-VL texte (0,789), au-dessus du meilleur
  texte seul (0,770) et de la meilleure image seule (0,704) ; en macro, il passe de 0,440 à 0,458.
- **En univers, peu de marge** : les modalités seules (HOG mis à part) sont déjà entre 0,89 et
  0,97 ; les gains vont de 0,003 à 0,026 et ne sont pas tous significatifs.
- **En ligne de produit, la fusion n'aide pas toujours.** Pour la meilleure paire, elle fait moins
  bien que le texte seul (−0,016, significatif ; pour CLIP, −0,009 n'est pas significatif) : le nom
  identifie la ligne (« coco crush »), tandis que l'image ajoute des produits de la même catégorie
  mais d'une autre ligne. Le
  poids α est choisi sur les catégories ; une recommandation « même ligne » demanderait de donner
  plus de poids au texte. Pour SigLIP 2 + FastText, la fusion aide aussi la ligne (+0,013).
- **Fusion précoce ou tardive : même résultat une fois α réglé.** Somme brute (équivalente à la
  concaténation) et z-score diffèrent de 0,003 au plus. La fusion par rang (RRF), sans poids, perd
  quand une modalité est nettement plus faible : −0,049 pour HOG + TF-IDF, parce qu'elle donne autant
  de voix à HOG qu'au texte. Le poids compte plus que la manière de combiner.
- **Le réglage est stable** : d'un pli à l'autre, α varie de 0,2 au plus. Ce n'est pas un artefact
  d'un découpage."""

READ_COMPLEMENT = """**Lecture.** Le gain dépend de la **complémentarité** des modalités, pas de leur force. Pour
CLIP, l'image l'emporte sur 29 % des requêtes et le texte sur 36 % : leurs erreurs ne se recouvrent
pas, et la fusion comble 93 % de l'écart entre la meilleure modalité et l'oracle (0,754 pour un oracle
à 0,760 ; l'oracle choisit après coup la meilleure modalité pour chaque requête, c'est donc une borne
haute optimiste). Pour HOG + TF-IDF, le texte gagne sur 68 % des requêtes et l'image sur 13 % seulement : il
reste peu à prendre à l'image, et le gain est faible (+0,013) même si la fusion comble 49 % d'un petit
écart. Pour SigLIP 2 + Qwen3-VL texte, le texte gagne 39 % des requêtes contre 21 % : 45 % de l'écart
est comblé. Les courbes le confirment : pour chaque paire, la P@10 est maximale pour un α intermédiaire,
jamais pour une modalité seule."""

READ_WHERE = """**Lecture.** Pour la paire CLIP, le gain est le plus fort sur les classes moyennes (+0,114) et
rares (+0,066), plus faible sur les fréquentes (+0,033), déjà au-dessus de 0,95. Même tendance pour
ResNet50 fine-tuné + FastText (+0,108 et +0,044, contre +0,017). **La fusion aide donc d'abord les
produits sous-représentés** : quand une modalité manque d'exemples proches, l'autre en apporte.
Exception : HOG + TF-IDF, sans effet sur les rares (−0,010, intervalle contenant 0), car HOG y est
presque aléatoire. Par univers (paire CLIP), le gain est le plus fort pour WATCHES (+0,160), MAKEUP
(+0,102) et FASHION (+0,100) ; il est nul pour FRAGRANCE."""

READ_LEARNED = """**Lecture.**

- **La porte ne fait pas mieux qu'un poids fixe** : 0,755 contre 0,754 pour CLIP, 0,789 contre 0,789
  pour SigLIP 2 + Qwen3-VL texte, écarts non significatifs. Pourtant l'oracle (0,811) montre qu'il
  reste de la marge : choisir la bonne modalité requête par requête rapporterait 0,022. Les
  statistiques des scores (hauteur et séparation des premiers résultats) ne disent pas quelle
  modalité aura raison : il faudrait d'autres indices, ou bien plus de requêtes pour les apprendre.
- **L'autoencodeur fait moins bien que la fusion tardive** : son code commun obtient une R-précision de
  0,618 contre 0,658 (−0,040, significatif). Environ 1 100 produits par pli ne suffisent pas à
  apprendre un espace commun aussi bon que deux encodeurs pré-entraînés sur des milliards d'exemples.
- **Sa traduction texte → image donne un substitut de photo** (R-précision 0,533 en recherche par
  image seule), au niveau du substitut par correction de l'écart de modalité (0,534, notebook 3c), qui
  ne demande aucun apprentissage.
- **Conclusion pour ce catalogue** : avec des encodeurs pré-entraînés déjà alignés, une fusion tardive
  simple, dont le seul poids est réglé sur les autres plis, reste la meilleure. Les fusions apprises
  du cours deviennent utiles quand les données d'entraînement sont nombreuses."""

READ_JOINT = """**Lecture.** Le vecteur unique de Qwen3-VL fait **moins bien que son propre texte seul** : 0,747
contre 0,770 en sous-catégorie (−0,023, significatif), et nettement moins en ligne de produit (0,229
contre 0,334). Encoder la photo avec le nom dilue l'information la plus précise, le nom. La fusion
tardive avec un poids choisi sur les données (SigLIP 2 + Qwen3-VL texte, 0,789) fait mieux : régler la
part de chaque modalité compte plus que les fusionner dans le modèle. Le vecteur unique reste utile
quand le texte n'est qu'un court complément d'une photo (« rose ») : c'est le cas de la recherche
combinée de la plateforme, où il a été retenu."""

READ_MISSING = """**Lecture.** Un détail de calcul compte ici : un produit avec photo reçoit la moyenne de deux
scores standardisés, moins dispersée qu'un score seul ; comparé tel quel, un produit sans photo (score
texte seul) atteindrait plus souvent les extrêmes et serait favorisé. Le score fusionné des produits
avec photo est donc recalé sur la moyenne et la dispersion de leur score texte, et α est celui choisi
sans le pli de la requête.

- Sur le catalogue entier, l'image seule ne peut recommander aucun des 524 produits sans photo : sa
  R-précision tombe à 0,504. La fusion atteint 0,657, au-dessus du texte seul (0,631), avec 28 % de
  produits sans photo dans ses top 10 (37 % de la galerie).
- **Le gain n'est pas qu'une question de couverture** : mesurée sur la seule galerie avec photo, là
  où l'image peut tout classer, la R-précision de la fusion (0,691) dépasse aussi le texte (0,657) et
  l'image (0,593).
- Le gain sur l'image seule est le plus fort là où les photos manquent le plus : JEWELRY 0,33 → 0,53
  et WATCHES 0,25 → 0,77.

C'est la réponse aux données manquantes de la partie 1 : la fusion rend tout le catalogue accessible
et classe mieux, y compris les produits qui ont une photo."""

SYNTHESIS = """## Synthèse

**Ce que la fusion apporte, chiffré sans fuite (validation croisée groupée, α choisi hors du pli).**
- Un gain significatif en sous-catégorie pour toutes les paires testées, de +0,013 à +0,077. Le
  meilleur système produit → produit fusionne SigLIP 2 et Qwen3-VL texte (P@10 0,789).
- Un gain plus fort sur les classes moyennes et rares que sur les fréquentes : la fusion compense
  le déséquilibre mis en évidence dans la partie 1.
- L'accès aux 524 produits sans photo, avec un gain de R-précision sur l'image seule de 0,15 en
  moyenne et jusqu'à 0,52 pour les montres, et un meilleur classement que chaque modalité même sur
  les seuls produits avec photo.

**Ce qui détermine le gain.** La complémentarité des erreurs (requêtes où l'image gagne et d'autres
où le texte gagne) plutôt que la force de chaque modalité ; et le poids, qui doit être réglé sur les
données : sans poids, RRF peut faire moins bien qu'une modalité seule.

**Limites.** La pertinence reste la catégorie ; en ligne de produit, la fusion réglée pour la
catégorie ne bat pas toujours le texte seul. Les intervalles ré-échantillonnent des groupes entiers
de quasi-doublons, mais les produits d'une même ligne restent corrélés. Pour le ResNet50 fine-tuné, le
poids α d'un pli est choisi sur des requêtes notées par des modèles qui ont vu ce pli (un seul
nombre, effet négligeable). Le remplacement du score image manquant par le score texte recalé est
volontairement simple ; un poids propre aux produits sans photo, ou un modèle appris pour
prédire le vecteur image depuis le texte, sont des pistes non testées. Les requêtes sont des produits
du catalogue, pas des requêtes d'utilisateurs."""


def claims_cell() -> str:
    return '''# Vérification : chaque chiffre cité dans ce notebook doit correspondre à cv_fusion.json
r2 = lambda x: round(x, 2)
r3 = lambda x: round(x, 3)
z = lambda pair: P[pair]["fusion"]["z-score"]
g = lambda pair, lab="category2_code", name="z-score": P[pair]["fusion"][name]["vs_best_single"][lab]
pairs = list(P)
best = "siglip2_image + qwen3vl_text"
alpha_span = max(max(s["alpha_per_fold"].values()) - min(s["alpha_per_fold"].values())
                 for r in P.values() for n, s in r["fusion"].items() if "alpha_per_fold" in s)
mm = fu["missing_modality"]["variants"]
img, txt, fus = mm["image seule (904 produits)"], mm["texte seul"], mm["fusion, image manquante remplacée par le texte"]
jq = fu["joint_qwen3vl"]
claims = {
    "gains z-score cat2": (tuple(r3(g(p)["gain"]) for p in pairs), (0.013, 0.077, 0.065, 0.033, 0.019, 0.015)),
    "porte : CLIP fixe / porte, SigLIP fixe / porte / oracle": ((r3(lf["gated"]["clip_vit_b32 + clip_text"]["category2_code"]["alpha fixe"]),
        r3(lf["gated"]["clip_vit_b32 + clip_text"]["category2_code"]["porte (gated)"]),
        r3(lf["gated"]["siglip2_image + qwen3vl_text"]["category2_code"]["alpha fixe"]),
        r3(lf["gated"]["siglip2_image + qwen3vl_text"]["category2_code"]["porte (gated)"]),
        r3(lf["gated"]["siglip2_image + qwen3vl_text"]["category2_code"]["oracle"])), (0.754, 0.755, 0.789, 0.789, 0.811)),
    "porte non significative": (any(r["category2_code"]["gated_vs_fixed"]["significant"] for r in lf["gated"].values()), False),
    "autoencodeur : code / référence / écart": ((r3(lf["autoencoder"]["code joint de l'autoencodeur"]["r_prec"]),
        r3(lf["autoencoder"]["fusion tardive z-score (référence)"]["r_prec"]),
        r3(lf["autoencoder"]["code joint de l'autoencodeur"]["vs_late_r_prec"]["gain"]),
        lf["autoencoder"]["code joint de l'autoencodeur"]["vs_late_r_prec"]["significant"]), (0.618, 0.658, -0.040, True)),
    "autoencodeur : traduction": (r3(lf["autoencoder"]["image seule, photo manquante traduite du texte"]["r_prec"]), 0.533),
    "tous significatifs cat2": (all(g(p)["ci95"][0] > 0 for p in pairs), True),
    "meilleure paire / texte / image": ((r3(z(best)["category2_code"]["precision@k"]),
                                         r3(P[best]["single"]["texte"]["category2_code"]["precision@k"]),
                                         r3(P[best]["single"]["image"]["category2_code"]["precision@k"])), (0.789, 0.770, 0.704)),
    "meilleure paire = max z-score": (max(pairs, key=lambda p: z(p)["category2_code"]["precision@k"]), best),
    "macro texte -> fusion": ((r3(P[best]["single"]["texte"]["category2_code"]["macro_precision@k"]),
                               r3(z(best)["category2_code"]["macro_precision@k"])), (0.440, 0.458)),
    "univers seules min/max (sans HOG)": ((r2(min(s["category1_code"]["precision@k"] for r in P.values() for s in r["single"].values()
                                               if s is not P["hog + tfidf_char"]["single"]["image"])),
                                           r2(max(s["category1_code"]["precision@k"] for r in P.values() for s in r["single"].values()))),
                                          (0.89, 0.97)),
    "gains univers min/max": ((r3(min(g(p, "category1_code")["gain"] for p in pairs)),
                               r3(max(g(p, "category1_code")["gain"] for p in pairs))), (0.003, 0.026)),
    "univers pas tous significatifs": (all(g(p, "category1_code")["significant"] for p in pairs), False),
    "ligne clip / meilleure / siglip2+fasttext": ((r3(g("clip_vit_b32 + clip_text", "line")["gain"]), r3(g(best, "line")["gain"]),
                                                  r3(g("siglip2_image + fasttext", "line")["gain"])), (-0.009, -0.016, 0.013)),
    "ligne significatif clip / meilleure": ((g("clip_vit_b32 + clip_text", "line")["significant"], g(best, "line")["significant"]), (False, True)),
    "brute vs z-score max écart cat2": (r3(max(abs(P[p]["fusion"]["somme brute (= concaténation)"]["category2_code"]["precision@k"]
                                                - z(p)["category2_code"]["precision@k"]) for p in pairs)), 0.003),
    "RRF hog": (r3(g("hog + tfidf_char", name="RRF")["gain"]), -0.049),
    "amplitude alpha": (r2(alpha_span), 0.2),
    "clip complémentarité": ((r2(P["clip_vit_b32 + clip_text"]["complementarity"]["category2_code"]["image_better"]),
                              r2(P["clip_vit_b32 + clip_text"]["complementarity"]["category2_code"]["text_better"]),
                              r2(g("clip_vit_b32 + clip_text")["share_of_oracle_gap"]),
                              r3(P["clip_vit_b32 + clip_text"]["complementarity"]["category2_code"]["oracle"]),
                              r3(z("clip_vit_b32 + clip_text")["category2_code"]["precision@k"])), (0.29, 0.36, 0.93, 0.760, 0.754)),
    "hog complémentarité": ((r2(P["hog + tfidf_char"]["complementarity"]["category2_code"]["text_better"]),
                             r2(P["hog + tfidf_char"]["complementarity"]["category2_code"]["image_better"]),
                             r2(g("hog + tfidf_char")["share_of_oracle_gap"])), (0.68, 0.13, 0.49)),
    "meilleure complémentarité": ((r2(P[best]["complementarity"]["category2_code"]["text_better"]),
                                   r2(P[best]["complementarity"]["category2_code"]["image_better"]),
                                   r2(g(best)["share_of_oracle_gap"])), (0.39, 0.21, 0.45)),
    "max intérieur des courbes": (all(0 < int(np.argmax(r["fusion"]["z-score"]["curve_all_queries"]["category2_code"])) < 10
                                      for r in P.values()), True),
    "clip gains par classe": (tuple(r3(P["clip_vit_b32 + clip_text"]["gain_by_bin"][k]["gain"]) for k in ("moyenne", "rare", "fréquente")),
                              (0.114, 0.066, 0.033)),
    "clip fréquentes > 0.95": (P["clip_vit_b32 + clip_text"]["single"]["image"]["category2_code"]["bins"]["fréquente"] > 0.95, True),
    "ft gains par classe": (tuple(r3(P["resnet50_ft + fasttext"]["gain_by_bin"][k]["gain"]) for k in ("moyenne", "rare", "fréquente")),
                            (0.108, 0.044, 0.017)),
    "hog rare": ((r3(P["hog + tfidf_char"]["gain_by_bin"]["rare"]["gain"]), P["hog + tfidf_char"]["gain_by_bin"]["rare"]["significant"]),
                 (-0.010, False)),
    "clip par univers": (tuple(r3(P["clip_vit_b32 + clip_text"]["gain_by_category1"][c]["gain"]) for c in ("WATCHES", "MAKEUP", "FASHION", "FRAGRANCE")),
                         (0.160, 0.102, 0.100, 0.0)),
    "joint / texte / gain": ((r3(jq["photo + texte (un vecteur)"]["category2_code"]["precision@k"]),
                              r3(jq["texte"]["category2_code"]["precision@k"]),
                              r3(jq["photo + texte (un vecteur)"]["vs_best_single"]["category2_code"]["gain"]),
                              jq["photo + texte (un vecteur)"]["vs_best_single"]["category2_code"]["significant"]), (0.747, 0.770, -0.023, True)),
    "joint ligne / texte ligne": ((r3(jq["photo + texte (un vecteur)"]["line"]["precision@k"]), r3(jq["texte"]["line"]["precision@k"])), (0.229, 0.334)),
    "manquant : sans photo": (fu["missing_modality"]["n_without_photo"], 524),
    "manquant : R-précision image / texte / fusion": ((r3(img["r_prec"]), r3(txt["r_prec"]), r3(fus["r_prec"])), (0.504, 0.631, 0.657)),
    "manquant : galerie photo image / texte / fusion": ((r3(img["r_prec_photo_gallery"]), r3(txt["r_prec_photo_gallery"]),
                                                       r3(fus["r_prec_photo_gallery"])), (0.593, 0.657, 0.691)),
    "manquant : part du top 10 sans photo / de la galerie": ((r2(fus["share_top10_without_photo"]),
                                                             r2(fu["missing_modality"]["share_gallery_without_photo"])), (0.28, 0.37)),
    "manquant : JEWELRY / WATCHES": ((r2(img["by_category1_r_prec"]["JEWELRY"]), r2(fus["by_category1_r_prec"]["JEWELRY"]),
                                      r2(img["by_category1_r_prec"]["WATCHES"]), r2(fus["by_category1_r_prec"]["WATCHES"])), (0.33, 0.53, 0.25, 0.77)),
    "manquant : gain moyen / max par univers": ((r2(fus["r_prec"] - img["r_prec"]),
                                                 r2(max(fus["by_category1_r_prec"][c] - img["by_category1_r_prec"][c] for c in img["by_category1_r_prec"]))),
                                                (0.15, 0.52)),
}
bad = {k: (got, want) for k, (got, want) in claims.items() if got != want}
print(f"{len(claims) - len(bad)} / {len(claims)} chiffres vérifiés")
assert not bad, bad'''
