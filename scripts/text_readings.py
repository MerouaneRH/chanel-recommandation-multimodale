"""Wording of the cross-validation section and of the final synthesis of
notebook 3. The numbers are checked against cv.json by CV_CLAIMS."""

JUSTIFICATION = """### Justification des choix méthodologiques

- **Deux textes (D2).** Le titre seul décrit la matière et la couleur (« genarbtes kalbsleder & goldfarbenes metall, schwarz ») ; le
  nom tiré de l'URL dit ce qu'est le produit (« klassische maxi handtasche »). Les comparer sépare l'apport
  de la méthode de celui de l'information disponible.
- **Méthodes sparse.** Le sac de mots sert de référence. TF-IDF pondère les mots rares, qui
  distinguent les produits ; les bigrammes captent « 18 karat ». Les n-grammes de caractères (3 à 5)
  répondent à une particularité de l'allemand : les mots composés (« kalbsleder », « lammleder »)
  partagent leurs morceaux (« leder ») sans partager le mot.
- **FastText entraîné sur le corpus.** Les vecteurs de mots génériques ignorent les noms de
  produits Chanel ; FastText apprend sur 1 331 textes et compose un mot inconnu à partir de ses
  sous-mots (Bojanowski et al., 2017), utile pour les mots composés et les fautes.
- **Transformers.** SBERT multilingue est entraîné pour la similarité de phrases (Reimers et
  Gurevych, 2019) ; BERT multilingue moyenné sert de témoin (un modèle de langue non entraîné pour la
  similarité) ; CLIP texte partage son espace avec CLIP image, ce qui rend la fusion directe. Les
  modèles récents (Qwen3-Embedding, Qwen3-VL) testent ce que gagne un encodeur multilingue de 2025-2026.
- **Corpus dédoublonné.** 562 titres répètent un autre titre : les modèles sont ajustés sur les
  textes uniques, pour que les doublons ne faussent ni les IDF ni l'apprentissage de FastText.
- **Exclusion des textes identiques.** Deux produits au texte identique ont le même vecteur : les
  laisser dans les résultats avantagerait toutes les méthodes de la même façon et masquerait leurs
  différences. La variante « avec doublons » (première analyse) vérifie que les conclusions n'en
  dépendent pas.
- **Requêtes libres.** 28 requêtes écrites à la main, en allemand, français et anglais, mesurent ce
  que la recherche produit → produit ne voit pas : la langue de l'utilisateur et un vocabulaire
  absent du catalogue."""

READ_CV = """**Lecture.**

- **Les modèles récents se détachent ; les autres sont à égalité.** Sur 1 382 requêtes (au lieu de
  415), Qwen3-VL texte (0,767 en sous-catégorie) et SigLIP 2 texte (0,751) devancent nettement le
  reste. Entre CLIP texte (0,702), TF-IDF caractères (0,696), TF-IDF mots (0,694) et FastText
  (0,690), l'écart (0,012 au plus) est inférieur à la variation d'un pli à l'autre (écart-type jusqu'à
  0,023) : ces quatre méthodes ne se départagent pas. Le split unique les classait (CLIP 0,725,
  FastText et TF-IDF mots 0,716) sur des écarts qui ne résistent pas à la validation croisée.
- **Le texte varie moins que l'image d'un pli à l'autre** (écart-type de 0,004 à 0,024 en
  sous-catégorie, contre 0,028 à 0,042 pour l'image) : deux fois plus de requêtes, et un nom de
  produit souvent très informatif.
- **FastText structure le mieux l'univers entier.** Sa R-précision en univers (0,814) est de loin la
  meilleure (0,52 à 0,70 pour les autres) : au-delà du top 10, il range presque tout l'univers avant
  les autres produits. C'est cohérent avec sa silhouette, la meilleure de la première analyse.
- **Le texte enrichi reste décisif** : sur le titre seul, la P@10 macro en sous-catégorie va de 0,21
  à 0,25 ; avec le nom du produit, de 0,33 à 0,41."""

READ_RARE = """**Lecture.**

- **Les 26 sous-catégories de 10 produits ou moins (114 requêtes) restent difficiles** : P@10 de 0,11
  à 0,18, précision normalisée de 0,26 à 0,38. La moyenne macro (0,33 à 0,41) est environ deux fois
  plus basse que la moyenne micro.
- **Sur les classes rares, les mots exacts comptent.** TF-IDF caractères (0,331 normalisée) y dépasse
  FastText (0,287) et CLIP texte (0,257), alors que les trois sont à égalité en micro. Une petite
  classe se reconnaît souvent à un mot rare (un nom de collection) ; TF-IDF lui donne un poids fort,
  alors que la moyenne de vecteurs de FastText ou l'encodage de CLIP le noient dans le reste de la
  phrase. Qwen3-VL texte reste le meilleur (0,381).
- **Par univers, SKINCARE (0,23 à 0,32) et JEWELRY (0,52 à 0,61) sont les plus difficiles**, comme
  pour l'image. En bijouterie, le même titre (« 18 karat weißgold, diamanten ») décrit une bague, des
  boucles d'oreilles ou un collier : seul le nom les sépare. EYEWEAR est le plus facile (jusqu'à
  0,96)."""

READ_INDUCTIVE = """**Lecture.** BoW et TF-IDF ne bougent pas (écart de 0,004 au plus en sous-catégorie) : l'IDF
d'un mot change à peine quand on retire un cinquième des textes. FastText perd 0,014 en
sous-catégorie (0,690 → 0,676) et passe derrière le sac de mots (0,684) ; en univers il reste devant
les méthodes de 2021 (0,971). Il profite donc un peu d'avoir vu les mots des requêtes pendant son
apprentissage. Pour un catalogue fermé, connu d'avance, l'ajustement sur tout le catalogue est
légitime ; pour des produits nouveaux, c'est la version inductive qu'il faut retenir."""

SYNTHESIS = """## Synthèse finale : résultats robustes, choix et limites

""" + JUSTIFICATION + """

### Ce que montrent les résultats

- **L'information disponible compte plus que la méthode.** Ajouter le nom du produit au titre
  améliore toutes les méthodes, et plus que l'écart entre les méthodes de 2021 entre elles. Sur le
  catalogue, un modèle entraîné sur 1 331 textes (FastText, TF-IDF) vaut un Transformer
  pré-entraîné de la même époque.
- **Les encodeurs récents changent la donne** : Qwen3-VL texte gagne 0,065 de P@10 en sous-catégorie
  sur CLIP texte (0,767 contre 0,702) et améliore les classes rares. Sur les requêtes libres
  multilingues (première analyse et vague 3), l'écart est encore plus grand, surtout en français.
- **Les méthodes corpus résistent mieux aux requêtes courtes** ; les Transformers, qui s'appuient sur
  le contexte de la phrase, perdent beaucoup quand la requête se réduit à deux mots (première
  analyse).
- **Le déséquilibre pèse autant qu'en image** : macro environ moitié du micro, classes rares à moins
  de 0,4 en précision normalisée.

### Limites

- **Pertinence approchée** par la catégorie, et requêtes libres peu nombreuses (28, écrites pour le
  projet) : ordre de grandeur, pas mesure fine.
- **Taxonomie bruitée** : FACE et LIPS existent en MAKEUP et en SKINCARE, ce qui plafonne SKINCARE
  quelle que soit la méthode.
- **Ajustement transductif** des méthodes corpus : sans effet pour TF-IDF et BoW, léger avantage
  (0,014) pour FastText.
- **46 produits sans titre** (ni photo) : seule l'URL les décrit.

### Choix pour la suite

Qwen3-VL texte devient l'encodeur texte par défaut. TF-IDF caractères reste un bon second choix,
léger et explicable, en particulier pour les classes rares. Le texte couvre tout le catalogue : il
est la base de la fusion avec l'image (partie 3 bis)."""


def cv_claims_cell() -> str:
    return '''# Vérification : chaque chiffre de la section validation croisée et de la synthèse finale
cvt = json.loads(Path("artifacts/metrics/cv.json").read_text())["text"]
E = {m: r for m, r in cvt["variants"]["text_enriched"].items() if not m.endswith("_inductive")}
TC = cvt["variants"]["title_clean"]
I = cvt["variants"]["text_enriched"]
cvv = json.loads(Path("artifacts/metrics/cv.json").read_text())["visual"]["methods"]
r2 = lambda x: round(x, 2)
r3 = lambda x: round(x, 3)
p = lambda m, lab="category2_code", key="precision@k": r3(E[m][lab][key])
b = lambda m, bin_, key="p_norm": E[m]["category2_code"]["bins"][bin_][key]
four = ["clip_text", "tfidf_char", "tfidf_word", "fasttext"]
single = lambda m: r3(report["methods"][f"{m}|text_enriched"]["category2_code"]["precision@k"])
others = [m for m in E if m != "fasttext"]
cv_claims = {
    "n requêtes": (cvt["n_queries"], 1382),
    "qwen3vl / siglip2 / clip / tfidf_char / tfidf_word / fasttext cat2":
        (tuple(p(m) for m in ["qwen3vl_text", "siglip2_text", "clip_text", "tfidf_char", "tfidf_word", "fasttext"]),
         (0.767, 0.751, 0.702, 0.696, 0.694, 0.690)),
    "écart max entre les quatre": (r3(max(E[m]["category2_code"]["precision@k"] for m in four)
                                     - min(E[m]["category2_code"]["precision@k"] for m in four)), 0.012),
    "std max des quatre": (r3(max(E[m]["category2_code"]["precision@k_std"] for m in four)), 0.023),
    "split unique clip / fasttext / tfidf_word": ((single("clip_text"), single("fasttext"), single("tfidf_word")), (0.725, 0.716, 0.716)),
    "std texte min/max": ((r3(min(E[m]["category2_code"]["precision@k_std"] for m in E)),
                           r3(max(E[m]["category2_code"]["precision@k_std"] for m in E))), (0.004, 0.024)),
    "std image min/max": ((r3(min(cvv[m]["category2_code"]["precision@k_std"] for m in cvv)),
                           r3(max(cvv[m]["category2_code"]["precision@k_std"] for m in cvv))), (0.028, 0.042)),
    "fasttext R-précision univers": (p("fasttext", "category1_code", "r_prec"), 0.814),
    "autres R-précision univers min/max": ((r2(min(E[m]["category1_code"]["r_prec"] for m in others)),
                                           r2(max(E[m]["category1_code"]["r_prec"] for m in others))), (0.52, 0.70)),
    "macro titre seul min/max": ((r2(min(r["category2_code"]["macro_precision@k"] for r in TC.values())),
                                  r2(max(r["category2_code"]["macro_precision@k"] for r in TC.values()))), (0.21, 0.25)),
    "macro texte enrichi min/max": ((r2(min(E[m]["category2_code"]["macro_precision@k"] for m in E)),
                                     r2(max(E[m]["category2_code"]["macro_precision@k"] for m in E))), (0.33, 0.41)),
    "rares : classes, requêtes": ((b("fasttext", "rare", "n_classes"), b("fasttext", "rare", "n_queries")), (26, 114)),
    "rares P@10 min/max": ((r2(min(b(m, "rare", "precision@k") for m in E)), r2(max(b(m, "rare", "precision@k") for m in E))), (0.11, 0.18)),
    "rares normalisée min/max": ((r2(min(b(m, "rare") for m in E)), r2(max(b(m, "rare") for m in E))), (0.26, 0.38)),
    "rares normalisée tfidf_char / fasttext / clip / qwen3vl": ((r3(b("tfidf_char", "rare")), r3(b("fasttext", "rare")),
                                                                r3(b("clip_text", "rare")), r3(b("qwen3vl_text", "rare"))),
                                                               (0.331, 0.287, 0.257, 0.381)),
    "SKINCARE min/max": ((r2(min(E[m]["category2_code"]["by_category1"]["SKINCARE"]["precision@k"] for m in E)),
                          r2(max(E[m]["category2_code"]["by_category1"]["SKINCARE"]["precision@k"] for m in E))), (0.23, 0.32)),
    "JEWELRY min/max": ((r2(min(E[m]["category2_code"]["by_category1"]["JEWELRY"]["precision@k"] for m in E)),
                         r2(max(E[m]["category2_code"]["by_category1"]["JEWELRY"]["precision@k"] for m in E))), (0.52, 0.61)),
    "EYEWEAR max": (r2(max(E[m]["category2_code"]["by_category1"]["EYEWEAR"]["precision@k"] for m in E)), 0.96),
    "inductif : écart max BoW/TF-IDF": (r3(max(abs(I[m]["category2_code"]["precision@k"] - I[m + "_inductive"]["category2_code"]["precision@k"])
                                              for m in ["bow", "tfidf_word", "tfidf_char"])), 0.004),
    "inductif fasttext cat2 / écart / bow": ((r3(I["fasttext_inductive"]["category2_code"]["precision@k"]),
                                              r3(I["fasttext"]["category2_code"]["precision@k"] - I["fasttext_inductive"]["category2_code"]["precision@k"]),
                                              p("bow")), (0.676, 0.014, 0.684)),
    "inductif fasttext cat1 devant 2021": (r3(I["fasttext_inductive"]["category1_code"]["precision@k"]) > max(
        p(m, "category1_code") for m in ["bow", "tfidf_word", "tfidf_char", "sbert_multilingual", "mbert_mean", "clip_text"]), True),
    "inductif fasttext cat1": (r3(I["fasttext_inductive"]["category1_code"]["precision@k"]), 0.971),
    "qwen3vl - clip cat2": (r3(E["qwen3vl_text"]["category2_code"]["precision@k"] - E["clip_text"]["category2_code"]["precision@k"]), 0.065),
}
bad = {k: (got, want) for k, (got, want) in cv_claims.items() if got != want}
print(f"{len(cv_claims) - len(bad)} / {len(cv_claims)} chiffres vérifiés")
assert not bad, bad'''
