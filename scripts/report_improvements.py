"""Section 6 of the PDF report: the improvement wave (numbers from improvements.json)."""
from __future__ import annotations

from report_common import C1, C2, CAP, I, H1, bullets, fr, n, p, pct, table


def improvements_section() -> list:
    """Section 6: the improvement wave, numbers from improvements.json."""
    s = [p("6. Vague d'amélioration", H1)]
    s.append(p("Les limites mesurées dans les parties 3 et 4 ont guidé quatre améliorations, sans entraînement "
               "supplémentaire, chacune derrière un réglage de <i>config.yaml</i> pour que la version initiale "
               "reste reproductible."))
    s += bullets([
        "<b>CLIP texte multilingue</b> : un encodeur texte distillé de CLIP en 50 langues, dans le même espace "
        "que CLIP image (Reimers et Gurevych, 2020).",
        "<b>Fusion par rang (RRF)</b> de plusieurs encodeurs texte (Cormack et al., 2009) : chaque encodeur "
        "ajoute 1 / (60 + rang). "
        "Chaque méthode gagnait sur un cas différent (TF-IDF caractères : attributs allemands ; FastText : "
        "requêtes courtes ; CLIP : requêtes libres) ; la fusion par rang évite d'aligner leurs échelles.",
        "<b>Reclassement par attributs</b> : les mots de couleur et de matière de la requête (allemand, français, "
        "anglais) sont ramenés aux termes allemands du catalogue ; les 50 premiers candidats qui les portent "
        "reçoivent un bonus.",
        "<b>Produits sans photo</b> : chacun reçoit une image « virtuelle », moyenne des embeddings CLIP image de "
        "ses 5 plus proches voisins par le texte.",
    ])
    s.append(p("Même protocole qu'aux parties 2 à 4 : poids choisis sur les requêtes <i>train</i>, résultats lus "
               "sur le <i>test</i>, règle de choix fixée avant la mesure. Pour la recherche combinée, une nouvelle "
               "tâche mesure ce que le cas « rosa » montrait : la requête est l'image d'un produit et une couleur "
               "qu'il n'a pas, posée en allemand ou en français ; un résultat est pertinent s'il est de la même "
               "sous-catégorie et de cette couleur."))
    T_ = I["text"]
    rows = [["Recherche par texte", "Libres univers", "Libres sous-cat.", "Produits sous-cat.", "2 mots sous-cat.", "Score"]]
    for m in ["clip_text", "mclip_text", "sbert_multilingual", "fasttext", "clip_text+fasttext",
              "hybrid_rrf3", "hybrid_rrf4", "hybrid_rrf4+attributs"]:
        r = T_[m]
        rows.append([m.replace("+attributs", " + attributs"), fr(r[C1]["free"]), fr(r[C2]["free"]),
                     fr(r[C2]["products"]), fr(r[C2]["truncated"]), fr(r["score"])])
    best_row = 1 + ["clip_text", "mclip_text", "sbert_multilingual", "fasttext", "clip_text+fasttext",
                    "hybrid_rrf3", "hybrid_rrf4", "hybrid_rrf4+attributs"].index(I["best"]["text"])
    s.append(table(rows, [4.6, 2.2, 2.4, 2.5, 2.4, 1.5], highlight_rows=(best_row,)))
    s.append(p("Tableau 6 — Recherche par texte (P@10). Score = moyenne des quatre colonnes ; la ligne surlignée "
               "est la méthode retenue.", CAP))
    b, base = T_[I["best"]["text"]], T_["clip_text"]
    lang = b[C1]["free_by_lang"]
    blang = base[C1]["free_by_lang"]
    s.append(p(f"Le CLIP multilingue seul déçoit (score {fr(T_['mclip_text']['score'])}) : meilleur en français, "
               "moins bon en allemand et en anglais. Mais combiné aux autres par la fusion par rang, il apporte "
               f"la meilleure méthode : de {fr(base['score'])} à {fr(b['score'])}, avec un gain marqué sur les "
               f"requêtes de deux mots ({fr(base[C2]['truncated'])} → {fr(b[C2]['truncated'])}). Sur les requêtes "
               f"libres, la P@10 progresse dans l'ensemble ({fr(base[C1]['free'])} → {fr(b[C1]['free'])} en univers), "
               f"nettement en allemand ({fr(blang['de'], 2)} → {fr(lang['de'], 2)}) et en français "
               f"({fr(blang['fr'], 2)} → {fr(lang['fr'], 2)}), mais recule en anglais "
               f"({fr(blang['en'], 2)} → {fr(lang['en'], 2)}) : CLIP seul y restait meilleur, et la fusion lui "
               "adjoint des méthodes au vocabulaire allemand."))
    C_ = I["combined"]
    names = [k for k in C_ if not k.startswith("_")]
    rows = [["Recherche combinée (CLIP image + …)", "α", "Univers", "Sous-cat.", "Couleur (de)", "Couleur (fr)", "Score"]]
    for k in names:
        r = C_[k]
        rows.append([k.replace("clip_vit_b32 + ", ""), fr(r["alpha"], 1), fr(r["test"]["category"][C1]),
                     fr(r["test"]["category"][C2]), fr(r["test"]["attribute"]["de"]), fr(r["test"]["attribute"]["fr"]),
                     fr(r["score"])])
    s.append(table(rows, [5.4, 0.9, 1.6, 1.8, 2.0, 2.0, 1.5], highlight_rows=(1 + names.index(I["best"]["combined"]),)))
    aq = C_["_attribute_queries"]
    s.append(p(f"Tableau 7 — Recherche combinée, P@10 sur le test ({aq['n_test']} requêtes « couleur »). "
               "Les poids α et du reclassement sont choisis sur le train.", CAP))
    bc, bl = C_[I["best"]["combined"]], C_["clip_vit_b32 + clip_text+fasttext"]
    s.append(p("Le reclassement par attributs est le gain le plus net : pour retrouver un produit de la même "
               "sous-catégorie dans la couleur demandée, la P@10 passe de "
               f"{fr(bl['test']['attribute']['de'])} à {fr(bc['test']['attribute']['de'])} en allemand et de "
               f"{fr(bl['test']['attribute']['fr'])} à {fr(bc['test']['attribute']['fr'])} en français, sans "
               f"dégrader la tâche de catégorie ({fr(bl['test']['category'][C1])} → {fr(bc['test']['category'][C1])} "
               f"en univers). Réglage retenu : CLIP image + hybride RRF à trois encodeurs + attributs, "
               f"α = {fr(bc['alpha'], 1)}."))
    cv = I["coverage"]
    s.append(p("<b>Produits sans photo.</b> Pour savoir si une image virtuelle remplace bien une vraie, les produits "
               "de test sont cachés derrière leur image virtuelle, construite avec les seules images du train. La "
               f"P@10 reste comparable ({fr(cv['virtual_for_test_items'][C1])} contre {fr(cv['real'][C1])} en "
               f"univers, {fr(cv['virtual_for_test_items'][C2])} contre {fr(cv['real'][C2])} en sous-catégorie) "
               f"et l'image virtuelle est proche de la vraie (cosinus moyen {fr(cv['virtual_vs_real_cos'], 2)}). "
               f"La recherche par image peut ainsi atteindre {n(cv['n_products_reachable']['after'])} produits au "
               f"lieu de {n(cv['n_products_reachable']['before'])} ; c'est une option de l'application, désactivée "
               "par défaut puisque ces résultats s'affichent sans photo."))
    raw, calb = cv["full_gallery_raw"], cv["full_gallery_calibrated"]
    s.append(p("<b>Deux défauts trouvés en testant l'application.</b> Une image virtuelle est une moyenne de "
               "photos : elle ressemble à tout son voisinage plus qu'aucune vraie photo. Sur la galerie complète, "
               f"les produits sans photo occupaient {pct(raw['share_without_photo_in_top_k'])} des places du top 10 "
               f"pour {pct(cv['gallery_share_without_photo'])} de la galerie. Leurs scores sont maintenant ramenés "
               "sur l'échelle des vraies photos par appariement de quantiles, appris sur les produits du train : "
               f"{pct(calb['share_without_photo_in_top_k'])} des places, une P@10 en hausse en sous-catégorie "
               f"({fr(raw[C2])} → {fr(calb[C2])}) et quasi stable en univers ({fr(raw[C1])} → {fr(calb[C1])}). "
               "Second défaut : quand un produit du catalogue "
               "sert de requête, sa propre photo se retrouvait dans les images virtuelles de ses voisins ; elles "
               "sont désormais reconstruites sans les produits exclus."))
    return s


